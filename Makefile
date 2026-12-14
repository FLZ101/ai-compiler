PYTHON ?= python3
VENV ?= .venv
VENV_PIP ?= $(VENV)/bin/pip
VENV_PYTHON ?= $(VENV)/bin/python
VENV_BLACK ?= $(VENV)/bin/black
VENV_PRE_COMMIT ?= $(VENV)/bin/pre-commit
VENV_MARKER ?= $(VENV)/.marker

# PyTorch publishes wheels per CUDA release line, and each wheel bundles its own
# CUDA runtime: the host's nvcc toolkit version is only a proxy for what the
# NVIDIA driver supports. CUDA 12.x drivers (>=525, <580) run every 12.x wheel
# via minor-version compatibility, so CUDA 12 maps to cu126 — the last line
# carrying torch 2.10+, which introduced config.triton.native_matmul.
# Override PYTORCH_CUDA_TAG for a different CUDA line.
NVCC ?= $(shell command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
CUDA_MAJOR := $(shell $(NVCC) --version 2>/dev/null | sed -n 's/.*release \([0-9]*\)\.[0-9]*.*/\1/p')
PYTORCH_CUDA_TAG ?= $(if $(filter 12,$(CUDA_MAJOR)),cu126,cu$(CUDA_MAJOR)0)
PYTORCH_INDEX_URL ?= https://download.pytorch.org/whl/$(PYTORCH_CUDA_TAG)
ifeq ($(PYTORCH_CUDA_TAG),cu121)
TORCH_VERSION ?= 2.5.1+$(PYTORCH_CUDA_TAG)
TRITON_VERSION ?= 3.1.0
PTXAS ?= $(shell command -v ptxas 2>/dev/null || echo /usr/local/cuda/bin/ptxas)
TRITON_ENV := TRITON_PTXAS_PATH=$(PTXAS)
PIP_INDEX_ARGS := --index-url $(PYTORCH_INDEX_URL) --extra-index-url https://pypi.org/simple
else ifeq ($(PYTORCH_CUDA_TAG),cu126)
TORCH_VERSION ?= 2.10.0+$(PYTORCH_CUDA_TAG)
TRITON_VERSION ?= 3.6.0
TRITON_ENV :=
PIP_INDEX_ARGS := --index-url $(PYTORCH_INDEX_URL)
else
TORCH_VERSION ?= 2.14.1+$(PYTORCH_CUDA_TAG)
TRITON_VERSION ?= 3.8.0
TRITON_ENV :=
PIP_INDEX_ARGS := --index-url $(PYTORCH_INDEX_URL)
endif

CMAKE ?= cmake

SCRIPT ?=
LOG_DIR ?= $(dir $(SCRIPT))debug
LOG_FILE ?= $(LOG_DIR)/$(basename $(notdir $(SCRIPT))).log

.PHONY: venv check shell run run-log torchao format-python precommit cuda cuda-clean clean help

$(VENV_MARKER):
	$(PYTHON) -m venv $(VENV)
	$(VENV_PIP) install --upgrade pip
	$(VENV_PIP) install "torch==$(TORCH_VERSION)" "triton==$(TRITON_VERSION)" $(PIP_INDEX_ARGS)
	$(VENV_PIP) install -r requirements-dev.txt
	$(VENV_PRE_COMMIT) install
	touch "$(VENV_MARKER)"

venv: $(VENV_MARKER)

check: venv
	@nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
	$(VENV_PYTHON) -c 'import torch; print(f"torch {torch.__version__}, cuda {torch.version.cuda}, available {torch.cuda.is_available()}, device {torch.cuda.get_device_name(0)}")'
	$(VENV_PYTHON) -c 'import triton; print(f"triton {triton.__version__}")'

shell: venv
	$(VENV_PYTHON)

run: venv
	@test -n "$(SCRIPT)" || { echo "usage: make run SCRIPT=<path.py>"; exit 1; }
	$(TRITON_ENV) $(VENV_PYTHON) $(SCRIPT)

run-log: venv
	@test -n "$(SCRIPT)" || { echo "usage: make run-log SCRIPT=<path.py> [TORCH_LOGS=...] [TORCH_COMPILE_DEBUG=1]"; exit 1; }
	@mkdir -p "$(LOG_DIR)"
	@echo "writing log to $(LOG_FILE)"
	@$(if $(TORCH_LOGS),TORCH_LOGS='$(TORCH_LOGS)') $(if $(TORCH_COMPILE_DEBUG),TORCH_COMPILE_DEBUG='$(TORCH_COMPILE_DEBUG)') $(TRITON_ENV) $(VENV_PYTHON) $(SCRIPT) > "$(LOG_FILE)" 2>&1

torchao: venv
	$(VENV_PIP) install torchao

format-python: venv
	find . -path ./.venv -prune -o -name '*.py' -print0 | xargs -0r $(VENV_BLACK)

precommit: venv
	$(VENV_PRE_COMMIT) run --all-files

cuda:
	$(CMAKE) -S cuda -B cuda/build -DCMAKE_CUDA_COMPILER="$(NVCC)"
	$(CMAKE) --build cuda/build

cuda-clean:
	rm -rf cuda/build

clean: cuda-clean
	rm -rf $(VENV) .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

help:
	@echo "Targets:"
	@echo "  make venv          Bootstrap .venv and install all dependencies"
	@echo "  make check         Verify the CUDA/PyTorch/Triton environment"
	@echo "  make shell         Open a shell with the venv Python"
	@echo "  make run           Run a study script: make run SCRIPT=00_baseline.py"
	@echo "  make run-log       Run a script and write output to its task debug dir"
	@echo "  make torchao       Install TorchAO for the quantization tasks"
	@echo "  make format-python Format Python sources with black from .venv"
	@echo "  make precommit      Run pre-commit on all files"
	@echo "  make cuda          Build the CUDA examples in cuda/build"
	@echo "  make cuda-clean    Remove the CUDA examples build directory"
	@echo "  make clean         Remove the virtualenv, Python caches, and CUDA build directory"
