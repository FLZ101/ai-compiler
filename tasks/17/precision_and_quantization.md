# Task 17: Numerical Precision (`TF32`, `AMP` + `GradScaler`, `FP8`) & Fused Quantized GEMMs

Modern NVIDIA Tensor Cores provide massive throughput steps across numerical formats—each trading dynamic range or mantissa bits for compute & HBM bandwidth:

| Format | Sign / Exp / Mantissa | Bytes | Tensor Core Hardware | Primary Role |
| --- | --- | --- | --- | --- |
| `FP32` (`highest`) | $1 / 8 / 23$ | 4 B | SIMT CUDA Cores | Master weights, reductions, loss |
| `TF32` (`high`) | $1 / 8 / 10$ | 4 B (in FP32 storage) | Ampere+ (`sm_80+`) | Drop-in 3–6$\times$ faster FP32 GEMM |
| `BF16` | $1 / 8 / 7$ | 2 B | Ampere+ (`sm_80+`) | Training default (FP32 exponent range, no GradScaler needed) |
| `FP16` | $1 / 5 / 10$ | 2 B | Volta+ (`sm_70+`) | Higher precision than BF16, requires `GradScaler` for underflow |
| `FP8` (`e4m3fn` / `e5m2`) | $1 / 4 / 3$ or $1 / 5 / 2$ | 1 B | Ada/Hopper+ (`sm_89+`) | Native `torch._scaled_mm` FP8 GEMM (storage works on `sm_86`) |
| `INT8` (`torch._int_mm`) | 8-bit two's complement | 1 B | Turing/Ampere+ (`sm_75+`) | W8A8 & W8A16 quantized inference |

## 1. `torch.amp.autocast` & `GradScaler` Under `torch.compile`

- `torch.amp.autocast("cuda", dtype=torch.bfloat16 | torch.float16)` pushes `AutocastCUDA` onto the C++ dispatch key set:
  - **Cast-to-lower-precision list**: `mm`, `bmm`, `linear`, `conv2d` cast inputs to FP16/BF16 for Tensor Cores.
  - **Promote-to-FP32 list**: `softmax`, `layer_norm`, `rms_norm`, `cross_entropy`, reductions stay in FP32 to prevent catastrophic cancellation or overflow.
- Under `torch.compile`, Inductor **fuses the FP16$\leftrightarrow$FP32 casts** directly into producer/consumer Triton kernels so mixed precision incurs zero extra HBM traffic!

## 2. INT8 Tensor Core `torch._int_mm` & Inductor Epilogue Fusion

On Ampere (`sm_80` / `sm_86`) and newer GPUs:
- **W8A16 Weight-Only Quantization** stores weights in `int8` ($2\times$ smaller than FP16) and fuses `(w_int8.to(fp16) * scale)` into the GEMM or Triton consumer.
- **W8A8 Dynamic Quantization** quantizes activations per-token (`x_q, x_scale`), runs `torch._int_mm(x_q, w_q_t) -> int32` on **INT8 Tensor Cores**, and fuses `(acc_i32.to(bf16) * x_scale * w_scale)` into a single Inductor epilogue!

> **TorchAO Note**: In production repositories with `torchao` installed (`make torchao`), `from torchao.quantization import quantize_, int8_weight_only, int8_dynamic_activation_int8_weight` wraps `nn.Linear` weights in traceable Tensor subclasses (just like `SymmetricInt8Tensor` in Task 10) using these exact `torch._int_mm` / dequant primitives under the hood.

## Run

```bash
make run SCRIPT=tasks/17/precision_and_quantization.py
make run SCRIPT=tasks/17/exercise.py
make run SCRIPT=tasks/17/exercise.py -- --check-solution
```
