"""Task 09 Exercise: Persistent SwiGLU Custom `@triton_op` Compatible with `torch.compile(fullgraph=True)`.

Goal:
  Every modern LLM MLP (LLaMA, Qwen, DeepSeek, Mistral) applies **SwiGLU** to `[M, 2*N]` projections
  (or separate `gate` `[M, N]` and `up` `[M, N]` tensors):
      fwd:   y = silu(gate) * up     where  silu(g) = g * sigmoid(g)
      bwd:   s = sigmoid(gate)
             silu_g = gate * s
             d_up   = dy * silu_g
             d_gate = dy * up * s * (1 + gate * (1 - s))

  Implement:
    1. SM-persistent forward kernel `swiglu_fwd_kernel` (`for pid in range(tl.program_id(0), num_tiles, tl.num_programs(0)):`)
    2. SM-persistent backward kernel `swiglu_bwd_kernel` computing `(d_gate, d_up)` in one fused pass
    3. Register both inside `@triton_op` with `wrap_triton` + `register_autograd` so
       `torch.compile(fn, fullgraph=True)` traces forward + backward with ZERO graph breaks!

Run:
  make run SCRIPT=triton/09/exercise.py -- --check-solution
"""

import argparse
import torch
from torch.library import triton_op, wrap_triton
import triton
import triton.language as tl

NUM_SMS = torch.cuda.get_device_properties(0).multi_processor_count


@triton.jit
def swiglu_fwd_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    # TODO(Task 09): Write an SM-persistent loop over tile IDs `tile_id` from `tl.program_id(0)`
    # to `tl.cdiv(n_elements, BLOCK)` stepping by `tl.num_programs(0)`:
    #   compute `y = (g * tl.sigmoid(g)) * u` in fp32 and store back in `out_ptr.dtype.element_ty`.
    tile_id = tl.program_id(0)
    offs = tile_id * BLOCK + tl.arange(0, BLOCK)
    tl.store(
        out_ptr + offs,
        tl.zeros((BLOCK,), dtype=out_ptr.dtype.element_ty),
        mask=offs < n_elements,
    )


@triton.jit
def swiglu_bwd_kernel(
    dy_ptr, gate_ptr, up_ptr, dgate_ptr, dup_ptr, n_elements, BLOCK: tl.constexpr
):
    # TODO(Task 09): Write an SM-persistent loop computing `d_gate` and `d_up` in fp32 and storing both.
    tile_id = tl.program_id(0)
    offs = tile_id * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    z = tl.zeros((BLOCK,), dtype=dgate_ptr.dtype.element_ty)
    tl.store(dgate_ptr + offs, z, mask=mask)
    tl.store(dup_ptr + offs, z, mask=mask)


@triton.jit
def solution_swiglu_fwd_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    num_tiles = tl.cdiv(n_elements, BLOCK)
    for tile_id in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        offs = tile_id * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = (g * tl.sigmoid(g)) * u
        tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def solution_swiglu_bwd_kernel(
    dy_ptr, gate_ptr, up_ptr, dgate_ptr, dup_ptr, n_elements, BLOCK: tl.constexpr
):
    num_tiles = tl.cdiv(n_elements, BLOCK)
    for tile_id in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        offs = tile_id * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        sig = tl.sigmoid(g)
        silu_g = g * sig
        d_up = dy * silu_g
        d_gate = dy * u * sig * (1.0 + g * (1.0 - sig))

        tl.store(dgate_ptr + offs, d_gate.to(dgate_ptr.dtype.element_ty), mask=mask)
        tl.store(dup_ptr + offs, d_up.to(dup_ptr.dtype.element_ty), mask=mask)


USE_SOLUTION = False


@triton_op("ai_compiler_tutorial::persistent_swiglu_fwd", mutates_args=())
def persistent_swiglu_fwd(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    gate_c = gate.contiguous()
    up_c = up.contiguous()
    out = torch.empty_like(gate_c)
    n_elements = out.numel()
    BLOCK = 1024
    num_ctas = min(triton.cdiv(n_elements, BLOCK), NUM_SMS * 4)
    if USE_SOLUTION:
        wrap_triton(solution_swiglu_fwd_kernel)[(num_ctas,)](
            gate_c, up_c, out, n_elements, BLOCK=BLOCK
        )
    else:
        wrap_triton(swiglu_fwd_kernel)[(num_ctas,)](gate_c, up_c, out, n_elements, BLOCK=BLOCK)
    return out


@triton_op("ai_compiler_tutorial::persistent_swiglu_bwd", mutates_args=())
def persistent_swiglu_bwd(
    dy: torch.Tensor, gate: torch.Tensor, up: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    dy_c = dy.contiguous()
    gate_c = gate.contiguous()
    up_c = up.contiguous()
    dgate = torch.empty_like(gate_c)
    dup = torch.empty_like(up_c)
    n_elements = gate_c.numel()
    BLOCK = 1024
    num_ctas = min(triton.cdiv(n_elements, BLOCK), NUM_SMS * 4)
    if USE_SOLUTION:
        wrap_triton(solution_swiglu_bwd_kernel)[(num_ctas,)](
            dy_c, gate_c, up_c, dgate, dup, n_elements, BLOCK=BLOCK
        )
    else:
        wrap_triton(swiglu_bwd_kernel)[(num_ctas,)](
            dy_c, gate_c, up_c, dgate, dup, n_elements, BLOCK=BLOCK
        )
    return dgate, dup


def _setup_ctx(ctx, inputs, output):
    del output
    gate, up = inputs
    ctx.save_for_backward(gate, up)


def _bwd(ctx, dy):
    gate, up = ctx.saved_tensors
    return persistent_swiglu_bwd(dy, gate, up)


persistent_swiglu_fwd.register_autograd(_bwd, setup_context=_setup_ctx)


def main() -> None:
    global USE_SOLUTION
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-solution", action="store_true")
    args = parser.parse_args()
    USE_SOLUTION = args.check_solution

    torch.manual_seed(0)
    M, N = 513, 1536  # awkward M so persistent loop spans multiple uneven waves!

    g_ref = torch.randn((M, N), device="cuda", dtype=torch.float16, requires_grad=True)
    u_ref = torch.randn((M, N), device="cuda", dtype=torch.float16, requires_grad=True)
    dy = torch.randn((M, N), device="cuda", dtype=torch.float16)

    y_ref = torch.nn.functional.silu(g_ref) * u_ref
    y_ref.backward(dy)

    compiled_fn = torch.compile(lambda g, u: persistent_swiglu_fwd(g, u) * 0.5, fullgraph=True)
    g_tri = g_ref.detach().clone().requires_grad_(True)
    u_tri = u_ref.detach().clone().requires_grad_(True)
    y_tri = compiled_fn(g_tri, u_tri)
    y_tri.backward(dy * 2.0)

    torch.testing.assert_close(y_tri, y_ref * 0.5, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(g_tri.grad, g_ref.grad, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(u_tri.grad, u_ref.grad, atol=2e-3, rtol=2e-3)
    print(
        "[Task 09 Exercise] Persistent SwiGLU `@triton_op` under `torch.compile(fullgraph=True)` passed!"
    )


if __name__ == "__main__":
    main()
