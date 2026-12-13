# Task 06: Low-Bit Quantization (`W4A16` Fused Dequant-GEMM) & Alignment Hints

## 1. Why LLM Inference Needs Fused `W4A16` Kernels

During autoregressive LLM token generation (`batch = 1..16`), linear layers compute $Y = X W$ where $X \in \mathbb{R}^{M \times K}$ (`fp16`) has small $M$, while $W \in \mathbb{R}^{K \times N}$ has tens of millions of weights:
- Arithmetic intensity is $\approx 2M$ FLOPs per weight element. For $M = 8$, reading `fp16` weights (2 bytes) yields only $8$ FLOP/byte—far below a GPU's ~100–300 FLOP/byte ridge point. Generation is strictly **weight-bandwidth bound**.
- Packing 8 unsigned 4-bit weights (`uint4` $\in [0, 15]$) into a single `int32` shrinks weight DRAM traffic by **$4\times$** (plus negligible per-group FP16 `scales` and `zeros` of group size `G = 128`).
- **Why unfused PyTorch dequantization loses**: Dequantizing `qweight -> fp16` into a temporary $[K, N]$ tensor in HBM and then calling `torch.matmul` writes $2KN$ bytes and reads $2KN$ bytes right back—destroying the $4\times$ bandwidth savings!
- **Fused Triton `W4A16`**: Loads packed `int32` (`0.5` bytes/weight) once from DRAM, unpacks `>> (4 * sub_k) & 0xF` **in registers**, applies `(q - zero) * scale` **in registers**, and feeds the FP16 tile straight into Tensor Core `tl.dot(x, w_fp16, acc)`!

## 2. Bitwise Packing Layout Along $K$

Pack 8 consecutive $K$-rows into one `int32` (`qweight` has shape `[K // 8, N]`, dtype `int32`):

$$\text{qweight}[k // 8, n] = \sum_{r=0}^{7} \left(W^{\text{int4}}_{8(k//8) + r, \, n} \; \& \; \text{0xF}\right) \ll (4r)$$

Inside the Triton K-loop (`offs_k = k_start + tl.arange(0, BLOCK_K)`):
```python
packed = tl.load(qw_ptr + (offs_k[:, None] // 8) * stride_qwk + offs_n[None, :] * stride_qwn)
shifts = (offs_k[:, None] % 8) * 4
w_u4   = (packed >> shifts) & 0xF                       # integer bit-extract -> LOP3 / SHF in SASS!
w_fp16 = (w_u4.to(tl.float16) - zeros) * scales         # register-only dequantization
acc    = tl.dot(a, w_fp16, acc)                         # HMMA Tensor Core accumulate
```
Notice a subtle win in Triton's `Coalesce` + `ReduceDataDuplication` passes: even though `offs_k // 8` repeats each packed row index 8 times along axis 0, reading coalesced along `offs_n` (`stride_qwn == 1`) hits L1/SMEM cleanly and unpacks 8 4-bit nibbles per 32-bit word.

## 3. Compiler Alignment & Contiguity Hints (`tl.multiple_of`, `tl.max_contiguous`)

Triton's `Coalesce` pass only emits 128-bit `LDG.E.128` (`ld.global.v4.b32`) if it can **statically prove** in MLIR that:
1. Base pointer is 16-byte aligned (`tt.divisibility = 16`, inferred automatically from `tensor.data_ptr() % 16 == 0`).
2. Row stride is a multiple of the vector width (`tl.multiple_of(stride, 8)` or runtime `% 16 == 0` specialization).
3. Consecutive threads hold contiguous offsets (`tl.max_contiguous(offs_n, BLOCK_N)`).

When `offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N` uses modulo `% N` to keep pointers in bounds without masks, `% N` destroys static contiguity proof unless you annotate:
```python
offs_bn = tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_N), BLOCK_N)
```
That single annotation restores 128-bit vectorized loads in PTX/SASS!

## 4. Run & Exercise

```bash
make run SCRIPT=triton/06/quantized_gemm.py
make run SCRIPT=triton/06/exercise.py -- --check-solution
```
