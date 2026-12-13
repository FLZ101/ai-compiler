# Task 18: Fused Scaled Dot-Product Attention (`SDPA`) Backends & `FlexAttention`

Naive attention (`softmax(Q @ K.T / sqrt(d)) @ V`) materializes an $O(B \cdot H \cdot S^2)$ score matrix in HBM—at $S = 8192$, even FP16 attention scores consume $128\text{ MiB}$ *per head* and stall on memory bandwidth. PyTorch 2 provides two complementary fused-attention interfaces that keep the $S \times S$ matrix **entirely inside SRAM registers**.

```mermaid
flowchart LR
  subgraph SDPA ["F.scaled_dot_product_attention + sdpa_kernel(...)"]
    Flash["SDPBackend.FLASH_ATTENTION (FP16/BF16, Ampere+ sm_80+)"]
    MemEff["SDPBackend.EFFICIENT_ATTENTION (xFormers CUTLASS)"]
    Math["SDPBackend.MATH (Unfused C++/Inductor fallback)"]
  end
  subgraph Flex ["torch.nn.attention.flex_attention (Compiled Triton Template)"]
    Score["score_mod(score, b, h, q_idx, kv_idx): ALiBi / Tanh Softcap / RoPE"] --> Kernel["Inductor Fused FlashAttention Triton Kernel"]
    Mask["create_block_mask(mask_mod): Skips 100%-masked KV tiles in O(S * W)!"] --> Kernel
  end
```

## 1. `F.scaled_dot_product_attention` & `sdpa_kernel`

`torch.nn.attention.sdpa_kernel([SDPBackend.FLASH_ATTENTION, ...])` explicitly constrains which C++ fused kernel PyTorch selects:
- **FlashAttention-2** (`SDPBackend.FLASH_ATTENTION`): Online-softmax tiling in SRAM; requires `FP16`/`BF16`, head dim $D \le 256$, CUDA `sm_80+` (including `sm_86`), and no arbitrary dense float bias.
- **Memory-Efficient Attention** (`SDPBackend.EFFICIENT_ATTENTION`): Supports broader head dimensions and arbitrary `attn_mask` biases.
- Under `torch.compile`, SDPA lowers directly to `aten._scaled_dot_product_flash_attention` / `aten._scaled_dot_product_efficient_attention` without decomposing back to $O(S^2)$ math!

## 2. `FlexAttention`: Programmable FlashAttention via `torch.compile`

Historically, adding **Gemma-2 logit soft-capping** ($\tanh(\text{score} / c) \cdot c$), **ALiBi** ($-\alpha_h |q - k|$), **document masking**, or **sliding-window causal masks** forced falling back from FlashAttention to $O(S^2)$ unfused attention or writing 1,000 lines of custom CUDA.
- `flex_attention(q, k, v, score_mod=..., block_mask=...)` traces your 3-line Python `score_mod` and lowers it directly into Inductor's Triton FlashAttention template—inlining the scalar math on registers right between `tl.dot(q, kT)` and the online softmax update!
- `create_block_mask(mask_mod, B, H, Q_LEN, KV_LEN, device="cuda")` classifies 2D `(Q_BLOCK, KV_BLOCK)` tiles into:
  1. **Full blocks** (executed with *zero* elementwise mask predicates),
  2. **Partial boundary blocks** (mask predicate evaluated in-register),
  3. **Empty blocks** (**completely skipped**—never even loaded from HBM!).

## Run

```bash
make run SCRIPT=tasks/18/attention_sdpa_and_flex.py
make run SCRIPT=tasks/18/exercise.py
make run SCRIPT=tasks/18/exercise.py -- --check-solution
```
