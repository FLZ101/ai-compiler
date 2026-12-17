# A Guided Tour of the `torch.compile` Source

This index links six standalone guides. Each guide includes the running example,
its stage diagram, and the essential source excerpts and explanations for that
stage.

## The Running Example

```python
import torch
import torch._inductor.config as inductor_config

inductor_config.triton.native_matmul = True

@torch.compile
def matmul_bias_relu(x, w, b):
    return torch.relu(x @ w + b)

x = torch.randn(256, 256, device="cuda")
w = torch.randn(256, 256, device="cuda")
b = torch.randn(256, device="cuda")
out = matmul_bias_relu(x, w, b)
torch.cuda.synchronize()
```

## The Route at a Glance

| Stage | Essential work | Representation passed on | Standalone guide |
| --- | --- | --- | --- |
| 1. TorchDynamo | Symbolically trace Python; record reuse conditions | Python frame → FX graph + guards | [Read](source_code_analysis_guide_dynamo.md) |
| 2. AOTAutograd | Prepare and capture a functional ATen graph | Dynamo graph → ATen FX graph | [Read](source_code_analysis_guide_aot.md) |
| 3. Inductor lowering | Turn operators into loops, buffers, and dependencies | ATen FX graph → Inductor IR | [Read](source_code_analysis_guide_inductor.md) |
| 4. Scheduling | Order work and fuse compatible operations | Inductor IR → scheduled nodes | [Read](source_code_analysis_guide_scheduler.md) |
| 5. Code generation | Emit GPU kernel code and its host-side launch | Scheduled nodes → Triton function + wrapper | [Read](source_code_analysis_guide_codegen.md) |
| 6. Triton runtime/compiler | Specialize, compile, cache, and launch | JIT function → GPU work | [Read](source_code_analysis_guide_triton.md) |

## End-to-End Example

For output position `(i, j)`, all six stages preserve this computation:

```text
out[i, j] = max(x[i, 0] * w[0, j] + ... + x[i, 255] * w[255, j] + b[j], 0)
```
