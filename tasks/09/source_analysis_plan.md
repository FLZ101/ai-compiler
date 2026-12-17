# Task 09: Source-Code Analysis Guide Plan

## Goal

Create `source_code_analysis_guide.md`, a clear guide to what happens inside
`torch.compile`. It will follow one small example through the main compiler
stages and explain the essential work in each one.

The guide should stand on its own: readers should understand the main path
without having to open PyTorch or Triton's source files. To make that possible,
it will include short excerpts of the important source code, explain them in
plain language, and show where they fit in the pipeline. Source file names,
symbols, and package versions will be included so readers can check the
original code if they want to.

The guide will build on [source_trace.md](source_trace.md), the quick source
map, and [execution_trace.md](execution_trace.md), which follows an example
through compiler artifacts. It should link to those guides instead of
repeating their full contents.

## What the Guide Will Contain

1. **Introduction** — the example, the compiler stages, and the PyTorch and
   Triton versions used for the source excerpts.
2. **Six stage chapters** — one each for TorchDynamo, AOTAutograd, Inductor
   lowering, scheduling and fusion, kernel and wrapper generation, and Triton
   compilation and launch.
3. **A diagram for each stage** — an SVG showing the important parts and how
   calls and data flow between them.
4. **Essential source excerpts** — short pieces of the actual implementation,
   each explained and connected to a labeled part of the diagram.
5. **A final summary** — a table showing what each stage receives, what it
   produces, and where that output goes next.

The same example, `torch.relu(x @ w + b)`, will run through all six chapters so
the reader can follow one continuous path. The intended reader has seen the
basics of `torch.compile` in Tasks 01–08, but may not know where to find or how
to read its implementation.

## Stages and Essential Steps

| Stage | What to explain | Main source files | Input → output |
| --- | --- | --- | --- |
| **1. TorchDynamo** | Catch a Python call; symbolically run its bytecode; create FX nodes and runtime guards; pass the completed graph to the backend. | `torch/_dynamo/eval_frame.py`, `torch/_dynamo/symbolic_convert.py`, `torch/_dynamo/variables/`, `torch/_dynamo/output_graph.py`, `torch/_dynamo/guards.py` | Python frame → FX graph and guards |
| **2. AOTAutograd** | Prepare the captured graph for ahead-of-time work; make mutations explicit and break complex operations into simpler ones; trace forward and backward as needed; split the graph into compiler-ready parts. | `torch/_functorch/aot_autograd.py`, `torch/_functorch/partitioners.py` | Dynamo FX graph → functional ATen forward/backward graphs |
| **3. Inductor lowering** | Start compilation; visit FX operations and find their lowerings; build Inductor's loop-level representation, buffers, and layouts. | `torch/_inductor/compile_fx.py`, `torch/_inductor/graph.py`, `torch/_inductor/lowering.py` | ATen FX graph → Inductor IR and buffers |
| **4. Scheduling and fusion** | Work out dependencies and execution order; decide which operations can run together; form fused groups for code generation. | `torch/_inductor/scheduler.py` | Inductor IR → ordered and possibly fused work |
| **5. Kernel and wrapper generation** | Turn scheduled work into Triton kernels; choose launch settings; generate host code that prepares data and launches the kernels. | `torch/_inductor/codegen/triton.py`, `torch/_inductor/codegen/wrapper.py` | Scheduled work → Triton code and host wrapper |
| **6. Triton compilation and launch** | Specialize the generated JIT function; compile it to a GPU binary; load and launch the compiled kernel. | `triton/runtime/jit.py`, `triton/compiler/compiler.py`, generated wrapper code | Triton JIT function → GPU binary → kernel launch |

## How Each Chapter Will Work

Each chapter will use the same order:

1. **Show the SVG.** Draw the important components as labeled boxes, connect
   them with arrows, and label the data entering and leaving the stage. Use the
   same short labels in the diagram, explanation, and code excerpt.
2. **Explain the steps.** Describe what happens in plain language and in
   execution order. Explain the important choices and changes before asking
   the reader to look at code.
3. **Include the source excerpts.** For each essential step, show a small,
   faithful excerpt from the installed PyTorch or Triton version. Include its
   file, symbol, and version, and connect it to the matching diagram label.
4. **Walk through the code.** Explain the relevant lines, values, and decisions
   in the excerpt. Define any term needed to understand what the code does.
5. **Show the handoff.** State what the step received, what it produced, and
   how the next step uses that result. Link to an existing artifact or script
   when it helps confirm the explanation.

Keep each SVG focused on the essential path. If one stage gets crowded, split
it into smaller diagrams rather than making labels too small or including every
helper function.

## Source Excerpt Rules

- Use short excerpts from the installed package version being documented.
- Keep enough context to make each excerpt understandable; omit unrelated code.
- Mark omitted lines with `...` so excerpts are not mistaken for complete
  functions.
- Explain excerpts in the guide itself. Readers should not need to look up
  unfamiliar terms or open the original files to follow the main path.
- Include file and symbol names, plus the package version, so readers can find
  the original implementation if they want more detail.
- Label any simplified pseudocode as pseudocode; do not present it as source.

## Work Plan

1. Use the existing example and record the active PyTorch and Triton versions.
2. Trace the normal route through the six stages, following only the code
   needed to explain the listed steps.
3. For each stage, make the SVG, select the matching source excerpts, and
   explain how the code implements the diagram.
4. Connect each stage's output to the next stage and to the example's existing
   graph, IR, generated code, or launch artifacts where possible.
5. Read the guide from start to finish and check that the story is clear and
   consistent, even without opening the original source files.

## Keep the Guide Focused

- Cover the normal path for the example. Mention other paths only when they
  change an important step or handoff.
- Focus on control flow, key data structures, and changes in representation.
- Keep the diagram, explanation, and code excerpt aligned: each should help
  explain the same step.
- Prefer stable file and symbol names. Treat line numbers as version-specific.
- Avoid line-by-line commentary, long code listings, and details that do not
  help explain the example or the next stage.
- Reuse Task 09 scripts and artifacts instead of adding duplicate examples.

## Completion Checklist

- [ ] The guide covers all six stages in execution order.
- [ ] Each stage has a clear SVG showing its essential components and handoffs.
- [ ] Each essential step is explained in plain language and linked to a short
      source excerpt in the diagram.
- [ ] Excerpts include enough context, plus their source file, symbol, and
      package version.
- [ ] Readers can follow the main path without opening the original source.
- [ ] Each stage's input, output, and handoff to the next stage are clear.
- [ ] The example connects the stages without unexplained jumps.
- [ ] Existing Task 09 guides and artifacts are linked rather than repeated.
