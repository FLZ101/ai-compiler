# Choosing a CUDA profiling tool

Run the examples from the repository root with the project's CUDA-enabled
`.venv`. Use one profiler per run, and compare the same inputs and execution
mode when measuring a change.

| Tool | Use it to answer | What it reports |
| --- | --- | --- |
| [PyTorch Profiler](https://docs.pytorch.org/docs/stable/profiler.html) | Which PyTorch op or compiled region accounts for GPU work? | Framework-level attribution, CUDA activity, grouped event timings, and an exportable timeline. |
| [Nsight Systems (`nsys`)](https://docs.nvidia.com/nsight-systems/UserGuide/) | Is the GPU busy, or are launches, copies, or synchronization leaving gaps? | A system timeline with CPU-side CUDA calls, GPU kernels and copies, streams, and NVTX ranges. |
| [Nsight Compute (`ncu`)](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) | Why is this particular kernel slow? | Per-kernel hardware metrics such as SM throughput, memory throughput, occupancy, and stall information. |
| CUDA events | Did an implementation get faster? | Elapsed GPU time between two stream events, without operator attribution or hardware counters. |

## PyTorch Profiler: rank work by framework event

```sh
make run SCRIPT=tasks/07/exercise.py
PROFILE=1 make run SCRIPT=tasks/07/transformer_block.py
```

The first command profiles five warmed-up calls and ranks `prof.key_averages()`
by `self_device_time_total`. Each row groups events by key. Self device time is
summed over the profiled occurrences and excludes device time attributed to
child events; it is not wall time. A `Call CompiledFxGraph` key names a compiled
region, not an individual CUDA kernel. The second command prints a top-events
table for the compiled transformer. Don't sum framework and kernel rows: they
can attribute the same GPU work at different levels. To troubleshoot ordering
rather than rank events, export a timeline with `prof.export_chrome_trace(...)`
after profiling.

## Nsight Systems: inspect the launch timeline

```sh
mkdir -p tasks/07/debug
PROFILE=0 nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --force-overwrite=true --output=tasks/07/debug/transformer_nsys \
  .venv/bin/python tasks/07/transformer_block.py

/usr/lib/nsight-systems/host-linux-x64/QdstrmImporter \
  --input-file tasks/07/debug/transformer_nsys.qdstrm \
  --output-file tasks/07/debug/transformer_nsys.nsys-rep &&
nsys stats tasks/07/debug/transformer_nsys.nsys-rep

# nsys stats tasks/07/debug/transformer_nsys.nsys-rep
```

`PROFILE=0` leaves the script's PyTorch Profiler disabled. Open the `.nsys-rep`
in Nsight Systems and inspect steady-state iterations, not compilation and
warmup. Look for large gaps between launches, expensive synchronization calls,
and overlap between streams. The stats command summarizes the events but
cannot show gaps or overlap. To select particular summaries with `--report`,
check `nsys stats --help-reports`: report names vary by version.
Add `--cuda-graph-trace=node` to the profile
command if you need individual CUDA Graph nodes instead of graph-level events;
node tracing can add overhead.

## Nsight Compute: inspect one GPU kernel

Use a kernel name from the timeline or PyTorch trace. This filter targets the
Triton GELU kernel family in the Task 07 trace; adjust it if your generated
names differ. The command skips the first three matching launches and collects
metrics for one match.

```sh
PROFILE=0 ncu --kernel-name-base function --kernel-name 'regex:^triton_.*gelu' \
  --launch-skip 3 --launch-count 1 --section SpeedOfLight --section LaunchStats \
  .venv/bin/python tasks/07/transformer_block.py
```

Start with SM and memory throughput to decide which resource to investigate
next. Metric collection may replay the kernel and change cache or concurrency
conditions, so use CUDA events or the Systems timeline for timing comparisons.
The [Task 07 notes](transformer_block.md#nsight-systems) describe environments
where Systems did not capture CUDA rows or Compute reported
`ERR_NVGPUCTRPERM`. Use PyTorch Profiler for attribution if those tools cannot
collect the required data; PyTorch Profiler does not replace hardware counters.

## CUDA events: benchmark steady-state runtime

```sh
make run SCRIPT=tasks/07/transformer_block.py
```

The script warms up each mode, records `torch.cuda.Event(enable_timing=True)`
before and after its timed calls, synchronizes, and divides
`start.elapsed_time(end)` by the number of calls. This reports milliseconds
per iteration for the measured stream, not Python wall-clock latency. For work
on other streams, arrange stream dependencies so it finishes before the end
event if it should count toward the time.
