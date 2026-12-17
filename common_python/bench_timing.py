"""
bench_timing.py  (Python / Triton)

Python counterpart of common_cuda/bench_timing.h for the tier4 Triton and
tier5 LLM benchmarks (llm_prefill.py): same contract, output protocol and timing bracket.

Contract:
  - Each process runs the operation under test EXACTLY ONCE and times it.
    Repetition across fresh processes is the harness's job (gpubench --reps);
    there is no in-program warmup or iteration loop.
  - Triton compiles a kernel on its first launch. precompile() compiles and
    loads it WITHOUT launching it, so the single timed launch is the only
    launch of that kernel in the process (an instruction trace then holds
    exactly the timed launch, and no compile time falls inside the bracket).
  - When BENCH_PARAM_vector_add_warmup is on (default), a clock warmer runs
    immediately before the timed launch: a read-modify-write over a 768 MB
    scratch buffer (far above the H100's 50 MB L2), repeated to ~100 ms of
    sustained load so the GPU clock ramps up from idle, the last pass evicting
    the benchmark's data from L2. The launch is then measured cold-cache at a
    boosted clock (matching a cold-cache simulator). With it off, the launch
    is timed as-is.
  - The timed bracket records BOTH host wall-clock (perf_counter around launch
    + sync) and device time (torch.cuda.Event pair around the launch), and is
    an NVTX range named BENCH_NVTX_RANGE ("gpubench_timed"), so
    `gpubench run --profilers nsys,ncu` keeps only the kernels launched in it.
  - Setup (input generation, allocation) and verification stay outside it.
  - Benchmarks emit raw times and work-descriptor params only; derived metrics
    (GB/s, TFLOPS) are computed downstream from the DB.

Output protocol (JSON lines on stdout, nothing else may be printed there):
  {"type":"kernel","name":<op>,"iter":0,"time_ms":<gpu event ms>,
   "host_time_ms":<host ms>,"params":{...}}      one line per kernel
  {"type":"summary","total_time_ms":<sum of all gpu event ms>}
"""

import json
import os
import sys
import time

import torch

BENCH_NVTX_RANGE = 'gpubench_timed'      # BENCH_NVTX_RANGE in common_cuda/bench_timing.h
BENCH_WARMER_BYTES = 768 * 1024 * 1024    # far above any NVIDIA L2
BENCH_WARMER_TARGET_MS = 100.0            # sustained load for the clock to ramp up

_warmer_buf = None


def vector_add_warmup():
    """BENCH_PARAM_vector_add_warmup, default on; 0/false/no switch it off."""
    v = os.environ.get('BENCH_PARAM_vector_add_warmup', '')
    return not v or v[0] not in '0fFnN'


def warmer_run():
    """Untimed, synced: repeat a >L2 read-modify-write pass until ~100 ms of
    sustained load has run (clock boost), the last pass evicting L2."""
    global _warmer_buf
    if _warmer_buf is None:
        _warmer_buf = torch.ones(BENCH_WARMER_BYTES // 4, device='cuda', dtype=torch.float32)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    while (time.perf_counter() - t0) * 1e3 < BENCH_WARMER_TARGET_MS:
        _warmer_buf.mul_(1.0000001).add_(0.0000001)
        torch.cuda.synchronize()


def precompile(kernel, grid, *args, **kwargs):
    """Compile and load a @triton.jit kernel for these arguments without launching it.

    The later `kernel[grid](*args, **kwargs)` then finds it in Triton's cache."""
    if not hasattr(kernel, 'warmup'):
        sys.exit('bench_timing: this Triton has no JITFunction.warmup; cannot compile '
                 'without launching (Triton >= 2.1 is required)')
    compiled = kernel.warmup(*args, grid=grid, **kwargs)
    init = getattr(compiled, '_init_handles', None)
    if callable(init):          # load the module now, not on the timed launch
        init()
    return compiled


def time_once(launch):
    """Run launch() once inside the timed bracket; returns (gpu_ms, host_ms)."""
    if vector_add_warmup():
        warmer_run()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    torch.cuda.nvtx.range_push(BENCH_NVTX_RANGE)
    t0 = time.perf_counter()
    start.record()
    launch()
    stop.record()
    stop.synchronize()
    host_ms = (time.perf_counter() - t0) * 1e3
    torch.cuda.nvtx.range_pop()
    return start.elapsed_time(stop), host_ms


class Recorder:
    """Collects one record per kernel, then prints them with the summary."""

    def __init__(self, params):
        self.params = params
        self.records = []

    def run(self, name, launch):
        """Warm (if on), time launch() once, and keep the record under name."""
        gpu_ms, host_ms = time_once(launch)
        self.records.append((name, gpu_ms, host_ms))
        print('%s: gpu = %.3f ms, host = %.3f ms' % (name, gpu_ms, host_ms), file=sys.stderr)
        return gpu_ms

    def emit(self):
        total = 0.0
        for name, gpu_ms, host_ms in self.records:
            g = '%.6f' % gpu_ms
            total += float(g)       # the summary is the sum of the printed values
            print('{"type":"kernel","name":%s,"iter":0,"time_ms":%s,"host_time_ms":%.6f,"params":%s}'
                  % (json.dumps(name), g, host_ms, json.dumps(self.params, separators=(',', ':'))))
        print('{"type":"summary","total_time_ms":%.6f}' % total)
        sys.stdout.flush()


def env_param(name, default, cast=str):
    """BENCH_PARAM_<name> from the environment, cast; the default when unset."""
    v = os.environ.get('BENCH_PARAM_' + name)
    return cast(v) if v not in (None, '') else default
