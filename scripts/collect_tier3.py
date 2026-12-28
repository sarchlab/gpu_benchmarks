#!/usr/bin/env python3
"""Run one validated ROCm library sweep and reduce each physical launch."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'common_python'))
import amd_dispatch as amd

BENCHMARKS = ('hipblaslt_gemm', 'rocblas', 'rocprim', 'rocfft', 'miopen', 'rocsparse',
              'aiter_rmsnorm', 'aiter_rope', 'aiter_silu_and_mul', 'aiter_flash_attention',
              'aiter_paged_attention', 'aiter_per_token_quant', 'aiter_moe_topk')


def profile(exe, parser, plan, folder, args):
    """Validate a single native process against its one-row plan and private trace."""
    folder.mkdir()
    trace_dir = folder / 'trace'
    stdout = folder / 'runs.jsonl'
    with stdout.open('w') as f:
        subprocess.run([amd.profiler(), '--kernel-trace', '--output-format', 'csv',
                        '--output-directory', trace_dir, '--', exe, '--sweep', plan,
                        '--repeats', '1'], stdout=f, **args)
    trace, = trace_dir.rglob('*kernel_trace.csv')
    cmd = [sys.executable, parser, '--plan', plan, '--stdout', stdout,
           '--trace', trace, '--repeats', '1']
    runtime = folder / 'runtime.jsonl'
    if exe.name == 'rocsparse':
        cmd += ['--runtime', runtime]
    data = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, **args).stdout
    operators = [json.loads(line) for line in data.splitlines()]
    prefix = []
    if exe.name == 'rocsparse':
        prefix = [json.loads(line) for line in runtime.read_text().splitlines()]
    if not operators or len(prefix) > 1:
        raise ValueError('expected a nonempty operator sequence and at most one runtime prefix')
    for rows in (operators, prefix):
        if any(row['launch'] != i for i, row in enumerate(rows, 1)):
            raise ValueError('unexpected launch order')
    return operators, prefix


def collect(name, dest, reps, subset, warmup):
    if reps <= 0 or (amd.timer() == 'wave-clock' and reps % 2 == 0):
        raise ValueError('expected a positive odd number of clock samples')
    working = ROOT/'tier3'/name
    scripts = working if (working/'cases.py').exists() else working.parent/'aiter_common'
    env = dict(os.environ, BENCH_PARAM_verify='true', BENCH_PARAM_vector_add_warmup=warmup,
               GPUBENCH_CLOCK_OBJECTS=str(amd.objects(dest)))
    args = dict(cwd=working, env=env, check=True)
    full = subprocess.run([sys.executable, scripts/'cases.py'], stdout=subprocess.PIPE,
                          text=True, **args).stdout.splitlines()
    if subset is None:
        lines = full
    else:
        lines = subset.read_text().splitlines()
        if len(lines) < 2 or lines[0] != full[0] or len(set(lines)) != len(lines) or not set(lines) <= set(full):
            raise ValueError('expected a unique subset of cases.py with the original TSV header')
    dest.mkdir(parents=True, exist_ok=False)
    plan = dest/'cases.tsv'
    plan.write_text('\n'.join(lines)+'\n')
    exe = working / name
    with (dest/'run.json').open('w') as f:
        json.dump(dict(benchmark=name, repetitions=reps, timer=amd.timer(), arch=amd.target(),
                       vector_add_warmup=warmup == 'true', process_per_sample=True), f)
    if name == 'miopen':
        with (dest/'solutions.tsv').open('w') as f:
            subprocess.run([exe, '--solutions', plan], stdout=f, **args)
    ids = {line: i for i, line in enumerate(full[1:], 1)}
    fields = full[0].split('\t')
    records, operators, runtime = [], [], []
    for line in lines[1:]:
        case = ids[line]
        folder = dest / f'case-{case}'
        folder.mkdir()
        one = folder / 'case.tsv'
        one.write_text(f'{full[0]}\n{line}\n')
        for rep in range(1, reps + 1):
            ops, prefix = profile(exe, scripts/'collect.py', one, folder/f'rep-{rep}', args)
            for row in prefix + ops:
                if (row['repetition'] != 1 or '\t'.join(str(row[k]) for k in fields) != line or
                        row['vector_add_warmup'] != (warmup == 'true') or
                        ('object_sha256' in row) != (amd.timer() == 'wave-clock')):
                    raise ValueError('unexpected case, repetition, warmup or measurement protocol')
                row['repetition'] = rep
            # The exported operator ordinals exclude rocSPARSE's runtime copy.
            # Restore physical ordinals only for the positional medians.
            operators.extend(ops)
            runtime.extend(prefix)
            for launch, row in enumerate(prefix + ops, 1):
                records.append(dict(row, benchmark=name, case=case, launch=launch))

    keys = ('benchmark', 'case', 'launch')
    if name == 'miopen':
        # Recreating the library handle can change the selected solution.
        keys += ('algorithm', 'solution_id', 'fallback', 'workspace_bytes')
    summary = list(amd.medians(records, keys, reps))
    with (dest/'measurements.jsonl').open('w') as f:
        for row in operators:
            print(json.dumps(row), file=f)
    if name == 'rocsparse':
        with (dest/'runtime.jsonl').open('w') as f:
            for row in runtime:
                print(json.dumps(row), file=f)
    with (dest/'medians.jsonl').open('w') as f:
        for record in sorted(summary, key=lambda r: (r['case'], r['launch'])):
            print(json.dumps(record), file=f)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('benchmark', choices=BENCHMARKS)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--vector-add-warmup', choices=('false', 'true'), default='false')
    args = parser.parse_args()
    collect(args.benchmark, args.output.resolve(), args.repeats, args.plan, args.vector_add_warmup)
