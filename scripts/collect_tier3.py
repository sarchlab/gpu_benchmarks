#!/usr/bin/env python3
"""Run one validated ROCm library sweep and reduce each physical launch."""
import argparse
import csv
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
                       vector_add_warmup=warmup == 'true'), f)
    if name == 'miopen':
        with (dest/'solutions.tsv').open('w') as f:
            subprocess.run([exe, '--solutions', plan], stdout=f, **args)
    raw = dest/'trace'
    stdout = dest/'runs.jsonl'
    with stdout.open('w') as f:
        subprocess.run([amd.profiler(), '--kernel-trace', '--output-format', 'csv',
                        '--output-directory', raw, '--', exe, '--sweep', plan,
                        '--repeats', str(reps)], stdout=f, **args)
    trace, = raw.rglob('*kernel_trace.csv')
    cmd = [sys.executable, scripts/'collect.py', '--plan', plan, '--stdout', stdout,
           '--trace', trace, '--repeats', str(reps)]
    runtime = dest/'runtime.jsonl'
    if name == 'rocsparse':
        cmd += ['--runtime', runtime]
    data = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, **args).stdout
    (dest/'measurements.jsonl').write_text(data)
    records = [json.loads(line) for line in data.splitlines()]
    fields = lines[0].split('\t')
    if runtime.exists():
        # Reconstitute physical order after rocSPARSE classified the D2D
        # prefix. Preserve the operator-only and runtime files separately.
        prefix = [json.loads(line) for line in runtime.read_text().splitlines()]
        def key(row):
            return tuple(row[k] for k in (*fields, 'repetition'))
        copied = {key(row) for row in prefix}
        for row in records:
            if key(row) in copied:
                row['launch'] += 1
        records = prefix + records
    ids = {tuple(row[k] for k in fields): i for i, row in enumerate(csv.DictReader(full, delimiter='\t'), 1)}
    for row in records:
        row['benchmark'] = name
        row['case'] = ids[tuple(str(row[k]) for k in fields)]
        if (row['vector_add_warmup'] != (warmup == 'true') or
                ('object_sha256' in row) != (amd.timer() == 'wave-clock')):
            raise ValueError('unexpected warmup or measurement protocol')
    summary = amd.medians(records, ('benchmark', 'case', 'launch'), reps)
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
