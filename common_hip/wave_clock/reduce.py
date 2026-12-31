#!/usr/bin/env python3
"""Publish verified per-position medians for a completed dispatch campaign."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import os
import sys
import tempfile

from collect import DIMS, FIELDS, verify_stream

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'common_python'))
import amd_dispatch as amd


def layout_warmup_matches(prefix, enabled):
    if enabled != 'true':
        return enabled == 'false' and not prefix
    # hipMemset for the scratch buffer can appear as a single ROCclr dispatch.
    fill = '__amd_rocclr_fillBufferUnAligned'
    if prefix and prefix[0]['kernel_symbol'] == prefix[0]['kernel'] == fill:
        prefix = prefix[1:]
    # bench_warmer_run launches at least once, then repeats to a time budget.
    return bool(prefix) and all(
        r['kernel_symbol'] == '_Z19bench_warmer_kernelPfyi' and
        r['kernel'].partition('(')[0] == 'bench_warmer_kernel' and
        r['workgroup'] == [256, 1, 1] and r['grid'] == [4096 * 256, 1, 1]
        for r in prefix)


def read_run(output, run, case, checked):
    root = output / run['trace_dir']
    if len(run['traces']) != 1:
        raise ValueError('expected one trace per process')
    records = []
    with (root / run['traces'][0]).open(newline='') as f:
        queues = {}
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError('unexpected trace format')
        for i, row in enumerate(reader, 1):
            if 'Duration_ns' not in row or int(row['Dispatch_Id']) != i:
                raise ValueError('legacy, missing, or misordered dispatch')
            item = amd.timing(row)
            amd.check_records([item], checked, output)
            queue = queues.setdefault((row['Agent_Id'], row['Queue_Id']), len(queues))
            dims = [int(row[k]) for k in DIMS]
            if min(dims) <= 0 or any(g % w for g, w in zip(dims[:3], dims[3:])):
                raise ValueError('invalid geometry')
            records.append(dict(item, kernel=row['Kernel_Name'], grid=dims[:3],
                                workgroup=dims[3:], queue=queue, timer='wave-clock'))
    if case['benchmark'] == 'empty_kernel' and 'stream_index' in case['parameters']:
        params = case['parameters']
        size = params['block_size']
        if (len(records) != 1 or records[0]['kernel_symbol'] != '_Z12empty_kernelv' or
                case['axis'] != 'num_blocks' or records[0]['workgroup'] != [size, 1, 1] or
                records[0]['grid'] != [case['x'] * size, 1, 1]):
            raise ValueError('unexpected empty-kernel dispatch or geometry')
        verify_stream(root, params['stream_index'], *next(iter(queues)))
    if case['benchmark'] == 'instruction_fetch_layout':
        params = case['parameters']
        symbol = f"instruction_fetch_layout_{case['x']}"
        prefix, pair = records[:-2], records[-2:]
        if (case['axis'] != 'shift_bytes' or params['launch_count'] != 2 or
                params['waves_per_group'] != 4 or params['workgroups'] not in (1, 16) or
                not layout_warmup_matches(prefix, params['vector_add_warmup']) or
                len(pair) != 2 or pair[0]['queue'] != pair[1]['queue'] or
                amd.identity(pair[0]) != amd.identity(pair[1]) or
                any(r['kernel_symbol'] != symbol or r['gpu_arch'] != 'gfx942' or
                    r['workgroup'] != [256, 1, 1] or
                    r['grid'] != [256 * params['workgroups'], 1, 1] for r in pair)):
            raise ValueError('unexpected instruction-fetch layout dispatch pair')
        # Only the target pair has stable launch positions across processes.
        return pair
    if case['benchmark'] == 'memory_bandwidth':
        if not any(r['kernel_symbol'].startswith('__amd_rocclr_copyBuffer') for r in records):
            raise ValueError('missing ROCclr device-to-device dispatch')
    if case['benchmark'] == 'pcie_bandwidth':
        before = len(records)
        # This benchmark times HIP host transfers, including concurrent
        # bidirectional streams. It does not have a timed compute kernel.
        for line in (root/'benchmark.jsonl').read_text().splitlines():
            if not line.startswith('{'):
                continue
            event = json.loads(line)
            if event['type'] != 'kernel':
                continue
            ns = round(event['time_ms'] * 1e6)
            if event['name'] not in ('memcpy_h2d', 'memcpy_d2h', 'memcpy_bidir') or ns <= 0:
                raise ValueError('invalid DMA measurement')
            records.append(dict(kernel=event['name'], duration_ns=ns, timer='transfer'))
        if len(records) == before:
            raise ValueError('missing host-transfer result')
    if not records:
        raise ValueError('no measured dispatch')
    return records


def reduce(output):
    info = json.loads((output/'collection.json').read_text())
    plan = json.loads((output/'plan.json').read_text())
    reps = info['repetitions']
    if info['timer'] != 'wave-clock' or reps <= 0 or reps % 2 == 0:
        raise ValueError('expected an odd number of wave-clock repetitions')
    runs = {}
    with (output/'runs.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            key = row['case'], row['rep']
            if key in runs or row['status'] != 'ok':
                raise ValueError('duplicate or failed repetition')
            runs[key] = row
    checked = {}
    changed = []
    with tempfile.TemporaryDirectory(dir=output) as staging:
        result = Path(staging)/'medians.jsonl'
        with result.open('w') as f:
            for case in plan:
                positions = {}
                signature = None
                mismatch = False
                for rep in range(1, reps+1):
                    run = runs.pop((case['case'], rep))
                    records = read_run(output, run, case, checked)
                    current = [{k: v for k, v in r.items() if k != 'duration_ns'} for r in records]
                    if signature is not None and signature != current:
                        mismatch = True
                    signature = current
                    for pos, record in enumerate(records, 1):
                        positions.setdefault(pos, []).append(dict(record, repetition=rep))
                source_id = case.get('source_case', case['case'])
                if mismatch:
                    changed.append(f"{case['benchmark']}/{source_id}")
                    continue
                for pos, group in positions.items():
                    event = dict(signature[pos-1], benchmark=case['benchmark'], case=source_id,
                                 launch=pos, repetitions=reps, duration_ns=amd.checked_median(group, reps))
                    print(json.dumps(event, separators=(',', ':')), file=f)
            if runs:
                raise ValueError('extra results outside of plan')
            if changed:
                raise ValueError('dispatch sequence changed for ' + ', '.join(changed))
        os.replace(result, output/'medians.jsonl')


if __name__ == '__main__':
    reduce(Path(sys.argv[1]))
