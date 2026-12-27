#!/usr/bin/env python3
"""Collect dispatch spans from the hardware clocks written by each wave."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SOURCES = ('../bench_timing.h', 'constants.hpp', 'images.hpp', 'instrument.py', 'measure.hpp', 'object.hpp', 'tool.cpp', 'collect.py')
DIMS = [f'{kind}_Size_{axis}' for kind in ('Grid', 'Workgroup') for axis in 'XYZ']
FIELDS = ['Dispatch_Id', 'Agent_Id', 'Queue_Id', 'Kernel_Name', *DIMS, 'Duration_ns',
          'Kernel_Symbol', 'Object_SHA256', 'Source_SHA256', 'GPU_Arch',
          'Private_Segment_Size', 'Group_Segment_Size', 'Kernarg_Storage', 'Wave_Log_Storage']
TICK_NS = 10


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def version():
    tag = hashlib.sha256(b''.join((HERE / key).read_bytes() for key in SOURCES))
    return 'wave-clock-v1-' + tag.hexdigest()


def build_key(root):
    # A matching ROCr trace table layout is required by the native tool.
    include = root / 'include/hsa'
    if not (include/'hsa_api_trace.h').is_file():
        raise ValueError('ROCr development headers required')
    key = hashlib.sha256(str(root.resolve()).encode())
    for path in sorted(include.rglob('*.h')):
        key.update(str(path.relative_to(include)).encode())
        key.update(path.read_bytes())
    return version() + '-' + key.hexdigest()


def build(out, root):
    # Cache the tool per collection, never in the source tree. Atomic
    # publication allows different benchmark processes to start together.
    out.mkdir(parents=True, exist_ok=True)
    so = out / (build_key(root) + '.so')
    if not so.exists():
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            lib = Path(tmp) / 'clock.so'
            subprocess.run([os.getenv('CXX', 'g++'), '-std=c++17', '-O2', '-shared',
                            '-fPIC', '-pthread', '-I'+str(root/'include'), HERE/'tool.cpp',
                            '-L'+str(root/'lib'), '-Wl,-rpath,'+str(root/'lib'),
                            '-lhsa-runtime64', '-lcrypto', '-o', lib], check=True)
            os.replace(lib, so)
    return so


def verified_object(directory, sha, generator=None):
    # Reduction, export and resume must also reject pre-stamp images,
    # even if their manifests and cached indices are internally consistent.
    if generator is None:
        generator = digest(HERE/'instrument.py')
    if not re.fullmatch('[a-f0-9]{64}', sha):
        raise ValueError('invalid clock digest')
    info = json.loads((directory / (sha+'.json')).read_text())
    if (info['sha256'] != sha or digest(directory / (sha+'.hsaco')) != sha or
            info['abi'] != 'wave-clock-v1' or info['arch'] not in ('gfx942', 'gfx950') or
            info['symbol'] != info['kernel']+'.kd' or not info['kernel'] or
            info['trailer_offset'] != ((info['original_size']+15) & ~15) or
            not 16 <= info['alignment'] <= 4096 or info['alignment'] & (info['alignment']-1) or
            info['kernarg_size'] != info['trailer_offset'] + 32 or
            not 0 <= info['copy_size'] <= info['original_size'] or
            not re.fullmatch('[a-f0-9]{64}', info['source_sha256']) or
            generator != info['generator']):
        raise ValueError(f'bad replay object or ABI for {sha}')
    index = ('source_sha256', 'descriptor', 'arch', 'generator', 'sha256',
             'copy_size', 'original_size', 'trailer_offset', 'kernarg_size', 'alignment', 'symbol')
    key = f"{info['source_sha256']}-{info['descriptor']}-{info['generator']}.idx"
    fields = [str(info[k]) for k in index]
    for start, size in info.get('constant_ranges', []):
        if type(start) is not int or type(size) is not int or start < 0 or size <= 0:
            raise ValueError('invalid constant symbol')
        fields.extend([str(start), str(size)])
    if (not re.fullmatch('[a-f0-9]{64}', info['generator']) or
            type(info['descriptor']) is not int or info['descriptor'] <= 0 or
            info.get('wave_log_storage') != 'gpu-coarse' or
            (directory / key).read_text().split() != fields):
        raise ValueError('kernel ABI does not match dispatch index')
    return info


def demangle(names):
    # The native marker validators consume the same demangled kernel names
    # as rocprofv3. Keep the exact symbol separately for replay.
    mangled = sorted(n for n in names if n.startswith('_Z'))
    if not mangled:
        return {}
    # AITER vector types and rocPRIM lambdas use GNU spelling in the
    # existing traces. LLVM's demangler formats both differently.
    version = subprocess.run(['c++filt', '--version'], text=True, check=True,
                             stdout=subprocess.PIPE)
    if 'GNU' not in version.stdout:
        raise ValueError('GNU binutils c++filt required for kernel names')
    result = subprocess.run(['c++filt'], input='\n'.join(mangled)+'\n',
                            text=True, check=True, stdout=subprocess.PIPE)
    names = dict(zip(mangled, result.stdout.splitlines(), strict=True))
    if not all(names.values()):
        raise ValueError('empty kernel name from c++filt')
    return names


def summaries(path):
    launches = {}
    completed = False
    for line in path.read_text().splitlines():
        parts = line.split()
        if completed:
            raise ValueError('unexpected extra HSA session')
        if len(parts) == 2 and parts[0] == 'complete':
            if int(parts[1]) != len(launches) or set(launches) != set(range(1, len(launches)+1)):
                raise ValueError('incomplete submission coverage')
            completed = True
            continue
        if len(parts) != 15:
            raise ValueError('invalid dispatch summary')
        index = int(parts[0])
        if index in launches:
            raise ValueError('duplicate dispatch ID')
        launches[index] = parts
    if not completed:
        raise ValueError('incomplete HSA tool shutdown')
    return [launches[i] for i in sorted(launches)]


def verify_stream(directory, index, agent, queue):
    """Check the HIP stream ordinal against the queues observed by ROCr."""
    with (directory/'queue_order.csv').open(newline='') as f:
        order = [tuple(row) for row in csv.reader(f)]
    if (index not in (2, 4) or len(order) != 8 or len(set(order)) != 8 or
            any(len(row) != 2 or row[0] != agent or not row[1].isdigit() for row in order) or
            order[index-1] != (agent, queue)):
        raise ValueError(f'expected stream {index} in eight ordered queues, got {agent}/{queue} in {order}')


def convert(raw, objects, path, generator, stream_index=None):
    traces = [summaries(p) for p in raw.glob('*.trace')]
    if not (os.getenv('GPUBENCH_CLOCK_HOST_TRANSFERS') == '1' and len(traces) == 1):
        traces = [events for events in traces if events]
    if len(traces) != 1:
        raise ValueError(f'expected one process with dispatches, found {len(traces)}')
    events, = traces
    images = {key: verified_object(objects, key, generator) for key in {r[11] for r in events}}
    names = demangle({i['kernel'] for i in images.values()})
    if images and {i['arch'] for i in images.values()} != {os.getenv('GPUBENCH_ARCH', 'gfx942')}:
        raise ValueError('mixed or unexpected GPU architecture')
    # Validate marker boundaries while absolute times are available. Only
    # durations survive the conversion. Cross-queue overlap is permitted.
    active, warmers = {}, {}
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging)/'clock.csv'
        with temporary.open('w', newline='') as tmp:
            writer = csv.writer(tmp)
            writer.writerow(FIELDS)
            for row in events:
                begin, end = map(int, row[9:11])
                sha = row[11]
                info = images[sha]
                name = names.get(info['kernel'], info['kernel'])
                queue = tuple(row[1:3])
                if stream_index is not None:
                    verify_stream(path.parent, stream_index, *queue)
                if not 0 < begin < end or min(map(int, row[3:9])) < 1:
                    raise ValueError('invalid clock interval or geometry')
                marker = name.split('(')[0]
                if marker == 'bench_warmer_kernel':
                    warmers[row[1]] = max(warmers.get(row[1], 0), end)
                elif begin < warmers.get(row[1], 0):
                    raise ValueError('dispatch overlaps vector-add warmer')
                if marker == 'lt_begin':
                    if queue in active:
                        raise ValueError('nested marker')
                    active[queue] = (end, end)
                elif marker == 'lt_end':
                    if queue not in active or begin < active.pop(queue)[1]:
                        raise ValueError('missing begin marker or target overlap with end')
                elif queue in active:
                    first, last = active[queue]
                    if begin < first:
                        raise ValueError('target overlaps begin marker')
                    active[queue] = first, max(last, end)
                writer.writerow([*row[:3], name, *row[3:9], (end-begin)*TICK_NS,
                                 info['kernel'], sha, info['source_sha256'], info['arch'], *row[12:], info['wave_log_storage']])
            if active:
                raise ValueError('incomplete marker sequence')
        os.replace(temporary, path)


def collect(dest, command):
    root = Path(os.getenv('ROCM_PATH', '/opt/rocm')).resolve()
    archive = os.getenv('GPUBENCH_CLOCK_OBJECTS')
    if archive and not Path(archive).is_absolute():
        raise ValueError('GPUBENCH_CLOCK_OBJECTS must be an absolute path')
    objects = Path(archive or dest/'objects').resolve()
    dest.mkdir(parents=True, exist_ok=True)
    trace = dest / 'clock_kernel_trace.csv'
    if any(dest.glob('*kernel_trace.csv')):
        raise ValueError('existing trace in output directory')
    if os.getenv('HSA_ENABLE_SDMA', '').strip().lower() in ('0', 'false'):
        raise ValueError('HSA_ENABLE_SDMA=0 can hide internal copy kernels from the collector')
    if os.getenv('HSA_TOOLS_LIB'):
        raise ValueError('refusing to mix HSA tools')
    default_llvm = root/'lib/llvm/bin'
    if not (default_llvm/'llvm-mc').is_file():
        default_llvm = root/'llvm/bin'
    llvm = Path(os.getenv('GPUBENCH_LLVM', default_llvm)).resolve()
    generator = digest(HERE/'instrument.py')
    tool = build(objects, root)
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, HSA_TOOLS_LIB=str(tool), HSA_TOOLS_ROCPROFILER_V1_TOOLS='1',
                   GPUBENCH_CLOCK_TMP=tmp, GPUBENCH_CLOCK_TOOL=str(tool), GPUBENCH_CLOCK_OBJECTS=str(objects),
                   GPUBENCH_CLOCK_SCRIPT=str(HERE/'instrument.py'), GPUBENCH_LLVM=str(llvm),
                   GPUBENCH_CLOCK_PYTHON=sys.executable, GPUBENCH_CLOCK_GENERATOR=generator)
        # The ROCr intercept API exposes a host AQL ring. Ask ROCclr for
        # that placement before HIP initializes so it uses the corresponding
        # packet and kernarg publication ordering. Keep kernarg policy intact.
        env['DEBUG_CLR_AQL_DEV_QUEUE'] = '0'
        env.pop('GPUBENCH_CLOCK_QUEUE_ORDER', None)
        stream_index = env.get('BENCH_PARAM_stream_index')
        if stream_index is not None:
            order = dest/'queue_order.csv'
            order.touch(exist_ok=False)
            env['GPUBENCH_CLOCK_QUEUE_ORDER'] = str(order.resolve())
            stream_index = int(stream_index)
        subprocess.run(command, env=env, check=True)
        convert(Path(tmp), objects, trace, generator, stream_index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', action='version', version=version())
    parser.add_argument('-d', '--output-directory', type=Path, required=True)
    parser.add_argument('-f', '--output-format', choices=['csv'], default='csv')
    parser.add_argument('--output-file', choices=['trace'])
    parser.add_argument('--kernel-trace', action='store_true')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command or args.command[0] != '--' or len(args.command) < 2:
        parser.error('expected -- followed by benchmark command')
    collect(args.output_directory.resolve(), args.command[1:])


if __name__ == '__main__':
    main()
