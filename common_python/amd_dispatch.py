"""Shared AMD calibration protocol. Ordinary runs retain their own timers."""
from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import re
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
CLOCK = ROOT / 'common_hip/wave_clock/collect.py'
IDENTITY = ('object_sha256', 'source_sha256', 'kernel_symbol', 'gpu_arch',
            'private_segment_size', 'group_segment_size', 'kernarg_storage', 'wave_log_storage')


def timer():
    name = os.getenv('GPUBENCH_TIMER') or 'wave-clock'
    if name not in ('wave-clock', 'rocprofv3'):
        raise ValueError('GPUBENCH_TIMER must be wave-clock or rocprofv3')
    if name == 'wave-clock':
        archive = os.getenv('GPUBENCH_CLOCK_OBJECTS')
        if archive and not Path(archive).is_absolute():
            raise ValueError('GPUBENCH_CLOCK_OBJECTS must be an absolute path')
    return name


def profiler():
    return str(CLOCK) if timer() == 'wave-clock' else 'rocprofv3'


def target():
    arch = os.getenv('GPUBENCH_ARCH', 'gfx942')
    if arch not in ('gfx942', 'gfx950'):
        raise ValueError('GPUBENCH_ARCH must be gfx942 or gfx950')
    return arch


def objects(output):
    return Path(os.getenv('GPUBENCH_CLOCK_OBJECTS') or output / 'objects').resolve()


def order(row):
    """Legacy timestamps or ordered dispatch endpoints, never synthetic times."""
    if 'Duration_ns' in row:
        timing(row)
        dispatch = int(row['Dispatch_Id'])
        return (dispatch, 0), (dispatch, 1)
    return int(row['Start_Timestamp']), int(row['End_Timestamp'])


def timing(row, include_duration=False):
    if 'Duration_ns' not in row:
        start, end = order(row)
        if end <= start:
            raise ValueError('invalid kernel timestamps')
        result = dict(start_ns=start, end_ns=end)
        if include_duration:
            result['duration_ns'] = end-start
        return result
    if row.get('Wave_Log_Storage') != 'gpu-coarse':
        raise ValueError('wrong or missing wave log storage')
    if 'Start_Timestamp' in row or 'End_Timestamp' in row:
        raise ValueError('mixed clock protocols')
    result = {k.lower(): row[k] for k in ('Object_SHA256', 'Source_SHA256', 'Kernel_Symbol', 'GPU_Arch', 'Kernarg_Storage', 'Wave_Log_Storage')}
    result.update(duration_ns=int(row['Duration_ns']), private_segment_size=int(row['Private_Segment_Size']),
                  group_segment_size=int(row['Group_Segment_Size']))
    if (result['duration_ns'] <= 0 or result['duration_ns'] % 10 or
            min(result['private_segment_size'], result['group_segment_size']) < 0 or
            not re.fullmatch(r'(cpu|gpu)-(coarse|fine)(-kernarg)?(-extended)?', result['kernarg_storage']) or
            not result['kernel_symbol'] or result['gpu_arch'] not in ('gfx942', 'gfx950') or
            any(not re.fullmatch('[a-f0-9]{64}', result[k]) for k in IDENTITY[:2])):
        raise ValueError('invalid hardware-clock data')
    return result


def duration(record):
    return record['duration_ns'] if 'duration_ns' in record else record['end_ns']-record['start_ns']


def identity(record):
    return {key: record[key] for key in IDENTITY} if 'object_sha256' in record else {}


def same_binary(event, expected):
    if 'object_sha256' in event and (expected['object_sha256'] != event['source_sha256'] or
                                     expected['kernel'] != event['kernel_symbol']):
        raise ValueError('source binary does not match plan')


def checked_median(group, reps):
    first = group[0]
    fields = (*IDENTITY, 'kernel', 'grid', 'workgroup', 'vector_add_warmup')
    expected = [first.get(k) for k in fields]
    if (len(group) != reps or {row['repetition'] for row in group} != set(range(1, reps+1)) or
            any([row.get(k) for k in fields] != expected for row in group)):
        raise ValueError('incomplete repetitions or changed dispatch identity')
    if reps % 2 == 0 and 'object_sha256' in first:
        raise ValueError('wave-clock requires an odd repetition count')
    return median(duration(row) for row in group)


def medians(rows, keys, reps):
    """Group by qualified benchmark/case identity and physical launch ordinal."""
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    for group in groups.values():
        row = dict(group[0])
        for k in ('repetition', 'start_ns', 'end_ns', 'warmer_gap_ns', 'gap_ns',
                  'dispatch_id', 'queue_id', 'agent_id', 'raw_dir', 'trace_sha256'):
            row.pop(k, None)
        yield dict(row, duration_ns=checked_median(group, reps), repetitions=reps)


def fp8_max():
    return 448 if target() == 'gfx950' else 240


def fp8_type():
    return 'fp8e4nv' if target() == 'gfx950' else 'fp8e4b8'


def fp8_dtype():
    import ml_dtypes
    return ml_dtypes.float8_e4m3fn if target() == 'gfx950' else ml_dtypes.float8_e4m3fnuz


def replay_key(record):
    if record.get('wave_log_storage') != 'gpu-coarse':
        raise ValueError('wrong or missing wave log storage')
    return (record['kernel_symbol'], record['source_sha256'], record['gpu_arch'])


@lru_cache(maxsize=1)
def clock_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location('wave_clock', CLOCK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_replay(directory, record):
    info = clock_module().verified_object(directory, record['object_sha256'])
    key = (info['kernel'], info['source_sha256'], info['arch'])
    if key != replay_key(record):
        raise ValueError('measurement does not match replay image')
    return key


def check_records(rows, checked, output):
    """Verify the protocol and replay artifacts again when reusing results."""
    for record in rows:
        if ('object_sha256' in record) != (timer() == 'wave-clock'):
            raise ValueError('dispatch timer does not match campaign')
        if 'object_sha256' in record:
            key = record['object_sha256']
            if key not in checked:
                checked[key] = verify_replay(objects(output), record)
            if checked[key] != replay_key(record) or record['gpu_arch'] != target():
                raise ValueError('unmatched dispatch object or architecture')
