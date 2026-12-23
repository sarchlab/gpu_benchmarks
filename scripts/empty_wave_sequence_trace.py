"""Extract a single warmed empty_wave_sequence run from rocprofv3 kernel tracing."""
import argparse
import csv
from pathlib import Path
import sys

from collect_empty_kernel_relaunch import SAMPLE_FIELDS, dispatches


def samples(directory, count, mode, repetition):
    traces = list(directory.rglob("*kernel_trace.csv"))
    if len(traces) != 1:
        raise ValueError(f"expected one kernel trace in {directory}, got {len(traces)}")
    case = dict(num_blocks=1, block_size=64, launch_count=count, sync_mode=mode)
    return dispatches(traces, case, repetition, sole_kernel="empty_wave")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--launch-count", type=int, default=16384)
    parser.add_argument("--sync-mode", choices=["each", "end"], required=True)
    parser.add_argument("--repetition", type=int, required=True)
    args = parser.parse_args()
    if args.launch_count < 1 or args.repetition < 1:
        parser.error("launch count and repetition must be positive")
    rows = samples(args.directory, args.launch_count, args.sync_mode, args.repetition)
    writer = csv.DictWriter(sys.stdout, SAMPLE_FIELDS)
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
