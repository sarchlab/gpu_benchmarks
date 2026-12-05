#!/usr/bin/env python3
"""Fit grouped_memory_access dispatch time against the number of issue-and-wait groups."""
import argparse
import csv
import itertools
import json
import math
import sqlite3
from pathlib import Path
from statistics import median

OPERATIONS = ("load", "store")
LENGTHS = (64, 128, 256, 512)
WIDTHS = (*range(1, 17), 32, 64)
INSTRUCTION_STRIDES = (0, 4, 8, 16, 128)
GROUP_STRIDES = (0, 8192)


def read_samples(db, session):
    row = db.execute("SELECT repetitions FROM sessions WHERE id=?", (session,)).fetchone()
    if not row:
        raise ValueError(f"unknown session {session}")
    repetitions = row[0]
    rows = db.execute("""
        SELECT r.non_scaling_params_json, r.scaling_param_value, r.repetition,
               r.status, k.kernel_name, k.time_ms
          FROM runs r LEFT JOIN kernel_results k ON k.run_id = r.id
         WHERE r.session_id = ? AND r.benchmark IN ('grouped_memory_access', 'vmem_group')
    """, (session,))
    samples = {}
    for config, n, rep, status, kernel, time_ms in rows:
        params = json.loads(config)
        op, width = params["operation"], int(params["ops_per_group"])
        key = (op, int(params["group_stride_bytes"]), int(params["instruction_stride_bytes"]),
               width, int(n), rep)
        if status != "ok" or kernel != f"vmem_{op}_k{width}" or key in samples:
            raise ValueError(f"failed, unexpected or duplicate measurement: {key}")
        if time_ms is None or not math.isfinite(time_ms) or time_ms <= 0:
            raise ValueError(f"invalid kernel duration: {key}")
        samples[key] = time_ms * 1e6
    return samples, repetitions


def fits(samples, repetitions):
    points, series = [], []
    for key in itertools.product(OPERATIONS, GROUP_STRIDES, INSTRUCTION_STRIDES, WIDTHS):
        medians = []
        for n in LENGTHS:
            times = []
            for rep in range(1, repetitions + 1):
                sample = (*key, n, rep)
                if sample not in samples:
                    raise ValueError(f"missing measurement: {sample}")
                times.append(samples[sample])
            value = median(times)
            medians.append(value)
            points.append((*key, n, len(times), min(times), value, max(times)))
        avg_n = sum(LENGTHS) / len(LENGTHS)
        slope = sum((n-avg_n)*t for n, t in zip(LENGTHS, medians)) / sum((n-avg_n)**2 for n in LENGTHS)
        intercept = sum(medians)/len(medians) - slope*avg_n
        adjacent = [(b-a)/(m-n) for a, b, n, m in zip(medians, medians[1:], LENGTHS, LENGTHS[1:])]
        series.append((*key, slope, intercept, *adjacent))
    if len(samples) != len(points) * repetitions:
        raise ValueError("unexpected measurement outside the configured sweep")
    return points, series


def write_csv(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def plot(directory, series):
    import matplotlib.pyplot as plt
    for op, group_stride in itertools.product(OPERATIONS, GROUP_STRIDES):
        fig, ax = plt.subplots()
        for stride in INSTRUCTION_STRIDES:
            pairs = [(width, ns) for operation, group, inner, width, ns, *_ in series
                     if (operation, group, inner) == (op, group_stride, stride)]
            x, y = zip(*pairs)
            ax.plot(x, y, marker="o", label=f"{stride} B")
        ax.set_title(f"{op.capitalize()} · {group_stride:,} B between groups")
        ax.set_xscale("log", base=2)
        ticks = [1, 2, 3, 4, 6, 8, 12, 16, 32, 64]
        ax.set_xticks(ticks, labels=ticks)
        ax.set_xlabel(f"{op.capitalize()} instructions per group (K)")
        ax.set_ylabel("Fitted time (ns/group)")
        ax.legend(title="Instruction stride")
        fig.tight_layout()
        fig.savefig(directory / f"{op}-group-stride-{group_stride}.svg")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--session", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--plot", action="store_true", help="also plot each operation and group stride")
    args = parser.parse_args()
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        points, series = fits(*read_samples(db, args.session))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    key = ["operation", "group_stride_bytes", "instruction_stride_bytes", "ops_per_group"]
    write_csv(args.out_dir / "timings.csv", key + ["num_groups", "repetitions",
              "min_ns", "median_ns", "max_ns"], points)
    write_csv(args.out_dir / "fits.csv", key + ["ns_per_group", "intercept_ns",
              "ns_per_group_64_128", "ns_per_group_128_256", "ns_per_group_256_512"], series)
    if args.plot:
        plot(args.out_dir, series)


if __name__ == "__main__":
    main()
