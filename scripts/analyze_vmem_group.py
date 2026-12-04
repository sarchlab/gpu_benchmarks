#!/usr/bin/env python3
"""Fit vmem_group dispatch time against the number of issue-and-wait groups."""
import argparse
import csv
import itertools
import json
import math
import sqlite3
from pathlib import Path
from statistics import median

LENGTHS = (64, 128, 256, 512)
WIDTHS = (*range(1, 17), 32, 64)


def read_samples(db, session):
    row = db.execute("SELECT repetitions FROM sessions WHERE id=?", (session,)).fetchone()
    if not row:
        raise ValueError(f"unknown session {session}")
    repetitions = row[0]
    rows = db.execute("""
        SELECT r.non_scaling_params_json, r.scaling_param_value, r.repetition,
               r.status, k.kernel_name, k.time_ms
          FROM runs r LEFT JOIN kernel_results k ON k.run_id = r.id
         WHERE r.session_id = ? AND r.benchmark = 'vmem_group'
    """, (session,))
    samples = {}
    for config, n, rep, status, kernel, time_ms in rows:
        params = json.loads(config)
        op, mode, width = params["operation"], params["address_mode"], int(params["ops_per_group"])
        key = (op, mode, width, int(n), rep)
        if status != "ok" or kernel != f"vmem_{op}_k{width}" or key in samples:
            raise ValueError(f"failed, unexpected or duplicate measurement: {key}")
        if time_ms is None or not math.isfinite(time_ms) or time_ms <= 0:
            raise ValueError(f"invalid kernel duration: {key}")
        samples[key] = time_ms * 1e6
    return samples, repetitions


def fits(samples, repetitions):
    points, series = [], []
    for op, mode, width in itertools.product(("load", "store"), ("repeated", "rotating"), WIDTHS):
        key = (op, mode, width)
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
    for op in ("load", "store"):
        fig, ax = plt.subplots()
        for mode in ("repeated", "rotating"):
            pairs = [(width, ns) for operation, m, width, ns, *_ in series
                     if (operation, m) == (op, mode)]
            x, y = zip(*pairs)
            ax.plot(x, y, marker="o", label=mode)
        ax.set_xscale("log", base=2)
        ticks = [1, 2, 3, 4, 6, 8, 12, 16, 32, 64]
        ax.set_xticks(ticks, labels=ticks)
        ax.set_xlabel(f"{op.capitalize()} instructions per group (K)")
        ax.set_ylabel("Fitted time (ns/group)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(directory / f"{op}.svg")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--session", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--plot", action="store_true", help="also write load.svg and store.svg")
    args = parser.parse_args()
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        points, series = fits(*read_samples(db, args.session))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    key = ["operation", "address_mode", "ops_per_group"]
    write_csv(args.out_dir / "timings.csv", key + ["num_groups", "repetitions",
              "min_ns", "median_ns", "max_ns"], points)
    write_csv(args.out_dir / "fits.csv", key + ["ns_per_group", "intercept_ns",
              "ns_per_group_64_128", "ns_per_group_128_256", "ns_per_group_256_512"], series)
    if args.plot:
        plot(args.out_dir, series)


if __name__ == "__main__":
    main()
