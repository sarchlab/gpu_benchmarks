"""Summarize a single CSV from the MI300X writeback probe."""
import argparse
import csv
import sys
from collections import defaultdict
from statistics import median


def summarize(stream, mode, output):
    columns = ("stride_bytes", "competitors", "b_offset_bytes")
    calibrate = mode == "eviction"
    columns += ("dirty",) if calibrate else ("lag_ticks",)
    pairs = defaultdict(dict)
    for line, row in enumerate(csv.DictReader(stream), start=2):
        if None in row or None in row.values():
            raise ValueError(f"wrong number of fields on line {line}")
        r = {k: int(v) for k, v in row.items()}
        c = r["calibration"]
        if c not in (0, 1, 2):
            raise ValueError(f"unknown calibration mode {c}")
        if bool(c) != calibrate:
            continue
        key = tuple(r[k] for k in columns) + (r["rep"],)
        if calibrate:
            arm = c
            measurement = r["producer_done"] - r["probe_issue"]
        else:
            arm = (r["dirty"], r["reread"])
            measurement = (r["b_done"] - r["b_issue"],
                           r["probe_issue"] <= r["b_issue"] < r["producer_done"])
        if arm in pairs[key]:
            raise ValueError(f"duplicate arm {arm} at {key}")
        pairs[key][arm] = measurement
    samples = defaultdict(list)
    for key, arms in pairs.items():
        if calibrate and set(arms) == {1, 2}:
            samples[key[:-1]].append((arms[1], arms[2], arms[2] - arms[1]))
        elif not calibrate and set(arms) == {(0, 0), (0, 1), (1, 0), (1, 1)}:
            baseline, clean_a, dirty_control, dirty_a = [arms[k][0] for k in sorted(arms)]
            interaction = (dirty_a - dirty_control) - (clean_a - baseline)
            samples[key[:-1]].append((baseline, clean_a, dirty_control, dirty_a,
                                      interaction, arms[1, 1][1]))
        else:
            raise ValueError(f"incomplete or invalid arms at {key}")
    if not samples:
        raise ValueError(f"no {mode} observations")
    writer = csv.writer(output)
    metrics = ("before_A_ticks", "after_A_ticks", "paired_difference_ticks") if calibrate else (
        "clean_control_B_ticks", "clean_reread_B_ticks",
        "dirty_control_B_ticks", "dirty_reread_B_ticks",
        "median_interaction_ticks", "dirty_reread_overlap_fraction")
    writer.writerow((*columns, "paired_reps", *metrics))
    for case, rows in sorted(samples.items()):
        values = list(zip(*rows))
        result = [median(col) for col in values]
        if not calibrate:
            result[-1] = sum(values[-1]) / len(rows)
        writer.writerow((*case, len(rows), *result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=argparse.FileType("r"))
    parser.add_argument("mode", choices=("eviction", "interference"))
    args = parser.parse_args()
    try:
        summarize(args.csv, args.mode, sys.stdout)
    except (KeyError, ValueError) as exc:
        parser.exit(1, f"invalid input: {exc}\n")
