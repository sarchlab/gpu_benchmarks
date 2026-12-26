#!/usr/bin/env python3
"""Collect ROCm Tier 1/2 calibration traces on a single clock-controlled GPU."""
import argparse
from contextlib import contextmanager
import ctypes
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common_python"))
import amd_dispatch as amd
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MASKS = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")


def select_gpu(index):
    """Resolve HIP enumeration to the PCI identifier used by sysfs and amd-smi."""
    masked = [key for key in MASKS if key in os.environ]
    if masked:
        raise ValueError("unset device visibility masks before selecting --gpu: " + ", ".join(masked))
    hip = ctypes.CDLL("libamdhip64.so")

    def check(status):
        if status:
            raise ValueError(f"HIP returned status {status} while identifying GPU {index}")

    count = ctypes.c_int()
    check(hip.hipGetDeviceCount(ctypes.byref(count)))
    if index is None:
        if count.value != 1:
            raise ValueError(f"found {count.value} HIP devices; select one explicitly with --gpu INDEX")
        index = 0
    if not 0 <= index < count.value:
        raise ValueError(f"GPU {index} outside HIP device range 0..{count.value - 1}")
    address, name = ctypes.create_string_buffer(64), ctypes.create_string_buffer(256)
    check(hip.hipDeviceGetPCIBusId(address, len(address), index))
    check(hip.hipDeviceGetName(name, len(name), index))
    bdf = address.value.decode().lower()
    if not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", bdf):
        raise ValueError(f"HIP returned invalid PCI address {bdf!r}")
    return index, bdf, name.value.decode()


def parse_clock(text):
    readings = {}
    current = None
    for line in text.splitlines():
        heading = re.fullmatch(r"\s*([A-Z][A-Z_0-9]*):\s*", line)
        if heading:
            key = heading[1]
            current = None
            if re.fullmatch(r"GFX(?:_\d+)?", key):
                if key in readings:
                    raise ValueError(f"ambiguous clock readback: duplicate {key}")
                readings[key] = current = {}
        elif current is not None:
            field = re.fullmatch(r"\s*(CLK|MIN_CLK|MAX_CLK):\s*(\d+)\s*MHz\s*", line, re.I)
            if field:
                current[field[1].upper()] = int(field[2])
    if not readings or any(set(v) != {"CLK", "MIN_CLK", "MAX_CLK"} for v in readings.values()):
        raise ValueError("amd-smi did not report actual, minimum and maximum clocks for each GFX domain")
    return readings


def limits(readings):
    values = {(v["MIN_CLK"], v["MAX_CLK"]) for v in readings.values()}
    if len(values) != 1:
        raise ValueError("per-domain prior limits differ and cannot be restored by a device-wide setter")
    low, high = values.pop()
    if not 0 < low <= high:
        raise ValueError(f"invalid GFX clock range {low}..{high}")
    return low, high


def set_limits(smi, current, desired):
    """Write the bound that makes the new interval admissible first."""
    low, high = desired
    ops = (("min", low, current[0]), ("max", high, current[1]))
    if low > current[0]:
        ops = tuple(reversed(ops))
    for bound, target, previous in ops:
        if previous != target:
            smi("set", "-L", "sclk", bound, str(target))


def run_clamped(bdf, name, mhz, logfile, collect, sysroot=Path("/sys/bus/pci/devices"), run=subprocess.check_output):
    def smi(action, *args):
        return run(["amd-smi", action, "-g", bdf, *args], text=True)

    def sample(event):
        readings = parse_clock(smi("metric", "--clock"))
        record = {"utc": dt.datetime.now(dt.timezone.utc).isoformat(), "event": event,
                  "pci": bdf, "gpu": name, "requested_mhz": mhz, "domains": readings}
        logfile.write(json.dumps(record) + "\n")
        logfile.flush()
        return readings

    original = sample("before")
    before = limits(original)
    if "MI300X" in name.upper() and set(original) != {f"GFX_{i}" for i in range(8)}:
        raise ValueError("incomplete MI300X GFX domain readback")
    performance = sysroot / bdf / "power_dpm_force_performance_level"
    prior_mode = performance.read_text().strip()
    if not prior_mode or not os.access(performance, os.W_OK):
        raise ValueError(f"cannot restore performance level at {performance}")

    def verify(event, expected):
        reading = sample(event)
        if reading.keys() != original.keys() or limits(reading) != expected:
            raise ValueError(f"{event}: GFX clock limits differ from {expected}")

    try:
        set_limits(smi, before, (mhz, mhz))
        verify("applied", (mhz, mhz))
        return collect(lambda: verify("sample", (mhz, mhz)))
    finally:
        try:
            try:
                current = limits(sample("before_restore"))
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                # We only changed bounds towards this target. Restoring from
                # this interval also works when one setter failed mid-change.
                current = (mhz, mhz)
                print(f"clock readback before restore failed: {exc}; restoring saved limits", file=sys.stderr)
            set_limits(smi, current, before)
        finally:
            if performance.read_text().strip() != prior_mode:
                performance.write_text(prior_mode + "\n")
        verify("restored", before)
        if performance.read_text().strip() != prior_mode:
            raise ValueError("could not restore original GPU performance level")


def collect_process(command, env, sample):
    p = subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True)
    try:
        while True:
            try:
                return p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                sample()
    finally:
        if p.poll() is None:
            # gpubench's handler stops its separate profiler process groups.
            os.killpg(p.pid, signal.SIGINT)
            p.wait()


@contextmanager
def campaign_clock_log(output, bdf, name, mhz):
    # Lock the directory before touching clocks, including on the first run.
    fd = os.open(output, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output / "clocks.jsonl"
        if any(output.iterdir()) and not path.is_file():
            raise ValueError("existing output has no ROCm clock log; choose an empty directory")
        with path.open("a+", encoding="utf-8") as log:
            log.seek(0)
            first = log.readline()
            if first:
                previous = json.loads(first)
                if (previous["pci"], previous["gpu"], previous["requested_mhz"]) != (bdf, name, mhz):
                    raise ValueError("resume requires the original GPU and clock setting")
            elif (output / "collection").exists():
                raise ValueError("missing clock history for existing collection")
            log.seek(0, os.SEEK_END)
            yield log
    finally:
        os.close(fd)


def add_warmup_argument(parser):
    parser.add_argument("--vector-add-warmup", choices=("true", "false"), default="false",
                        help="run the extra vector-add warmer before measurement (default: false)")


def configure_clock(output, gpu):
    if amd.timer() == "wave-clock":
        arch = "gfx950" if "MI355X" in gpu.upper() else "gfx942"
        if os.environ.setdefault("GPUBENCH_ARCH", arch) != arch:
            raise ValueError("GPUBENCH_ARCH does not match the selected GPU")
        os.environ.setdefault("GPUBENCH_CLOCK_OBJECTS", str(output / "objects"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_warmup_argument(parser)
    parser.add_argument("--gpu", type=int, help="physical HIP device index (required with multiple GPUs)")
    parser.add_argument("--clock-mhz", type=int, default=1680, help="verified minimum and maximum GFX clock")
    parser.add_argument("--output", type=Path, default=Path("dispatch-collection"), help="collection directory (automatically resumes an existing campaign)")
    parser.add_argument("--cpu-verify", choices=("on", "off"), default="off", help="run CPU output verification (default: off)")
    parser.add_argument("--full", action="store_true", help="restore all declared calibration configurations")
    parser.add_argument("--include-cache-lines", action="store_true",
                        help="add the separate global read and shared write stride sweeps")
    parser.add_argument("--tier", choices=("1", "2"))
    parser.add_argument("--benchmark")
    parser.add_argument("--case-ids", help="increasing comma-separated rows for one benchmark")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--timeout", type=int, help="per repetition, seconds")
    args = parser.parse_args()
    if min(args.clock_mhz, args.reps) < 1 or (args.timeout is not None and args.timeout < 1):
        parser.error("clock, repetitions and timeout must be positive")
    output = args.output.resolve()
    for tool in ("go", amd.profiler(), "amd-smi"):
        if not shutil.which(tool):
            parser.error(f"required executable missing: {tool}")
    index, bdf, name = select_gpu(args.gpu)
    cdna = any(model in name.upper() for model in ("MI300X", "MI355X"))
    arch = "gfx950" if "MI355X" in name.upper() else "gfx942"
    if amd.timer() == "wave-clock" and os.getenv("GPUBENCH_ARCH", arch) != arch:
        parser.error("GPUBENCH_ARCH does not match the selected GPU")
    if args.include_cache_lines and (not cdna or args.tier == "2" or
                                     args.benchmark not in (None, "strided_read", "strided_write")):
        parser.error("--include-cache-lines requires MI300X or MI355X strided_read or strided_write")
    with tempfile.TemporaryDirectory() as build:
        binary = Path(build) / "gpubench"
        subprocess.run(["go", "build", "-o", str(binary), "./cmd/gpubench"], cwd=ROOT, check=True)
        command = [str(binary), "collect-dispatches", "--calibration", "--output", str(output / "collection"),
                   "--reps", str(args.reps), "--cpu-verify", args.cpu_verify,
                   "--vector-add-warmup", args.vector_add_warmup]
        if cdna and not args.full:
            command.append("--mi300x-compact")
        if args.include_cache_lines:
            command.append("--include-cache-lines")
        for flag in ("tier", "benchmark", "timeout", "case_ids"):
            if getattr(args, flag) is not None:
                command.extend(["--" + flag.replace("_", "-"), str(getattr(args, flag))])
        env = {**os.environ, "HIP_VISIBLE_DEVICES": str(index), "GPUBENCH_ARCH": arch}
        output.mkdir(exist_ok=True)

        def interrupt(signum, frame):
            raise KeyboardInterrupt

        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, interrupt)
        with campaign_clock_log(output, bdf, name, args.clock_mhz) as log:
            return run_clamped(bdf, name, args.clock_mhz, log,
                               lambda sample: collect_process(command, env, sample))



if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
