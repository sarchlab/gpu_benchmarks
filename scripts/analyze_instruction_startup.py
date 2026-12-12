"""Read one decoded rocprofv3 ATT capture of the first-issue experiment."""

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path


TARGET = "instruction_startup_target"
CONDITIONERS = {
    "same_pc": TARGET,
    "same_region": "instruction_startup_same_region",
    "different_region": "instruction_startup_different_region",
}


def read_json(path):
    return json.loads(path.read_text())


def kernel_symbol(name):
    return name.split("(", 1)[0].removesuffix(".kd")


def dispatch_pair(capture, conditioner, workgroups):
    kernel_trace, = capture.glob("*_kernel_trace.csv")
    with kernel_trace.open(newline="") as data:
        launches = sorted(
            (row for row in csv.DictReader(data)
             if kernel_symbol(row["Kernel_Name"]) in CONDITIONERS.values()),
            key=lambda row: int(row["Dispatch_Id"]),
        )
    setup, target = launches
    for row, symbol, groups in ((setup, CONDITIONERS[conditioner], workgroups),
                                (target, TARGET, 1)):
        expected = {
            "Workgroup_Size_X": 64, "Workgroup_Size_Y": 1, "Workgroup_Size_Z": 1,
            "Grid_Size_X": 64 * groups, "Grid_Size_Y": 1, "Grid_Size_Z": 1,
        }
        if kernel_symbol(row["Kernel_Name"]) != symbol or any(
            int(row[key]) != value for key, value in expected.items()
        ):
            raise ValueError(f"unexpected kernel or dispatch geometry: {row}")
    if (any(setup[key] != target[key] for key in ("Agent_Id", "Queue_Id"))
            or int(setup["Dispatch_Id"]) >= int(target["Dispatch_Id"])
            or int(setup["Start_Timestamp"]) > int(target["Start_Timestamp"])):
        raise ValueError("conditioner must precede the target on the same GPU queue")
    return setup, target


def shader_waves(profile, symbol):
    occupancy = read_json(profile / "occupancy.json")
    kernel_ids = {
        int(i) for i, name in occupancy["dispatches"].items()
        if kernel_symbol(name) == symbol
    }
    waves = []
    for engine, rows in occupancy.items():
        if not engine.isdecimal():
            continue
        for row in rows:
            wave = dict(zip(occupancy["occupancy_fields"], row))
            if wave["kernel_id"] in kernel_ids:
                waves.append((int(engine), wave))
    return occupancy, waves


def realtime_tick(profile, engine, cycle):
    """Interpolate a cycle onto the ATT realtime clock within the trace."""
    ticks = read_json(profile / "realtime.json").get(f"SE{engine}", [])
    for (first_cycle, first_tick), (last_cycle, last_tick) in zip(ticks, ticks[1:]):
        if first_cycle <= cycle <= last_cycle and last_cycle > first_cycle and last_tick > first_tick:
            return first_tick + Fraction(
                (cycle - first_cycle) * (last_tick - first_tick), last_cycle - first_cycle
            )
    return None


def analyze(capture, conditioner, workgroups):
    setup, target = dispatch_pair(capture, conditioner, workgroups)
    setup_profile, = capture.glob(f'ui_output_agent_*_dispatch_{setup["Dispatch_Id"]}')
    target_profile, = capture.glob(f'ui_output_agent_*_dispatch_{target["Dispatch_Id"]}')
    _, setup_waves = shader_waves(setup_profile, CONDITIONERS[conditioner])
    occupancy, target_waves = shader_waves(target_profile, TARGET)
    [(engine, target_start)] = [(se, w) for se, w in target_waves if w["start"]]
    cu = target_start["cu"]
    [wave] = [
        trace["wave"] for path in target_profile.glob(f"se{engine}_sm*_sl*_wv*.json")
        if (trace := read_json(path))["wave"]["cu"] == cu
        and trace["wave"]["begin"] == target_start["time"]
    ]
    [first_instruction] = wave["instructions"]
    begin, issue = wave["begin"], first_instruction[0]
    [marker] = [
        event["time"] for event in occupancy["events"][str(engine)]
        if event["kind"] == "dispatch" and event["kernel_id"] == target_start["kernel_id"]
        and event["time"] <= begin
    ]
    if not marker <= begin <= issue <= wave["end"]:
        raise ValueError("target ATT timestamps are out of order")
    finishes = [w["time"] for se, w in setup_waves if se == engine and w["cu"] == cu and not w["start"]]
    # The earliest observed end only establishes when one conditioner wave
    # completed on this CU. Other waves in the conditioner can still be live.
    setup_tick = realtime_tick(setup_profile, engine, min(finishes)) if finishes else None
    target_tick = realtime_tick(target_profile, engine, begin)
    completed_first = None
    if setup_tick is not None and target_tick is not None and abs(target_tick - setup_tick) >= 2:
        completed_first = setup_tick < target_tick
    return {
        "conditioner": conditioner, "conditioner_workgroups": workgroups,
        "conditioner_dispatch_id": int(setup["Dispatch_Id"]),
        "target_dispatch_id": int(target["Dispatch_Id"]),
        "target_shader_engine": engine, "target_cu": cu,
        "conditioned_on_target_cu": bool(finishes),
        "conditioning_wave_ended_before_target_start": completed_first,
        "dispatch_to_wave_start_cycles": begin - marker,
        "wave_start_to_issue_cycles": issue - begin,
        "issue_to_wave_end_cycles": wave["end"] - issue,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("conditioner", choices=CONDITIONERS)
    parser.add_argument("--conditioner-workgroups", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(analyze(args.capture, args.conditioner, args.conditioner_workgroups)))


if __name__ == "__main__":
    main()
