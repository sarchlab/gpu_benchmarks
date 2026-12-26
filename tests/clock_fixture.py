"""Tiny synthetic AMD wave-clock records for CPU-only collector tests."""
import csv
import hashlib


def clocked(row, duration=100):
    record = {k:v for k,v in row.items() if k not in ('Start_Timestamp','End_Timestamp')}
    name = record['Kernel_Name'].split('(')[0]
    return dict(record, Duration_ns=duration, Kernel_Symbol=name,
                Object_SHA256=hashlib.sha256(name.encode()).hexdigest(), Source_SHA256='a'*64,
                GPU_Arch='gfx942', Private_Segment_Size=0, Group_Segment_Size=0,
                Kernarg_Storage='gpu-coarse', Wave_Log_Storage='gpu-coarse')


def marked(path, names, reps=5):
    records = []
    for i in range(1, reps+1):
        for name in ('lt_begin', *names, 'lt_end'):
            row = dict(Agent_Id=1, Queue_Id=3, Dispatch_Id=len(records)+1, Kernel_Name=name,
                       Grid_Size_X=256, Grid_Size_Y=1, Grid_Size_Z=1,
                       Workgroup_Size_X=256, Workgroup_Size_Y=1, Workgroup_Size_Z=1)
            records.append(clocked(row, i*10))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, records[0])
        writer.writeheader()
        writer.writerows(reversed(records))
