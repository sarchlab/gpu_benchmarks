"""Hardware-independent checks for Tier 4 selection, argument packing and trace pairing."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from clock_fixture import marked, worker_case, worker_fixture
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tier4/dsl"))
from bundle import digest, index, sources
from cases import cases
from collect import collect, completed_cases, measure, pair
from compile_case import bind
from plan import make_plan


class DSLTest(unittest.TestCase):
    def test_clocked_trace(self):
        import amd_dispatch as amd
        launch = dict(trace="embed", kernel="embed", grid=[256, 1, 1],
                      workgroup=[256, 1, 1], object_sha256="a"*64)
        sample = dict(id=0, size=128, batch=1, generated=1, vocab=8192, launches=[launch])
        with TemporaryDirectory() as tmp:
            log, trace = Path(tmp)/"runs.jsonl", Path(tmp)/"trace.csv"
            events = [dict(id=0, repetition=i, verified=True) for i in range(1, 6)]
            log.write_text("\n".join(map(json.dumps, events)))
            marked(trace, ["embed"])
            def read():
                return list(pair(trace, log, [sample], 5))
            record, = list(amd.medians(read(), ("id", "launch"), 5))
            self.assertEqual((record["duration_ns"], record["kernarg_storage"]), (30, "gpu-coarse"))
            for key, wrong in [("object_sha256", "b"*64), ("kernel", "unknown")]:
                with patch.dict(launch, {key:wrong}), self.assertRaisesRegex(ValueError, "source binary"):
                    read()

    def test_cross_product(self):
        rows = list(cases())
        self.assertEqual(len(rows), 2692)
        self.assertEqual(Counter(r["dsl"] for r in rows), {"triton":1834, "flydsl":618, "tlx":240})
        hip = json.loads((ROOT / "tier3/hipblaslt_gemm/params.json").read_text())
        shapes = {(s, v) for g in hip["sweep_groups"] if g["dtype"] == ["fp8"]
                  for s in g["shape"] for v in g["size"]}
        for dsl in ("triton", "flydsl"):
            self.assertEqual(shapes, {(c["params"]["shape"], c["size"]) for c in rows
                                      if c["op"] == "fp8_gemm" and c["dsl"] == dsl})
        for row in rows:
            plan = make_plan(row)
            for launch in plan.launches:
                self.assertGreater(min(launch.grid), 0)
                self.assertTrue(all(isinstance(a, int) or a in plan.buffers for a in launch.args))
            self.assertTrue(any(b["role"] == "output" for b in plan.buffers.values()))

    def test_abi(self):
        plan = make_plan(next(cases()))
        args = [{".value_kind":"global_buffer", ".offset": i*8, ".size":8} for i in range(5)]
        meta = {".args":args, ".name":"vecadd", ".kernarg_segment_size":40, ".max_flat_workgroup_size":128}
        def record():
            return bind(plan, plan.launches[0], meta, "a"*64, 0, "triton")
        self.assertEqual(record()["grid"], [512, 1, 1])
        self.assertEqual([p["offset"] for p in record()["pointers"]], [0,8,16])
        args[0][".size"] = 4
        with self.assertRaises(ValueError):
            record()

    def test_resume(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            path = folder / "3.jsonl"
            path.write_text("one\ntwo\n")
            self.assertFalse(completed_cases(folder))
            path.with_suffix(".sha256").write_text(digest(path))
            self.assertEqual(completed_cases(folder), {3:path})
            path.write_text("one\n")
            with self.assertRaises(ValueError):
                completed_cases(folder)
            (folder / "index.json").write_text(json.dumps(dict(revision="a"*40,catalog={})))
            with self.assertRaises(ValueError):
                index(folder)

    def test_bundle_architecture(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            data = dict(revision="a"*40, arch="gfx950", sources=sources(),
                        catalog={str(case["id"])+".json": "b"*64 for case in cases()})
            (folder / "index.json").write_text(json.dumps(data))
            with patch.dict("os.environ", GPUBENCH_ARCH="gfx942"):
                with self.assertRaisesRegex(ValueError, "architecture"):
                    index(folder)
            with patch.dict("os.environ", GPUBENCH_ARCH="gfx950"):
                self.assertEqual(index(folder), data)

    def test_resume_missing_clock_object(self):
        with TemporaryDirectory() as d, patch("collect.index"), patch("collect.versions", return_value={}):
            folder = Path(d)
            done = folder / "completed"
            done.mkdir()
            run = dict(timer="wave-clock", arch="gfx942", vector_add_warmup=False, process_per_sample=True)
            (folder / "run.json").write_text(json.dumps(run))
            path = done / "0.jsonl"
            path.write_text(json.dumps(dict(id=0, object_sha256="a"*64,
                                            kernel_symbol="embed", source_sha256="b"*64, gpu_arch="gfx942")))
            path.with_suffix(".sha256").write_text(digest(path))
            with patch.dict("os.environ", GPUBENCH_TIMER="wave-clock", GPUBENCH_ARCH="gfx942",
                            GPUBENCH_CLOCK_OBJECTS=str(folder/"objects")), patch("collect.build") as build:
                with self.assertRaisesRegex(FileNotFoundError, "a"*64):
                    collect(folder, folder, [dict(id=0), dict(id=1)], 5, 1)
                build.assert_not_called()

    def test_profiler_warmup(self):
        with TemporaryDirectory() as d, patch("collect.subprocess.run") as run, patch("collect.pair") as paired:
            folder = Path(d)
            run.side_effect = lambda cmd, **kw: (Path(cmd[cmd.index("-d")+1])/"kernel_trace.csv").touch()
            for mode in (False, True):
                measure(folder / "launch.so", folder, folder, dict(id=0), 1, mode)
                self.assertEqual(run.call_args.kwargs["env"]["BENCH_PARAM_vector_add_warmup"], str(mode).lower())
                self.assertIs(paired.call_args.kwargs["warmup"], mode)

    def test_process_per_repetition(self):
        for timer, reps in [("wave-clock", 5), ("rocprofv3", 2)]:
            with self.subTest(timer=timer), TemporaryDirectory() as tmp:
                root = Path(tmp)
                out = root / "output"
                profiler = worker_fixture(root, timer)
                plans = [worker_case(0), worker_case(1)]
                with patch.dict("os.environ", GPUBENCH_TIMER=timer), patch("collect.HERE", root), \
                        patch("amd_dispatch.profiler", return_value=profiler), patch("collect.index"), \
                        patch("collect.versions", return_value={}), patch("collect.build"), \
                        patch("collect.read_record", side_effect=plans):
                    collect(root, out, plans, reps, 16)
                    metadata = json.loads((out/"run.json").read_text())
                    self.assertTrue(metadata.pop("process_per_sample"))
                    (out/"run.json").write_text(json.dumps(metadata))
                    with self.assertRaisesRegex(ValueError, "process policy"):
                        collect(root, out, plans, reps, 16)
                workers = [line.split() for line in (root / "pids").read_text().splitlines()]
                self.assertEqual([i for i, _ in workers], ["0"]*reps + ["1"]*reps)
                self.assertEqual(len(set(pid for _, pid in workers)), 2*reps)
                rows = list(map(json.loads, (out/"measurements.jsonl").read_text().splitlines()))
                if timer == "wave-clock":
                    self.assertEqual([(r["id"], r["launch"], r["repetitions"]) for r in rows],
                                     [(0,1,5), (0,2,5), (1,1,5), (1,2,5)])
                else:
                    self.assertEqual([(r["id"], r["repetition"], r["start_ns"]) for r in rows],
                                     [(i, rep, t) for i in (0,1) for rep in (1,2) for t in (200,300)])

    def test_warmup_resume(self):
        with TemporaryDirectory() as d, patch("collect.index"), patch("collect.versions", return_value={}):
            folder = Path(d)
            metadata = folder / "run.json"
            metadata.write_text(json.dumps(dict(vector_add_warmup=True)))
            with self.assertRaisesRegex(ValueError, "warmup"):
                collect(folder, folder, [dict(id=0)], 1, 1)
            metadata.unlink()
            (folder / "completed").mkdir()
            (folder / "completed" / "0.sha256").touch()
            with self.assertRaisesRegex(ValueError, "missing run.json"):
                collect(folder, folder, [dict(id=0)], 1, 1)

    def test_trace(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            log = folder / "runs.jsonl"
            trace = folder / "trace.csv"
            log.write_text(json.dumps(dict(id=0,repetition=1,verified=True)))
            result = dict(id=0,size=1024,launches=[
                dict(trace=name,grid=[512,1,1],workgroup=[128,1,1]) for name in ("one","two")])
            def measure(names, warmup=True):
                with trace.open("w") as f:
                    writer = csv.writer(f)
                    writer.writerow(["Dispatch_Id","Agent_Id","Queue_Id","Kernel_Name",
                                     "Start_Timestamp","End_Timestamp",
                                     *[f"{v}_Size_{x}" for v in ("Grid","Workgroup") for x in "XYZ"]])
                    for i, name in enumerate(names):
                        writer.writerow([i,1,1,name,i*100,i*100+90,512,1,1,128,1,1])
                return list(pair(trace,log,[result],1,warmup=warmup))
            names = ["bench_warmer_kernel","lt_begin","one","two","lt_end"]
            self.assertEqual([d["launch"] for d in measure(names)], [1,2])
            unwarmed = measure(names[1:], warmup=False)
            self.assertEqual([r["warmer_gap_ns"] for r in unwarmed], [None, None])
            self.assertFalse(unwarmed[0]["vector_add_warmup"])
            with self.assertRaises(ValueError):
                measure(names, warmup=False)
            for bad in (names[1:],names[:-1],names+names,[*names[:2],"two","one","lt_end"]):
                with self.assertRaises(ValueError):
                    measure(bad)


if __name__ == "__main__":
    unittest.main()
