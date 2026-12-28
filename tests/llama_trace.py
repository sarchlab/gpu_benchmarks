"""CPU-only checks for the inference graph and profiler protocol."""
import base64
import csv
import struct
import json
from pathlib import Path
import sys
import tempfile
import unittest
from clock_fixture import marked, worker_case, worker_fixture
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tier5"/"llama_common"))
from cases import MODELS, cases, selection
from collect import collect, measure, pair
from graph import buffers, calls
from lt import parse
from plan import bind, bind_lt, check_inputs


class TestLlama(unittest.TestCase):
    def test_clocked_trace(self):
        import amd_dispatch as amd
        launch = dict(trace="embed", kernel="embed", grid=[256, 1, 1],
                      workgroup=[256, 1, 1], object_sha256="a"*64)
        sample = dict(id=0, size=128, batch=1, generated=1, vocab=8192, launches=[launch])
        with tempfile.TemporaryDirectory() as tmp:
            log, trace = Path(tmp)/"runs.jsonl", Path(tmp)/"trace.csv"
            events = [dict(id=0, repetition=i, verified=True, tokens=[248], maxima=[0.8]) for i in range(1, 6)]
            log.write_text("\n".join(map(json.dumps, events)))
            marked(trace, ["embed"])
            def read():
                return list(pair(trace, log, [sample], 5, {}))
            record, = list(amd.medians(read(), ("id", "launch"), 5))
            self.assertEqual((record["duration_ns"], record["kernarg_storage"]), (30, "gpu-coarse"))
            for key, wrong in [("object_sha256", "b"*64), ("kernel", "unknown")]:
                with patch.dict(launch, {key:wrong}), self.assertRaisesRegex(ValueError, "source binary"):
                    read()

    def test_legacy_weight_target(self):
        import amd_dispatch as amd
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"example.json"
            weight = dict(name="weights", file="example.bin", bytes=256, sha256="abc")
            plan = dict(buffers=[weight])
            path.write_text(json.dumps(weight))
            with patch.dict("os.environ", GPUBENCH_ARCH="gfx942"):
                self.assertEqual((amd.fp8_type(), amd.fp8_max()), ("fp8e4b8", 240))
                check_inputs(Path(tmp), plan)
            with patch.dict("os.environ", GPUBENCH_ARCH="gfx950"):
                self.assertEqual((amd.fp8_type(), amd.fp8_max()), ("fp8e4nv", 448))
                with self.assertRaisesRegex(ValueError, "plan architecture"):
                    check_inputs(Path(tmp), plan)
                plan["arch"] = "gfx950"
                with self.assertRaisesRegex(ValueError, "weight pack architecture"):
                    check_inputs(Path(tmp), plan)
                path.write_text(json.dumps(dict(weight, arch="gfx950")))
                check_inputs(Path(tmp), plan)

    def test_profiler_warmup(self):
        def simulate(cmd, **kwargs):
            if "--kernel-trace" in cmd:
                (Path(cmd[cmd.index("-d") + 1]) / "kernel_trace.csv").touch()

        for mode in (False, True):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp, \
                    patch("collect.subprocess.run", side_effect=simulate) as run, patch("collect.pair") as paired:
                folder = Path(tmp)
                (folder / "plans").mkdir()
                weights = dict(name="weights", file="example.bin", bytes=256, sha256="abc")
                (folder / "example.json").write_text(json.dumps(weights))
                (folder / "plans" / "0.json").write_text(json.dumps(dict(id=0, buffers=[weights])))
                paired.side_effect = lambda *a, **kw: kw["expected"].setdefault(0, {})
                out = folder / "output"
                with patch("collect.subprocess.check_output", return_value="clock-tool-version\n"):
                    collect(folder, out, [dict(id=0)], 1, 1, warmup=mode)
                provenance = json.loads((out / "run.json").read_text())
                self.assertEqual(provenance["profiler"], "clock-tool-version")
                self.assertIn("plan.py", provenance["sources"])
                self.assertIn("../../common_python/amd_dispatch.py", provenance["sources"])
                self.assertIs(json.loads((out / "run.json").read_text())["vector_add_warmup"], mode)
                self.assertEqual(run.call_args.kwargs["env"]["BENCH_PARAM_vector_add_warmup"], str(mode).lower())
                self.assertIs(paired.call_args.kwargs["warmup"], mode)

    def test_generation_repetitions(self):
        for timer in ("wave-clock", "rocprofv3"):
            with self.subTest(timer=timer), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                profiler = worker_fixture(folder, timer)
                with patch.dict("os.environ", GPUBENCH_TIMER=timer), patch("collect.HERE", folder), \
                        patch("amd_dispatch.profiler", return_value=profiler):
                    args = (folder/"generate.so", folder, folder, worker_case(3), 3, False)
                    rows, answer = measure(*args)
                    self.assertEqual(answer, dict(tokens=[0], maxima=[0.9]))
                    self.assertEqual(len(set((folder/"pids").read_text().splitlines())), 3)
                    if timer == "wave-clock":
                        self.assertEqual([r["repetitions"] for r in rows], [3, 3])
                    else:
                        self.assertEqual([r["repetition"] for r in rows], [1,1,2,2,3,3])
                    (folder/"vary").touch()
                    with self.assertRaisesRegex(ValueError, "nondeterministic"):
                        measure(*args)

    def test_steps(self):
        tasks = list(cases())
        self.assertEqual(len(tasks), 264)
        self.assertEqual(sum(c["generated"] == 1 for c in tasks), 36)
        lt_shapes = set()
        for c in tasks:
            m, n, b = MODELS[c["model_size"]], c["generated"], c["batch"]
            self.assertEqual(n, min(8, m.limit-c["context"]+1))
            ops = list(calls(c))
            lt_shapes.update(x.signature() for x in ops if x.fn == "lt")
            self.assertEqual(sum(x.op == "attention" for x in ops), n*m.layers)
            self.assertEqual(sum(x.fn == "quantize" for x in ops),
                             n*(4*m.layers+1) if c["precision"] == "fp8" else 0)
            self.assertEqual(sum(x.fn == "lt" for x in ops),
                             n*(4*m.layers+1) if c["precision"] != "fp8" and m.size != 260000 else 0)
            sizes = {v["name"]: v["bytes"] for v in buffers(c)}
            per_layer = 2*b*(c["context"]+n-1)*m.kv_dim
            self.assertEqual(sizes["kv"], 2*m.layers*per_layer)
            for i in range(n):
                step = [x for x in ops if x.step == i]
                self.assertEqual((step[0].op, step[-1].op), ("embed", "argmax"))
                self.assertEqual(step[-1].args[1].offset, i*4*b)
                if i == 0:
                    self.assertEqual(step[0].args[0].name, "prompt")
                else:
                    self.assertEqual(step[0].args[0], previous)
                previous = step[-1].args[1]
                kv = [x for x in step if x.op == "rope_kv"]
                for layer, op in enumerate(kv):
                    self.assertEqual(op.args[2].offset, 2*layer*per_layer)
                    self.assertEqual(op.args[3].offset, (2*layer+1)*per_layer)
                    self.assertEqual(op.args[4:6], (1, c["context"]+i-1) if i else (c["context"], 0))
            self.assertEqual(ops[-1].args[1].offset+4*b, sizes["tokens"])

        self.assertEqual(len(lt_shapes), 392)

    def test_aiter_abi(self):
        case, = selection([0])
        call = next(x for x in calls(case) if x.op == "attn_norm")
        abi = [{".offset": i*8, ".size": 8, ".value_kind": "global_buffer"} for i in range(5)]
        abi += [{".offset": 40+i*4, ".size": 4, ".value_kind": "by_value"} for i in range(5)]
        abi += [{".offset": 78, ".size": 2, ".value_kind": "hidden_group_size_y"}]
        op = dict(trace="rmsnorm_fp16", object_sha256="test", dynamic_lds=0,
                  metadata={".name": "rmsnorm", ".args": abi, ".kernarg_segment_size": 320})
        launch = bind(call, op)
        data = base64.b64decode(launch["args"])
        self.assertEqual(launch["workgroup"], [64, 16, 1])
        self.assertEqual(data[:40], bytes(40))
        self.assertEqual(data[40:60], struct.pack("<f4i", 1e-5, 16, 64, 64, 0))
        self.assertEqual(struct.unpack_from("<H", data, 78), (16,))
        self.assertEqual([p["buffer"] for p in launch["pointers"]], ["norm", "x", "weights"])
        abi[1][".size"] = 4
        with self.assertRaises(ValueError):
            bind(call, op)

    def test_lt_abi(self):
        case, = selection([36])
        call = next(x for x in calls(case) if x.fn == "lt")
        key = call.signature()
        m, n, k = call.args[-3:]
        data = bytearray(192)
        struct.pack_into("<4I", data, 16, n, m, 1, k)
        header = key+"\tCijk_Alik_Bljk_HHS_test\t256,1,1\t256,1,1\t0\t26214400\t"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"lt.tsv"
            path.write_text(header+data.hex())
            op = parse(path, [key])[key]
            scratch = {}
            launch = bind_lt(call, op, scratch)
            self.assertEqual(scratch, {"synchronizer": 26214400})
            self.assertEqual([p["buffer"] for p in launch["pointers"]],
                             ["weights", "norm", "qkv", "qkv", "qkv", "synchronizer"])
            self.assertEqual([p["offset"] for p in launch["pointers"]][-2:], [140, 148])
            path.write_text(header+data[:156].hex())
            narrow = bind_lt(call, parse(path, [key])[key], {})
            self.assertEqual([p["buffer"] for p in narrow["pointers"]][-2:], ["qkv", "synchronizer"])
            self.assertEqual([p["offset"] for p in narrow["pointers"]][-2:], [104, 112])
            for index in (104, 112):
                bad = data[:156]
                bad[index] = 1
                path.write_text(header+bad.hex())
                with self.assertRaises(ValueError):
                    parse(path, [key])
            plain = header.replace("\t26214400\t", "\t0\t")
            for size in (136, 172):
                path.write_text(plain+data[:size].hex())
                pointers = parse(path, [key])[key]["pointers"]
                self.assertEqual([p["offset"] for p in pointers], [32, 40, 72, 80])
            for bad in (header+data[:172].hex(), plain+data.hex(), plain+data[:144].hex(),
                        plain+data[:156].hex()):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    parse(path, [key])
            for index in (16, 32, 148):
                data[index] ^= 1
                path.write_text(header+data.hex())
                with self.assertRaises(ValueError):
                    parse(path, [key])
                data[index] ^= 1

    def test_inverted_starts(self):
        # The two target intervals reproduce MI300X dispatches 1958 and
        # 1959. Deliberately shuffle CSV rows to check submission order.
        intervals = [(1956, "bench_warmer_kernel", 180591400000, 180591450000),
                     (1957, "lt_begin", 180591500000, 180591503000),
                     (1958, "silu_mul", 180591506937, 180591511307),
                     (1959, "projection", 180591506546, 180591515125),
                     (1960, "lt_end", 180591518000, 180591522000)]
        plan, = selection([0])
        plan["launches"] = [dict(trace=k, grid=[256, 1, 1], workgroup=[256, 1, 1])
                            for k in ("silu_mul", "projection")]
        with tempfile.TemporaryDirectory() as tmp:
            trace, report = Path(tmp)/"trace.csv", Path(tmp)/"runs.jsonl"
            report.write_text(json.dumps(dict(id=0, repetition=1, verified=True,
                                              tokens=[123]*8, maxima=[2.5]*8)))
            fields = ["Dispatch_Id", "Kernel_Name", "Start_Timestamp", "End_Timestamp",
                      "Agent_Id", "Queue_Id", "Grid_Size_X", "Grid_Size_Y", "Grid_Size_Z",
                      "Workgroup_Size_X", "Workgroup_Size_Y", "Workgroup_Size_Z"]

            def check(events, warmup=True):
                with trace.open("w") as f:
                    csv.writer(f).writerows([fields, *reversed(events)])
                return list(pair(trace, report, [plan], 1, {}, warmup=warmup))

            rows = [[*e, 1, 1, 256, 1, 1, 256, 1, 1] for e in intervals]
            result = check(rows)
            self.assertEqual([(x["kernel"], x["start_ns"], x["end_ns"]) for x in result],
                             [e[1:] for e in intervals[2:4]])
            self.assertEqual([x["launch"] for x in result], [1, 2])
            for i, j, val in ((3, 0, 1958), (2, 3, rows[2][2]), (3, 2, rows[1][3]-1),
                              (2, 3, rows[4][2]+1), (3, 5, 2), (0, 5, 2), (4, 4, 2),
                              (0, 3, rows[1][2]+1), (3, 1, "silu_mul")):
                broken = [r.copy() for r in rows]
                broken[i][j] = val
                with self.assertRaises(ValueError):
                    check(broken)

    def test_pair(self):
        plan, = selection([0])
        plan["launches"] = [dict(trace="embed", grid=[256, 1, 1], workgroup=[256, 1, 1])]
        with tempfile.TemporaryDirectory() as tmp:
            trace, report = Path(tmp)/"trace.csv", Path(tmp)/"runs.jsonl"
            fields = ["Dispatch_Id", "Agent_Id", "Queue_Id", "Kernel_Name",
                      "Start_Timestamp", "End_Timestamp", "Grid_Size_X", "Grid_Size_Y",
                      "Grid_Size_Z", "Workgroup_Size_X", "Workgroup_Size_Y", "Workgroup_Size_Z"]
            rows = [[i, 1, 1, name, i*10, i*10+5, 256, 1, 1, 256, 1, 1]
                    for i, name in enumerate(("bench_warmer_kernel", "lt_begin", "embed", "lt_end"))]
            answer = dict(id=0, repetition=1, verified=True, tokens=[123]*8, maxima=[2.5]*8)
            report.write_text(json.dumps(answer))
            def check(events, warmup=True):
                with trace.open("w") as f:
                    csv.writer(f).writerows([fields, *events])
                return list(pair(trace, report, [plan], 1, {}, warmup=warmup))
            self.assertEqual(check(rows)[0]["warmer_gap_ns"], 15)
            self.assertIsNone(check(rows[1:], warmup=False)[0]["warmer_gap_ns"])
            with self.assertRaises(ValueError):
                check(rows, warmup=False)
            for bad in (rows[1:], rows[:-1], rows[:2]+rows[-1:]):
                with self.assertRaises(ValueError):
                    check(bad)
            for index, value in ((3, "unexpected"), (6, 512), (1, 2)):
                broken = [r.copy() for r in rows]
                broken[2][index] = value
                with self.assertRaises(ValueError):
                    check(broken)
            report.write_text(json.dumps(dict(answer, verified=False)))
            with self.assertRaises(ValueError):
                check(rows)


if __name__ == "__main__":
    unittest.main()
