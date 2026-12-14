"""CPU-only checks for the inference graph and profiler protocol."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tier5"/"llama_common"))
from cases import MODELS, cases, selection
from collect import pair
from graph import buffers, calls


class TestLlama(unittest.TestCase):
    def test_steps(self):
        tasks = list(cases())
        self.assertEqual(len(tasks), 264)
        self.assertEqual(sum(c["generated"] == 1 for c in tasks), 36)
        for c in tasks:
            m, n, b = MODELS[c["model_size"]], c["generated"], c["batch"]
            self.assertEqual(n, min(8, m.limit-c["context"]+1))
            ops = list(calls(c))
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
            def check(events):
                with trace.open("w") as f:
                    csv.writer(f).writerows([fields, *events])
                return list(pair(trace, report, [plan], 1, {}))
            self.assertEqual(check(rows)[0]["warmer_gap_ns"], 15)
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
