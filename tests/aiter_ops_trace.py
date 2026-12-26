"""Synthetic checks for AITER single-dispatch traces."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from clock_fixture import clocked

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tier3/aiter_common"))
from collect import collect, validate_dispatch
import attention_object

ROPE = ("void aiter::kn_entry_1c_sbhd_cached_indirect<aiter::OpCachedFwd, 0, true, false, "
        "true, true, 1, __half, float, int>(...)")
SILU = ("void aiter::act_and_mul_kernel<std::bfloat16_t, std::bfloat16_t, "
        "&aiter::silu_kernel<std::bfloat16_t>, 8, false, 3, aiter::ActAndMulStore>(...)")


def dispatch(name, grid, block):
    return dict(Agent_Id=1, Kernel_Name=name, Dispatch_Id=2, Start_Timestamp=100,
                End_Timestamp=180, Grid_Size_X=grid, Grid_Size_Y=1, Grid_Size_Z=1,
                Workgroup_Size_X=block, Workgroup_Size_Y=1, Workgroup_Size_Z=1)


class TraceTest(unittest.TestCase):
    def test_specializations(self):
        for case, symbol, block, grid in [
            (dict(rows=2048, heads=32, dtype="fp16"), ROPE, 256, 131072),
            (dict(rows=5, heads=8, dtype="bf16"), ROPE.replace("__half", "hip_bfloat16"), 256, 512),
            (dict(rows=5, width=11008, dtype="bf16"), SILU, 512, 2560),
            (dict(rows=1, width=4096, dtype="fp16"), SILU.replace("std::bfloat16_t", "_Float16"), 512, 512),
        ]:
            with self.subTest(case=case):
                row = dispatch(symbol, grid, block)
                self.assertEqual(validate_dispatch(row, case)["grid"], [grid, 1, 1])
                with self.assertRaises(ValueError):
                    validate_dispatch(row, dict(case, dtype="fp16" if case["dtype"] == "bf16" else "bf16"))
                with self.assertRaises(ValueError):
                    validate_dispatch(dict(row, Grid_Size_X=grid+1), case)

    def test_silu_mangled(self):
        symbol = ("_ZN5aiter18act_and_mul_kernelIDF16_DF16_TnPFfRKT_EXadL_ZNS_11silu_kernelIDF16_"
                  "EEfS3_EELi8ELb0ELi3ENS_14ActAndMulStoreIDF16_Li8EEEJEEEvNT5_5out_tEPS2_ifDpT6_")
        for dtype, target in [("fp16", symbol), ("bf16", symbol.replace("DF16_", "DF16b"))]:
            case = dict(rows=1, dtype=dtype, width=4096)
            row = dispatch(target, 512, 512)
            self.assertEqual(validate_dispatch(row, case)["kernel"], target)
            for wrong in [target.replace("silu", "gelu"), target.replace("Lb0", "Lb1"),
                          target.replace("Li8", "Li4"), target + ".kd"]:
                with self.assertRaises(ValueError):
                    validate_dispatch(dict(row, Kernel_Name=wrong), case)

    def test_reject_corrupt_object(self):
        with tempfile.TemporaryDirectory() as tmp:
            name = str(Path(tmp) / "test")
            Path(name + ".hsaco").write_bytes(b"invalid")
            attention_object.IMAGES[name] = attention_object.IMAGES["aiter_flash_attention"]
            self.addCleanup(attention_object.IMAGES.pop, name)
            with self.assertRaisesRegex(ValueError, "pinned gfx942"):
                attention_object.build(name)

    def test_attention(self):
        for case, name, block, y in [
            (dict(tokens=511, kv_heads=1), "aiter::fmha_fwd_hd128_bf16_causal_rtne", 512, 8),
            (dict(context=17, batch=4), "_ZN5aiter27pa_bf16_noquant_gqa8_1tg_4wE", 256, 4),
        ]:
            row = dict(dispatch(name, block, block), Grid_Size_Y=y)
            self.assertEqual(validate_dispatch(row, case)["grid"], [block, y, 1])
            for invalid in [dict(row, Grid_Size_Y=1), dict(row, Workgroup_Size_X=32),
                            dict(row, Kernel_Name=name+".kd")]:
                with self.assertRaises(ValueError):
                    validate_dispatch(invalid, case)

    def test_quant(self):
        for rows, width, dtype, special, blocks in [
            (128, 1024, "fp8", "kernel<std::bfloat16_t, _BitInt(8), 8>", 128),
            (256, 1024, "int8", "multirow_kernel<std::bfloat16_t, signed char, 64, 2, 1>", 64),
            (1024, 4096, "fp8", "kernel<std::bfloat16_t, _BitInt(8), 16>", 1024),
            (2048, 8192, "int8", "kernel<std::bfloat16_t, signed char, 32>", 2048),
        ]:
            case = dict(rows=rows, width=width, dtype=dtype)
            name = "void aiter::dynamic_per_token_scaled_quant_" + special + "(...)"
            row = dispatch(name, blocks*256, 256)
            self.assertEqual(validate_dispatch(row, case)["grid"], [blocks*256, 1, 1])
            with self.assertRaises(ValueError):
                validate_dispatch(row, dict(case, dtype="int8" if dtype == "fp8" else "fp8"))
            with self.assertRaises(ValueError):
                validate_dispatch(dict(row, Grid_Size_X=256), case)

    def test_quant_mangled(self):
        for rows, blocks, symbol in [
            (128, 128, "_ZN5aiter37dynamic_per_token_scaled_quant_kernelIDF16bDB8_Li8EEEvPT0_PfPT_PKfiPKii"),
            (256, 64, "_ZN5aiter46dynamic_per_token_scaled_quant_multirow_kernelIDF16bDB8_Li64ELi2ELi1EEEvPT0_PfPKT_iiPKii"),
        ]:
            case = dict(rows=rows, width=1024, dtype="fp8")
            row = dispatch(symbol, blocks*256, 256)
            self.assertEqual(validate_dispatch(row, case)["kernel"], symbol)
            for wrong in [symbol+".kd", symbol.replace("DB8_", "a"), symbol.replace("DF16b", "DF16_")]:
                with self.assertRaises(ValueError):
                    validate_dispatch(dict(row, Kernel_Name=wrong), case)

    def test_router(self):
        for rows, experts, special, blocks in [
            (512, 8, "kernel<hip_bfloat16, float, float __vector(4), true, 2>", 512),
            (1024, 8, "kernel_smem_n<hip_bfloat16, float, float __vector(4), true, 2, 8>", 128),
            (512, 64, "kernel_prefill<hip_bfloat16, float, 64, true, 2, 1>", 512),
            (1024, 64, "kernel_prefill<hip_bfloat16, float, 64, true, 2, 16>", 64),
        ]:
            case = dict(rows=rows, experts=experts, dtype="bf16")
            name = "void aiter::topk_gating_" + special + "(...)"
            row = dispatch(name, blocks*64, 64)
            self.assertEqual(validate_dispatch(row, case)["grid"], [blocks*64, 1, 1])
            with self.assertRaises(ValueError):
                validate_dispatch(dict(row, Kernel_Name=name.replace("true", "false")), case)
            with self.assertRaises(ValueError):
                validate_dispatch(dict(row, Workgroup_Size_X=128), case)

    def test_clocked_pairing(self):
        case = dict(rows=5, width=4096, dtype="bf16")
        name = "aiter_silu_and_mul"
        records = [clocked(dict(dispatch(SILU, 2560, 512), Dispatch_Id=i+1)) for i in range(5)]
        with tempfile.TemporaryDirectory() as tmp:
            trace, stdout = Path(tmp)/"trace.csv", Path(tmp)/"host.jsonl"
            events = [dict(type="kernel", name=name, iter=i, params=dict(
                case, verification="sampled", vector_add_warmup=False)) for i in range(5)]
            stdout.write_text("\n".join(map(json.dumps, events)))
            def read():
                with trace.open("w", newline="") as f:
                    writer = csv.DictWriter(f, records[0])
                    writer.writeheader()
                    writer.writerows(records)
                return collect(trace, stdout, name, [case], 5)
            self.assertEqual([r["duration_ns"] for r in read()], [100]*5)
            records[-1]["Object_SHA256"] = "9"*64
            with self.assertRaisesRegex(ValueError, "dispatch changed"):
                read()

    def test_pairing(self):
        case = dict(rows=5, width=4096, dtype="bf16")
        name = "aiter_silu_and_mul"
        event = dict(type="kernel", name=name, iter=0,
                     params=dict(case, verification="sampled", vector_add_warmup=True))
        target = dispatch(SILU, 2560, 512)
        warm = dict(target, Kernel_Name="bench_warmer_kernel(float*)", Dispatch_Id=1,
                    Start_Timestamp=1, End_Timestamp=90)
        with tempfile.TemporaryDirectory() as tmp:
            trace, stdout = Path(tmp)/"trace.csv", Path(tmp)/"host.jsonl"
            stdout.write_text(json.dumps(event))

            def run(records):
                with trace.open("w", newline="") as f:
                    writer = csv.DictWriter(f, target)
                    writer.writeheader()
                    writer.writerows(records)
                return collect(trace, stdout, name, [case], 1)

            self.assertEqual(run([target, warm])[0]["end_ns"], 180)
            for records in [[target], [warm], [dict(warm, Agent_Id=2), target],
                            [dict(warm, End_Timestamp=101), target], [warm, target, target]]:
                with self.assertRaises(ValueError):
                    run(records)
            event["params"]["vector_add_warmup"] = False
            stdout.write_text(json.dumps(event))
            self.assertFalse(run([target])[0]["vector_add_warmup"])
            with self.assertRaises(ValueError):
                run([warm, target])
            event["params"]["vector_add_warmup"] = True
            event["params"]["verification"] = "skipped"
            stdout.write_text(json.dumps(event))
            with self.assertRaises(ValueError):
                run([warm, target])


if __name__ == "__main__":
    unittest.main()
