"""Validate a single MI300X AITER kernel trace and matching host log."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common_python"))
import amd_dispatch as amd

from cases import inputs


def read_plan(path, fields, rows):
    allowed = {"\t".join(map(str, row)): dict(zip(fields, row)) for row in rows}
    header, *lines = path.read_text().splitlines()
    if header != "\t".join(fields) or not lines or len(set(lines)) != len(lines):
        raise ValueError("expected nonempty cases.py TSV without duplicates")
    return [allowed[line] for line in lines]


FLASH = ("aiter::fmha_fwd_hd128_bf16_causal_rtne", "_ZN5aiter31fmha_fwd_hd128_bf16_causal_rtneE")
FLASH_950 = ("aiter::fmha_fwd_hd128_bf16_causal", "_ZN5aiter26fmha_fwd_hd128_bf16_causalE")
PAGED = ("aiter::pa_bf16_noquant_gqa8_1tg_4w", "_ZN5aiter27pa_bf16_noquant_gqa8_1tg_4wE")


def attention_dispatch(row, case):
    if "tokens" in case:
        names = FLASH_950 if row.get("GPU_Arch", amd.target()) == "gfx950" else FLASH
        block = 512
        grid = [block*((case["tokens"]+511)//512), 8, 1]
    else:
        names = PAGED
        block = 256
        grid = [block, case["batch"], 1]
    name = row["Kernel_Name"]
    if name not in names:
        raise ValueError(f"unexpected assembly kernel {name} for {case}")
    for axis, expected in [("Grid", grid), ("Workgroup", [block, 1, 1])]:
        if [int(row[f"{axis}_Size_{xyz}"]) for xyz in "XYZ"] != expected:
            raise ValueError(f"unexpected {axis} for {case}")
    return dict(kernel=name, grid=grid, workgroup=[block, 1, 1])


def quant_dispatch(case):
    # AITER defaults for gfx942. At most 2,048 rows cannot fill the
    # 8 blocks/CU threshold for the two-rows-per-thread variant.
    rows, width = case["rows"], case["width"]
    bf16 = r"(?:__bf16|std::bfloat16_t)"
    out = r"_BitInt\(8\)" if case["dtype"] == "fp8" else "signedchar"
    # ROCm 10.2 leaves _BitInt(8) specializations mangled in kernel traces.
    code = "DB8_" if case["dtype"] == "fp8" else "a"
    if width == 1024 and rows >= 256:
        mangled = (f"_ZN5aiter46dynamic_per_token_scaled_quant_multirow_kernelIDF16b{code}"
                   "Li64ELi2ELi1EEEvPT0_PfPKT_iiPKii")
        pattern = rf"dynamic_per_token_scaled_quant_multirow_kernel<{bf16},{out},64,2,1>"
        return 256, rows//4, rf"^{mangled}$|{pattern}"
    size = {1024: 8, 4096: 16, 8192: 32}[width]
    mangled = (f"_ZN5aiter37dynamic_per_token_scaled_quant_kernelIDF16b{code}"
               f"Li{size}EEEvPT0_PfPT_PKfiPKii")
    pattern = rf"dynamic_per_token_scaled_quant_kernel<{bf16},{out},{size}>"
    return 256, rows, rf"^{mangled}$|{pattern}"


def routing_dispatch(case):
    rows = case["rows"]
    if case["experts"] == 64:
        tokens = 16 if rows >= 1024 else 1
        return 64, rows//tokens, rf"topk_gating_kernel_prefill<hip_bfloat16,float,64,true,2,{tokens}>"
    if rows >= 1024:
        return 64, rows//8, r"topk_gating_kernel_smem_n<hip_bfloat16,float,float__vector\(4\),true,2,8>"
    return 64, rows, r"topk_gating_kernel<hip_bfloat16,float,float__vector\(4\),true,2>"


def validate_dispatch(row, case):
    name = row["Kernel_Name"]
    if "tokens" in case or "context" in case:
        return attention_dispatch(row, case)
    fp16 = case["dtype"] == "fp16"
    if "experts" in case:
        block, blocks, pattern = routing_dispatch(case)
    elif case["dtype"] in ("fp8", "int8"):
        block, blocks, pattern = quant_dispatch(case)
    elif "heads" in case:
        # MI300X has 304 CUs. Even at 2048 rows the VP=2 candidate
        # yields < 304*8/2 waves, so get_grid_config selects VP=1.
        block = 256
        blocks = (case["rows"] + 3) // 4
        scalar = "__half" if fp16 else "hip_bfloat16"
        pattern = (r"kn_entry_1c_sbhd_cached_indirect<aiter::OpCachedFwd,0,true,false,true,true,1,"
                   + scalar + r",float,int>")
    else:
        # activation_kernels.cu caps both the vector length and waves at eight.
        block = 512
        blocks = case["rows"]
        scalar = r"(?:_Float16|__fp16|half)" if fp16 else r"(?:__bf16|std::bfloat16_t)"
        # ROCm 10.2 can leave the function-pointer template argument mangled.
        # Match the complete symbol so GELU and clipped variants cannot alias.
        code = "DF16_" if fp16 else "DF16b"
        mangled = (f"_ZN5aiter18act_and_mul_kernelI{code}{code}TnPFfRKT_EXadL_ZNS_11silu_kernelI"
                   f"{code}EEfS3_EELi8ELb0ELi3ENS_14ActAndMulStoreI{code}Li8EEEJEEEvNT5_5out_tEPS2_ifDpT6_")
        pattern = (rf"^{mangled}$|"
                   rf"act_and_mul_kernel<{scalar},{scalar},.*silu_kernel<{scalar}>.*?,8,false,3,")
    if not re.search(pattern, name.replace(" ", "")):
        raise ValueError(f"unexpected AITER specialization {name} for {case}")
    for axis, expected in [("Grid", block * blocks), ("Workgroup", block)]:
        if [int(row[f"{axis}_Size_{xyz}"]) for xyz in "XYZ"] != [expected, 1, 1]:
            raise ValueError(f"unexpected {axis} for {case}")
    return dict(kernel=name, grid=[block * blocks, 1, 1], workgroup=[block, 1, 1])


def targets(trace, warmup):
    with trace.open(newline="") as source:
        records = sorted(csv.DictReader(source), key=lambda row: int(row["Dispatch_Id"]))
    last = warm = None
    for row in records:
        name = row["Kernel_Name"]
        dispatch = int(row["Dispatch_Id"])
        start, end = amd.order(row)
        if not name or start >= end or dispatch == last:
            raise ValueError(f"invalid dispatch {dispatch}")
        last = dispatch
        if name.split("(")[0] == "bench_warmer_kernel":
            if not warmup:
                raise ValueError(f"unexpected warmer at {dispatch}")
            warm = (row["Agent_Id"], end)
        elif (name in FLASH or name in FLASH_950 or name in PAGED or "kn_entry_1c_sbhd_cached_indirect" in name
              or "act_and_mul_kernel" in name or "topk_gating_kernel" in name
              or "dynamic_per_token_scaled_quant" in name):
            if warmup and (not warm or row["Agent_Id"] != warm[0] or start < warm[1]):
                raise ValueError(f"absent or incomplete same-device warmer at {dispatch}")
            yield row, start, end
            warm = None
        elif warm:
            raise ValueError(f"unexpected dispatch after warmer: {name}")
    if warm:
        raise ValueError("warmer without final target")


def collect(trace, stdout, name, plan, repeats):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    events = (json.loads(line) for line in stdout.read_text().splitlines() if line.strip())
    samples = None
    result = []
    for case in plan:
        if name in ("aiter_per_token_quant", "aiter_moe_topk", "aiter_paged_attention"):
            verification = "full"
        elif name == "aiter_flash_attention":
            verification = "sampled"
        else:
            columns = case["heads"]*128 if "heads" in case else case["width"]
            verification = "full" if case["rows"] * columns <= 4096 else "sampled"
        previous = None
        for i in range(repeats):
            event = next(events, {})
            params = event.get("params", {})
            if samples is None:
                warmup = params.get("vector_add_warmup")
                samples = targets(trace, warmup)
            if (event.get("type") != "kernel" or event.get("name") != name
                    or event.get("iter") != i or not case.items() <= params.items()
                    or params.get("verification") != verification
                    or not isinstance(warmup, bool) or params.get("vector_add_warmup") is not warmup):
                raise ValueError(f"bad or missing host record for {case} repetition {i+1}")
            sample = next(samples, None)
            if not sample:
                raise ValueError(f"missing dispatch for {case} repetition {i+1}")
            row, start, end = sample
            signature = dict(validate_dispatch(row, case), **amd.identity(amd.timing(row)))
            if previous and signature != previous:
                raise ValueError(f"dispatch changed within {case}")
            previous = signature
            result.append(dict(case, vector_add_warmup=warmup, repetition=i+1, launch=1,
                               **{**signature, **amd.timing(row)}))
    if samples is None or next(events, None) is not None or next(samples, None) is not None:
        raise ValueError("extra samples")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--stdout", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    benchmark, fields, rows = inputs()
    try:
        plan = read_plan(args.plan, fields, rows)
        for record in collect(args.trace, args.stdout, benchmark, plan, args.repeats):
            print(json.dumps(record))
    except (ValueError, OSError, KeyError, TypeError) as error:
        sys.exit(f"invalid {benchmark} sweep: {error}")
