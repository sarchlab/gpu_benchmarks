# AITER per-token quantization

[Dynamic per-token quantization](https://github.com/ROCm/aiter/blob/3ac62c8c470be1bb19582c351044d36311e043cf/csrc/kernels/quant_kernels.cu)
maps each BF16 row to an FP32 scale and an equally wide row of quantized
bytes. The [sweep](params.json) crosses 12 powers of two from 1 to 2,048
rows with widths 1,024, 4,096 and 8,192 and two output types. For one run,
set `BENCH_PARAM_rows`, `BENCH_PARAM_width` and `BENCH_PARAM_dtype`
(`fp8` for E4M3 FNUZ on gfx942 or OCP E4M3 on gfx950, or `int8` for signed integers).

Leave `AITER_PER_TOKEN_QUANT_DISABLE_MULTIROW` unset. On gfx942, the default
dispatcher uses four rows per 256-thread block at width 1,024 with at
least 256 rows. Otherwise one block handles each token.

For zero-based row r and column j, the input is
`((13*j + 7*r) % 35 - 17) * 2^(r % 4) / 16`. Each row covers all 35 levels.
This varies the scale between rows and avoids FP8 rounding ties. The CPU
checks the scale against the row absolute maximum divided by 240 (gfx942 FP8),
448 (gfx950 FP8) or 127 (INT8), allowing relative error up to 1e-6. It compares every output
byte exactly, rounding to the nearest FP8 value or truncating toward zero
for INT8, as in AITER's scaled conversion.

[Build, verify and collect kernel traces](../aiter_common/).
