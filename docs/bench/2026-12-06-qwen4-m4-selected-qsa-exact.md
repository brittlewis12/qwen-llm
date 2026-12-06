# Qwen4 M4 Long-Prompt Prefill: Exact-Order Q16 Selected QSA (Value, Logits, Shallow Index Reuse)

- **Date:** 2026-12-06
- **Model:** Qwen4-35B-A3B UD-Q4_K_XL (`qwen4exp`, 16Q / 2KV / D=256, 10 QSA layers, 2048-token selected budget, ratio=4)
- **Hardware / Software:** Apple M4 Max (128 GB unified memory, 40 GPU cores, pre-Apple10 SIMD tier without Metal 4 TensorOps), macOS 15, Metal SDK `26.2`, `metalfe-32023.864`
- **Commits:**
  - `ed1ed7651`: M4 long-prompt prefill baseline & 8K–32K selected-chunk census ([census packet](2026-12-06-qwen4-m4-long-prefill-census/README.md))
  - `77f3c1f79`: Default-off implementation of exact-order M4 Q16 selected QSA value, logits, and shallow index reuse (`qwen-bench` measurement binary)
  - `1000856fe`: Promoted all three levers to default-on + regenerated `docs/ENV.md`
  - `ee3da1bfc`: Gated test-only `index_reuse::try_encode` wrapper with `#[cfg(test)]`
- **Scope guard:** Strictly Qwen4 (`16Q / 2KV / D=256 / budget=2048 / ratio=4`) on non-tensor pre-Apple10 SIMD GPUs. Flash-Next (24 heads) and Metal 4 TensorOps (M5) paths are unchanged. Zero new GPU buffers allocated (reuses existing `selected.attention_denominators` scratch).

## 1. Design & Mechanism

From the [M4 8K–32K selected-chunk census](2026-12-06-qwen4-m4-long-prefill-census/README.md), selected QSA accounted for **34.0% / 35.0% / 37.7%** of every 2048-token selected chunk (`755.8 / 818.4 / 913.3 ms`), dominated by three exact-order opportunities:

1. **Exact-order head-dim-split GQA8 selected value (`QWEN_FN_QSA_PREFILL_Q16_VALUE`, default on; `=0` rollback):**
   - Prior work on 16-head Qwen4 found that splitting along the `slot` axis changed F32 addition order (failing forced-ID v4 quality), while a chronological 256-thread GQA8 kernel regressed (`95.6 -> 136.9 ms`) due to tail-wave under-occupancy (`64` TGs on 40 cores), register pressure, and serial 1-slot random gathers.
   - Instead, we split into a tiny exact-order softmax pass (`kernel_qwen4exp_qsa_selected_softmax_q16_f32`, reusing `selected.attention_denominators` for `max/denom` diagnostics while preserving exact in-place softmax masses) followed by `kernel_qwen4exp_qsa_selected_value_q16_d64_sg1_p4`, which parallelizes across the **independent `head_dim = 256` axis**:
     - `1` SIMDgroup (`32` threads) per `64` dims via `half2` (128-byte full cache-line reads), `grid = (query_count, 4, 2) = 256` TGs for a 32-query band (6.4× the 40 M4 Max cores).
     - `query` on `group.x` so adjacent queries with overlapping top-2048 blocks co-locate in L2.
     - Lanes cooperatively load 32 `token_ids` and `32 × 8` softmax masses into registers and distribute them via `simd_broadcast` (zero threadgroup memory, zero barriers).
     - 4-way value prefetch (`token_ids[0..3]`) hides random gather latency while accumulating in **exact chronological `slot = 0..id_count-1` F32 order**.
2. **Exact-order batched-4 shared-key GQA8 selected logits (`QWEN_FN_QSA_PREFILL_Q16_LOGITS`, default on; `=0` rollback):**
   - `kernel_qwen4exp_qsa_logits_q16_gqa8_s16_b4` runs `128` threads (`2` slot-halves × `2` head-groups of 4 heads) over 16 keys per threadgroup.
   - All 4 SIMDgroups cooperatively stage 4 F16 key rows once per KV head into 4 KB threadgroup memory (1 barrier per 4 keys) while keeping 4 F32 query heads per SIMDgroup in registers, computing identical F32 dot products and `simd_sum` reductions in the exact same lane order as the incumbent GQA4 kernel.
3. **Shallow exact SIMD index-score query reuse (`QWEN_FN_QSA_INDEX_REUSE_SHALLOW`, default on; `=0` rollback):**
   - Lowers the existing bitwise-exact `kernel_qwen4exp_qsa_index_reuse8_f32` gate on non-tensor M4 Qwen4 bands from `end / ratio >= 8192` (32K) to `>= 512` (2K+). Flash-Next retains the 8192-block threshold.

## 2. Standalone GPU Micro-Screen (32K KV Cache, 1 QSA Layer = 64 Bands, 2048 Tokens)

Isolated GPU timing on M4 Max (32 MB F16 KV cache, 85% inter-query selected-block overlap, all candidates verified 100% bitwise identical to incumbent):

| Kernel / Candidate | Time / Layer (ms) | Scaled 10-Layer Chunk (ms) | Speedup vs Incumbent | Disposition |
| --- | ---: | ---: | ---: | --- |
| `softmax_value_packed_gqa4_f16` (incumbent) | 38.673 | 386.7 | 1.00× | Incumbent |
| `softmax_q16` + `value_q16_d32_sg1_p4` (V1) | 0.614 + 13.755 = 14.369 | 143.7 | 2.69× | Rejected (V2 faster) |
| **`softmax_q16` + `value_q16_d64_sg1_p4` (V2)** | **0.614 + 13.731 = 14.345** | **143.5** | **2.70×** | **Shipped** |
| `softmax_q16` + `value_q16_d64_sg2_p4_tg` (V3) | 0.614 + 19.305 = 19.919 | 199.2 | 1.94× | Rejected (barrier/occupancy) |
| `softmax_q16` + `value_q16_d128_sg4_p4_tg` (V4) | 0.614 + 18.906 = 19.520 | 195.2 | 1.98× | Rejected (barrier/occupancy) |
| `logits_packed_gqa4_f16` (incumbent) | 26.033 | 260.3 | 1.00× | Incumbent |
| `logits_reuse4_f32` (existing non-Q16 route) | 17.157 | 171.6 | 1.52× | Superseded |
| `logits_q16_gqa8_s8` | 14.333 | 143.3 | 1.82× | Rejected |
| `logits_q16_gqa8_s16` | 13.253 | 132.5 | 1.96× | Rejected |
| **`logits_q16_gqa8_s16_b4`** | **12.655** | **126.6** | **2.06×** | **Shipped** |

## 3. Quality & Correctness Verification

1. **Real-model forced-ID bitwise replay (`qwen4_prefill_selected_q16_quality` on full Qwen4-35B-A3B UD-Q4_K_XL, all 3 levers ON vs OFF, full 248,320-vocab F32 logits checked bit-for-bit on every next-token target across dense prefill + selected suffix + 256 scalar decode tokens):**
   - **v3 corpus (`4,309` tokens / `4,308` scored targets):** incumbent `mean_nll = 1.8308641566255792`, candidate `mean_nll = 1.8308641566255792`, `delta_nll = 0.0`, `mean_kl = 0.0`, **`exact_rows = 4,308 / 4,308`** (100% bitwise identical).
   - **v4 corpus (`3,942` tokens / `3,941` scored targets):** incumbent `mean_nll = 4.859565804632081`, candidate `mean_nll = 4.859565804632081`, `delta_nll = 0.0`, `mean_kl = 0.0`, **`exact_rows = 3,941 / 3,941`** (100% bitwise identical).
2. **Unit & contract tests (promoted default-on HEAD `1000856fe` / `ee3da1bfc`):**
   - `qwen4exp_qsa::` lib unit tests: **52 passed, 0 failed** (7 ignored hardware/model-gated tests), including `q16_exact_selected_value_and_logits_match_incumbent_bits_and_guards` (tail `query_count = 1..32`, invalid IDs, Flash-Next 24-head refusal, flag-off refusal, guard bands) and `qwen4_shallow_index_reuse_matches_incumbent_bits_and_keeps_flash_next_gate`.
   - `comparison_tripwire`: **10 passed, 0 failed**.
   - `env_knobs.py --check --output docs/ENV.md`: **866 knobs, polarity conflicts: none**.
   - `cargo fmt --check` and `git diff --check`: clean.

## 4. End-to-End Separate-Process A-B-B-A Results (`qwen-bench`)

All arms ran from the same clean release `qwen-bench` binary built at `77f3c1f79` (`--pp 8192,16384,32768 --runs 1 --seed 1 -o json`), differing only in the three env flags, serialized under both build lock and Metal lease. Thermal, performance, and CPU power warnings were all `false` on AC power (`powermode_ac = 2`, disk 44–45 GiB free) across all 18 processes.

### Summary Table (Each Lever Individually and Combined)

| Comparison (Same-Window A-B-B-A) | `pp8192` A -> B (Delta) | `pp16384` A -> B (Delta) | `pp32768` A -> B (Delta) |
| --- | --- | --- | --- |
| **Combined `V+L+I`** (`w2_A1, ALL1, ALL2, w2_A2`) | **1017.955 -> 1196.940 tok/s** (**+17.58%**, `-1,203.2 ms`) | **977.210 -> 1180.014 tok/s** (**+20.75%**, `-2,881.6 ms`) | **937.278 -> 1153.300 tok/s** (**+23.05%**, `-6,549.3 ms`) |
| `VALUE` alone (`w3_A0, V1, V2, w3_A1`, quiet load) | 1024.410 -> 1141.962 tok/s (**+11.48%**, `-822.2 ms`) | 955.211 -> 1096.254 tok/s (**+14.77%**, `-2,216.4 ms`) | 946.666 -> 1057.168 tok/s (**+11.67%**, `-3,618.5 ms`) |
| `VALUE` alone (`w1_A0, V1, V2, w1_A1`, early load drift) | 980.254 -> 1010.831 tok/s (+3.12%, `-251.9 ms`) | 935.139 -> 995.991 tok/s (+6.51%, `-1,068.8 ms`) | 845.233 -> 975.630 tok/s (+15.43%, `-5,383.1 ms`) |
| `LOGITS` alone (`w1_A1, L1, L2, w1_A2`) | 993.768 -> 1050.678 tok/s (**+5.73%**, `-452.1 ms`) | 955.090 -> 1019.170 tok/s (**+6.71%**, `-1,087.8 ms`) | 923.543 -> 985.172 tok/s (**+6.67%**, `-2,227.4 ms`) |
| `INDEX_REUSE_SHALLOW` alone (`w2_A0, I1, I2, w2_A1`) | 1025.188 -> 1018.521 tok/s (-0.65%, `+51.9 ms`, within jitter) | 975.036 -> 987.489 tok/s (**+1.28%**, `-211.9 ms`) | 941.284 -> 956.026 tok/s (**+1.57%**, `-536.2 ms`) |

Additive check at `pp32768`: individual latency savings (`-3,618.5 - 2,227.4 - 536.2 = -6,382.1 ms`) match the measured combined savings (`-6,549.3 ms`) to within 2.6%.

### Every Individual Sample (All Three Windows)

#### Window 1 (`VALUE` and `LOGITS`, host 15m load tapering `6.03 -> 2.80`)

| Arm | Flags (`V/L/I`) | 1m Load (start -> end) | `pp8192` tok/s (ms) | `pp16384` tok/s (ms) | `pp32768` tok/s (ms) |
| --- | --- | --- | ---: | ---: | ---: |
| `w1_A0` | `0/0/0` | `1.77 -> 1.42` | 994.931 (8233.74) | 939.452 (17439.95) | 784.252 (41782.48) |
| `w1_V1` | `1/0/0` | `1.42 -> 0.51` | 992.007 (8258.01) | 984.858 (16635.90) | 969.557 (33796.86) |
| `w1_V2` | `1/0/0` | `0.51 -> 1.03` | 1029.655 (7956.06) | 1007.123 (16268.12) | 981.703 (33378.72) |
| `w1_A1` | `0/0/0` | `1.03 -> 1.27` | 965.577 (8484.05) | 930.825 (17601.60) | 906.215 (36159.20) |
| `w1_L1` | `0/1/0` | `1.27 -> 1.09` | 1038.493 (7888.35) | 1008.290 (16249.29) | 973.562 (33657.83) |
| `w1_L2` | `0/1/0` | `1.09 -> 1.33` | 1062.862 (7707.49) | 1030.050 (15906.03) | 996.782 (32873.80) |
| `w1_A2` | `0/0/0` | `1.33 -> 1.10` | 1021.959 (8015.98) | 979.355 (16729.38) | 940.871 (34827.29) |

#### Window 2 (`INDEX_REUSE_SHALLOW` and Combined `V+L+I`, steady host load `1.18 -> 2.38`)

| Arm | Flags (`V/L/I`) | 1m Load (start -> end) | `pp8192` tok/s (ms) | `pp16384` tok/s (ms) | `pp32768` tok/s (ms) |
| --- | --- | --- | ---: | ---: | ---: |
| `w2_A0` | `0/0/0` | `1.72 -> 1.18` | 1033.225 (7928.57) | 974.976 (16804.51) | 940.657 (34835.24) |
| `w2_I1` | `0/0/1` | `1.18 -> 1.61` | 1016.500 (8059.02) | 988.931 (16567.38) | 959.988 (34133.75) |
| `w2_I2` | `0/0/1` | `1.61 -> 2.11` | 1020.542 (8027.11) | 986.046 (16615.85) | 952.064 (34417.87) |
| `w2_A1` | `0/0/0` | `2.11 -> 1.40` | 1017.152 (8053.86) | 975.095 (16802.47) | 941.911 (34788.84) |
| `w2_ALL1` | `1/1/1` | `1.40 -> 2.17` | 1190.579 (6880.68) | 1179.553 (13890.00) | 1153.529 (28406.74) |
| `w2_ALL2` | `1/1/1` | `2.17 -> 1.20` | 1203.302 (6807.94) | 1180.474 (13879.17) | 1153.071 (28418.02) |
| `w2_A2` | `0/0/0` | `1.20 -> 2.38` | 1018.757 (8041.17) | 979.326 (16729.88) | 932.644 (35134.51) |

#### Window 3 (Clean Quiet-Load `VALUE` Attribution, steady host load `0.77 -> 2.67`)

| Arm | Flags (`V/L/I`) | 1m Load (start -> end) | `pp8192` tok/s (ms) | `pp16384` tok/s (ms) | `pp32768` tok/s (ms) |
| --- | --- | --- | ---: | ---: | ---: |
| `w3_A0` | `0/0/0` | `2.11 -> 2.67` | 1029.314 (7958.70) | 932.570 (17568.65) | 950.116 (34488.44) |
| `w3_V1` | `1/0/0` | `2.67 -> 2.10` | 1156.248 (7084.99) | 1095.103 (14961.16) | 1055.784 (31036.65) |
| `w3_V2` | `1/0/0` | `2.10 -> 1.41` | 1127.676 (7264.50) | 1097.406 (14929.76) | 1058.551 (30955.52) |
| `w3_A1` | `0/0/0` | `1.41 -> 0.77` | 1019.506 (8035.26) | 977.851 (16755.10) | 943.217 (34740.68) |

## 5. Rollback & Remaining Long-Prefill Headroom

- **Rollback knobs:** `QWEN_FN_QSA_PREFILL_Q16_VALUE=0`, `QWEN_FN_QSA_PREFILL_Q16_LOGITS=0`, `QWEN_FN_QSA_INDEX_REUSE_SHALLOW=0` (and legacy `QWEN4EXP_QSA_GQA4_VALUE=0`, `QWEN4EXP_QSA_GQA4_LOGITS=0`, `QWEN_FN_QSA_INDEX_QUERY_TILE=0`, `QWEN_FN_SIMD_PREFILL_QSA=0` retain priority).
- **Remaining M4 long-prefill cost after this change (~1.94 s/chunk at 32K, down from ~2.38 s/chunk):**
  1. Prefill Q8_0 mat-mats (~580 ms/chunk, ~30% — separate lane).
  2. Routed experts prefill (~558 ms/chunk, ~29% — out of scope here).
  3. Selected QSA (~475 ms/chunk, ~24%, down from ~913 ms/chunk): ~143 ms value, ~127 ms logits, ~95 ms index scores, ~33 ms selector scan, plus QSA projections/misc.
  4. GDN non-Q8 (~152 ms/chunk) and HC/router/PLE/misc (~215 ms/chunk).
