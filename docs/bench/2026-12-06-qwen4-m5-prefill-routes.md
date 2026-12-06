# Qwen4 M5 Ultra Packed Prefill Routes: Five Bitwise-Exact Routes Enabled (+26.6% to +48.3%, Strict Beat at Every Length)

- **Date:** 2026-12-06
- **Model:** Qwen4-35B-A3B UD-Q4_K_XL (`qwen4exp`, 2048 hidden, 30 GDN + 10 QSA layers, 16Q/2KV, D256, 256 experts top-8, packed chunk = 2048)
- **Hardware:** Apple M5 Ultra (256 GB unified memory, 80 GPU cores, Metal 4 TensorOps, AC power)
- **Base commit:** `085cb6b25` (`main`)
- **Commits on `perf/qwen4-m5-prefill-routes`:**
  - `5840259bc` — Rank 1 default-off `QWEN_FN_QSA_PREFILL_Q16_M5` (exact-order Q16 selected QSA value + logits)
  - `5f895a9f8` -> reverted `fa56d2d01` — Rank 2 `QWEN_FN_M5_Q8_PREFILL_TILES` (M4 `64x64x32_swz` tiles regressed on 80 cores)
  - `a579a8f5b` — Rank 3 default-off `QWEN_FN_M5_SMALL_F32_PREFILL` (full-F32 linear K-order MMA for router/HC/GDN + `hc_dot` mode 2 candidate)
  - `da6ec77d8` — Rank 4 default-off `QWEN_FN_M5_PLE_MMA` and `QWEN_FN_M5_QSA_INDEX_MMA` (full-F32 BF16 MMA for `K=2048`)
  - `38cdb248a` — Rank 5 default-off `QWEN_FN_M5_PARALLEL_BUCKET` + real-model v3/v4 full-vocab witnesses
  - `7243ad0c5` — Default-on promotion of all 5 bitwise-exact winners (`=0` rollback each) and removal of v4-failing `hc_dot` mode 2
  - `6c72aefab` — Run `small_f32_mma` precision and bitwise unit tests on Apple10 when the M5 route is active
- **Scope:** Strictly Qwen4 packed prefill on Apple10 / tensor tier. Metal 4 TensorOps QSA index scoring (`qsa_index_tensor_f32`) stays active. Flash-Next (`H=2560`, 24 QSA heads, `E=512/top-10`) and pre-Apple10 (M4 Max) are completely untouched. Zero new GPU buffers; zero operand narrowing.

## 1. Formal Separate-Process A-B-B-A (`qwen-bench pp`, at `7243ad0c5`)

Every sample ran in a fresh process under the canonical Metal lease (`--runs 1` with warmup, `AC Power`, `thermal_warning_recorded = false`, `performance_warning_recorded = false` across all 22 runs).
- **Arm A (baseline):** all 5 M5 knobs explicitly `=0` (exact `main` `085cb6b25` behavior).
- **Arm B (shipped default):** zero env overrides (`7243ad0c5` default-on).

| Prompt | Arm | Thermal (`notifyutil`) | Load (1m / 5m / 15m) start -> end | Wall (ms) | Throughput (tok/s) |
| --- | --- | --- | --- | ---: | ---: |
| `pp512` | `A0` | `0 -> 0` | `13.19 12.43 11.63` -> `13.50 12.51 11.67` | `283.2` | `1,808.19` |
| `pp512` | `B0` | `0 -> 0` | `13.50 12.51 11.67` -> `13.50 12.51 11.67` | `224.0` | `2,285.31` |
| `pp512` | `B1` | `0 -> 0` | `13.50 12.51 11.67` -> `13.46 12.52 11.67` | `222.7` | `2,299.24` |
| `pp512` | `A1` | `0 -> 0` | `13.46 12.52 11.67` -> `13.46 12.52 11.67` | `282.9` | `1,810.04` |
| `pp512` | `B2` | `0 -> 0` | `13.46 12.52 11.67` -> `13.66 12.57 11.70` | `223.6` | `2,289.53` |
| `pp512` | `A2` | `0 -> 0` | `13.66 12.57 11.70` -> `13.66 12.57 11.70` | `283.6` | `1,805.25` |
| `pp4096` | `A0` | `0 -> 0` | `13.66 12.57 11.70` -> `14.25 12.74 11.77` | `2,229.0` | `1,837.59` |
| `pp4096` | `B0` | `0 -> 0` | `14.25 12.74 11.77` -> `14.31 12.77 11.78` | `1,626.6` | `2,518.17` |
| `pp4096` | `B1` | `0 -> 0` | `14.31 12.77 11.78` -> `14.36 12.81 11.80` | `1,618.9` | `2,530.11` |
| `pp4096` | `A1` | `0 -> 0` | `14.36 12.81 11.80` -> `14.35 12.86 11.83` | `2,230.9` | `1,836.04` |
| `pp4096` | `B2` | `0 -> 0` | `14.35 12.86 11.83` -> `14.24 12.87 11.84` | `1,627.1` | `2,517.31` |
| `pp4096` | `A2` | `0 -> 0` | `14.24 12.87 11.84` -> `14.38 12.94 11.88` | `2,232.6` | `1,834.63` |
| `pp16384` | `A0` | `0 -> 0` | `14.38 12.94 11.88` -> `13.09 12.79 11.86` | `10,201.0` | `1,606.12` |
| `pp16384` | `B0` | `0 -> 2` | `13.09 12.79 11.86` -> `12.65 12.74 11.87` | `7,037.0` | `2,328.28` |
| `pp16384` | `B1` | `2 -> 2` | `12.65 12.74 11.87` -> `12.51 12.69 11.88` | `7,060.7` | `2,320.47` |
| `pp16384` | `A1` | `2 -> 2` | `12.51 12.69 11.88` -> `10.78 12.25 11.74` | `10,167.9` | `1,611.35` |
| `pp16384` | `B2` | `2 -> 2` | `10.78 12.25 11.74` -> `10.43 12.08 11.69` | `6,919.3` | `2,367.88` |
| `pp16384` | `A2` | `2 -> 1` | `10.43 12.08 11.69` -> `9.78 11.74 11.58` | `10,168.9` | `1,611.19` |
| `pp32768` | `A0` | `1 -> 1` | `9.78 11.74 11.58` -> `10.66 11.63 11.55` | `20,948.3` | `1,564.23` |
| `pp32768` | `B0` | `1 -> 1` | `10.66 11.63 11.55` -> `11.50 11.67 11.57` | `14,118.3` | `2,320.97` |
| `pp32768` | `B1` | `1 -> 1` | `11.50 11.67 11.57` -> `11.78 11.68 11.57` | `14,134.2` | `2,318.35` |
| `pp32768` | `A1` | `1 -> 1` | `11.78 11.68 11.57` -> `11.18 11.49 11.51` | `20,940.3` | `1,564.83` |

### Summary

| Prompt | Baseline median (A) | Shipped median (B) | Delta | Wall saved | Strict beat |
| --- | ---: | ---: | ---: | ---: | :---: |
| **`pp512`** | `1,808.19 tok/s` (`283.2 ms`) | **`2,289.53 tok/s` (`223.6 ms`)** | **`+26.62%`** | `-59.5 ms` | **Yes** |
| **`pp4096`** | `1,836.04 tok/s` (`2,230.9 ms`) | **`2,518.17 tok/s` (`1,626.6 ms`)** | **`+37.15%`** | `-604.3 ms` | **Yes** |
| **`pp16384`** | `1,611.19 tok/s` (`10,168.9 ms`) | **`2,328.28 tok/s` (`7,037.0 ms`)** | **`+44.51%`** | `-3,131.9 ms` | **Yes** |
| **`pp32768`** | `1,564.53 tok/s` (`20,944.3 ms`) | **`2,319.66 tok/s` (`14,126.2 ms`)** | **`+48.27%`** | `-6,818.1 ms` | **Yes** |

## 2. Before vs After Monotonic `MTLEvent`-Isolated `prefill-nodes` (`7243ad0c5`)

Captured on the identical `7243ad0c5` binary (`fn_solo_bounds <MODEL> 0 1 prefill-nodes`, two 2,048-row selected-QSA chunks at `d47104..51200`, `4,096` tokens total):
- **BEFORE (all 5 knobs `=0`, thermal `1->1`, load `11.18->11.53`):** `13,352` nodes, `0` non-monotonic pairs, `0` zero/negative spans, `bitwise = true`, `2,695.40 ms` = **`1,347.70 ms / 2,048-row chunk`** (`1,519.6 tok/s`).
- **AFTER (shipped default-on, thermal `1->1`, load `11.53->12.74`):** `14,632` nodes, `0` non-monotonic pairs, `0` zero/negative spans, `bitwise = true`, `1,787.37 ms` = **`893.68 ms / 2,048-row chunk`** (`2,291.6 tok/s`, **`+50.80%`**, **`-454.02 ms/chunk`**).

| Stage (per 2,048-row chunk) | Before (ms) | After (ms) | Delta (ms) | Speedup | After share |
| --- | ---: | ---: | ---: | ---: | ---: |
| **QSA attention / index / select** | `520.93` | `265.13` | **`-255.80`** | **1.96x** | 29.7% |
| — QSA value (`gqa4` -> `q16_d64_sg1_p4` + `softmax_q16`) | `347.05` | `136.10` | `-210.95` | 2.55x | 15.2% |
| — QSA logits (`gqa4` -> `q16_gqa8_s16_b4`) | `109.34` | `64.93` | `-44.41` | 1.68x | 7.3% |
| — QSA index TensorOps (`qsa_index_tensor_f32`, unchanged) | `17.82` | `17.78` | `-0.04` | 1.00x | 2.0% |
| **Dense `BF16` (PLE + QSA index `idx_q`/`idx_k`)** | `98.35` | `17.91` | **`-80.43`** | **5.49x** | 2.0% |
| **Dense `F32` (router + HC inject + GDN controls)** | `108.93` | `29.08` | **`-79.85`** | **3.75x** | 3.3% |
| **MoE routing / bucketing / reduce** | `45.27` | `6.78` | **`-38.49`** | **6.68x** | 0.8% |
| Dense `Q8_0` mat-mat (incumbent `kernel_mat_mat_q8_0_f32`) | `271.79` | `272.35` | `+0.56` | 1.00x | **30.5%** |
| MoE routed experts (generic `Q4_K`/`Q5_K`/`Q6_K`) | `210.97` | `210.44` | `-0.52` | 1.00x | **23.5%** |
| GDN recurrence / prep | `53.87` | `54.36` | `+0.48` | 0.99x | 6.1% |
| Hyper-connections (HC) | `19.93` | `19.93` | `+0.01` | 1.00x | 2.2% |
| PLE norms / conv / embed | `14.13` | `14.20` | `+0.07` | 0.99x | 1.6% |
| Norms / RoPE / copy / other | `3.54` | `3.51` | `-0.03` | 1.01x | 0.4% |
| **Total (2,048-row chunk)** | **`1,347.70`** | **`893.68`** | **`-454.02`** | **1.51x (+50.80%)** | **100.0%** |

## 3. Per-Route Individual Screen & Rejected Candidates

Single-lever screen at `38cdb248a` (`pp4096` thermal `0->0`, load `17.7->13.7`; `pp16384` thermal `0->2->1`, load `14.0->8.8`):

| Route | Knob | `pp4096` (tok/s, vs base) | `pp16384` (tok/s, vs base) | Disposition |
| --- | --- | --- | --- | --- |
| Baseline (`BASE0 / BASE1`) | all `=0` | `1,689.90 / 1,840.67` | `1,513.15 / 1,544.44` | — |
| Rank 1: Q16 Selected QSA | `QWEN_FN_QSA_PREFILL_Q16_M5=1` | `1,897.54 (+7.49%)` | `1,767.90 (+15.64%)` | **Shipped default-on** |
| Rank 2: M4 Q8_0 tiles (`64x64x32_swz`) | `QWEN_FN_M5_Q8_PREFILL_TILES=1` | `1,700.12 (-3.69%)` | `1,483.84 (-2.94%)` | **Reverted (`fa56d2d01`)** |
| Rank 3: Small-F32 MMA (mode 1) | `QWEN_FN_M5_SMALL_F32_PREFILL=1` | `1,828.65 (+3.59%)` | `1,660.85 (+8.64%)` | **Shipped default-on** |
| Rank 4a: BF16 PLE MMA | `QWEN_FN_M5_PLE_MMA=1` | `1,755.76 (-0.54%)` | `1,620.38 (+5.99%)` | **Shipped default-on** |
| Rank 4b: BF16 QSA Index MMA | `QWEN_FN_M5_QSA_INDEX_MMA=1` | `1,728.39 (-2.09%)` | `1,552.50 (+1.55%)` | **Shipped default-on** |
| Rank 5: Parallel MoE Bucketing | `QWEN_FN_M5_PARALLEL_BUCKET=1` | `1,928.85 (+9.27%)` | `1,593.93 (+4.26%)` | **Shipped default-on** |

### Rejected / Reverted Candidates
1. **`QWEN_FN_M5_Q8_PREFILL_TILES` (`5f895a9f8` -> reverted `fa56d2d01`):** Bitwise identical, but M4's `64x64x32_swz` tiles regressed on M5's 80 cores (`pp4096 -3.69%`, `pp16384 -2.94%`; against `WIN5`: `pp4096 -0.25%`, `pp16384 -2.74%`; isolated `MTLEvent` `Q8_0` time `573.76 -> 578.16 ms` for 4,096 rows, `+4.4 ms` slower). Halving M-tiles (`m/64` vs `m/32`) and doubling shmem (`8 KB` vs `4 KB`) hurts occupancy across 80 cores — the same architectural effect observed for M4 Q8 decode tiles in L31. Dense `Q8_0` (`272.3 ms/chunk`, now **30.5%** of all remaining M5 prefill) is the #1 next target for M5-specific tiles or F32-accum TensorOps.
2. **`hc_dot` mode 2 for Qwen4 HC inject `(8192, 4)` (`a579a8f5b` -> removed `7243ad0c5`):** Passed v3 barely (`delta_nll = +0.001869`, `mean_kl = 0.008415`, `0 / 4,308` exact rows) and **failed v4** (`delta_nll = +0.007390`, `mean_kl = 0.186428`, `0 / 3,941` exact rows vs bar `0.005 / 0.01`). Its cross-lane `simd_sum` tree reduction breaks linear K-order and trips Qwen4's near-tie expert router; linear K-order `small_f32_mma` (mode 1) is 100% bitwise exact.

## 4. Bitwise Witness & Verification Contracts

- **Real-model v3 corpus (`qwen4_prefill_m5_routes_quality`, M5 at `7243ad0c5`):** **`4,308 / 4,308`** full-vocab F32 rows bitwise exact (`delta_nll = 0.0`, `mean_kl = 0.0`).
- **Real-model v4 corpus (`qwen4_prefill_m5_routes_quality`, M5 at `7243ad0c5`):** **`3,941 / 3,941`** full-vocab F32 rows bitwise exact (`delta_nll = 0.0`, `mean_kl = 0.0`).
- **Touched-module unit tests (M5 & M4):**
  - M5: `qwen4exp_qsa::` **53/53**, `qwen4exp_moe::` **39/39**, `qwen4exp_prefill_tensor::` **13/13** (after `6c72aefab`), `comparison_tripwire` **10/10**.
  - M4 Max (unchanged verification): `selected_q16::` **1/1**, `qwen4exp_prefill_tensor::` **13/13**, `qwen4_parallel_bucket` **1/1**.
- **Contract checks:** `cargo fmt --check`, `uv run scripts/reference/env_knobs.py --check --output docs/ENV.md`, and `uv run scripts/reference/acceptance_inventory.py` (**196/196 CPU acceptance tests**, 0 unclassified) all pass.
