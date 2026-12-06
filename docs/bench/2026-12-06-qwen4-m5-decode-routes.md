# Qwen4 M5 Ultra Singleton Decode: Generalized M5 Routes (GDN Fusion, QSA Prepare Packets, QSA Logits Reuse) & Rejected Q8_0 Row Tiles

- **Date:** 2026-12-06
- **Model:** Qwen4-35B-A3B UD-Q4_K_XL (`qwen4exp`, hidden 2048, 40 layers = 30 GDN + 10 QSA, 16Q / 2KV / D=256)
- **Hardware / Software:** Apple M5 Ultra (256 GB unified memory, 80 GPU cores, Metal 4 TensorOps), macOS 26 / Metal SDK `27.2`, default decode (`gpu_token_loop=true`, `causal_executor=true`, `forward_token+logits_copy`)
- **Base & Commits:**
  - Base `main`: `ef96c2106` (includes M5 baseline census `1f2f25f7a`, exact-order routed experts `b57fd8ad8`, and HC decode `0a23c9924`)
  - `18edac772` (reverted by `3a4f5f87b`): Default-off M5 gate for exact Q8_0 decode row tiles (negative — removed)
  - `023295685`: Generalize M5 GDN controls + prep fusion to Qwen4
  - `e680d661e`: Add M5 gate for Qwen4 QSA prepare packets
  - `11754edff`: Add M5 gate for Qwen4 16-head QSA logits reuse
  - `f06bb6d80`: Real-model M5 decode routes bitwise corpus witness (`qwen4_decode_m5_routes_corpus`; benchmarked clean release binary at `f06bb6d80`)
  - `3a4f5f87b`: Removed negative `QWEN_FN_Q8_0_EXACT_TILES_M5` candidate & updated witness
  - `096c8f5a7`: Enabled the 3 winning M5 routes by default + regenerated `docs/ENV.md`
- **Scope guard:** Strictly Qwen4 singleton decode on the M5 tensor-capable tier. Flash-Next (24 heads / 2560 hidden) and M4 paths are unchanged. Zero new GPU buffers allocated.

## 1. Candidates Evaluated & Dispositions

| Candidate & Flag | Mechanism | 8K Census Target Kernel Impact | A-B-B-A `tg128` (`d0 / d8K / d32K`) | Disposition |
| --- | --- | --- | --- | --- |
| **`QWEN_FN_GDN_QWEN4_M5`** (`=0` rollback) | Generalizes M5 `qwen4exp_gdn_controls_prep_f32` fusion from Flash-Next (2560/48/128) to aligned HD128/K4 geometries (Qwen4 2048/16/32/128) | **-120 dispatches/tok** (`1134.5 -> 1014.5`); GDN controls+prep `0.815 -> 0.301 ms` (**-0.514 ms/tok, 2.71×**) | W1: `+0.81% / +1.24% / +3.58%`<br>W3: `-1.48% / +0.38% / +0.81%` (load drift on `w3_A1`) | **Shipped (default on)** |
| **`QWEN_FN_QWEN4_QSA_PREP_M5`** (`=0` rollback) | Enables Qwen4 QSA preparation packets (`index_prepare_qwen4` + `main_prepare_qwen4`: serial norm + pending index + parallel pool + Q/K norm + F16 KV pub) on M5 | **-32.5 dispatches/tok** (`1134.5 -> 1102.0`); QSA prepare `0.565 -> 0.153 ms` (**-0.412 ms/tok, 3.69×**) | W2 (steady load `4.8–5.2`): **`+2.85% / +1.81% / +1.84%`** | **Shipped (default on)** |
| **`QWEN_FN_QSA_LOGITS_REUSE_Q16_M5`** (`=0` rollback) | Enables existing bitwise `qwen4exp_qsa_decode_logits_reuse_f32` for Qwen4 Q16/KV2/D256 selected decode on M5 | QSA logits `0.202 -> 0.156 ms` (**-0.046 ms/tok, -22.8%**); on top of GP: `0.205 -> 0.160 ms` (`-0.045 ms`) | W2 alone: `+0.96% / +1.40% / +0.99%`<br>W3 on top of GP: **`+1.42% / +2.57% / +0.22%`** | **Shipped (default on)** |
| **Combined `GPR` (`GDN+PREP+REUSE`)** | All three winning M5 routes active together | **-152.5 dispatches/tok** (`1134.5 -> 982.0`, -13.4%); `kernel_ms 10.694 -> 10.162` (`-0.532 ms`), `span_ms 11.098 -> 9.200` (`-1.898 ms`) | W3 vs base: **`+4.80% / +5.07% / +3.50%`** (`118.2 -> 123.9`, `111.1 -> 116.8`, `109.9 -> 113.7 tok/s`) | **Default on (`096c8f5a7`)** |
| `QWEN_FN_Q8_0_EXACT_TILES_M5` (removed) | Enabled pre-Apple10 exact Q8_0 LCPP row tiling (`R4/G2`, `R4/G4`) on M5 | `110` Q8 projections `2.059 -> 2.542 ms` (**+0.483 ms/tok slower**, `kernel_ms 10.694 -> 11.324`); `R4/G4` cuts grid 4× and under-occupies M5 Ultra's 80 cores | W1: **`-2.36% / -2.67% / -1.55%`** (every sample slower than adjacent A) | **Rejected & removed (`3a4f5f87b`)** |

## 2. Correctness & Bitwise Verification (On M5 Ultra)

1. **Real-model teacher-forced singleton bitwise corpus witness (`qwen4_decode_m5_routes_corpus`, full Qwen4-35B-A3B UD-Q4_K_XL, every token decoded via `forward_token`, all 248,320 F32 logits checked bit-for-bit on every step across dense `<2051` and selected `>=2051` regimes):**
   - **v3 corpus (`4,308` targets):** `exact = 4,308 / 4,308`, `top1 = 4,308 / 4,308`, `dNLL = 0.000000000`, `mean_KL = 0.000000000`, `max_abs = 0.000000000`.
   - **v4 corpus (`3,941` targets):** `exact = 3,941 / 3,941`, `top1 = 3,941 / 3,941`, `dNLL = 0.000000000`, `mean_KL = 0.000000000`, `max_abs = 0.000000000`.
2. **Unit & contract tests on M5 Ultra at promoted HEAD `096c8f5a7`:**
   - `qwen4exp_gdn::`: **16 passed, 0 failed** (3 ignored), including `fused_controls_and_prep_match_separate_bits_for_qwen4`.
   - `qwen4exp_qsa::`: **52 passed, 0 failed** (7 ignored), including `qwen4_qsa_preparation_packets_match_separate_bits` and `scalar_query_reuse_preserves_bits_invalid_ids_and_padding`.
   - `qwen4exp_metal::`: **26 passed, 0 failed** (20 ignored).
   - `comparison_tripwire`: **10 passed, 0 failed**.
   - `env_knobs.py --check --output docs/ENV.md`: **870 knobs, polarity conflicts: none**; `cargo fmt --check` and `git diff --check` clean.

## 3. 8K Per-Dispatch GPU Census (`QWEN_FN_DECODE_DISPATCHES=1`, `--tg 8 --depth 8192`)

Steady-state per-token averages over the 8 measured tokens at depth 8192 (0 overflow across all runs):

| Arm (`Q8/GDN/PREP/REUSE`) | Dispatches / tok | Sum Kernel Time (ms/tok) | Span Time (ms/tok) | Key Kernel Deltas vs `base` |
| --- | ---: | ---: | ---: | --- |
| `base` (`0/0/0/0`) | 1134.5 | 10.694 | 11.098 | Incumbent (post-`ef96c2106`) |
| `Q8` (`1/0/0/0`, rejected) | 1134.5 | 11.324 | 9.460 | `q8_0_lcpp` `-2.059`, `exact_r4_g2` `+0.254`, `exact_r4_g4` `+2.288` (`+0.483 ms` net regression) |
| `GDN` (`0/1/0/0`) | 1014.5 | 10.273 | 10.122 | Removes 150 separate GDN control/prep dispatches (`-0.815 ms`), adds 30 `gdn_controls_prep_f32` (`+0.301 ms`, net `-0.514 ms`) |
| `PREP` (`0/0/1/0`) | 1102.0 | 10.738 | 10.015 | Removes 52.5 separate QSA norm/pool/kv dispatches (`-0.565 ms`), adds 10 `index_prepare` (`+0.072`) + 10 `main_prepare` (`+0.081`, net `-0.412 ms`) |
| `REUSE` (`0/0/0/1`) | 1134.5 | 10.803 | 11.715 | Replaces 10 `qsa_attention_logits_f16` (`-0.202 ms`) with 10 `qsa_decode_logits_reuse_f32` (`+0.156 ms`, net `-0.046 ms`) |
| `GP` (`0/1/1/0`) | 982.0 | 10.477 | 9.746 | Combined GDN + PREP (`-152.5` dispatches/tok) |
| **`GPR` (`0/1/1/1`, shipped)** | **982.0** | **10.162** | **9.200** | Combined GDN + PREP + REUSE (`-152.5` dispatches/tok, `-0.532 ms` kernel sum, `-1.898 ms` span) |

## 4. End-to-End Separate-Process A-B-B-A Samples (`qwen-bench --tg 128 --depth 0,8192,32768`)

All 23 arms ran from the same clean release `qwen-bench` binary at `f06bb6d80`, differing only in the four env flags, serialized under the M5 Metal lease. Thermal, performance, and CPU power warnings were `false` across every process; disk 237–240 GiB free. Note that background shared-machine host load oscillated between `~4.7–5.2` (baseline `~121.4 / 114.1 / 112.9 tok/s`) and `~6.3–9.9` (baseline `~115.3 / 108.2 / 107.1 tok/s`); 1-minute load before and after every arm is reported below.

### Window 1 (`Q8` and `GDN`, host 1m load tapering `9.88 -> 5.03`)

| Arm | Flags (`Q8/G/P/R`) | 1m Load (start -> end) | `d0` tok/s (ms/t) | `d8192` tok/s (ms/t) | `d32768` tok/s (ms/t) |
| --- | --- | --- | ---: | ---: | ---: |
| `w1_A0` | `0/0/0/0` | `9.88 -> 8.10` | 115.834 (8.633) | 109.539 (9.129) | 107.438 (9.308) |
| `w1_Q8_1` | `1/0/0/0` | `8.10 -> 7.85` | 112.762 (8.868) | 105.991 (9.435) | 105.155 (9.510) |
| `w1_Q8_2` | `1/0/0/0` | `7.85 -> 7.03` | 112.312 (8.904) | 105.941 (9.439) | 106.131 (9.422) |
| `w1_A1` | `0/0/0/0` | `7.03 -> 6.71` | 114.680 (8.720) | 108.214 (9.241) | 107.177 (9.330) |
| `w1_GDN_1` | `0/1/0/0` | `6.71 -> 6.10` | 116.407 (8.591) | 110.056 (9.086) | 113.954 (8.775) |
| `w1_GDN_2` | `0/1/0/0` | `6.10 -> 5.52` | 121.387 (8.238) | 114.720 (8.717) | 113.813 (8.786) |
| `w1_A2` | `0/0/0/0` | `5.52 -> 5.03` | 121.210 (8.250) | 113.801 (8.787) | 112.715 (8.872) |

- `Q8` A-B-B-A (`w1_A0, Q8_1, Q8_2, w1_A1`): `d0` **-2.36%** (`+0.210 ms/t`), `d8192` **-2.67%** (`+0.252 ms/t`), `d32768` **-1.55%** (`+0.147 ms/t`).
- `GDN` A-B-B-A (`w1_A1, GDN_1, GDN_2, w1_A2`): `d0` **+0.81%** (`-0.071 ms/t`), `d8192` **+1.24%** (`-0.113 ms/t`), `d32768` **+3.58%** (`-0.320 ms/t`).

### Window 2 (`PREP` and `REUSE`, host 1m load `4.66 -> 6.64`)

| Arm | Flags (`Q8/G/P/R`) | 1m Load (start -> end) | `d0` tok/s (ms/t) | `d8192` tok/s (ms/t) | `d32768` tok/s (ms/t) |
| --- | --- | --- | ---: | ---: | ---: |
| `w2_A0` | `0/0/0/0` | `5.08 -> 5.14` | 121.292 (8.245) | 114.229 (8.754) | 112.950 (8.853) |
| `w2_PREP_1` | `0/0/1/0` | `5.14 -> 5.24` | 124.916 (8.005) | 116.225 (8.604) | 115.099 (8.688) |
| `w2_PREP_2` | `0/0/1/0` | `5.24 -> 5.17` | 124.967 (8.002) | 116.553 (8.580) | 115.141 (8.685) |
| `w2_A1` | `0/0/0/0` | `5.17 -> 4.77` | 121.672 (8.219) | 114.419 (8.740) | 113.136 (8.839) |
| `w2_REUSE_1` | `0/0/0/1` | `4.77 -> 4.66` | 121.324 (8.242) | 114.513 (8.733) | 113.193 (8.834) |
| `w2_REUSE_2` | `0/0/0/1` | `4.66 -> 6.34` | 120.952 (8.268) | 114.161 (8.760) | 108.692 (9.200) |
| `w2_A2` | `0/0/0/0` | `6.34 -> 6.64` | 118.304 (8.453) | 111.100 (9.001) | 106.569 (9.384) |

- `PREP` A-B-B-A (`w2_A0, PREP_1, PREP_2, w2_A1`): `d0` **+2.85%** (`-0.228 ms/t`), `d8192` **+1.81%** (`-0.155 ms/t`), `d32768` **+1.84%** (`-0.160 ms/t`).
- `REUSE` A-B-B-A (`w2_A1, REUSE_1, REUSE_2, w2_A2`): `d0` `+0.96%` (`-0.081 ms/t`, load bump on `w2_A2`; `REUSE` inactive at `d0`), `d8192` **+1.40%** (`-0.124 ms/t`), `d32768` **+0.99%** (`-0.094 ms/t`).

### Window 3 (`GDN`, `GP` vs `GPR`, and Combined vs `BASE`, host 1m load `4.71 -> 6.62`)

| Arm | Flags (`Q8/G/P/R`) | 1m Load (start -> end) | `d0` tok/s (ms/t) | `d8192` tok/s (ms/t) | `d32768` tok/s (ms/t) |
| --- | --- | --- | ---: | ---: | ---: |
| `w3_A0` | `0/0/0/0` | `6.43 -> 6.35` | 115.333 (8.671) | 107.962 (9.263) | 107.326 (9.317) |
| `w3_GDN_1` | `0/1/0/0` | `6.35 -> 5.46` | 116.918 (8.553) | 109.138 (9.163) | 108.123 (9.249) |
| `w3_GDN_2` | `0/1/0/0` | `5.46 -> 5.64` | 116.136 (8.611) | 113.594 (8.803) | 113.691 (8.796) |
| `w3_A1` | `0/0/0/0` | `5.64 -> 4.73` | 121.214 (8.250) | 113.933 (8.777) | 112.700 (8.873) |
| `w3_GP_1` | `0/1/1/0` | `4.73 -> 4.71` | 125.997 (7.937) | 117.306 (8.525) | 116.494 (8.584) |
| `w3_GPR_1` | `0/1/1/1` | `4.71 -> 4.92` | 122.783 (8.144) | 115.546 (8.655) | 114.616 (8.725) |
| `w3_GPR_2` | `0/1/1/1` | `4.92 -> 5.56` | 124.965 (8.002) | 118.024 (8.473) | 112.774 (8.867) |
| `w3_GP_2` | `0/1/1/0` | `5.56 -> 5.46` | 118.281 (8.454) | 110.416 (9.057) | 110.390 (9.059) |
| `w3_A2` | `0/0/0/0` | `5.46 -> 6.62` | 115.187 (8.682) | 108.357 (9.229) | 107.010 (9.345) |

- `GDN` A-B-B-A (`w3_A0, GDN_1, GDN_2, w3_A1`): `d0` `-1.48%` (`+0.122 ms/t`), `d8192` **+0.38%** (`-0.037 ms/t`), `d32768` **+0.81%** (`-0.073 ms/t`).
- `REUSE` on top of `GP` (`w3_GP_1, GPR_1, GPR_2, w3_GP_2`): `d0` `+1.42%` (`-0.122 ms/t`), `d8192` **+2.57%** (`-0.227 ms/t`), `d32768` **+0.22%** (`-0.025 ms/t`).
- `GP` vs `BASE` (`w3_A1, GP_1, GP_2, w3_A2`): `d0` **+3.33%** (`-0.270 ms/t`), `d8192` **+2.44%** (`-0.212 ms/t`), `d32768` **+3.26%** (`-0.288 ms/t`).
- **`GPR` (`GDN+PREP+REUSE`) vs `BASE` (`w3_A1, GPR_1, GPR_2, w3_A2`):** `d0` **+4.80%** (`-0.392 ms/t`, `118.200 -> 123.874 tok/s`), `d8192` **+5.07%** (`-0.439 ms/t`, `111.145 -> 116.785 tok/s`), `d32768` **+3.50%** (`-0.313 ms/t`, `109.855 -> 113.695 tok/s`).

## 5. Rollback & Remaining M5 Singleton Decode Headroom

- **Rollback knobs:** `QWEN_FN_GDN_QWEN4_M5=0`, `QWEN_FN_QWEN4_QSA_PREP_M5=0`, `QWEN_FN_QSA_LOGITS_REUSE_Q16_M5=0` (legacy family knobs retain priority).
- **Remaining M5 8K decode cost (`982` dispatches/tok, `10.162 ms` kernel sum, `9.200 ms` span, ~117–118 tok/s quiet):**
  1. `kernel_mat_vec_q8_0_f32_lcpp` (`170` calls, `3.20 ms` — needs an M5-80-core-aware Q8_0 kernel, NOT the M4 `R4/G4` tile which regressed).
  2. Routed experts (`gate_up` + `down`, `56` calls, `~1.31 ms`) and top-k (`40` calls, `~0.31 ms`).
  3. HC (`down_silu_inject_q8`, `up_mix_q8`, `rms_norm`, `inject`: `~1.79 ms`).
  4. LM head `mat_vec_q6_K_f32` (`~0.38 ms`) and QSA attention/selection (`~0.85 ms`).
