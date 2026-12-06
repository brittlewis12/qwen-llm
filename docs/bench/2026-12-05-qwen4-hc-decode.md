# Qwen4 Hyper-Connection Decode Fusion & Batching (M4 Singleton + M5 Batched)

## Scope & Provenance

- **Artifact:** `Qwen4-35B-A3B` `UD-Q4_K_XL` (both shards; `qwen4exp`, 40 trunk layers: 30 GDN, 10 QSA; H=2048, HC 4×2048 low-rank 256, Q8_0 HC down/up, F32 HC norm/inject).
- **Base:** `4e0cd44cd` (includes landed M4 Q8 projection tiles, M4 singleton decode structure, M4 prefill gates, and M5 batched decode gates).
- **Commits:**
  - `c51538319`: default-off exact singleton Q8_0 HC read (`down`+SiLU+inject) and up-mix fusions (measured M4 binary).
  - `e49e07940`: default-on qualified singleton Q8_0 HC read and up-mix fusions.
  - `471c4832d`: default-off weight-shared batched Q8_0 HC decode candidate (screened on M5).
  - `1d4b47732`: replace weight-shared with member-axis batched Q8_0 HC decode after M5 screen (measured M5 binary).
  - `ea77489c0`: default-on qualified member-axis batched Q8_0 HC decode.
- **Invariance:** Flash-Next (`4×2560/320`, BF16/Q8_0) routes, kernels, and arithmetic are unchanged. No new runtime buffers. All three knobs respect prior global rollbacks (`QWEN_MATVEC_Q8_0_LCPP=0`, `QWEN_FN_HC_WIDE=0`, `QWEN_FN_HC_UP_MIX=0`, `QWEN_FN_NATIVE_HC_BATCH=0`, `QWEN_FN_BATCH_HC_INJECTION=0`).

## 1. Design Summary

1. **Singleton Q8_0 HC read fusion (`QWEN_FN_QWEN4_HC_READ_FUSED`, default on):**
   - `kernel_qwen4exp_hc_down_silu_inject_q8_k8192` (grid `260×1×1`, threads `128`) and `kernel_qwen4exp_hc_down_silu_q8_k8192` (grid `256×1×1`, final HC read or `QWEN_FN_HC_WIDE=0`).
   - Uses 1 row/TG (`grid=256` instead of incumbent LCPP `grid=128`) while preserving the exact LCPP split-K stripe (`ib = sg*8 + ix`, `ib += 32`), lane-local F32 dots, both 32-lane `simd_sum` reductions, and `volatile float raw * 0.25f` SiLU epilogue.
   - Rows `256..259` reuse the shared `fn_hc_inject_dot_1024<8192>` helper (generalized from Flash-Next's `<10240>`), preserving the exact 1024-lane `hc_combine_f32` reduction order while `normalized` is hot in cache.
   - Preparing injection switches `encode_combine` from `hc_combine_f32` to `hc_inject_f32`, automatically unlocking the causal executor's existing FFN-epilogue fold (38 post-PLE layers: `weighted_sum + axpy + copy + inject → ffn_epilogue_f32`, -114 dispatches) and QSA `copy + inject` fold (10 layers, -10 dispatches).
2. **Singleton exact Q8_0 HC up-mix (`QWEN_FN_QWEN4_HC_UP_MIX`, default on):**
   - `kernel_qwen4exp_hc_up_mix_q8_exact_k256` (grid `512×1×1`, threads `128`).
   - Each SIMDgroup owns 1 hidden index across all 4 branches (4 rows/SIMDgroup, matching L24's winning R4/G1 tile), preserving exact LCPP lane dots and both 32-lane `simd_sum` reductions, writing `raw_gate`, and computing the exact `hc_gated_mean_f32` epilogue (`#pragma clang loop unroll(disable)` preserves even signed-zero `-0.0` bits).
3. **Batched Q8_0 HC decode (`QWEN_FN_QWEN4_HC_BATCH`, default on):**
   - Generalizes `decode_batch` `hc_rms_norm_batch` args and `kernel_fn_batch_hc_inject` dispatch geometry (`width = hidden.div_ceil(256)`) to support both `(4, 2560)` and `(4, 2048)`.
   - Adds thin member-axis (`grid.y = B`) wrappers `kernel_qwen4exp_hc_down_silu_inject_q8_k8192_batch`, `kernel_qwen4exp_hc_down_silu_q8_k8192_batch`, and `kernel_qwen4exp_hc_up_mix_q8_exact_k256_batch` calling the exact singleton inline helpers, plus batched final HC read (`decode_batch::encode_final`).

## 2. Exactness & Parity Verification

- **Unit tests (`qwen4exp_metal::hc_read::tests`, `qwen4exp_metal::hc_up::tests`, 5/5 pass):**
  - `qwen4_q8_hc_read_and_up_mix_match_incumbent_bits_with_offsets`: bitwise identical across random, alternating `+1/-1` cancellation, and `-0.0` signed-zero inputs with 2-byte-aligned shifted Q8_0 weights and guard bytes; final read leaves `injection` untouched.
  - `qwen4_q8_native_hc_batch_matches_singleton_bits_and_guards`: B=2, 3, 4 batched read+combine and final read match singleton bitwise for `hyper_input`, `normalized`, `low`, `raw_gate`, `mixed`, `injection` with guards intact.
  - Flash-Next tests (`fused_hc_matches_incumbent_bits_with_offsets_and_keeps_fallbacks`, `native_hc_axis_matches_member_reductions_and_guards`, `bf16_up_mix_matches_f64_reference`): all pass unchanged.
- **Full-vocabulary teacher-forced singleton replay (`qwen4_decode_hc_corpus`, real Qwen4-35B-A3B, guarded top-k & split decode enabled in both arms):**

| Corpus | Targets | Candidate read / up calls | Bitwise rows | dNLL | mean KL | max_abs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v3 | 4,308 | 348,948 / 348,948 (81/tok) | 4,308 / 4,308 | 0.000000000 | 0.000000000 | 0.000000000 |
| v4 | 3,941 | 319,221 / 319,221 (81/tok) | 3,941 / 3,941 | 0.000000000 | 0.000000000 | 0.000000000 |

- **M5 batched parity (`fn_native_batch_check`, commit `1d4b47732`):**
  - `stream_hash` is **bitwise identical across all 8 arms at 8K** (`0,0,0`, `1,1,0`, `1,1,1`: B=1 `a27f8a9237ddedc4`, B=2 `d853f96151af2c68`, B=3 `4f9a65b1c65cd3ad`, B=4 `b20b9f246e16eadd`) and **all 4 arms at 253** (B=1 `bf5db355fd23e194`, B=2 `fa46d6437327d16f`, B=3 `1bbf10231c4595d3`, B=4 `889a80bb196bd175`).
  - Worst member/aggregate vs singleton `forward_token`: 8K `|dNLL| <= 1.645e-5`, `mean KL <= 5.819e-7`; 253 `|dNLL| <= 5.574e-6`, `mean KL <= 2.250e-10`; `fork_exact = 32/32`; `gpu_native_roundtrip = 0.0`.
  - `batch-loop-check` at 8K (`B=2, 3, 4`): `cpu_gpu_exact_rows` and `loop_step_tokens_exact_rows` = `32/32`, `48/48`, `64/64`.
- **Tripwire & hygiene:** `cargo test -p qwen-llm --test comparison_tripwire` 10/10 passed; `cargo fmt --check`, `git diff --check`, and `env_knobs.py` (no polarity conflicts) clean.

## 3. M4 Max Singleton Results (Separate-Process A-B-B-A, `c51538319`)

Protocol: single clean release binary (`c51538319`), `qwen-bench suite --tg 128 --depth 0,8192,32768 --runs 1 --seed 1`, nice 0, per-machine build lock + Metal lease, AC power mode 2, all thermal/performance/CPU-power warnings `false`. Shared-A sequence (`A0 → S1 → A1 → S2 → A2 → BOTH → A3`) gives every lever its own A-B-B-A at all three depths.

### All Samples (tok/s, wall ms/tok in parentheses)

| Arm | `READ` / `UP` | d0 | d8192 | d32768 | 1/5/15m load start → end |
| --- | --- | ---: | ---: | ---: | --- |
| A0 | 0 / 0 | 71.176 (14.050) | 67.085 (14.907) | 65.017 (15.381) | 20.11/10.35/11.68 → 5.81/8.12/10.65 |
| S1-B1 | 1 / 0 | 71.876 (13.913) | 69.702 (14.347) | 68.000 (14.706) | 5.81/8.12/10.65 → 2.87/6.54/9.77 |
| S1-B2 | 1 / 0 | 73.361 (13.631) | 70.689 (14.146) | 69.987 (14.288) | 2.87/6.54/9.77 → 2.37/5.27/8.92 |
| A1 | 0 / 0 | 70.220 (14.241) | 66.486 (15.041) | 64.666 (15.464) | 2.37/5.27/8.92 → 1.99/4.36/8.16 |
| S2-B1 | 0 / 1 | 70.751 (14.134) | 67.981 (14.710) | 65.251 (15.325) | 1.99/4.36/8.16 → 1.86/3.69/7.49 |
| S2-B2 | 0 / 1 | 70.497 (14.185) | 68.749 (14.546) | 65.894 (15.176) | 1.86/3.69/7.49 → 3.60/3.69/7.06 |
| A2 | 0 / 0 | 69.768 (14.333) | 66.543 (15.028) | 64.747 (15.445) | 3.60/3.69/7.06 → 2.69/3.39/6.59 |
| BOTH-B1 | 1 / 1 | 74.922 (13.347) | 71.510 (13.984) | 69.483 (14.392) | 2.69/3.39/6.59 → 2.12/3.02/6.09 |
| BOTH-B2 | 1 / 1 | 76.108 (13.139) | 70.991 (14.086) | 70.984 (14.088) | 2.12/3.02/6.09 → 3.10/3.08/5.79 |
| A3 | 0 / 0 | 70.665 (14.151) | 66.455 (15.048) | 66.365 (15.068) | 3.10/3.08/5.79 → 2.75/2.99/5.45 |

### Summary Ratios (Every B Beats Both Corresponding A Samples)

| Lever | Depth | mean A (tok/s / ms) | mean B (tok/s / ms) | B/A | delta (ms/tok) |
| --- | ---: | ---: | ---: | ---: | ---: |
| S1 (`HC_READ_FUSED`) | 0 | 70.698 / 14.145 | 72.619 / 13.771 | 1.0272x | -0.374 |
| S1 (`HC_READ_FUSED`) | 8192 | 66.786 / 14.973 | 70.196 / 14.246 | 1.0511x | -0.727 |
| S1 (`HC_READ_FUSED`) | 32768 | 64.841 / 15.422 | 68.994 / 14.494 | 1.0640x | -0.928 |
| S2 (`HC_UP_MIX`) | 0 | 69.994 / 14.287 | 70.624 / 14.159 | 1.0090x | -0.127 |
| S2 (`HC_UP_MIX`) | 8192 | 66.515 / 15.034 | 68.365 / 14.627 | 1.0278x | -0.407 |
| S2 (`HC_UP_MIX`) | 32768 | 64.707 / 15.454 | 65.573 / 15.250 | 1.0134x | -0.204 |
| **BOTH (`S1+S2`)** | **0** | **70.217 / 14.242** | **75.515 / 13.242** | **1.0755x** | **-0.999** |
| **BOTH (`S1+S2`)** | **8192** | **66.499 / 15.038** | **71.251 / 14.035** | **1.0715x** | **-1.003** |
| **BOTH (`S1+S2`)** | **32768** | **65.556 / 15.254** | **70.234 / 14.238** | **1.0714x** | **-1.016** |

### M4 8K Dispatch Census (last 8 timed rows, `QWEN_FN_DECODE_DISPATCHES=1`, overflow 0)

| Arm | Dispatches/tok | Isolated GPU (ms) | Key HC & causal-fold changes |
| --- | ---: | ---: | --- |
| A (`0/0`) | 1,402.00 | 14.0362 | Q8 down 81 (0.845 ms), low_silu 81 (0.187), Q8 up R4/G1 81 (0.658), gated_mean 81 (0.231), combine 80 (0.476), weighted_sum 40 (0.189), axpy 40 (0.106), copy_offset 57 (0.137) |
| S1 (`1/0`) | 1,197.00 (-205) | 13.4217 | `down_silu_inject` 80 (0.731 ms) + `down_silu` 1 (0.008), `hc_inject` 42 (0.147), `ffn_epilogue` 38 (0.242), `weighted_sum` 2 (0.012), `axpy` 2 (0.005), `copy_offset` 9 (0.033) |
| S2 (`0/1`) | 1,321.00 (-81) | 13.9965 | `up_mix_q8_exact_k256` 81 (0.648 ms) replaces R4/G1 (0.658) + `gated_mean` (0.231) |
| **BOTH (`1/1`)** | **1,116.00 (-286)** | **13.2514** | `down_silu_inject` 80 (0.740), `down_silu` 1 (0.008), `up_mix` 81 (0.651), `hc_inject` 42 (0.155), `ffn_epilogue` 38 (0.269), `copy_offset` 9 (0.034) |

## 4. M5 Ultra Batched Results (`fn_native_batch_check`, `1d4b47732`)

### Batched Kernel Layout Screen (8K `1,4 census`, directional — losers removed)

| Variant | B=4 dispatches | B=4 iso (ms) | `down+silu+inject` (80) | `up_mix` (81) | HC subtotal (ms / %) | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline (`4e0cd44cd`) | 3,743 | 29.4336 | 3.175 + 1.000 + inject | 3.086 + 1.387 | 12.4077 (42.2%) | baseline |
| Runtime weight-shared (`471c4832d`) | 2,126 | 24.3340 | 3.6875 (register spill) | 1.1930 | 5.9263 (24.4%) | reject, removed |
| Compile-time weight-shared (`b2/b3/b4`) | 2,126 | 21.3134 | 1.1000 | 1.0529 | 3.0335 (14.2%) | reject, removed |
| **Member-axis (`grid.y = B`, `1d4b47732`)** | **2,126 (-1,617)** | **20.8586** | **0.9189** | **0.9590** | **2.7795 (13.3%)** | **retain** |

Member-axis beat both weight-shared variants on both `down+inject` (1,040 vs 260 TGs) and `up_mix` (2,048 vs 512 TGs) while eliminating all helper duplication and reusing the exact singleton inline helpers. Both weight-shared variants were removed.

### Separate-Process A-B-B-A at 8K and Short (253) (`steps=32`, widths `1,2,3,4`, shared loaded host)

| Arm | `R/U/B` | B=1 ser/nat (ms) | B=2 ser/nat (ms) | B=3 ser/nat (ms) | B=4 ser/nat (ms) | B=4 tok/s | B=4 agg | 1/5/15m load start → end |
| --- | --- | --- | --- | --- | --- | ---: | ---: | --- |
| 8K-A1 | 0/0/0 | 14.545 / 14.262 | 26.935 / 18.998 | 41.389 / 24.007 | 58.083 / 29.640 | 135.0 | 1.9596x | 26.58/30.63/30.20 → 35.02/32.14/30.76 |
| 8K-B1 | 1/1/1 | 14.922 / 13.466 | 27.866 / 15.541 | 42.110 / 20.370 | 58.269 / 24.163 | 165.5 | 2.4115x | 35.02/32.14/30.76 → 43.12/34.38/31.63 |
| 8K-B2 | 1/1/1 | 12.335 / 11.840 | 25.327 / 15.862 | 36.506 / 18.896 | 48.578 / 22.345 | 179.0 | 2.1740x | 43.12/34.38/31.63 → 38.97/34.34/31.72 |
| 8K-A2 | 0/0/0 | 13.739 / 13.312 | 29.104 / 18.861 | 39.960 / 24.605 | 56.779 / 31.207 | 128.2 | 1.8194x | 38.97/34.34/31.72 → 31.62/33.03/31.36 |
| 8K-S1 | 1/1/0 | 11.604 / 11.686 | 23.402 / 16.853 | 36.051 / 22.626 | 48.551 / 24.615 | 162.5 | 1.9724x | 31.62/33.03/31.36 → 29.00/32.26/31.15 |
| 8K-SB1 | 1/1/1 | 12.957 / 12.894 | 25.825 / 16.541 | 40.303 / 22.277 | 54.265 / 20.670 | 193.5 | 2.6253x | 29.00/32.26/31.15 → 26.97/31.38/30.87 |
| 8K-SB2 | 1/1/1 | 11.585 / 12.287 | 23.976 / 14.447 | 33.034 / 17.928 | 46.577 / 21.215 | 188.5 | 2.1955x | 26.97/31.38/30.87 → 24.66/30.37/30.53 |
| 8K-S2 | 1/1/0 | 11.980 / 11.558 | 24.543 / 16.266 | 34.414 / 20.517 | 47.124 / 25.483 | 157.0 | 1.8492x | 24.66/30.37/30.53 → 27.44/30.39/30.52 |
| 253-A1 | 0/0/0 | 13.097 / 12.929 | 25.678 / 18.293 | 38.216 / 23.296 | 49.633 / 28.848 | 138.7 | 1.7205x | 27.44/30.39/30.52 → 25.90/29.96/30.37 |
| 253-B1 | 1/1/1 | 11.107 / 10.827 | 23.223 / 15.101 | 33.592 / 18.006 | 45.294 / 21.107 | 189.5 | 2.1459x | 25.90/29.96/30.37 → 25.01/29.63/30.25 |
| 253-B2 | 1/1/1 | 9.390 / 9.251 | 21.807 / 13.399 | 28.281 / 16.543 | 38.124 / 18.912 | 211.5 | 2.0159x | 25.01/29.63/30.25 → 23.86/29.23/30.10 |
| 253-A2 | 0/0/0 | 10.897 / 10.973 | 23.592 / 16.539 | 33.494 / 22.045 | 46.842 / 28.790 | 138.9 | 1.6270x | 23.86/29.23/30.10 → 22.39/28.64/29.87 |

### M5 Mean A-B-B-A Summary

| Window | B=1 nat (ms / x) | B=2 nat (ms / x) | B=3 nat (ms / x) | B=4 nat (ms / x) | B=4 tok/s | B=4 agg |
| --- | --- | --- | --- | --- | --- | --- |
| 8K full (`0/0/0 → 1/1/1`) | 13.79 → 12.65 (1.090x) | 18.93 → 15.70 (1.206x) | 24.31 → 19.63 (1.238x) | 30.42 → 23.25 (1.308x) | 131.5 → 172.0 | 1.888x → 2.297x |
| 8K batch-only (`1/1/0 → 1/1/1`) | 11.62 → 12.59 (0.923x, load) | 16.56 → 15.49 (1.069x) | 21.57 → 20.10 (1.073x) | 25.05 → 20.94 (1.196x) | 159.7 → 191.0 | 1.910x → 2.408x |
| 253 full (`0/0/0 → 1/1/1`) | 11.95 → 10.04 (1.190x) | 17.42 → 14.25 (1.222x) | 22.67 → 17.28 (1.312x) | 28.82 → 20.01 (1.440x) | 138.8 → 199.9 | 1.674x → 2.085x |

### Final M5 8K Census Before/After (`1d4b47732`, `1,4 census`)

- **A0 (`0/0/0`, load `22.39/28.64/29.87 → 20.83/27.87/29.56`):**
  - B=1: `1,462` dispatches, `12.8677 ms` total (HC: `528` disp, `4.3622 ms`, 33.9%).
  - B=4: `3,743` dispatches, `36.5267 ms` total (HC: `1,960` disp, `15.3517 ms`, 42.0%).
- **B (`1/1/1`, load `20.83/27.87/29.56 → 21.10/27.36/29.33`):**
  - B=1: `1,148` dispatches (`-314`), `11.2675 ms` total (HC: `366` disp, `3.1965 ms`, 28.4%).
  - B=4: `2,126` dispatches (`-1,617`), `20.8979 ms` total (HC: `343` disp, `3.2377 ms`, 15.5%: `down_silu_inject_batch` 80 calls `1.008 ms`, `up_mix_batch` 81 calls `0.986 ms`, `rms_norm_batch` 81 calls `0.444 ms`, `fn_batch_hc_inject` 80 calls `0.357 ms`).
- **Next B=4 bottleneck (out of HC scope):** F32 router (`1.18 ms`), Q4_K experts (`1.17 ms`), Q8_0 shared SwiGLU (`1.13 ms`), and Q8_0 shared down (`1.09 ms`).

## 5. Rollback

- `QWEN_FN_QWEN4_HC_READ_FUSED=0`: restores incumbent Q8_0 down + `hc_low_silu_f32` + `hc_combine_f32` (disabling the unlocked causal folds).
- `QWEN_FN_QWEN4_HC_UP_MIX=0`: restores separate Q8_0 up projection + `hc_gated_mean_f32`.
- `QWEN_FN_QWEN4_HC_BATCH=0`: restores per-member Q8_0 HC launches and per-member combine/final read in batched decode.
