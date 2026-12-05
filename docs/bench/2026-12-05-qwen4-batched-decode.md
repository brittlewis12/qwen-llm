# Qwen4-35B-A3B M5 Native Batched Decode Scaling & Gate Audit

Measurement-first audit, per-dispatch B=1 vs B=4 census, and three geometry-gate generalizations for `Qwen4-35B-A3B` (`UD-Q4_K_XL`, `qwen4exp`) native independent-member decode (B=1..4) on Apple M5 Ultra (Metal 4 TensorOps).

## Conditions

- **Artifact:** `Qwen4-35B-A3B` `UD-Q4_K_XL` (40 trunk layers: 30 GDN, 10 QSA; H=2048, HC 4×256, QSA 16Q/2KV×256, GDN 16K/32V×128, MoE 256 experts top-8 F=512, shared expert Q8_0 F=512, dense projections Q8_0, router F32, QSA indexer & PLE BF16, LM head Q6_K).
- **Harness:** release `fn_native_batch_check` under the Metal lease; 32 steps per width (8 warm + 24 retained rounds) for speed/distribution, 16 steps for `batch-loop-check` and `1,4 census`.
- **Machine state:** shared M5 Ultra under unrelated background CPU load (`1/5/15-min` load averages recorded before and after every arm); thermal and performance warnings unrecorded (`nominal`) across all runs.

## 1. Initial Baseline (`02ebe78a5`, single process ascending/descending)

| Depth | Histories | Width | Order | Serial (ms) | Native (ms) | Agg tok/s | Agg vs serial | 1/5/15m load start → end |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| 253 | `[255]` | 1 | asc | 13.022 | 13.000 | 76.9 | 1.0017x | 23.15/23.43/24.74 → 22.70/23.33/24.66 |
| 253 | `[255,272]` | 2 | asc | 26.903 | 19.778 | 101.1 | 1.3602x | 23.15/23.43/24.74 → 22.70/23.33/24.66 |
| 253 | `[255,272,289]` | 3 | asc | 38.881 | 26.051 | 115.2 | 1.4925x | 23.15/23.43/24.74 → 22.70/23.33/24.66 |
| 253 | `[255,272,289,306]` | 4 | asc | 54.201 | 33.012 | 121.2 | 1.6419x | 23.15/23.43/24.74 → 22.70/23.33/24.66 |
| 253 | `[255,272,289,306]` | 4 | desc | 50.871 | 32.255 | 124.0 | 1.5772x | 23.15/23.43/24.74 → 22.70/23.33/24.66 |
| 253 | `[255,272,289]` | 3 | desc | 38.331 | 25.065 | 119.7 | 1.5293x | 23.15/23.43/24.74 → 22.70/23.33/24.66 |
| 253 | `[255,272]` | 2 | desc | 25.597 | 18.952 | 105.5 | 1.3506x | 23.15/23.43/24.74 → 22.70/23.33/24.66 |
| 253 | `[255]` | 1 | desc | 12.694 | 12.889 | 77.6 | 0.9849x | 23.15/23.43/24.74 → 22.70/23.33/24.66 |
| 8192 | `[8194]` | 1 | asc | 12.658 | 13.002 | 76.9 | 0.9736x | 22.70/23.33/24.66 → 27.26/24.43/25.00 |
| 8192 | `[8194,8211]` | 2 | asc | 26.898 | 19.686 | 101.6 | 1.3664x | 22.70/23.33/24.66 → 27.26/24.43/25.00 |
| 8192 | `[8194,8211,8228]` | 3 | asc | 39.650 | 26.908 | 111.5 | 1.4735x | 22.70/23.33/24.66 → 27.26/24.43/25.00 |
| 8192 | `[8194,8211,8228,8245]` | 4 | asc | 54.573 | 32.742 | 122.2 | 1.6668x | 22.70/23.33/24.66 → 27.26/24.43/25.00 |
| 8192 | `[8194,8211,8228,8245]` | 4 | desc | 53.032 | 33.166 | 120.6 | 1.5990x | 22.70/23.33/24.66 → 27.26/24.43/25.00 |
| 8192 | `[8194,8211,8228]` | 3 | desc | 40.034 | 26.725 | 112.3 | 1.4980x | 22.70/23.33/24.66 → 27.26/24.43/25.00 |
| 8192 | `[8194,8211]` | 2 | desc | 26.564 | 19.760 | 101.2 | 1.3443x | 22.70/23.33/24.66 → 27.26/24.43/25.00 |
| 8192 | `[8194]` | 1 | desc | 13.152 | 13.543 | 73.8 | 0.9711x | 22.70/23.33/24.66 → 27.26/24.43/25.00 |

## 2. 8K Per-Dispatch Census Progression (`1,4 census`)

Baseline (`02ebe78a5`, load `21.67/23.20/24.71 → 23.15/23.43/24.74`) vs Lever 1 (`759db6c46`, load `17.57/24.24/25.43 → 19.06/23.99/25.31`) vs Lever 2 (`fe85535a7`, load `30.14/29.58/27.12 → 30.70/29.81/27.29`) vs Lever 3 (`1e3d33eb8`, load `27.37/26.69/26.71 → 27.32/26.77/26.74`):

| Stage | B=1 dispatches | B=1 iso ms | B=4 dispatches | B=4 iso ms | Lever target B=4 before → after |
| --- | ---: | ---: | ---: | ---: | --- |
| Baseline | 1462 | 12.989 | 4481 | 35.670 | — |
| + Lever 1 (QSA attention) | 1462 | 12.667 | 4361 | 34.803 | QSA attn 160 disp 3.105 ms → 40 disp 0.962 ms |
| + Lever 2 (MoE top-k) | 1462 | 14.374 | 4247 | 35.251 | Top-k 160 disp 1.254 ms → 8+38 disp 0.394 ms |
| + Lever 3 (GDN controls+prep) | 1462 | 13.271 | 3743 | 30.770 | GDN ctrl+prep 600→40 disp + 56 batch (-2.591 ms net) |

## 3. Per-Lever Separate-Process A-B-B-A at 8K (`fn_native_batch_check ... 8192 32 1,2,3,4`)

All three levers are bitwise identical to their own rollback (`QWEN_FN_BATCH_QSA_ATTENTION=0`, `QWEN_FN_MOE_BATCH_TOPK=0`, `QWEN_FN_GDN_BATCH_MEMBERS=0`) across all widths (`stream_hash` at B=1..4: `255ae529381b6d71`, `71e481193ec02000`, `aa909431f0d616d7`, `3b3cd64b8e063ef8`).

| Lever (knob) | Arm | B=1 ser/nat (ms) | B=2 ser/nat (ms) | B=3 ser/nat (ms) | B=4 ser/nat (ms) | B=4 agg | 1/5/15m load start → end |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| L1 QSA attn | A1 (=0) | 12.124 / 12.233 | 24.075 / 19.496 | 36.086 / 25.190 | 48.807 / 31.809 | 1.5344x | 19.06/23.99/25.31 → 17.71/23.18/24.96 |
| L1 QSA attn | B1 (=1) | 11.872 / 11.899 | 23.840 / 18.565 | 36.265 / 22.750 | 50.077 / 30.157 | 1.6605x | 17.71/23.18/24.96 → 15.98/22.18/24.53 |
| L1 QSA attn | B2 (=1) | 13.118 / 13.476 | 26.694 / 19.385 | 39.332 / 24.538 | 52.560 / 31.626 | 1.6619x | 15.98/22.18/24.53 → 17.49/21.88/24.32 |
| L1 QSA attn | A2 (=0) | 14.855 / 15.009 | 29.802 / 21.805 | 45.062 / 28.507 | 60.119 / 35.733 | 1.6824x | 17.49/21.88/24.32 → 17.03/21.31/24.02 |
| L2 MoE top-k | A1 (=0) | 14.449 / 14.533 | 28.698 / 21.381 | 43.926 / 26.657 | 58.102 / 33.807 | 1.7187x | 30.70/29.81/27.29 → 29.41/29.66/27.34 |
| L2 MoE top-k | B1 (=1) | 14.189 / 14.428 | 28.246 / 21.054 | 43.673 / 26.547 | 57.850 / 33.530 | 1.7253x | 29.41/29.66/27.34 → 31.75/30.19/27.64 |
| L2 MoE top-k | B2 (=1) | 13.786 / 13.333 | 26.992 / 19.409 | 43.615 / 26.144 | 57.237 / 33.249 | 1.7215x | 31.75/30.19/27.64 → 33.80/30.85/27.98 |
| L2 MoE top-k | A2 (=0) | 15.585 / 15.860 | 31.653 / 21.458 | 44.595 / 27.565 | 58.924 / 35.387 | 1.6651x | 33.80/30.85/27.98 → 31.07/30.61/28.03 |
| L3 GDN prep | A1 (=0) | 15.982 / 15.447 | 32.301 / 21.107 | 45.021 / 26.608 | 60.610 / 34.135 | 1.7756x | 27.32/26.77/26.74 → 25.58/26.41/26.61 |
| L3 GDN prep | B1 (=1) | 14.972 / 14.878 | 28.660 / 19.415 | 43.811 / 25.039 | 57.159 / 30.638 | 1.8656x | 25.58/26.41/26.61 → 25.13/26.25/26.55 |
| L3 GDN prep | B2 (=1) | 14.871 / 14.577 | 30.619 / 20.559 | 45.490 / 25.803 | 58.638 / 31.524 | 1.8601x | 25.13/26.25/26.55 → 27.45/26.68/26.69 |
| L3 GDN prep | A2 (=0) | 14.556 / 14.595 | 28.533 / 20.201 | 42.331 / 26.297 | 55.546 / 32.859 | 1.6904x | 27.45/26.68/26.69 → 25.85/26.37/26.57 |

## 4. Combined Same-Binary A-B-B-A at Short (253) and 8K (8192) Histories

`A` disables all three knobs (`QWEN_FN_BATCH_QSA_ATTENTION=0 QWEN_FN_MOE_BATCH_TOPK=0 QWEN_FN_GDN_BATCH_MEMBERS=0`); `B` enables all three (`=1`). Both arms are bitwise identical at every width (`253` hashes: `8ce536854e692832`, `02fc003ae99dc7e2`, `fbde21c13cd46d7f`, `f91b3c2237cee463`; `8192` hashes as above). Worst member/aggregate distribution against singleton `forward_token`: `|dNLL| <= 2.91e-6` (short) / `9.23e-7` (8K), mean `KL <= 3.74e-10` (short) / `4.28e-8` (8K), `fork_exact = 32/32`, `gpu_native_roundtrip = 0.0`.

| Depth | Arm | B=1 ser/nat (ms) | B=2 ser/nat (ms) | B=3 ser/nat (ms) | B=4 ser/nat (ms) | B=4 tok/s | B=4 agg | 1/5/15m load start → end |
| ---: | --- | --- | --- | --- | --- | ---: | ---: | --- |
| 253 | A1 | 13.637 / 13.957 | 27.226 / 21.059 | 41.777 / 27.734 | 54.672 / 34.975 | 114.4 | 1.5632x | 24.14/25.96/26.43 → 23.88/25.82/26.37 |
| 253 | B1 | 14.299 / 14.116 | 28.085 / 19.542 | 42.344 / 25.175 | 56.156 / 31.800 | 125.8 | 1.7659x | 23.88/25.82/26.37 → 23.67/25.71/26.32 |
| 253 | B2 | 14.337 / 14.260 | 27.999 / 19.459 | 42.578 / 25.459 | 56.804 / 31.955 | 125.2 | 1.7776x | 23.67/25.71/26.32 → 24.24/25.74/26.32 |
| 253 | A2 | 14.274 / 14.248 | 28.806 / 21.244 | 42.598 / 27.967 | 57.898 / 35.888 | 111.5 | 1.6133x | 24.24/25.74/26.32 → 24.94/25.81/26.34 |
| 8192 | A1 | 14.445 / 14.155 | 28.827 / 21.604 | 44.064 / 28.440 | 59.505 / 35.975 | 111.2 | 1.6541x | 24.94/25.81/26.34 → 24.10/25.49/26.19 |
| 8192 | B1 | 14.986 / 14.644 | 29.472 / 19.559 | 44.169 / 24.590 | 56.286 / 30.574 | 130.8 | 1.8410x | 24.10/25.49/26.19 → 27.27/26.05/26.37 |
| 8192 | B2 | 14.899 / 14.500 | 28.867 / 19.277 | 43.552 / 24.629 | 57.399 / 31.116 | 128.6 | 1.8447x | 27.27/26.05/26.37 → 29.59/26.82/26.64 |
| 8192 | A2 | 14.492 / 15.088 | 28.970 / 21.406 | 44.097 / 28.306 | 59.588 / 35.765 | 111.8 | 1.6661x | 29.59/26.82/26.64 → 28.77/26.97/26.70 |

## 5. Remaining Structural Costs at B=4 (`3,743` dispatches, `30.770 ms` isolated GPU)

After all three gate generalizations, B=4 still runs `2,281` more dispatches than B=1 (`1,462 → 3,743`), dominated by non-gate structural gaps (no batched Q8_0 / F32 kernels for these geometries):

- **HC Q8_0 path (~12.5 ms, >40% of B=4):** `qwen4exp_metal/decode_batch.rs` only batches BF16 HC (`down`/`up` BF16 + hardcoded 2560/320 in shared inline helpers). Qwen4 uses Q8_0 HC weights, so all 81 HC stages fall back per member: Q8_0 `up` (`grid=(4096,1,1)` 324+8 calls = 3.310 ms), Q8_0 `down` (`grid=(128,1,1)` 324 calls = 3.264 ms), `hc_combine_f32` (320 calls = 2.136 ms), `hc_rms_norm_f32` (324+12 calls = 1.597 ms), `hc_gated_mean_f32` (324 calls = 1.330 ms), and `hc_low_silu_f32` (324 calls = 1.005 ms).
- **MoE Q8_0 shared expert & F32 router (~4.2 ms):** `shared_gate`/`shared_up`/`shared_down` are Q8_0 (not Q4_K/Q5_K/Q6_K/IQ4_XS or IQ4_NL): `kernel_shared_swiglu_q8_0_f32_lcpp` (160 calls = 1.176 ms) + Q8_0 `shared_down` (160 of `grid=(1024,1,1)`, ~1.07 ms); F32 router (`mat_vec_f32_f32_lcpp_r2` `grid=(128,1,1)` 160 calls = 1.271 ms) + `dot_sigmoid_tg_f32` (160 calls = 0.669 ms).
- **Routed experts (~4.0 ms):** generic token-grid `q4_K`/`q5_K`/`q6_K` + L0/1 singleton fallback (`~4.02 ms`).
