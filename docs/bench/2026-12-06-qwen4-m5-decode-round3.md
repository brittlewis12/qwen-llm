# Qwen4 M5 Ultra Singleton Decode (Round 3): Causal Wave Schedule, Concurrency-Preserving NR1 Q8_0 Mat-Vec, Fused HC-Inject Epilogues, and D8 QSA Split-Merge (All Bitwise)

- **Date:** 2026-12-06
- **Model:** Qwen4-35B-A3B UD-Q4_K_XL (`qwen4exp`, hidden 2048, 40 layers = 30 GDN + 10 QSA, 16Q / 2KV, 256 experts top-8)
- **Hardware / Software:** Apple M5 Ultra (256 GB unified memory, 80 GPU cores, Metal 4 TensorOps), macOS 26 / Metal SDK `27.2`, default decode (`gpu_token_loop=true`, `causal_executor=true`)
- **Base & Commits:**
  - Base `main`: `116892cef` (includes M5 round-2 HC/Q6_K routes)
  - `a1896a5dd` / `c452fcd86`: Default-off concurrency-preserving exact-order M5 Q8_0 decode mat-vec and shared SwiGLU candidates + bitwise unit tests
  - `6a55155f0`: Default-off M5 exact fused Q8_0-out + HC-inject and Q6_K-MoE + axpy + HC-inject epilogues inside `fuse_flash_next` + bitwise unit test
  - `12c38e13b` / `3e9eecf0d`: Default-off M5 exact D8 QSA split-merge kernel (128 TGs instead of 16) + bitwise unit test
  - `9984238fe`: Real-model M5 decode round-3 bitwise corpus witness (`qwen4_decode_m5_round3_corpus`)
  - `850a4eda1`: Enabled the three bitwise winners by default (`QWEN_FN_Q8_0_M5_EXACT`, `QWEN_FN_HC_INJECT_EPILOGUE_M5`, `QWEN_FN_QSA_SPLIT_MERGE_M5`), pruned neutral/negative screening variants (`shared_swiglu`, `sg1_t128`, `sg1_r2_t64`, standalone `sg1_t32`/`sg1_t64`), and regenerated `docs/ENV.md`
- **Scope guard:** Strictly Qwen4 singleton decode on Apple10 / tensor-capable GPUs (M5 tier). Flash-Next and M4 paths are untouched; zero new GPU buffers allocated.

## 1. Real-Schedule M5 Causal Wave Structure (Baseline `116892cef`, Depth 8192)

Captured via `fn_solo_bounds` (`--features perf-ablations`, `graph` + `nodes`, 1 full decode token, bitwise verified):

- **DAG structure:** `983` nodes across `41` scopes collapsed into `776` waves (`133` multi-node concurrent waves).
- **Concurrency accounting:**
  - Sum of isolated node GPU times: **`9.403 ms`**
  - Sum of `max(wave)` (isolated): **`7.980 ms`** (**`-1.423 ms`** wave-overlap savings)
  - DAG critical path: **`7.680 ms`** (`0.299 ms` cross-wave slack)
  - Uninstrumented production GPU-loop wall (`reference_wall_ms_token`): **`7.703–7.921 ms`** — M5's causal executor already achieves essentially 100% of theoretical wave concurrency.
- **DRAM ceiling calibration:** `lm_head` (`mat_vec_q6_K_f32`, 417 MB) ran in `381–413 µs` = **`1,010–1,095 GB/s`** (~1 TB/s streaming ceiling).
- **Active multi-node concurrent waves (must be preserved):**
  - `×30` GDN `qkv(4096×1) || gate(2048×1)`: med `33.3 µs` vs `37.2 µs` iso sum (`26.74 MB` -> `803 GB/s`)
  - `×10` QSA `q(4096×1) || k(256×1) || v(256×1) || idx_q(512×1) || idx_k(128×1)`: `28.3 µs` vs `44.0 µs` iso sum (`22.66 MB` -> `801 GB/s`)
  - `×40` FFN `router(128×1) || dot_sigmoid(1×1) || shared_swiglu(256×1)`: med `9.0 µs` vs `18.1 µs` iso sum (`2.0×` overlap)
  - `×40` FFN `topk(1×1) || shared_down(1024×1)`: med `7.3 µs` vs `12.2 µs` iso sum (`1.67×` overlap)
- **Top real-schedule opportunities identified from wave graph + `waste_audit.py`:**
  1. **Q8_0 decode mat-vec keeping projection independence & LCPP order:** `GDN/QSA out` (`40×` SOLO, `14.6–15.6 µs` = only `571–610 GB/s`), `GDN qkv || gate` (`30×`, `724–803 GB/s`), `shared_down` (`K=512` wastes 2 of 4 SGs in `lcpp`).
  2. **86 serial single-consumer HC-inject waves:** `38` post-PLE `Q8_0 out -> hc_inject_f32` (`~0.114 ms` + 38 barriers) and `24` post-PLE `Q6_K R1 MoE down -> axpy_scalar_f32 -> hc_inject_f32` (`~0.144 ms` + 48 barriers).
  3. **QSA split-merge under-occupancy:** `kernel_qwen4exp_qsa_split_merge_f32` launched only `16` TGs × `32` threads across 80 cores (`20%` of GPU), costing `235 µs` (`23.5 µs × 10`) at depth 8K+.

## 2. Summary of Candidates & Dispositions

| Candidate & Flag | Mechanism | Real-Schedule Wave / 8K Census | Production GPU-Loop A-B-B-A | `qwen-bench` `tg128` A-B-B-A (`d0 / d8K / d32K`) | Disposition |
| --- | --- | --- | --- | --- | --- |
| **`QWEN_FN_Q8_0_M5_EXACT`** (`=0` rollback) | Concurrency-preserving exact-order `NR=1` Q8_0 mat-vec: `nr1_nsg4` (`K>512`, `grid=N`, 16B shmem, 1 barrier, `packed_ushort4`/`float4`) and `nr1_nsg2_k512` (`K<=512`, 64 threads, 8B shmem, 0 idle SGs) | 8K census: Q8 mat-vec **`3.409 -> 3.020 ms` (-11.4%)**, `k_ms 10.429 -> 9.937 ms` | d8K (load `15.9–16.9`): **`+1.82%`** (`-0.133 ms/t`, peak `140.28 tok/s`) | W1 (load `26.2–34.0`): **`+5.49% / +6.67% / -0.20%`** | **Shipped (default on, `850a4eda1`)** |
| **`QWEN_FN_HC_INJECT_EPILOGUE_M5`** (`=0` rollback) | Exact post-PLE causal-scope fusion in `fuse_flash_next`: `Q8_0 out + hc_inject` (`sg1_t32_hc_inject`, 38 layers) and `Q6_K R1 MoE down + axpy + hc_inject` (24 layers) | **-86 dispatches & -86 serial waves** (`982 -> 896`, `776 -> 690` waves); 8K census `span_ms 9.410 -> 8.209 ms` | d8K (load `16.4–18.8`): **`+2.07%`** (`-0.151 ms/t`, peak `140.93 tok/s`) | W2 (load `22.0–32.7`): **`+5.08% / +2.67% / -2.13%`** | **Shipped (default on, `850a4eda1`)** |
| **`QWEN_FN_QSA_SPLIT_MERGE_M5`** (`=0` rollback) | Exact `grid=[16, 8, 1]` × `32` threads (`128` TGs instead of `16`, 8× core occupancy, 1/8th register count) for QSA split-merge | Wave & 8K census: split-merge **`235–242 -> 196–201 µs` (-16.6% to -17.9%)** across every run | d8K (load `12.2–14.1`): **`+0.60%`** (`-0.044 ms/t`, matches `-40 µs` wave cut) | Measured in combined `ALL3` W3 | **Shipped (default on, `850a4eda1`)** |
| **Combined `ALL3` (shipped default)** | All three winners above together (`Q8_M5 + EPI + MERGE_M5`) | **-86 dispatches / -86 waves**; `d64` `726 -> 640` waves, `d8K/32K` `776 -> 690` waves | **`d64` +4.05%** (`141.45 -> 147.18 t/s`, strict)<br>**`d8K` +3.21%** (`131.59 -> 135.81 t/s`, strict)<br>**`d32K` +2.48%** (`134.95 -> 138.30 t/s`, strict) | W3 (load `12.2–16.4`): **`+15.85% / +9.82% / +3.33%`** (`106.4->123.3`, `104.3->114.6`, `108.5->112.1 t/s`; `d0`/`d8K` strict) | **Shipped default (`850a4eda1`)** |
| Screening variants pruned (`850a4eda1`) | Standalone `sg1_t32` (`+0.51%` GPU-loop vs `nr1_nsg4` `+1.82%`), `sg1_t64`, `sg1_t128`, `sg1_r2_t64` (regressed on wave screen), and `QWEN_FN_SHARED_SWIGLU_M5_EXACT` (`W12` already 2.0× overlapped behind `router \|\| dot_sigmoid`, neutral) | Real-schedule wave screen showed `sg1_t128`/`sg1_r2_t64` regressed `Q8/NonQ8` and `shared_swiglu` gave zero W12 win | `sg1_t32` alone: `+0.51%` vs `nr1_nsg4` `+1.82%`; `sg1_t32+EPI`: `+2.25%` vs `nr1_nsg4+EPI`: `+2.63%` (strict) | W1 `sg1_t32`: `+18.50% / +15.54% / -1.70%` (high load `26–40`) | **Pruned (`850a4eda1`)** |

## 3. Correctness & Bitwise Verification (On M5 Ultra)

1. **Real-model teacher-forced singleton bitwise corpus witness (`qwen4_decode_m5_round3_corpus` at `3e9eecf0d`, testing all 3 shipped levers together on full Qwen4-35B-A3B UD-Q4_K_XL, full 248,320-vocab F32 logits checked bit-for-bit on every token across dense `<2051` and selected `>=2051` regimes):**
   - **v3:** **`4,308 / 4,308`** exact rows (`top1 = 4,308`, `dNLL = 0.000000000`, `mean_KL = 0.000000000`, `max_abs = 0.000000000`, `split_steps = 40,530`).
   - **v4:** **`3,941 / 3,941`** exact rows (`top1 = 3,941`, `dNLL = 0.000000000`, `mean_KL = 0.000000000`, `max_abs = 0.000000000`, `split_steps = 36,860`).
2. **Full touched-module unit & contract test sweep on M5 Ultra at final promoted HEAD `850a4eda1`:**
   - `metal::causal::`: **3 passed, 0 failed** (including `m5_hc_inject_epilogue_fusions_match_unfused_bits`).
   - `qwen4exp_metal::`: **28 passed, 0 failed** (20 ignored; including `m5_q8_0_exact_nr1_matches_incumbent_bits`).
   - `qwen4exp_gdn::`: **16 passed, 0 failed** (3 ignored).
   - `qwen4exp_qsa::`: **53 passed, 0 failed** (7 ignored; including `m5_qsa_split_merge_d8_matches_incumbent_bits`).
   - `qwen4exp_moe::`: **39 passed, 0 failed** (5 ignored).
   - `comparison_tripwire`: **10 passed, 0 failed**.
   - `env_knobs.py --check --output docs/ENV.md`: **876 knobs, polarity conflicts: none**; `cargo fmt --check` and `git diff --check` clean.

## 4. Real-Schedule Wave Screen of Exact Q8_0 Variants (`c452fcd86`, Depth 8192)

Non-Q8 control waves (`lm_head`, `MoE_q4`, `NonQ8_ms`) track host clock/load drift (`load 24.6–28.3`):

| Mode | RefMed (ms) | NonQ8_ms | Q8_ms | `lm_head` | `MoE_q4` | `GDN_qg` (med) | `OUT_4k` (med) | `QSA_5` (med) | `W12` (med) | `W13` (med) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m0_start` (`lcpp`) | 7.439 | 5.297 | 2.447 | 381.1 µs | 17.2 µs | 31.1 µs | 14.6 µs | 27.5 µs | 8.8 µs | 7.2 µs |
| `m1` (`sg1_t32`) | 7.610 | 5.406 | 2.409 | 399.1 µs | 18.2 µs | 30.8 µs | **13.2 µs** | 27.8 µs | 9.0 µs | 7.5 µs |
| `m2` (`sg1_t64`) | 7.815 | 5.442 | 2.467 | 410.0 µs | 18.1 µs | 31.0 µs | **13.2 µs** | 27.4 µs | 8.9 µs | 7.4 µs |
| `m3` (`sg1_t128`, pruned) | 8.059 | 6.076 | 2.800 | 416.1 µs | 19.3 µs | 34.9 µs | 14.6 µs | 30.1 µs | 9.5 µs | 7.4 µs |
| `m4` (`sg1_r2_t64`, pruned) | 8.179 | 5.404 | 2.592 | 419.6 µs | 17.9 µs | 33.6 µs | 15.2 µs | 30.2 µs | 9.0 µs | 6.9 µs |
| **`m5` (`nr1_nsg4`, shipped)** | 7.883 | 5.378 | 2.441 | 406.6 µs | 18.2 µs | **30.7 µs** | **13.5 µs** | 27.7 µs | 9.0 µs | 7.4 µs |
| `m6` (`hybrid`, pruned) | 8.425 | 6.042 | 3.012 | 409.0 µs | 19.9 µs | 34.5 µs | 14.2 µs | 30.8 µs | 9.5 µs | 7.3 µs |
| `m7` (`solo_out+sd`, pruned) | 8.426 | 6.093 | 3.016 | 476.5 µs | 19.0 µs | 35.2 µs | 14.7 µs | 31.9 µs | 9.4 µs | 7.3 µs |
| `sw1` (`sg1_t64`, pruned) | 8.395 | 6.386 | 3.042 | 469.8 µs | 19.7 µs | 37.4 µs | 16.5 µs | 31.7 µs | 9.8 µs | 7.3 µs |
| `sw2` (`nr1_nsg4`, pruned) | 8.125 | 6.433 | 2.924 | 404.8 µs | 19.9 µs | 35.6 µs | 16.4 µs | 30.6 µs | 9.6 µs | 7.3 µs |
| `sw3` (`sg1_t32`, pruned) | 8.249 | 5.663 | 2.638 | 404.7 µs | 18.3 µs | 33.3 µs | 15.5 µs | 29.0 µs | 9.4 µs | 7.3 µs |
| `m0_end` (`lcpp`) | 8.216 | 6.098 | 2.865 | 484.5 µs | 18.7 µs | 34.8 µs | 15.8 µs | 30.2 µs | 9.2 µs | 7.3 µs |

## 5. Production GPU-Loop Separate-Process A-B-B-A (`fn_solo_bounds`, 3×32 tokens/process)

Because `fn_solo_bounds` uses the production GPU token loop (`generate_gpu_tokens`), it eliminates host CPU-wakeup jitter between tokens even on a loaded shared host. Every process is separate; 1-minute load before -> after is reported beside every sample.

### 5a. Lever-by-Lever Isolation at Depth 8192 (`6a55155f0`, load `15.40–20.03`)

| Arm | Flags (`Q8/EPI/MRG`) | 1m Load (start -> end) | 3-Rep Median (ms/t) | tok/s | Waves | Total Wave (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `d8_A0` | `0/0/0` | `15.40 -> 16.18` | 7.238 | 138.17 | 776 | 7.690 |
| `d8_M1_1` | `1/0/0` | `16.18 -> 16.48` | 7.288 | 137.20 | 776 | 7.629 |
| `d8_M1_2` | `1/0/0` | `16.48 -> 16.31` | 7.197 | 138.94 | 776 | 7.611 |
| `d8_A1` | `0/0/0` | `16.31 -> 15.88` | 7.321 | 136.59 | 776 | 7.663 |
| `d8_M5_1` | `5/0/0` | `15.88 -> 16.88` | 7.129 | 140.28 | 776 | 7.653 |
| `d8_M5_2` | `5/0/0` | `16.88 -> 16.41` | 7.545 | 132.54 | 776 | 8.200 |
| `d8_A2` | `0/0/0` | `16.41 -> 16.83` | 7.619 | 131.25 | 776 | 7.861 |
| `d8_EPI_1` | `0/1/0` | `16.83 -> 17.08` | 7.479 | 133.71 | 690 | 8.128 |
| `d8_EPI_2` | `0/1/0` | `17.08 -> 18.13` | 7.096 | 140.93 | 690 | 7.498 |
| `d8_A3` | `0/0/0` | `18.13 -> 18.79` | 7.258 | 137.79 | 776 | 7.758 |
| `d8_M1E_1` | `1/1/0` | `18.79 -> 18.65` | 7.274 | 137.47 | 690 | 7.451 |
| `d8_M1E_2` | `1/1/0` | `18.65 -> 19.29` | 7.131 | 140.24 | 690 | 7.418 |
| `d8_A4` | `0/0/0` | `19.29 -> 19.51` | 7.472 | 133.84 | 776 | 7.824 |
| `d8_M5E_1` | `5/1/0` | `19.51 -> 20.03` | 7.302 | 136.95 | 690 | 7.889 |
| `d8_M5E_2` | `5/1/0` | `20.03 -> 19.47` | 7.210 | 138.70 | 690 | 7.410 |
| `d8_A5` | `0/0/0` | `19.47 -> 19.68` | 7.422 | 134.74 | 776 | 7.917 |

- `M1 (sg1_t32)`: `+0.51%` (`-0.037 ms/t`)
- **`M5 (nr1_nsg4)`:** **`+1.82%`** (`-0.133 ms/t`)
- **`EPI (hc_inject)`:** **`+2.07%`** (`-0.151 ms/t`)
- `M1 + EPI`: `+2.25%` (`-0.162 ms/t`)
- **`M5 + EPI`:** **`+2.63%`** (`-0.191 ms/t`, **`strict_beat = True`**)

### 5b. `MERGE_M5` and Full Shipped `ALL3 (Q8_M5 + EPI + MERGE_M5)` Across `d64`, `d8192`, `d32768` (`3e9eecf0d`)

| Depth & Arm | Flags (`Q8/EPI/MRG`) | 1m Load (start -> end) | 3-Rep Median (ms/t) | tok/s | Waves | Total Wave (ms) | `split_merge` (10×) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `d8_A0` | `0/0/0` | `12.59 -> 12.20` | 7.143 | 139.99 | 776 | 7.642 | 235 µs (23.5) |
| `d8_MRG_1` | `0/0/1` | `12.20 -> 12.58` | 7.320 | 136.61 | 776 | 7.634 | **196 µs (19.6)** |
| `d8_MRG_2` | `0/0/1` | `12.58 -> 13.40` | 7.309 | 136.82 | 776 | 7.713 | **196 µs (19.6)** |
| `d8_A1` | `0/0/0` | `13.40 -> 14.09` | 7.573 | 132.05 | 776 | 7.951 | 235 µs (23.5) |
| `d8_ALL3_1` | `5/1/1` | `14.09 -> 15.77` | 7.255 | 137.84 | 690 | 7.431 | **193 µs (19.3)** |
| `d8_ALL3_2` | `5/1/1` | `15.77 -> 16.03` | 7.471 | 133.84 | 690 | 8.298 | **212 µs (19.5)** |
| `d8_A2` | `0/0/0` | `16.03 -> 16.20` | 7.626 | 131.12 | 776 | 7.831 | 235 µs (23.5) |
| `d64_A0` | `0/0/0` | `13.74 -> 13.74` | 7.077 | 141.31 | 726 | 7.491 | — |
| `d64_ALL3_1` | `5/1/1` | `13.74 -> 14.24` | 6.797 | **147.12** | 640 | 7.174 | — |
| `d64_ALL3_2` | `5/1/1` | `14.24 -> 14.24` | 6.792 | **147.23** | 640 | 7.109 | — |
| `d64_A1` | `0/0/0` | `14.24 -> 14.46` | 7.063 | 141.58 | 726 | 7.665 | — |
| `d32k_A0` | `0/0/0` | `14.46 -> 14.03` | 7.297 | 137.04 | 776 | 7.823 | — |
| `d32k_ALL3_1` | `5/1/1` | `14.03 -> 27.93` | 7.215 | 138.61 | 690 | 7.633 | — |
| `d32k_ALL3_2` | `5/1/1` | `27.93 -> 36.34` | 7.247 | 137.99 | 690 | 7.649 | — |
| `d32k_A1` | `0/0/0` | `36.34 -> 35.49` | 7.523 | 132.93 | 776 | 8.003 | — |

- **`MERGE_M5` alone (`d8192`):** **`+0.60%`** (`-0.044 ms/t`; wave time cut `235 -> 196 µs = -39 µs`).
- **Shipped `ALL3` (`d64`):** **`+4.05%`** (`141.45 -> 147.18 tok/s`, `-0.275 ms/t`, **`strict_beat = True`**).
- **Shipped `ALL3` (`d8192`):** **`+3.21%`** (`131.59 -> 135.81 tok/s`, peak rep **`142.57 tok/s`**, `-0.237 ms/t`, **`strict_beat = True`**; additive check: `-0.191 + -0.044 = -0.235 ms` vs `-0.237 ms` measured!).
- **Shipped `ALL3` (`d32768`):** **`+2.48%`** (`134.95 -> 138.30 tok/s`, `-0.179 ms/t`, **`strict_beat = True`**).

## 6. Separate-Process `qwen-bench suite --tg 128` A-B-B-A (`d0,8192,32768`)

Thermal, performance, and CPU power warnings were `false` across all 18 processes (`forward_token+logits_copy` mode is CPU-sync sensitive under shared host load; start -> end 1m load listed beside every sample).

### Window 1 (`6a55155f0`: `Q8_M1` and `Q8_M5` alone, load `26.23–39.60`)

| Arm | Flags (`Q8/EPI/MRG`) | 1m Load (start -> end) | `d0` tok/s (ms/t) | `d8192` tok/s (ms/t) | `d32768` tok/s (ms/t) |
| --- | --- | --- | ---: | ---: | ---: |
| `w1_A0` | `0/0/0` | `37.89 -> 39.60` | 73.292 (13.644) | 69.865 (14.313) | 83.062 (12.039) |
| `w1_M1_1` | `1/0/0` | `39.60 -> 33.67` | 93.062 (10.746) | 86.455 (11.567) | 89.524 (11.170) |
| `w1_M1_2` | `1/0/0` | `33.67 -> 30.39` | 94.783 (10.550) | 88.169 (11.342) | 80.604 (12.406) |
| `w1_A1` | `0/0/0` | `30.39 -> 26.23` | 85.227 (11.733) | 81.270 (12.305) | 90.008 (11.110) |
| `w1_M5_1` | `5/0/0` | `26.23 -> 33.99` | 95.707 (10.449) | 90.074 (11.102) | 86.825 (11.517) |
| `w1_M5_2` | `5/0/0` | `33.99 -> 28.77` | 91.515 (10.927) | 86.390 (11.575) | 83.646 (11.955) |
| `w1_A2` | `0/0/0` | `28.77 -> 33.51` | 92.253 (10.840) | 84.160 (11.882) | 80.801 (12.376) |

- `Q8_M1` (pruned): `d0` `+18.50%`, `d8192` `+15.54%`, `d32768` `-1.70%`.
- `Q8_M5` (shipped): `d0` **`+5.49%`**, `d8192` **`+6.67%`**, `d32768` `-0.20%`.

### Window 2 (`6a55155f0`: `EPI` alone and `Q8_M5 + EPI`, load `17.77–32.70`)

| Arm | Flags (`Q8/EPI/MRG`) | 1m Load (start -> end) | `d0` tok/s (ms/t) | `d8192` tok/s (ms/t) | `d32768` tok/s (ms/t) |
| --- | --- | --- | ---: | ---: | ---: |
| `w2_A0` | `0/0/0` | `32.70 -> 27.06` | 95.175 (10.507) | 90.837 (11.009) | 87.922 (11.374) |
| `w2_EPI_1` | `0/1/0` | `27.06 -> 24.44` | 98.533 (10.149) | 92.229 (10.843) | 90.559 (11.043) |
| `w2_EPI_2` | `0/1/0` | `24.44 -> 22.03` | 91.130 (10.973) | 91.788 (10.895) | 83.350 (11.998) |
| `w2_A1` | `0/0/0` | `22.03 -> 23.04` | 85.314 (11.721) | 88.393 (11.313) | 89.763 (11.140) |
| `w2_M5E_1` | `5/1/0` | `23.04 -> 24.97` | 103.487 (9.663) | 96.237 (10.391) | 91.718 (10.903) |
| `w2_M5E_2` | `5/1/0` | `24.97 -> 22.76` | 100.007 (9.999) | 91.036 (10.985) | 87.623 (11.413) |
| `w2_A2` | `0/0/0` | `22.76 -> 17.77` | 91.065 (10.981) | 101.300 (9.872) | 90.398 (11.062) |

- `EPI` alone: `d0` **`+5.08%`**, `d8192` **`+2.67%`**, `d32768` `-2.13%`.
- `Q8_M5 + EPI`: `d0` **`+15.37%`**, `d8192` `-1.28%` (`w2_A2` load fell to `17.8`), `d32768` `-0.45%`.

### Window 3 (`3e9eecf0d`: Shipped `ALL3 = Q8_M5 + EPI + MERGE_M5` vs `BASE`, steady load `12.25–16.38`)

| Arm | Flags (`Q8/EPI/MRG`) | 1m Load (start -> end) | `d0` tok/s (ms/t) | `d8192` tok/s (ms/t) | `d32768` tok/s (ms/t) |
| --- | --- | --- | ---: | ---: | ---: |
| `w3_A0` | `0/0/0` | `16.38 -> 12.25` | 106.936 (9.351) | 103.653 (9.648) | 112.236 (8.910) |
| `w3_ALL3_1` | `5/1/1` | `12.25 -> 12.98` | 125.711 (7.955) | 114.218 (8.755) | 113.067 (8.844) |
| `w3_ALL3_2` | `5/1/1` | `12.98 -> 14.30` | 120.886 (8.272) | 114.897 (8.703) | 111.177 (8.995) |
| `w3_A1` | `0/0/0` | `14.30 -> 13.74` | 105.915 (9.442) | 104.979 (9.526) | 104.791 (9.543) |

- **Shipped `ALL3` (W3):** **`d0` +15.85%** (`106.425 -> 123.298 tok/s`, `-1.286 ms/t`, strict), **`d8192` +9.82%** (`104.316 -> 114.557 tok/s`, `-0.857 ms/t`, strict), **`d32768` +3.33%** (`108.514 -> 112.122 tok/s`, `-0.297 ms/t`).

## 7. Real-Model 8K Per-Dispatch Censuses (`QWEN_FN_DECODE_DISPATCHES=1`, `--tg 8 -d 8192`)

Steady-state medians over 8 tokens at depth 8192 (0 overflow, load `32.05–43.79`):

| Arm | 1m Load | Dispatches | Med Kernel Sum (ms) | Med Span (ms) | Key Target Kernel Breakdown (ms/tok) |
| --- | --- | ---: | ---: | ---: | --- |
| `base` (`0/0/0`) | `35.49 -> 43.79` | 982 | 10.429 | 9.410 | `q8_lcpp` (170×) 3.409, `moe_q6k` (24×) 0.322, `split_merge` (10×) 0.242, `hc_inject` (66×) 0.207, `axpy` (26×) 0.081 |
| `q8m5` (`5/0/0`) | `43.79 -> 39.61` | 982 | **9.937** | 9.916 | **`nr1_nsg4` (130×) 2.792 + `nr1_nsg2_k512` (40×) 0.228 = 3.020 (-11.4%)** |
| `epi` (`0/1/0`) | `39.61 -> 36.99` | **896 (-86)** | 10.023 | **8.209** | `q8_out+hc` (38×) 0.550, `moe_q6k+axpy+hc` (24×) 0.343, `hc_inject` 66->4 (0.013), `axpy` 26->2 (0.007) |
| `mrg` (`0/0/1`) | `36.99 -> 35.30` | 982 | 10.038 | 10.038 | **`split_merge_d8` (10×) 0.202 (-16.5%)** |
| `all3` (**shipped**) | `35.30 -> 32.05` | **896 (-86)** | 10.117 | **8.553** | `nr1_nsg4` (92×) 2.546, `nr1_nsg2_k512` (40×) 0.231, `q8_out+hc` (38×) 0.558, `moe_q6k+axpy+hc` (24×) 0.344, **`split_merge_d8` (10×) 0.201 (-16.9%)** |

## 8. Rollback Knobs

- `QWEN_FN_Q8_0_M5_EXACT=0` (legacy `QWEN_MATVEC_Q8_0_LCPP=0` retains priority)
- `QWEN_FN_HC_INJECT_EPILOGUE_M5=0`
- `QWEN_FN_QSA_SPLIT_MERGE_M5=0`
