# Qwen4-35B-A3B M4 Packed Prefill: GDN Mixers and HC Read/Combine

## Scope and Provenance

- **Device:** Apple M4 Max, 128 GB unified memory, macOS 15, MSL SDK 26.2 (`metalfe-32023.864`), no Metal 4 TensorOps.
- **Artifact:** `Qwen4-35B-A3B` `UD-Q4_K_XL`, both GGUF shards (`qwen4exp`, H=2048, HC 4x256, GDN 16K/32V x 128, inner 4096, conv 8192, Q8_0 dense/HC projections, F32 `ssm_alpha`/`ssm_beta`/`hc_*_inject`).
- **Base:** `02ebe78a5`. Candidate build: `eff8b6a4c` (clean `status: "match"`, single release binary with independent runtime switches `QWEN_FN_M4_GDN_CONTROLS_MMA` and `QWEN_FN_M4_HC_INJECT_TAIL`).
- **Discipline:** All timing runs used `qwen-bench suite -m MODEL --pp 512,2048,4096 --runs 1 --seed 1` in separate processes under both the machine build lock and Metal lease at `nice -n 0`; AC power, `powermode_ac=2`, no recorded thermal/performance/CPU-power warning in JSON power snapshots. All completed samples are retained below, including thermally drifted windows. No routed-expert, decode, batched-decode, selected-QSA, or Flash-Next routes were changed.

## Per-Kernel GDN & HC Breakdown (M4 Max, Synthetic Qwen4 Geometry)

Isolated single-encoder GPU timestamps (median of 5 timed reps after 2 warmups) at M=512, M=2045 (selected-chunk width in `pp4096`), and M=2048:

| Stage / Kernel | Shape / Dtype | M=512 (ms) | M=2045 (ms) | M=2048 (ms) | Full chunk @2048 | Classification |
|---|---|---:|---:|---:|---:|---|
| `gdn.qkv` (`kernel_mat_mat_q8_0_f32`) | Q8_0 2048→8192 | 1.9147 | 5.0120 | 5.0070 | 150.21 ms (30L) | Structural (64x32x32 SIMD MMA) |
| `gdn.gate` (`kernel_mat_mat_q8_0_f32`) | Q8_0 2048→4096 | 0.6535 | 2.5272 | 2.5232 | 75.70 ms (30L) | Structural |
| `gdn.output` (`kernel_mat_mat_q8_0_f32`) | Q8_0 4096→2048 | 0.6685 | 2.5629 | 2.5594 | 76.78 ms (30L) | Structural |
| `gdn.recurrence` (`kernel_gdn_step_decay_packed_nsg4_f32`) | F32 32V/16K/128 | 0.7368 | 3.6349 | 3.6052 | 108.16 ms (30L) | Structural on M4 (chunked requires TensorOps) |
| `gdn.prep` (`kernel_gdn_prep_packed_f32`) | F32 conv 8192 | 0.1711 | 0.8460 | 0.8548 | 25.64 ms (30L) | Structural |
| `gdn.beta` (`kernel_mat_mat_f32_f32` → `small_f32_mma`) | F32 2048→32 | 0.1643 → **0.0524** | 0.6078 | 0.6094 → **0.0652** | 18.28 → **1.96 ms** | **Missed gate** (`(2560,48)` literal) |
| `gdn.alpha` (`kernel_mat_mat_f32_f32` → `small_f32_mma`) | F32 2048→32 | 0.1641 → **0.0527** | 0.6068 | 0.6072 → **0.0648** | 18.22 → **1.94 ms** | **Missed gate** (`(2560,48)` literal) |
| `gdn.gate_norm` (`gdn_rmsnorm_sigmoid_hd128_r4_f32`) | F32 32x128 | 0.0226 | 0.1886 | 0.1788 | 5.36 ms (30L) | Structural (already `hd128_r4`) |
| `gdn.l2_norm` (`l2_norm_pair_hd128_r4_f32`) | F32 16x128 | 0.0156 | 0.1014 | 0.0972 | 2.92 ms (30L) | Structural (already `hd128_r4`) |
| `gdn.decay_chain` + `beta_sigmoid` | F32 32 | 0.0052 | 0.0059 | 0.0058 | 0.17 ms (30L) | Negligible |
| **GDN 1L incumbent sum (30L)** | — | **4.5165 (135.5)** | **16.0934 (482.8)** | **16.0479 (481.4)** | **481.44 ms** | **-32.6 ms recoverable @2048** |
| `hc.down` (`kernel_mat_mat_q8_0_f32`) | Q8_0 8192→256 | 0.2804 | 0.7570 | 0.7565 | 60.52 ms (80x) | Structural (beats `r2c4k64` 0.8840 ms) |
| `hc.up` (`kernel_mat_mat_q8_0_f32`) | Q8_0 256→8192 | 0.1683 | 0.6415 | 0.6363 | 50.90 ms (80x) | Structural (beats `r2c4k64` 0.8343 ms) |
| `hc.norm_packed` (`ple_grouped_rms_norm_packed_f32`) | F32 4x2048 | 0.0592 | 0.2784 | 0.2749 | 21.99 ms (80x) | Structural |
| `hc.gated_mean_packed` | F32 4x2048 | 0.0368 | 0.2645 | 0.2589 | 20.71 ms (80x) | Structural |
| `hc.low_silu` | F32 256 | 0.0030 | 0.0076 | 0.0076 | 0.61 ms (80x) | Negligible |
| **HC read 1x incumbent sum (80x)** | — | **0.5477 (43.8)** | **1.9490 (155.9)** | **1.9342 (154.7)** | **154.74 ms** | **0 missed gates (`hc_device` is M5 BF16 TensorOps)** |
| `hc.inject_proj` (`mat_mat_f32` / `small_f32_mma`) | F32 8192→4 | 0.1579 (MMA) | 0.6826 (scalar) | 0.2505 (MMA) | 20.04 ms (54.6 @2045) | **Missed gate on ragged M** (`m%128==0`) |
| `hc.inject_add_packed` | F32 4x2048 | 0.1067 | 0.4041 | 0.4047 | 32.38 ms (80x) | Structural |

*(Alternative `hc.inject_dot4` measured 0.0589 / 0.1464 / 0.1460 ms in isolation, but was rejected on v4 quality below.)*

**Structural accounting at M=2048:** 93.2% of GDN mixer time (Q8_0 projections 62.9%, serial recurrence 22.5%, conv/prep + norms 7.8%) and 100% of HC read time (`154.74 ms`, 80x) have no missed M4 Flash-Next gate. `qwen4exp_metal/hc_device.rs` is BF16 + TensorOps only, `metal/gdn_chunked.rs` requires TensorOps, and `qwen4exp_hc_read.rs` / `qwen4exp_hc_up.rs` / `qwen4exp_gdn/controls.rs` are decode/batch only.

## Exactness and Quality (`frontier_quality` on v3 and v4)

All teacher-forced next-token rows (4,308 on v3, 3,941 on v4, including the final 64 causal singleton rows) compared against the preceding packed route via `qwen4_prefill_*_quality`. Bounds for nonexact routes: `|dNLL| <= 0.005`, `mean KL <= 0.01`.

| Lever | Commit | Corpus | Targets | Bitwise rows | signed dNLL | mean KL | Verdict |
|---|---|---|---:|---:|---:|---:|---|
| `hc_dot` (rejected) | `c0119e473` (removed `9bd434e91`) | v3 | 4308 | 0 | +0.001586590 | 0.008510122 | pass |
| `hc_dot` (rejected) | `c0119e473` (removed `9bd434e91`) | v4 | 3941 | 0 | **+0.037585693** | **0.181158274** | **FAIL (removed)** |
| `gdn_controls_mma` | `fe6df8f2f` | v3 | 4308 | **4308** | **0** | **0** | **bitwise exact** |
| `gdn_controls_mma` | `fe6df8f2f` | v4 | 3941 | **3941** | **0** | **0** | **bitwise exact** |
| `hc_inject_tail` (on top of GDN controls) | `eff8b6a4c` | v3 | 4308 | **4308** | **0** | **0** | **bitwise exact** |
| `hc_inject_tail` (on top of GDN controls) | `eff8b6a4c` | v4 | 3941 | **3941** | **0** | **0** | **bitwise exact** |

- **Negative result (`hc_dot`):** `kernel_qwen4exp_hc_inject_dot4_f32` / `_tail` passed all F64 operator/tail/offset-guard tests (`max_abs = 1.99e-6`, 5.5x lower RMS error than scalar `mat_mat_f32`), but its 32-lane strided `simd_sum` changes F32 reduction order across 80 HC injections and perturbs Qwen4's v4 distribution (`4.859566 → 4.897152`), mirroring the earlier decode HC reduction-order rejection. Removed completely in `9bd434e91`; no timing claim made.
- **Qualified levers:** `kernel_qwen4exp_small_f32_mma_k128_s4` (untouched) and its partial-M companion `kernel_qwen4exp_small_f32_mma_k128_s4_tail` preserve linear K-order F32 accumulation, yielding bitwise-identical logits across all 4,308 v3 and 3,941 v4 rows (mean NLL `1.8308641616` / `4.8595658178`). Flash-Next's `(2560, 48)` and `(10240, 4)` routes and Apple10 devices are unchanged.
- **Unit & tripwire checks (`eff8b6a4c`):** `qwen4exp_prefill_tensor::` 10 passed / 0 failed (F64, partial tiles `513`/`544`/`1827`/`2045`/`2047`, offset guards, alias/concurrent/shape/Flash-Next/rollback rejection); `comparison_tripwire` 10 passed / 0 failed; `cargo fmt --check` and `git diff --check` clean.

## Every A-B-B-A Timing Sample (tok/s; wall ms in parentheses)

| Window | Width | A1 | B2 | B3 | A4 | mean B/A (d ms) | Load 1/5/15 (A1 → A4) |
|---|---:|---:|---:|---:|---:|---:|---|
| `gdn_controls` | `pp512` | 1187.03 (431.3) | 1193.02 (429.2) | 1202.12 (425.9) | 1209.87 (423.2) | 0.9993x (+0.3) | 8.98/7.09/6.93 → 6.14/6.58/6.75 |
| `gdn_controls` | `pp2048` | 1301.95 (1573.0) | 1325.22 (1545.4) | 1335.55 (1533.4) | 1333.42 (1535.9) | 1.0096x (-15.0) | (falling load drift) |
| `gdn_controls` | `pp4096` | 1079.53 (3794.2) | 1100.65 (3721.4) | 1116.56 (3668.4) | 1114.87 (3674.0) | 1.0104x (-39.2) | |
| `gdn_controls_repeat` | `pp512` | 1156.06 (442.9) | 1151.38 (444.7) | 1168.64 (438.1) | 1083.94 (472.4) | 1.0357x (-16.2) | 3.93/4.55/5.60 → 3.76/4.44/5.49 |
| `gdn_controls_repeat` | `pp2048` | 1245.92 (1643.8) | 1258.29 (1627.6) | 1216.36 (1683.7) | 1064.18 (1924.5) | 1.0712x (-128.5) | (late thermal drift on A4) |
| `gdn_controls_repeat` | `pp4096` | 1027.55 (3986.2) | 1019.33 (4018.3) | 958.05 (4275.4) | 855.08 (4790.2) | 1.0503x (-241.3) | |
| `hc_tail` | `pp512` | 1233.24 (415.2) | 1084.51 (472.1) | 1220.29 (419.6) | 1216.45 (420.9) | 0.9409x (+27.8) | 6.14/6.58/6.75 → 4.39/6.06/6.54 |
| `hc_tail` | `pp2048` | 1384.15 (1479.6) | 1297.05 (1579.0) | 1365.38 (1499.9) | 1358.33 (1507.7) | 0.9708x (+45.8) | (B2 transient spike; inactive at 512/2048) |
| `hc_tail` | `pp4096` | 1081.55 (3787.2) | 1078.45 (3798.0) | 1076.76 (3804.0) | 1091.35 (3753.1) | 0.9919x (+30.9) | |
| `hc_tail_repeat` | `pp512` | 929.62 (550.8) | 842.26 (607.9) | 994.93 (514.6) | 1045.91 (489.5) | 0.9300x (+41.1) | 3.76/4.44/5.49 → 4.21/4.43/5.40 |
| `hc_tail_repeat` | `pp2048` | 918.80 (2229.0) | 914.18 (2240.3) | 978.32 (2093.4) | 1037.19 (1974.6) | 0.9675x (+65.0) | (thermal recovery across window) |
| `hc_tail_repeat` | `pp4096` | 732.14 (5594.6) | 822.55 (4979.7) | 880.90 (4649.8) | 902.33 (4539.4) | 1.0422x (-252.3) | |
| **`combined`** | **`pp512`** | **1203.67 (425.4)** | **1211.82 (422.5)** | **1224.48 (418.1)** | **1202.05 (425.9)** | **1.0127x (-5.3)** | **4.39/6.06/6.54 → 3.53/5.56/6.33** |
| **`combined`** | **`pp2048`** | **1337.17 (1531.6)** | **1361.19 (1504.6)** | **1359.46 (1506.5)** | **1334.07 (1535.1)** | **1.0185x (-27.8)** | **(quiet; A1 vs A4 within 0.5/3.5/0.9 ms)** |
| **`combined`** | **`pp4096`** | **1065.14 (3845.5)** | **1090.30 (3756.8)** | **1087.17 (3767.6)** | **1065.38 (3844.6)** | **1.0220x (-82.9)** | |

## Stage Profiles (`QWEN4EXP_PACKED_PREFILL_PROFILE=1`, GPU ms)

| Profile | Flags (`gdn,hc_tail`) | First / Warm / Profile GPU | Observer GPU/wall ratio, accepted? | L5 HC read (attn/ffn) | L5 GDN mixer | L5 HC combine (attn/ffn) | L7 QSA mixer |
|---|---|---:|---|---:|---:|---:|---:|
| `base-512` (`02ebe78a5`) | default | 447.40 / 435.60 / 436.07 | 1.0011 / 1.0025, **true** | 0.556 / 0.554 | 3.956 | 0.363 / 0.357 | 3.548 |
| `base-2048` (`02ebe78a5`) | default | 1534.15 / 1617.07 / 1588.88 | 0.9826 / 0.9825, false | 2.124 / 2.123 | 16.885 | 0.742 / 0.779 | 21.063 |
| `512-A` | `0,0` | 450.31 / 436.05 / 436.91 | 1.0020 / 1.0034, **true** | 0.556 / 0.554 | **3.977** | 0.362 / 0.360 | 3.547 |
| `512-B` | `1,1` | 441.59 / 430.01 / 430.23 | 1.0005 / 1.0033, **true** | 0.556 / 0.556 | **3.742** | 0.373 / 0.368 | 3.550 |
| `2048-A` | `0,0` | 1535.51 / 1524.90 / 1585.21 | 1.0396 / 1.0396, false | 2.033 / 2.021 | 16.136 | 0.729 / 0.752 | 19.894 |
| `2048-B` | `1,1` | 1503.67 / 1494.76 / 1496.03 | 1.0009 / 1.0012, **true** | 2.020 / 2.025 | **15.143** | 0.731 / 0.756 | 19.929 |
| `2048r-A` | `0,0` | 1538.18 / 1531.35 / 1563.20 | 1.0208 / 1.0203, false | 2.069 / 2.036 | 16.244 | 0.741 / 0.776 | 20.278 |
| `2048r-B` | `1,1` | 1546.15 / 1574.30 / 1607.61 | 1.0212 / 1.0214, false | 2.120 / 2.144 | 15.980 | 0.740 / 0.782 | 21.014 |
| `2045-A` | `0,0` | 1730.68 / 1722.16 / 1728.02 | 1.0034 / 1.0034, **true** | 2.028 / 2.024 | 16.104 | **1.156 / 1.166** | 21.694 |
| `2045-M` | `1,0` | 1715.06 / 1727.23 / 1747.82 | 1.0119 / 1.0123, **true** | 2.128 / 2.029 | **15.627** | **1.200 / 1.200** | 22.285 |
| `2045-B` | `1,1` | 1706.86 / 1729.24 / 1740.18 | 1.0063 / 1.0068, **true** | 2.126 / 2.136 | 15.979 | **0.743 / 0.764** | 22.657 |

*(In `2045-A/M/B`, gradual GPU clock drift raised baseline non-target stages by ~4.4%, e.g. L7 QSA 21.694 → 22.657 ms, while L5 HC combine still dropped 1.156/1.166 → 0.743/0.764 ms, -0.815 ms/layer = ~-32.6 ms across 40 layers.)*

## Decision and Rollback

Retain both bitwise-exact levers (`fe6df8f2f` and `eff8b6a4c`), default on, with independent rollbacks `QWEN_FN_M4_GDN_CONTROLS_MMA=0` and `QWEN_FN_M4_HC_INJECT_TAIL=0` (both also respect `QWEN_FN_PREFILL_F32_MMA=0`, `QWEN_FN_SHORT_SMALL_F32=0`, and `QWEN_FN_SMALL_F32_TILES=0`). In the quiet combined ABBA window (`A1` vs `A4` within 0.5/3.5/0.9 ms), every B sample beats both A samples: **1202.86→1218.15** (`1.0127x`, `-5.3 ms`) at `pp512`, **1335.62→1360.33** (`1.0185x`, `-27.8 ms`) at `pp2048`, and **1065.26→1088.74** (`1.0220x`, `-82.9 ms`) at `pp4096`, reconciling cleanly with the per-kernel and accepted stage profiles. Remaining GDN mixer and HC read cost on M4 is structural (`kernel_mat_mat_q8_0_f32` and serial `kernel_gdn_step_decay_packed_nsg4_f32`).
