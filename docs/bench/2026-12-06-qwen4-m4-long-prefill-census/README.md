# Qwen4-35B-A3B M4 Max Long-Prompt Prefill Baseline & Selected-Chunk Census (8K–32K)

Long-prompt prefill baseline (`pp4096`, `pp8192`, `pp16384`, `pp32768`), representative 2048-token packed stage profiles (`0..2048`, `6144..8192`, `14336..16384`, `30720..32768`), and full per-kernel GPU attribution for `Qwen4-35B-A3B` (`UD-Q4_K_XL`, 2-shard `qwen4exp`) on Apple M4 Max at main `1f2f25f7a`. Measurement and analysis only; no kernel or default changed in this commit.

## Conditions & Provenance

- **Device:** Apple M4 Max, 128 GB unified memory, macOS 15 (no Metal 4 TensorOps).
- **Artifact:** `Qwen4-35B-A3B-UD-Q4_K_XL` (2 shards, 40 trunk layers: 30 GDN, 10 QSA; H=2048, QSA 16Q/2KV×256, GQA8, selection budget 2048, ratio 4; GDN 16K/32V×128; MoE 256E top-8 F=512).
- **Build:** release `qwen-bench` at `1f2f25f7a` (clean `status: "match"`, `metallib_sdk_version: "26.2"`, `Apple metal version 32023.864 (metalfe-32023.864)`).
- **Discipline:** separate processes under both the per-machine build lock and Metal lease; AC power, thermal warning / performance warning / CPU power status all `false` before and after every run.

## 1. Long-Prompt Prefill Baseline (`qwen-bench suite --pp 4096,8192,16384,32768 --runs 1 --seed 1`)

Two separate processes, default warmup per row, packed 2048-token chunks:

| Shape | Mean tok/s | Mean wall (ms) | ms/tok | Rep 1 tok/s (ms) | Rep 2 tok/s (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pp4096` | **1031.897** | 3973.76 | 0.9702 | 1066.103 (3842.03) | 997.691 (4105.48) |
| `pp8192` | **950.420** | 8620.66 | 1.0523 | 962.120 (8514.53) | 938.720 (8726.78) |
| `pp16384` | **847.773** | 19446.30 | 1.1869 | 781.075 (20976.23) | 914.471 (17916.37) |
| `pp32768` | **834.640** | 39372.78 | 1.2016 | 789.977 (41479.69) | 879.303 (37265.87) |

- Load brackets (1/5/15m): Rep 1 `7.71/7.52/6.86 → 1.84/5.21/6.03`; Rep 2 `1.84/5.21/6.03 → 1.19/3.64/5.26`.
- Incremental cost per additional 2048-token selected chunk (mean of both reps): `4K→8K` **`+2323.5 ms/chunk`**, `8K→16K` **`+2706.4 ms/chunk`** (`+2297.4 ms/chunk` in quieter Rep 2), `16K→32K` **`+2490.8 ms/chunk`** (`+2418.7 ms/chunk` in Rep 2).

## 2. Selected-Chunk Stage Profiles Across Depth (Dense vs 8K / 16K / 32K)

Exact 2048-token packed chunks on a 32,768-token real-token stream (`forced-ids-v3` cycled), checkpointed before each measured chunk to compare warm unprofiled GPU time, official stage-profiled GPU time (`execute_qwen4exp_text_packed_profiled_sync`, L5 GDN + L7 QSA detail), and full per-kernel dispatch timing (`dispatch_profile_begin`, 0 overflow across all 6,646 dispatches):

### Observer Acceptance & Chunk Totals

| Chunk range | Warm GPU (ms) | Profiled GPU (ms) | Prof / Warm | Raw coverage | Dispatches (ovf) | Isolated kernel sum (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0..2048` (dense) | **1505.21** | 1503.45 | 0.9988 | 1.000000 | 3,456 (0) | 1546.64 |
| `6144..8192` (8K) | **2133.92** | 2142.27 | 1.0039 | 1.000000 | 6,646 (0) | 2222.74 |
| `14336..16384` (16K) | **2262.79** | 2275.10 | 1.0054 | 1.000000 | 6,646 (0) | 2338.24 |
| `30720..32768` (32K) | **2376.27** | 2365.03 | 0.9953 | 1.000000 | 6,646 (0) | 2420.56 |

### Coarse Layer Group Sums (All 40 Layers, Profiled GPU ms)

| Chunk | Bootstrap (L0+L1+PLE) | Post-PLE GDN (28L) | QSA (10L) | QSA share of chunk | Tail | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0..2048` (dense) | 100.28 | 998.21 | **404.02** | 26.9% | 0.89 | 1503.40 |
| `6144..8192` (8K) | 104.33 | 1003.85 | **1033.16** | **48.2%** | 0.90 | 2142.24 |
| `14336..16384` (16K) | 100.97 | 1058.60 | **1114.61** | **49.0%** | 0.90 | 2275.08 |
| `30720..32768` (32K) | 90.68 | 1056.02 | **1217.36** | **51.5%** | 0.90 | 2364.97 |

### Representative Block Detail (L5 GDN & L7 QSA, ms/layer)

| Layer / Stage | d0 | 8K | 16K | 32K |
| --- | ---: | ---: | ---: | ---: |
| L5 `block.attention_hc` | 2.012 | 2.019 | 2.117 | 2.115 |
| L5 `block.mixer` (GDN) | 15.013 | 15.233 | 15.844 | 15.942 |
| L5 `block.mixer_bridge_attention_combine` | 0.725 | 0.724 | 0.733 | 0.733 |
| L5 `block.ffn_hc` | 2.014 | 2.015 | 2.114 | 2.089 |
| L5 `block.moe` (total) | 14.647 | 14.680 | 15.636 | 15.704 |
| └ `moe.router` | 0.366 | 0.367 | 0.395 | 0.392 |
| └ `moe.topk` | 0.119 | 0.120 | 0.128 | 0.130 |
| └ `moe.bucket` | 0.032 | 0.033 | 0.035 | 0.034 |
| └ `moe.routed_gate_up` | 8.228 | 8.263 | 8.799 | 8.746 |
| └ `moe.routed_down` | 4.502 | 4.494 | 4.737 | 4.920 |
| └ `moe.routed_reduce` | 0.290 | 0.292 | 0.291 | 0.291 |
| └ `moe.shared_tail` | 1.106 | 1.108 | 1.249 | 1.187 |
| L5 `block.moe_bridge_ffn_combine` | 0.749 | 0.760 | 0.772 | 0.776 |
| L7 `block.attention_hc` | 2.012 | 2.022 | 2.114 | 2.116 |
| **L7 `block.mixer` (QSA)** | **19.954** | **82.090** | **89.869** | **100.196** |
| L7 `block.moe` | 14.313 | 14.744 | 15.251 | 15.113 |

## 3. Exact Per-Kernel Attribution & Depth Scaling (Selected QSA vs Rest of Chunk)

Full-chunk isolated per-kernel GPU time across all 40 layers (0 overflow):

| Bucket / Kernel | Calls (32K) | d0 (ms) | 8K (ms) | 16K (ms) | 32K (ms) | 8K→32K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Selected QSA total** | **4,480** | **0.00** | **755.81** | **818.38** | **913.27** | **+157.46** |
| └ `qsa_attention_softmax_value_packed_gqa4_f16` (value) | 640 | 0.00 | **412.15** | **415.50** | **413.26** | +1.11 |
| └ `qsa_attention_logits_packed_gqa4_f16` (logits) | 640 | 0.00 | **256.34** | **260.52** | **260.26** | +3.92 |
| └ `qsa_index_scores_packed_4x128_f16` (index scores) | 630 | 0.00 | **40.66** | **85.55** | **170.78** | **+130.12** |
| └ `qsa_index_reuse8_f32` (last band only at 32K!) | 10 | 0.00 | 0.00 | 0.00 | **1.47** | +1.47 |
| └ `qsa_select_scan_f32` (top-512 selection) | 640 | 0.00 | 15.54 | 21.53 | **33.25** | **+17.71** |
| └ `qsa_reset_selected_controls_i32` | 640 | 0.00 | 11.97 | 17.08 | 15.11 | +3.14 |
| └ `qsa_norm_rope_packed_f32` (index Q) | 640 | 0.00 | 9.14 | 8.79 | 8.86 | -0.28 |
| └ `qsa_audit_selected_i32` | 640 | 0.00 | 5.79 | 5.43 | 5.71 | -0.08 |
| └ `qsa_expand_ids_packed_i32` | 640 | 0.00 | 4.23 | 4.00 | 4.58 | +0.36 |
| **Q8_0 mat-mats** (`kernel_mat_mat_q8_0_f32`, L34 domain) | 410 | 552.16 | 559.77 | 583.84 | 580.18 | +20.41 |
| **Routed experts** (Q4_K/Q5_K/Q6_K grouped + weighted_sum) | 120 | 539.06 | 547.75 | 567.22 | 558.44 | +10.69 |
| **GDN recurrence + prep** (excl. Q8_0) | 150 | 143.59 | 146.87 | 151.51 | 152.06 | +5.19 |
| **HC + router MMA + BF16 index/PLE + misc** | 886 | 311.83 | 212.54 | 217.29 | 216.61 | +4.07 |
| **Total isolated kernels** | **6,646** | **1546.64** | **2222.74** | **2338.24** | **2420.56** | **+197.82** |

## 4. Key Findings & Ranked In-Scope Selected-QSA Levers

Selected QSA is the **#1 cost in long-prompt prefill** (**34.0% / 35.0% / 37.7%** of isolated chunk time at 8K / 16K / 32K, putting the 10 QSA layers at **48.2%–51.5%** of every selected chunk), and drives **80% of the 8K→32K depth growth**:

1. **Selected value accumulation (`412–416 ms/chunk`, flat with depth — ~6.2 s on `pp32768`):**
   `kernel_qwen4exp_qsa_attention_softmax_value_packed_gqa4_f16` launches `grid = (2, 2, 32)` (GQA4, reading F16 `value_cache` **twice** per KV head across `2048` selected positions × `20,480` queries = `81.9 GB` logical value reads/chunk, plus 256× redundant per-slot reads of `token_ids` and `masses`). Because `head_dim = 256` lanes are completely independent, splitting along `head_dim` (not `slot`) with GQA8 reuse, `simd_broadcast` tile loading of `token_ids`/`masses`, and L2-friendly query-axis scheduling preserves **100% bitwise-identical F32 chronological accumulation order** while halving `value_cache` traffic and eliminating redundant metadata loads.
2. **Selected logits (`256–261 ms/chunk`, flat with depth — ~3.9 s on `pp32768`):**
   `kernel_qwen4exp_qsa_attention_logits_packed_gqa4_f16` reloads F32 queries from device memory on every slot and reads F16 `key_cache` twice per KV head. Exact-order query reuse across slots and/or GQA8 key reuse (`kernel_qwen4exp_qsa_logits_reuse4_f32` or a GQA8 exact twin) keeps bitwise-identical F32 dot/reduction order.
3. **Selected index scoring (`40.7 → 85.6 → 170.8 ms/chunk`, 66% of 8K→32K depth growth):**
   `kernel_qwen4exp_qsa_index_reuse8_f32` (exact SIMD query reuse, unchanged F32 reduction order) already exists in-repo and ran the deepest band at 32K in **`1.47 ms` for 10 calls (`0.147 ms/call`)** vs **`0.271 ms/call`** for `index_scores_packed_4x128_f16` (**1.84× faster**, bitwise exact), yet fired on only **10 of 640** calls at 32K and **0 of 640** at 8K/16K because `index_reuse.rs:69` gates on `end / ratio >= 8192`. Lowering that gate on M4 recovers **~19 / 40 / 78 ms/chunk** at 8K / 16K / 32K bitwise.
4. **Out-of-scope dominance reported for sibling lanes:** `kernel_mat_mat_q8_0_f32` (`552–584 ms/chunk`, 24–26%, L34 domain) and routed experts (`539–567 ms/chunk`, 23–25%).
