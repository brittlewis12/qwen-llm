# Qwen4-35B-A3B M5 Ultra Singleton Decode Baseline & 8K Per-Dispatch Census

First M5 Ultra singleton decode baseline (`tg128` at depth 0, 8K, 32K), 8K per-dispatch census (`QWEN_FN_DECODE_DISPATCHES=1`), M5 byte floor, gap attribution, and audit of M5-only / Qwen4-missed decode routes for `Qwen4-35B-A3B` (`UD-Q4_K_XL`, 2-shard `qwen4exp`) at main `0a23c9924` (post L20 decode gates, L24 M4 Q8 tiles, L25 A3B Q6_K down fusion, L27 M4 decode structure, L28 Q8 HC decode fusion). Measurement and analysis only; no kernel or default changed in this commit.

## Conditions & Provenance

- **Device:** Apple M5 Ultra, 256 GB unified memory, Metal 4 TensorOps (`Apple10` + `Metal4`).
- **Artifact:** `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (24,719,106,144 B) + `00002-of-00002.gguf` (11,520,258,240 B PLE IQ4_NL table); 40 trunk layers (30 GDN, 10 QSA) + 1 in-file MTP block (set aside); H=2048, HC 4×256, QSA 16Q/2KV×256, GDN 16K/32V×128 (inner 4096), MoE 256 experts top-8 F=512 (16L Q4_K/Q5_K, 8L Q4_K/Q6_K, 16L Q5_K/Q6_K), shared expert Q8_0 F=512, dense projections Q8_0, router F32, QSA indexer & PLE projections BF16, LM head Q6_K.
- **Build:** release `qwen-bench` at `0a23c9924` (clean `status: "match"`, `metallib_sdk_version: "27.2"`, `Apple metal version 32023.922 (metalfe-32023.922.4)`).
- **Execution mode:** defaults (`gpu_token_loop = true`, `causal_executor = true`, `forward_token+logits_copy`). Each sample ran in a separate process under both the per-machine build lock and Metal process lease; AC power, thermal warning / performance warning / CPU power status all `false` before and after every run. The M5 is a shared machine under unrelated background CPU load (~21–51 load average); 1/5/15m load is recorded beside every sample.

## 1. M5 Singleton Decode Baseline (`qwen-bench suite --tg 128 --depth 0,8192,32768 --runs 1 --seed 1`)

Three separate processes, default warmup per row, untimed packed prefix fills:

| Rep | d0 tok/s (ms/tok) | d8192 tok/s (ms/tok) | d32768 tok/s (ms/tok) | 1/5/15m load start → end |
| ---: | ---: | ---: | ---: | --- |
| 1 | 92.086 (10.859) | 89.118 (11.221) | 92.340 (10.830) | 28.74/26.50/28.24 → 21.66/24.84/27.46 |
| 2 | 99.402 (10.060) | 93.378 (10.709) | 87.779 (11.392) | 21.66/24.84/27.46 → 21.75/24.07/26.97 |
| 3 | 90.183 (11.089) | 89.465 (11.178) | 85.733 (11.664) | 21.75/24.07/26.97 → 38.67/27.86/28.11 |
| **Mean (sd)** | **93.890 (4.867)** / **10.669 ms** | **90.654 (2.366)** / **11.036 ms** | **88.617 (3.382)** / **11.295 ms** | — |

Observations:
- Depth scaling is flat: **+0.367 ms/tok** from d0 to d8192 (`10.669 → 11.036 ms/tok`) and **+0.259 ms/tok** from d8192 to d32768 (`11.036 → 11.295 ms/tok`).
- Host load spikes (rep 3 climbed to 38.7 load average during d32768) introduce ~2–5% run-to-run jitter on host-wall `forward_token+logits_copy`, making separate-process interleaved A-B-B-A essential for every gate evaluation.

## 2. Active Byte Floor (8K Decode)

Using the exact GGUF active payload accounting from the M4 baseline packet (`docs/bench/2026-12-05-qwen4-m4-baseline/README.md`):
- **Raw GGUF active weights:** `3,105.668 MB` (`2.892 GiB`).
- **Resident active weights** (including `+19.251 MB` Q8_0→F32 promotion for `ssm_alpha`/`ssm_beta`/`hc_*_inject`): `3,124.919 MB` (`2.910 GiB`).
- **Persistent state at 8K (R+W):** `179.110 MB` (GDN state 125.83 + GDN/PLE conv 6.09 + QSA index 5.24 + QSA KV 2048 tok 41.94).
- **Total active payload (8K):** **`3,304.029 MB` (`3.077 GiB`)**.

M5 Ultra roofline anchors:
- **Live measured M5 streaming anchor** (from `kernel_mat_vec_q6_K_f32` LM head inside this census: `417.178 MB / 0.41640 ms = 1,001.9 GB/s`):
  - Raw GGUF weights only: `3.1057 GB / 1,001.9 GB/s = 3.100 ms/tok` (**322.6 tok/s**).
  - Resident weights + 8K state: `3.3040 GB / 1,001.9 GB/s = 3.298 ms/tok` (**303.2 tok/s**).
- **Calibrated M5 Ultra warm streaming roof** (`1,184.33 GB/s` from the 2026-11-06 Flash-Next M5 decode census):
  - Raw GGUF weights only: `2.622 ms/tok` (**381.3 tok/s**).
  - Resident weights + 8K state: `2.790 ms/tok` (**358.5 tok/s**).
- Current M5 `tg128@d8192` (**11.036 ms/tok**, **90.654 tok/s**) achieves **299.4 GB/s** effective active-payload bandwidth (**29.9%** of the live 1,002 GB/s LM-head anchor; **25.3%** of the 1,184 GB/s streaming roof). Gap to the live 1,002 GB/s byte floor: **`7.738 ms/tok`** (`8.246 ms/tok` to 1,184 GB/s).

## 3. Decode Per-Dispatch Census at Depth 8K (`QWEN_FN_DECODE_DISPATCHES=1`)

Measured via `QWEN_FN_DECODE_DISPATCHES=1 qwen-bench suite --tg 8 --depth 8192 --runs 1 --seed 1` (load 38.67/27.86/28.11 → 42.90/29.10/28.55; 8 timed tokens after warmup covering two 4-token QSA publication periods: 6 ordinary tokens at 1,172 dispatches + 2 publication tokens at 1,182 dispatches = **`1,174.50` dispatches/tok**, **0 overflow**).

### Reconciliation to Wall Time

| Quantity | ms/tok | Notes |
| --- | ---: | --- |
| Sum of isolated kernel GPU times (`kernel_ns`) | **12.189** | 1,174.50 dispatches, each in its own sampled encoder |
| Instrumented GPU span (`last_end - first_start`) | **15.061** | Includes +2.872 ms inter-encoder profiling gap |
| Instrumented wall time (`tg8@d8192`) | **27.028** | Includes +11.967 ms dispatch-profiling host/encoder overhead |
| **Uninstrumented wall time (`tg128@d8192`)** | **11.036** | Causal executor hides ~1.15+ ms of isolated kernel sum net of host encode/submit/`logits.to_vec()` |
| Live 1,002 GB/s active-payload floor (weights + 8K state) | **3.298** | Gap to live byte floor: **7.738 ms/tok** (8.246 ms to 1,184 GB/s roof) |

*(Depth-0 census comparison from `census_0`, load 42.90/29.10/28.55 → 50.52/30.91/29.19: `1,150.75` dispatches/tok, `11.482 ms` isolated kernel sum vs `10.669 ms` uninstrumented `tg128@d0` wall.)*

### Role Breakdown (Exact Measured Buckets, 8K)

Every one of the 40 active kernels is accounted for without overlap (`1,174.50` calls, `12.1892 ms` exact reconciliation):

| Role | Calls/tok | Iso GPU (ms) | % of 8K wall | Active payload (MB) | Achieved GB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared-grid Q8_0 projections (GDN qkv/out, QSA q/out, Shared down) | 120.0 | **2.237** | 20.27% | 1114.11 | 498.0 |
| GDN recurrence + controls + `attn_gate` (excl. qkv/out) | 240.0 | **2.151** | 19.49% | 418.78 | 194.7 |
| HC (fused down+SiLU+inject, exact up-mix, rms_norm, inject, ffn_epilogue) | 326.0 | **2.006** | 18.17% | 374.11 | 186.5 |
| QSA (split attn + select + norm/rope/pool + K/V, excl. Q/O Q8_0 & BF16 idx) | 142.5 | **1.956** | 17.73% | 69.47 | 35.5 |
| Routed experts (Q4_K/Q5_K native + Q6_K fused down + weighted_sum) | 122.0 | **1.862** | 16.87% | 668.47 | 359.0 |
| Router + top-k (F32 router + guarded SIMD top-k) | 80.0 | **0.641** | 5.81% | 83.89 | 130.8 |
| Shared expert (`shared_swiglu_q8_0` + `dot_sigmoid` + `axpy`, excl. down) | 106.0 | **0.601** | 5.45% | 89.46 | 148.7 |
| LM head (`mat_vec_q6_K_f32`) | 1.0 | **0.416** | 3.77% | 417.18 | **1001.9** |
| BF16 projections (QSA indexer Q/K 20× + PLE K/V 2×) | 22.0 | **0.246** | 2.23% | 68.16 | 276.8 |
| Other (`copy_offset` 11×, `get_rows` 2×, PLE gate/conv 2×) | 15.0 | **0.071** | 0.65% | 0.27 | 3.8 |
| **Total isolated kernels** | **1174.5** | **12.189** | **110.45%** | **3303.90** | **271.1** |

#### Exact `kernel_mat_vec_q8_0_f32_lcpp` Grid Breakdown (170 calls, `3.3021 ms`, `1,403.77 MB` = `425.1 GB/s`)

| Grid (`thr=128`) | Calls/tok | Iso GPU (ms) | us/call | Payload (MB) | GB/s | Tensors included |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `(4096, 1, 1)` | 40 | **1.323** | 33.07 | 713.03 | 539.1 | 30 GDN `attn_qkv` (`2048×8192`) + 10 QSA `attn_q` (`2048×8192`) |
| `(1024, 1, 1)` | 80 | **0.914** | 11.43 | 401.08 | 438.7 | 30 GDN `ssm_out` (`4096×2048`) + 10 QSA `attn_output` (`4096×2048`) + 40 Shared down (`512×2048`) |
| `(2048, 1, 1)` | 30 | **0.839** | 27.97 | 267.39 | **318.7** | 30 GDN `attn_gate` (`2048×4096`) |
| `(256, 1, 1)` | 20 | **0.226** | 11.30 | 22.28 | 98.6 | 10 QSA `attn_k` (`2048×512`) + 10 QSA `attn_v` (`2048×512`) |

#### Routed Experts + Router + Top-k Breakdown (202 calls, `2.5036 ms`, `752.36 MB` — Out of L31 Scope, Reported for L30)

| Kernel & Role | Grid | Calls/tok | Iso GPU (ms) | us/call | Payload (MB) | GB/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `kernel_expert_native_q4_K_f32` (24L gate + up, 2-pass) | `(128, 8, 1)` | 48 | 0.662 | 13.79 | 226.49 | 342.3 |
| `kernel_expert_native_q5_K_f32_split` (16L gate + up, 2-pass) | `(128, 8, 1)` | 32 | 0.495 | 15.46 | 184.55 | 373.1 |
| `kernel_moe_down_weighted_sum_q6_K_f32` (24L fused down) | `(512, 1, 1)` | 24 | 0.395 | 16.47 | 165.15 | 417.9 |
| `kernel_expert_native_q5_K_f32_split` (16L down) | `(512, 8, 1)` | 16 | 0.301 | 18.80 | 92.28 | 306.8 |
| `kernel_moe_weighted_sum_f32` (2L bootstrap reduce; 14L in `ffn_epilogue`) | — | 2 | 0.010 | 4.89 | — | — |
| `kernel_mat_vec_f32_f32_lcpp_r2` (40L router) | `(128, 1, 1)` | 40 | 0.336 | 8.41 | 83.89 | 249.4 |
| `kernel_qwen4exp_topk_guarded_simd_f32` (40L top-k) | `(1, 1, 1)` | 40 | 0.305 | 7.63 | — | — |
| **Subtotal MoE routed + router + top-k** | — | **202** | **2.504** | — | **752.36** | **300.5** |

### Complete Per-Kernel Census (All 40 Kernels at 8K)

| # | Kernel | Calls/tok | Iso GPU (ms) | us/call | % of 8K wall |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `kernel_mat_vec_q8_0_f32_lcpp` | 170.00 | 3.3021 | 19.42 | 29.92% |
| 2 | `kernel_expert_native_q5_K_f32_split` | 48.00 | 0.7955 | 16.57 | 7.21% |
| 3 | `kernel_expert_native_q4_K_f32` | 48.00 | 0.6617 | 13.79 | 6.00% |
| 4 | `kernel_qwen4exp_hc_down_silu_inject_q8_k8192` | 80.00 | 0.6595 | 8.24 | 5.98% |
| 5 | `kernel_qwen4exp_hc_up_mix_q8_exact_k256` | 81.00 | 0.6204 | 7.66 | 5.62% |
| 6 | `kernel_mat_vec_f32_f32_lcpp_r2` | 70.00 | 0.5734 | 8.19 | 5.20% |
| 7 | `kernel_mat_vec_q6_K_f32` | 1.00 | 0.4164 | 416.40 | 3.77% |
| 8 | `kernel_qwen4exp_hc_rms_norm_f32` | 84.00 | 0.4158 | 4.95 | 3.77% |
| 9 | `kernel_moe_down_weighted_sum_q6_K_f32` | 24.00 | 0.3952 | 16.47 | 3.58% |
| 10 | `kernel_shared_swiglu_q8_0_f32_lcpp` | 40.00 | 0.3350 | 8.38 | 3.04% |
| 11 | `kernel_mat_vec_f32_f32_sigmoid` | 30.00 | 0.3201 | 10.67 | 2.90% |
| 12 | `kernel_qwen4exp_topk_guarded_simd_f32` | 40.00 | 0.3051 | 7.63 | 2.76% |
| 13 | `kernel_qwen4exp_qsa_norm_rope_f32` | 20.00 | 0.2580 | 12.90 | 2.34% |
| 14 | `kernel_qwen4exp_qsa_split_merge_f32` | 10.00 | 0.2490 | 24.90 | 2.26% |
| 15 | `kernel_gdn_step_decay_f32` | 30.00 | 0.2484 | 8.28 | 2.25% |
| 16 | `kernel_mat_vec_bf16_f32_tg` | 22.00 | 0.2463 | 11.19 | 2.23% |
| 17 | `kernel_qwen4exp_qsa_select_scan_f32` | 10.00 | 0.2236 | 22.36 | 2.03% |
| 18 | `kernel_qwen4exp_hc_inject_f32` | 66.00 | 0.2174 | 3.29 | 1.97% |
| 19 | `kernel_qwen4exp_qsa_attention_logits_f16` | 10.00 | 0.2102 | 21.02 | 1.90% |
| 20 | `kernel_qwen4exp_qsa_split_f16` | 10.00 | 0.2047 | 20.47 | 1.85% |
| 21 | `kernel_dot_sigmoid_tg_f32` | 40.00 | 0.1757 | 4.39 | 1.59% |
| 22 | `kernel_qwen4exp_qsa_qgate_norm_rope_f32` | 10.00 | 0.1637 | 16.37 | 1.48% |
| 23 | `kernel_qwen4exp_gdn_rmsnorm_sigmoid_hd128_r4_f32` | 30.00 | 0.1545 | 5.15 | 1.40% |
| 24 | `kernel_l2_norm_pair_hd128_r4_f32` | 30.00 | 0.1343 | 4.48 | 1.22% |
| 25 | `kernel_ssm_conv_silu_f32` | 30.00 | 0.1115 | 3.72 | 1.01% |
| 26 | `kernel_gdn_decay_chain_f32` | 30.00 | 0.1061 | 3.54 | 0.96% |
| 27 | `kernel_qwen4exp_qsa_pool_publish_parallel_f16` | 2.50 | 0.1025 | 41.01 | 0.93% |
| 28 | `kernel_qwen4exp_qsa_expand_ids_par_i32` | 10.00 | 0.0909 | 9.09 | 0.82% |
| 29 | `kernel_axpy_scalar_f32` | 26.00 | 0.0907 | 3.49 | 0.82% |
| 30 | `kernel_qwen4exp_ffn_epilogue_f32` | 14.00 | 0.0840 | 6.00 | 0.76% |
| 31 | `kernel_qwen4exp_qsa_index_scores_4x128_f16` | 10.00 | 0.0743 | 7.43 | 0.67% |
| 32 | `kernel_qwen4exp_qsa_split_softmax_f32` | 10.00 | 0.0665 | 6.65 | 0.60% |
| 33 | `kernel_qwen4exp_qsa_publish_kv_f16` | 10.00 | 0.0496 | 4.96 | 0.45% |
| 34 | `kernel_copy_offset_f32` | 11.00 | 0.0411 | 3.74 | 0.37% |
| 35 | `kernel_qwen4exp_qsa_write_pending_f32` | 10.00 | 0.0375 | 3.75 | 0.34% |
| 36 | `kernel_get_rows_iq4_nl_f32` | 2.00 | 0.0155 | 7.76 | 0.14% |
| 37 | `kernel_moe_weighted_sum_f32` | 2.00 | 0.0098 | 4.89 | 0.09% |
| 38 | `kernel_qwen4exp_hc_down_silu_q8_k8192` | 1.00 | 0.0084 | 8.39 | 0.08% |
| 39 | `kernel_qwen4exp_ple_gate_f32` | 1.00 | 0.0076 | 7.59 | 0.07% |
| 40 | `kernel_qwen4exp_ple_conv_epilogue_f32` | 1.00 | 0.0072 | 7.20 | 0.07% |

## 4. Gap Attribution & Audit of Missed Decode Routes on M5

Gap to live 1,002 GB/s byte floor: **`7.738 ms/tok`** (`11.036 ms` wall vs `3.298 ms` floor). Isolating each bucket's excess above `payload / 1,001.9 GB/s`:
- **Q8_0 projections:** `3.302 ms` iso vs `1.401 ms` floor (`~1.90 ms` excess; `attn_gate` at 319 GB/s, `attn_qkv`/`attn_q` at 539 GB/s, `ssm_out`/`attn_out`/`shared_down` at 439 GB/s).
- **QSA:** `1.956 ms` iso vs `0.069 ms` floor (`~1.89 ms` excess; unfused prep+pool `0.611 ms` across 52.5 dispatches, 1-head `attention_logits_f16` `0.210 ms`, split attention `0.520 ms`, select+index `0.389 ms`, K/V Q8_0 `0.226 ms`).
- **Routed experts + router + top-k (L30 domain):** `2.504 ms` iso vs `0.751 ms` floor (`~1.75 ms` excess; routed experts at 359 GB/s).
- **HC:** `2.006 ms` iso vs `0.373 ms` floor (`~1.63 ms` excess; 326 small dispatches).
- **GDN controls + prep + recurrence (excl. `attn_gate`):** `1.312 ms` iso vs `0.151 ms` floor (`~1.16 ms` excess; unfused controls+prep `0.909 ms` across 150 dispatches).
- **Shared expert + BF16 + Other:** `0.919 ms` iso vs `0.158 ms` floor (`~0.76 ms` excess).
- *Note:* Sum of isolated excesses (`~9.09 ms`) exceeds wall excess (`7.74 ms`) by `~1.35 ms` because the causal executor overlaps independent dispatches within the command buffer.

### Ranked M5 Decode Routes Currently Missed by Qwen4 (In-Scope for L31)

| Rank | Route / Gate | Current M5 8K cost | Est. recoverable | Root cause |
| ---: | --- | ---: | ---: | --- |
| 1 | **Q8_0 exact row tiles (`QWEN_FN_Q8_0_EXACT_TILES`)** | `3.076 ms` (`150` calls in `4096`/`2048`/`1024` grids) | **~0.5–1.0 ms** (needs M5 A-B-B-A) | `qwen4exp_metal/q8_decode.rs:61-64` explicitly excludes `Apple10` / `tensor_ops_status().is_available()`, leaving `attn_qkv`/`attn_q`, `attn_gate`, and `shared_down` on un-tiled LCPP (`319–539 GB/s`). |
| 2 | **GDN controls + prep fusion (`QWEN_FN_GDN_CONTROLS_FUSED` / `QWEN_FN_GDN_PREP_FUSED`)** | `0.909 ms` (`150` dispatches: `beta` 0.320 + `alpha` 0.237 + `decay` 0.106 + `conv_silu` 0.112 + `l2_norm` 0.134) | **~0.4–0.6 ms** (`-120` dispatches) | `qwen4exp_gdn/controls.rs:49` hard-codes `(2560, 48, 128)` and `qwen4exp_gdn_controls_prep.metal:32,46,49` hard-codes `width=10240`, `head<32`, `head<16`. Batch path already parameterized `(hidden, key_heads, value_heads, HD128)`. |
| 3 | **QSA prepare packets (`QWEN_FN_QWEN4_QSA_PREP_M4`)** | `0.611 ms` (`52.5` dispatches: `norm_rope` 20 + `qgate` 10 + `pool_par` 2.5 + `publish_kv` 10 + `write_pending` 10) | **~0.3–0.45 ms** (`-32.5` dispatches) | `qwen4exp_metal/decode_structure.rs:56-59` excludes `Apple10` / `tensor_ops_status().is_available()`. Exact bitwise Qwen4 kernels (`kernel_qwen4exp_qsa_index_prepare_qwen4` / `main_prepare_qwen4`) already exist. |
| 4 | **QSA decode logits reuse (`QWEN_FN_DECODE_QSA_REUSE`)** | `0.210 ms` (`10` dispatches, 1-head `attention_logits_f16`) | **~0.08–0.12 ms** | `qwen4exp_qsa/decode_reuse.rs:18-28` locks M5 to 24 heads (`selected_value::geometry_qualified`) and gates 16-head Qwen4 on M4-only `decode_structure::selected(Lever::Reuse)`. Kernel already supports 16 heads bitwise. |
| — | **Direct GDN output (`QWEN_FN_QWEN4_GDN_DIRECT_OUTPUT`)** | `0.007 ms` (`2` bootstrap `copy_offset_f32` calls) | **~0.007 ms** (negligible) | Causal `copy_offset + hc_inject` fold (unlocked by L28) already eliminates all 28 post-PLE GDN copies; only 2 bootstrap copies remain (`11` total `copy_offset_f32` = `0.041 ms`). Low priority. |
| — | **Already active on M5** | — | — | `QWEN_FN_QSA_POOL_PAR` (`pool_publish_parallel_f16` active), `QWEN_FN_QSA_DECODE_SELECT` (`select_scan_f32` active at 8K; `WIDE` at 32K), `QWEN_FN_QSA_SPLIT_DECODE` (16 heads active), `QWEN_FN_QWEN4_HC_READ_FUSED` + `UP_MIX` (active), guarded SIMD top-k (active). |
| — | **Not applicable / Out of L31 scope** | — | — | `QWEN_FN_FFN_PROJECTIONS_FUSED`: Qwen4 uses Q8_0 shared gate/up (already fused into `shared_swiglu_q8_0_f32_lcpp`) and router/top-k/routed experts (`2.504 ms`, 22.7% of wall) belong to L30. |
