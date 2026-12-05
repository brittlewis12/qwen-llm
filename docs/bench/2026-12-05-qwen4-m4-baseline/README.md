# Qwen4-35B-A3B M4 Max Baseline & Per-Dispatch Census

First quiet-machine baseline, 8K per-dispatch decode census, packed prefill stage profile, and lever ranking for `Qwen4-35B-A3B` (`UD-Q4_K_XL`, 2-shard `qwen4exp`) on Apple M4 Max. Analysis and measurement only; no kernel or default changed.

## Conditions & Provenance

- **Device:** Apple M4 Max, 128 GB unified memory, macOS 15 (no Metal 4 TensorOps).
- **Artifact:** `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (24,719,106,144 B) + `00002-of-00002.gguf` (11,520,258,240 B PLE IQ4_NL table); total 36,239,364,384 B; 40 trunk layers (30 GDN, 10 QSA) + 1 in-file MTP block (set aside); H=2048, HC 4×256, QSA 16Q/2KV×256, GDN 16K/32V×128 (inner 4096), MoE 256 experts top-8 F=512 (16 layers Q4_K/Q5_K, 8 layers Q4_K/Q6_K, 16 layers Q5_K/Q6_K), shared expert Q8_0 F=512, dense projections Q8_0, router F32, QSA indexer & PLE projections BF16, LM head Q6_K.
- **Build:** release `qwen-bench` and `qwen` at `437b30e67` (clean `status: "match"`, `metallib_sdk_version: "26.2"`, `metalfe-32023.864`, off main `8339fbd95` + `scripts/bench/models-families.toml` entry for `qwen4-35b-a3b`).
- **Quiet-machine discipline:** each timing window ran under both the machine build lock and the Metal process lease at `nice -n 0`; AC power, `powermode_ac=2`, thermal warning/performance warning/CPU power status all unrecorded (`false`) before and after every run; memory free 88%.

## 1. Family Baseline (`qwen-bench suite`)

Three timed reps per cell after each row's default warmup (`--seed 1`). Decode runs `forward_token+logits_copy` with the default causal executor (`causal_executor=true`, no GPU token loop in `qwen-bench`); prefill runs `packed` (2048-token packed chunks).

| Shape | Depth | Reps | Mean tok/s | Stddev tok/s | Mean wall (ms) | ms/tok | All samples (tok/s) | All samples (ms) | Mode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `pp512` | 0 | 3 | **929.202** | 0.503 | 551.01 | 1.076 | 929.469, 928.622, 929.516 | 550.85, 551.35, 550.82 | `packed` |
| `pp2048` | 0 | 3 | **1069.171** | 3.816 | 1915.52 | 0.935 | 1070.742, 1071.951, 1064.820 | 1912.69, 1910.53, 1923.33 | `packed` |
| `pp4096` | 0 | 3 | **832.412** | 35.613 | 4926.60 | 1.203 | 870.188, 827.598, 799.452 | 4707.03, 4949.27, 5123.51 | `packed` |
| `tg128` | 0 | 3 | **43.290** | 0.037 | 2956.78 | 23.100 | 43.301, 43.249, 43.321 | 2956.04, 2959.59, 2954.72 | `forward_token+logits_copy` |
| `tg128` | 8192 | 3 | **31.876** | 0.032 | 4015.55 | 31.371 | 31.873, 31.909, 31.846 | 4015.99, 4011.37, 4019.29 | `forward_token+logits_copy` |
| `tg128` | 32768 | 3 | **30.891** | 0.061 | 4143.66 | 32.372 | 30.904, 30.823, 30.944 | 4141.81, 4152.68, 4136.50 | `forward_token+logits_copy` |

Key observations from the baseline alone:
- **+8.271 ms/tok jump from depth 0 to depth 8192** (`23.100 -> 31.371 ms/tok`), followed by only `+1.001 ms/tok` from 8K to 32K (`31.371 -> 32.372 ms/tok`): the step change sits at the QSA sparse-selection frontier (2051 tokens).
- **`pp4096` slows down sharply vs `pp2048`** (`1069 -> 870 tok/s` on rep 1; `4707 - 1916 = 2791 ms` for the second 2048 tokens vs `1916 ms` for the first 2048), plus minor consecutive-rep thermal drift across 4 back-to-back ~5 s full-GPU passes (`4707 -> 4949 -> 5124 ms`).

## 2. Active Byte Floor (8K Decode)

Exact tensor accounting from the `UD-Q4_K_XL` GGUF headers (40 trunk layers, 8/256 routed experts active, 16×128 IQ4_NL PLE rows, 1 IQ4_NL embedding row):

| Component | Raw GGUF active (MB) | Share of GGUF weights | Resident active (MB) | Notes |
| --- | ---: | ---: | ---: | --- |
| GDN projections & norms | 1077.681 | 34.70% | 1089.231 | `ssm_alpha`/`ssm_beta` promoted Q8_0→F32 (+11.550 MB) |
| Routed experts (8/256) | 668.467 | 21.52% | 668.467 | Q4_K gate/up 226.49, Q5_K gate/up 184.55, Q5_K down 92.28, Q6_K down 165.15 |
| LM head (`output.weight` Q6_K) | 417.178 | 13.43% | 417.178 | `2048 × 248320` Q6_K + `output_norm` |
| HC projections & norms | 366.412 | 11.80% | 374.113 | Incl. `output_hc_*`; `hc_*_inject` promoted Q8_0→F32 (+7.701 MB) |
| QSA projections & indexer | 315.914 | 10.17% | 315.914 | Q8_0 Q/K/V/O (289.67 MB) + BF16 indexer Q/K (26.21 MB) + norms |
| Shared expert | 134.021 | 4.32% | 134.021 | Q8_0 gate/up/down (133.69 MB) + F32 gate_inp (0.33 MB) |
| Router (`ffn_gate_inp`) | 83.886 | 2.70% | 83.886 | 40 × `[2048, 256]` F32 |
| PLE projections & table | 42.108 | 1.36% | 42.108 | BF16 `ple_key`/`ple_value` (41.94 MB) + F16 conv + norms + 16 IQ4_NL rows |
| Token embedding | 0.001 | 0.00% | 0.001 | 1 row IQ4_NL |
| **Total active weights** | **3105.668** (**2.892 GiB**) | **100.00%** | **3124.919** (**2.910 GiB**) | Resident F32 promotion adds +19.251 MB |
| Persistent state at 8K (R+W) | — | — | **179.110** | GDN state 125.83 + GDN/PLE conv 6.09 + QSA index 5.24 + QSA KV (2048 tok) 41.94 |
| **Total active payload (8K)** | — | — | **3304.029** (**3.077 GiB**) | Logical weight + state traffic (excludes scratch/L2 misses) |

Roofline anchors:
- **Nominal 400 GB/s (weight-only):** `3.1057 GB / 400 GB/s = 7.764 ms/tok` (**128.8 tok/s**).
- **Live measured M4 Max streaming anchor** (from `kernel_mat_vec_q6_K_f32` LM head inside this census: `417.178 MB / 0.8283 ms = 503.7 GB/s`):
  - Weights only: `3.1057 GB / 503.7 GB/s = 6.166 ms/tok` (**162.2 tok/s**).
  - Resident weights + 8K state: `3.3040 GB / 503.7 GB/s = 6.560 ms/tok` (**152.4 tok/s**).
- Current `tg128@d8192` (`31.371 ms/tok`, `31.876 tok/s`) achieves **105.3 GB/s** effective active-payload bandwidth (**20.9%** of the live 504 GB/s floor; **24.7%** of the 400 GB/s weight anchor). Current `tg128@d0` (`23.100 ms/tok`, `43.290 tok/s`) reaches **27.5%** of the live 504 GB/s floor (**33.6%** of 400 GB/s).

## 3. Decode Per-Dispatch Census at Depth 8K (`QWEN_FN_DECODE_DISPATCHES=1`)

Measured via `QWEN_FN_DECODE_DISPATCHES=1 qwen-bench suite --tg 8 --depth 8192 --runs 1` (8 timed tokens after warmup, covering two complete 4-token QSA publication periods: 6 ordinary tokens at 1,442 dispatches + 2 publication tokens at 1,452 dispatches = **1,444.50 dispatches/tok**, **0 overflow**).

### Reconciliation to Wall Time

| Quantity | ms/tok | Notes |
| --- | ---: | --- |
| Sum of isolated kernel GPU times (`kernel_ns`) | **31.320** | 1,444.50 dispatches, each in its own sampled encoder |
| Instrumented GPU span (`last_end - first_start`) | **33.211** | Includes +1.891 ms inter-encoder profiling gap |
| Instrumented wall time (`tg8@d8192`) | **40.400** | Includes +7.189 ms dispatch-profiling host/encoder overhead |
| **Uninstrumented wall time (`tg128@d8192`)** | **31.371** | Causal executor hides ~1.5–2 ms of small-kernel serial latency, roughly offsetting host CPU encode + submit/wait + `logits.to_vec()` copy (+0.051 ms net above isolated kernel sum) |
| Live 504 GB/s active-payload floor (weights + 8K state) | **6.560** | Gap to byte floor: **24.811 ms/tok** |

*(Depth-0 warmup comparison from rows 8–15 of the same run: isolated kernel sum `23.137 ms/tok` vs uninstrumented `tg128@d0` wall `23.100 ms/tok`; the entire `+8.18 ms` isolated kernel jump from d0 to d8192 comes from QSA attention `softmax_value` `+7.730 ms` + `attention_logits` `+0.630 ms` + `select_scan` `+0.243 ms`.)*

### Role Breakdown (Exact Measured Buckets, 8K)

Because `QWEN_FN_DECODE_DISPATCHES=1` aggregates by `(kernel, grid, threads)`, two `kernel_mat_vec_q8_0_f32_lcpp` grids (`grid=(4096,1,1)` and `grid=(1024,1,1)`) and `kernel_mat_vec_bf16_f32_tg` span multiple roles. They are kept explicit below rather than silently split, followed by the exact grid decomposition.

| Role | Calls/tok | Iso GPU (ms) | % of 8K wall | Active payload (MB) | Achieved GB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| QSA (attention + index + norm/rope/pool + K/V, excl. Q/O Q8_0 & BF16 idx) | 122.5 | **9.685** | 30.87% | 69.47 | 7.2 |
| Router + top-k (F32 router + 1-thread scalar top-k) | 80.0 | **7.584** | 24.18% | 83.89 | 11.1 |
| Shared-grid Q8_0 projections (GDN qkv/out, QSA q/out, HC up, Shared down) | 201.0 | **5.404** | 17.22% | 1294.60 | 239.6 |
| Routed experts (Q4_K/Q5_K/Q6_K `expert_native` + `weighted_sum`) | 160.0 | **2.857** | 9.11% | 668.47 | 234.0 |
| HC (Q8_0 down + combine + rms_norm + gated_mean + low_silu, excl. HC up) | 407.0 | **2.128** | 6.78% | 193.63 | 91.0 |
| GDN recurrence + controls + `attn_gate` (excl. qkv/out) | 240.0 | **1.820** | 5.80% | 418.78 | 230.1 |
| LM head (`mat_vec_q6_K_f32`) | 1.0 | **0.828** | 2.64% | 417.18 | **503.7** |
| Shared expert (`shared_swiglu_q8_0` + `dot_sigmoid` + `axpy`, excl. down) | 120.0 | **0.560** | 1.78% | 89.46 | 159.8 |
| BF16 projections (QSA indexer Q/K 20× + PLE K/V 2×) | 22.0 | **0.219** | 0.70% | 68.16 | 311.6 |
| Other (`copy_offset` 87×, `get_rows` 2×, PLE gate/conv 2×) | 91.0 | **0.236** | 0.75% | 0.27 | 1.1 |
| Sampling (`qwen-bench` copies logits, does not sample) | 0.0 | **0.000** | 0.00% | 0.00 | — |
| **Total isolated kernels** | **1444.5** | **31.320** | **99.84%** | **3303.88** | **105.5** |

#### Exact `kernel_mat_vec_q8_0_f32_lcpp` Grid Breakdown (332 calls, 7.019 ms, 1,497.38 MB = 213.3 GB/s)

| Grid (`thr=128`) | Calls/tok | Iso GPU (ms) | us/call | Payload (MB) | GB/s | Tensors included |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `(4096, 1, 1)` | 121 | **3.999** | 33.05 | 893.52 | 223.4 | 30 GDN `attn_qkv` (`2048×8192`, 534.77 MB) + 10 QSA `attn_q` (`2048×8192`, 178.26 MB) + 81 HC up (`256×8192`, 180.49 MB) |
| `(1024, 1, 1)` | 80 | **1.404** | 17.55 | 401.08 | 285.7 | 30 GDN `ssm_out` (`4096×2048`, 267.39 MB) + 10 QSA `attn_output` (`4096×2048`, 89.13 MB) + 40 Shared down (`512×2048`, 44.56 MB) |
| `(128, 1, 1)` | 81 | **0.818** | 10.10 | 180.49 | 220.7 | 81 HC down (`8192×256`, 180.49 MB) |
| `(2048, 1, 1)` | 30 | **0.667** | 22.22 | 267.39 | **401.1** | 30 GDN `attn_gate` (`2048×4096`, 267.39 MB) |
| `(256, 1, 1)` | 20 | **0.130** | 6.52 | 22.28 | 171.0 | 10 QSA `attn_k` (`2048×512`) + 10 QSA `attn_v` (`2048×512`) |

*Derived HC-up isolation:* Anchoring the 40 `K=2048` calls in `grid=(4096,1,1)` (`713.03 MB`) at the measured `401.1 GB/s` of `attn_gate` (`K=2048`) puts `attn_qkv` + `attn_q` at `~1.78 ms`, implying the 81 `K=256` HC up calls (`180.49 MB`) take **`~2.22 ms` (`~27.4 us/call`, `~81 GB/s`)** because `grid=4096` launches 524K threads for 8 Q8_0 blocks/row. Combined with `hc_gated_mean_f32` (`0.301 ms`), unfused HC up+mean costs **`~2.52 ms/tok`** (and total HC **`~4.35 ms/tok`**).

#### Routed Experts by Dtype Pair (160 calls, 2.857 ms, 668.47 MB = 234.0 GB/s)

| Kernel & Role | Grid (`thr=128`) | Calls/tok | Iso GPU (ms) | us/call | Payload (MB) | GB/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `kernel_expert_native_q4_K_f32` (24L gate + up, 2-pass) | `(128, 8, 1)` | 48 | 0.898 | 18.71 | 226.49 | 252.2 |
| `kernel_expert_native_q5_K_f32_split` (16L gate + up, 2-pass) | `(128, 8, 1)` | 32 | 0.734 | 22.95 | 184.55 | 251.3 |
| `kernel_expert_native_q6_K_f32` (24L down) | `(512, 8, 1)` | 24 | 0.549 | 22.87 | 165.15 | 300.9 |
| `kernel_expert_native_q5_K_f32_split` (16L down) | `(512, 8, 1)` | 16 | 0.474 | 29.63 | 92.28 | 194.7 |
| `kernel_moe_weighted_sum_f32` (40L reduce) | — | 40 | 0.201 | 5.03 | — | — |
| **Total routed experts** | — | **160** | **2.857** | — | **668.47** | **234.0** |

### Complete Per-Kernel Census (All 36 Kernels at 8K)

| # | Kernel | Calls/tok | Iso GPU (ms) | us/call | % of 8K wall |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `kernel_qwen4exp_qsa_attention_softmax_value_f16` | 10.00 | 7.730 | 772.97 | 24.64% |
| 2 | `kernel_topk_logits_softmax_f32` | 40.00 | 7.278 | 181.94 | 23.20% |
| 3 | `kernel_mat_vec_q8_0_f32_lcpp` | 332.00 | 7.019 | 21.14 | 22.37% |
| 4 | `kernel_expert_native_q5_K_f32_split` | 48.00 | 1.208 | 25.17 | 3.85% |
| 5 | `kernel_expert_native_q4_K_f32` | 48.00 | 0.898 | 18.71 | 2.86% |
| 6 | `kernel_mat_vec_q6_K_f32` | 1.00 | 0.828 | 828.29 | 2.64% |
| 7 | `kernel_qwen4exp_qsa_attention_logits_f16` | 10.00 | 0.630 | 62.98 | 2.01% |
| 8 | `kernel_expert_native_q6_K_f32` | 24.00 | 0.549 | 22.87 | 1.75% |
| 9 | `kernel_mat_vec_f32_f32_lcpp_r2` | 70.00 | 0.477 | 6.81 | 1.52% |
| 10 | `kernel_qwen4exp_hc_combine_f32` | 80.00 | 0.474 | 5.93 | 1.51% |
| 11 | `kernel_qwen4exp_hc_rms_norm_f32` | 84.00 | 0.348 | 4.14 | 1.11% |
| 12 | `kernel_shared_swiglu_q8_0_f32_lcpp` | 40.00 | 0.334 | 8.36 | 1.07% |
| 13 | `kernel_gdn_step_decay_f32` | 30.00 | 0.328 | 10.95 | 1.05% |
| 14 | `kernel_qwen4exp_qsa_norm_rope_f32` | 20.00 | 0.302 | 15.09 | 0.96% |
| 15 | `kernel_qwen4exp_hc_gated_mean_f32` | 81.00 | 0.301 | 3.72 | 0.96% |
| 16 | `kernel_qwen4exp_qsa_pool_publish_f16` | 2.50 | 0.271 | 108.31 | 0.86% |
| 17 | `kernel_qwen4exp_qsa_select_scan_f32` | 10.00 | 0.243 | 24.35 | 0.78% |
| 18 | `kernel_mat_vec_f32_f32_sigmoid` | 30.00 | 0.237 | 7.89 | 0.75% |
| 19 | `kernel_mat_vec_bf16_f32_tg` | 22.00 | 0.219 | 9.94 | 0.70% |
| 20 | `kernel_copy_offset_f32` | 87.00 | 0.216 | 2.48 | 0.69% |
| 21 | `kernel_moe_weighted_sum_f32` | 40.00 | 0.201 | 5.03 | 0.64% |
| 22 | `kernel_qwen4exp_qsa_qgate_norm_rope_f32` | 10.00 | 0.189 | 18.89 | 0.60% |
| 23 | `kernel_qwen4exp_hc_low_silu_f32` | 81.00 | 0.186 | 2.29 | 0.59% |
| 24 | `kernel_qwen4exp_gdn_rmsnorm_sigmoid_hd128_r4_f32` | 30.00 | 0.140 | 4.66 | 0.45% |
| 25 | `kernel_dot_sigmoid_tg_f32` | 40.00 | 0.119 | 2.97 | 0.38% |
| 26 | `kernel_ssm_conv_silu_f32` | 30.00 | 0.109 | 3.64 | 0.35% |
| 27 | `kernel_axpy_scalar_f32` | 40.00 | 0.107 | 2.67 | 0.34% |
| 28 | `kernel_l2_norm_pair_hd128_r4_f32` | 30.00 | 0.096 | 3.19 | 0.31% |
| 29 | `kernel_gdn_decay_chain_f32` | 30.00 | 0.073 | 2.45 | 0.23% |
| 30 | `kernel_qwen4exp_qsa_expand_ids_par_i32` | 10.00 | 0.071 | 7.08 | 0.23% |
| 31 | `kernel_qwen4exp_qsa_index_scores_4x128_f16` | 10.00 | 0.066 | 6.58 | 0.21% |
| 32 | `kernel_qwen4exp_qsa_publish_kv_f16` | 10.00 | 0.027 | 2.72 | 0.09% |
| 33 | `kernel_qwen4exp_qsa_write_pending_f32` | 10.00 | 0.026 | 2.61 | 0.08% |
| 34 | `kernel_get_rows_iq4_nl_f32` | 2.00 | 0.008 | 4.16 | 0.03% |
| 35 | `kernel_qwen4exp_ple_gate_f32` | 1.00 | 0.007 | 6.67 | 0.02% |
| 36 | `kernel_qwen4exp_ple_conv_epilogue_f32` | 1.00 | 0.005 | 5.03 | 0.02% |

## 4. Packed Prefill Stage Profile (`QWEN4EXP_PACKED_PREFILL_PROFILE=1`)

### Scope Note on `pp4096` vs `packed_capacity = 2048`

`QWEN4EXP_PACKED_PREFILL_PROFILE=1` profiles a single packed command buffer and enforces `prompt_tokens <= packed_capacity` (`2048`; verified directly on a 4,071-token prompt, which errors with `requires the complete prompt to fit packed capacity 2048`). In production, a ~4K prompt executes as **3 packed commands**:
1. **Command 1 (tokens 0..2048, dense QSA):** profiled directly at exact `N=2048` below (**1938.2 ms GPU**).
2. **Command 2 (tokens 2048..2051, 3-token dense shoulder):** ~20–25 ms.
3. **Command 3 (tokens 2051..4096, selected-range QSA):** inferred from `qwen` on a 4,071-token natural-text prompt (`prefill_commands=3`, `prefill_mode=packed_contains_selection`, total `prefill_gpu_ms=4676.38 ms`, `prefill_ms=4974.3 ms` first-use) and `qwen-bench` `pp4096` rep 1 (`4707.03 ms` wall) minus Command 1 (`1938.2 ms`) and the 3-token shoulder (`~22 ms`) = **`~2715–2745 ms`**, i.e. **`~780–800 ms` slower than Command 1** solely in selected-range QSA.

### Observer Acceptance (Natural Technical Prose Prompts)

| Tokens | Pass | Wall (ms) | GPU (ms) | Outside GPU (ms) | Observer GPU / Wall ratio | Coverage | Endpoint logits |
| ---: | --- | ---: | ---: | ---: | --- | ---: | --- |
| 512 | warm | 566.361 | 563.989 | 2.371 | — | — | bitwise equal |
| 512 | profiled | 567.614 | 564.473 | 3.141 | 1.000857 / 1.002213 (accepted) | 1.000000 | bitwise equal |
| 2048 | warm | 1939.729 | 1935.469 | 4.259 | — | — | bitwise equal |
| 2048 | profiled | 1942.684 | 1938.202 | 4.482 | 1.001412 / 1.001524 (accepted) | 1.000000 | bitwise equal |

### Representative Block & MoE Substage Breakdown (L5 GDN Q4_K/Q5_K, L7 QSA Q4_K/Q5_K)

| Stage | N=512 L5 GDN (ms) | N=512 L7 QSA (ms) | N=2048 L5 GDN (ms) | N=2048 L7 QSA (ms) |
| --- | ---: | ---: | ---: | ---: |
| `block.attention_hc` | 0.557 | 0.554 | 2.036 | 2.024 |
| `block.mixer` | 3.940 | 3.957 | 16.176 | 21.926 |
| `block.mixer_bridge_attention_combine` | 0.790 | 0.791 | 1.157 | 1.160 |
| `block.ffn_hc` | 0.557 | 0.556 | 2.029 | 2.031 |
| `block.moe` (total) | 6.221 | 6.172 | 19.812 | 19.567 |
| └ `moe.router` | 0.963 | — | 4.312 | — |
| └ `moe.topk` | 0.038 | — | 0.119 | — |
| └ `moe.bucket` | 0.337 | — | 1.301 | — |
| └ `moe.routed_gate_up` | 2.738 | — | 8.214 | — |
| └ `moe.routed_down` | 1.727 | — | 4.457 | — |
| └ `moe.routed_reduce` | 0.067 | — | 0.297 | — |
| └ `moe.shared_tail` | 0.348 | — | 1.109 | — |
| `block.moe_bridge_ffn_combine` | 0.783 | 0.777 | 1.166 | 1.172 |
| **Coarse block total** | **12.850** | **12.809** | **42.379** | **47.883** |

### Coarse Per-Layer Group Means at Exact `N=2048`

| Block group | Layers | Mean GPU (ms) | Min–Max (ms) | Delta vs Q4_K/Q5_K |
| --- | --- | ---: | --- | ---: |
| `bootstrap_layers_zero_one` (L0 + L1 + PLE) | 2 + PLE | **247.295** | — | PLE ≈ **162.36 ms** (`247.30 - 2×42.47`) |
| GDN `Q4_K / Q5_K` | L2–L14 (10) | 42.469 | 42.118–42.729 | baseline |
| GDN `Q4_K / Q6_K` | L16–L22 (6) | 42.294 | 42.137–42.472 | -0.175 |
| GDN `Q5_K / Q6_K` | L24–L38 (12) | 43.786 | 43.462–44.009 | +1.317 |
| QSA `Q4_K / Q5_K` | L3–L15 (4) | 48.085 | 47.800–48.424 | baseline |
| QSA `Q4_K / Q6_K` | L19–L23 (2) | 47.849 | 47.651–48.046 | -0.236 |
| QSA `Q5_K / Q6_K` | L27–L39 (4) | 49.450 | 49.130–49.672 | +1.365 |
| `tail` (final HC + LM head) | 1 | **0.940** | — | — |

### Extrapolated Full-Chunk Role Attribution (`N=2048` Chunk 1 & `pp4096` Estimate)

Extrapolating L5/L7 detail across all 40 layers with the observed Q4_K/Q6_K (-0.175 ms) and Q5_K/Q6_K (+1.317 ms) block deltas yields `1935.39 ms` vs measured `1938.20 ms` GPU (residual `+2.81 ms`, `0.14%`):

| Role | N=2048 Chunk 1 (ms) | % of N=2048 | Estimated `pp4096` (~2 chunks + selected QSA) |
| --- | ---: | ---: | --- |
| Routed experts (gate/up + down + reduce, 40L) | **538.39** | 27.78% | ~1077 ms (~23%) |
| GDN mixers (30L) | **485.28** | 25.04% | ~971 ms (~21%) |
| QSA mixers (10L: dense Chunk 1 + selected Chunk 3) | **219.26** | 11.31% | ~1215–1240 ms (~26%; Chunk 3 adds ~780–800 ms) |
| MoE router (40L × 4.312 ms) | **172.48** | 8.90% | ~345 ms (~7.4%) |
| HC reads (attn + ffn, 40L) | **162.60** | 8.39% | ~325 ms (~6.9%) |
| PLE (bootstrap minus 2 GDN layers) | **162.36** | 8.38% | ~325 ms (~6.9%) |
| HC bridges + combines (40L) | **92.92** | 4.79% | ~186 ms (~4.0%) |
| MoE route bucketing (40L × 1.301 ms) | **52.04** | 2.68% | ~104 ms (~2.2%) |
| Shared expert (40L) | **44.36** | 2.29% | ~89 ms (~1.9%) |
| MoE top-k (40L) | **4.76** | 0.25% | ~10 ms (~0.2%) |
| Tail (final HC + LM head) | **0.94** | 0.05% | ~2 ms (<0.1%) |
| **Total GPU (reconciled)** | **1938.20** | **100.00%** | **4676.38 ms GPU** (4071 tok) / **4707 ms** wall (pp4096 rep 1) |

## 5. Ranked Optimization Levers & Existing Kernel Audit

### Decode Levers (M4 Max, Ranked by Recoverable ms/tok at 8K)

| Rank | Lever | Current cost (8K / d0) | Est. recoverable | Existing kernel / gate location |
| ---: | --- | ---: | ---: | --- |
| 1 | **QSA split decode at 16 heads** | 7.730 ms / ~0 ms | **~7.0–7.2 ms** (8K/32K) | `qwen4exp_qsa.rs:420` & `qwen4exp_qsa/split_decode.rs`: `supports_split_decode()` is gated on `(24, 2, 256, 2048, 4)`. Generalizing 24Q (12/KV) → 16Q (8/KV) replaces 16-tg unsplit attention (`773 us/call`) with Flash-Next's 3-stage split decode (~0.56 ms across 10 layers). |
| 2 | **Guarded SIMD top-k at `(256, 8)`** | 7.278 ms / 7.263 ms | **~6.9–7.0 ms** (all depths) | `qwen4exp_topk.rs:32`: gated on `(512, 10)`, forcing 40 calls of 1-thread `kernel_topk_logits_softmax_f32` (`182 us/call`). Flash-Next's `qwen4exp_topk_guarded_simd_f32` ran 48 layers of `(512, 10)` in 0.331 ms on M4. |
| 3 | **HC Q8_0 up-mix at `(4, 2048, 256)`** | ~2.52 ms / ~2.50 ms | **~1.5–2.0 ms** (all depths) | `qwen4exp_hc_up.rs:4`: `hc_up::eligible` is gated on `(4, 2560, 320)`, leaving 81 HC up calls on `mat_vec_q8_0` at `grid=4096` (~2.22 ms, ~81 GB/s) + 81 `hc_gated_mean_f32` (0.301 ms). A `k256` twin of `kernel_qwen4exp_hc_up_mix_q8_k320` uses `grid=512` (8× fewer tgs) and removes 81 dispatches. |
| 4 | **A3B-tuned routed expert decode recipes** | 2.857 ms / 2.85 ms | **~0.9–1.2 ms** (all depths) | `qwen4exp_moe.rs:1892-1988` uses `metal/expert_native.rs` (`fuse=false`, 160 dispatches, 234 GB/s). Existing exact-shape H2048/F512/E256/top-8 kernels in `metal_forward/moe.rs:578-628, 954-1000, 1279-1342` & `metal/moe.rs`: `encode_moe_swiglu_q4_K_f32` (24L fused), `encode_moe_down_weighted_sum_q5_K_f32_packed_slots_k512_r2` (16L fused, K=512 tuned), `encode_moe_down_weighted_sum_q6_K_f32` (24L fused). Eliminates 64 dispatches (40 `weighted_sum` + 24 split Q4_K passes). |
| 5 | **Q8_0 body matvec tuning (`hc_down`, `ssm_out`, merged `attn_qkv_gate`)** | ~4.80 ms (excl. HC up) | **~0.5–1.0 ms** (all depths) | Remaining Q8_0 runs at 274 GB/s average (`hc_down` 0.818 ms at 221 GB/s, `ssm_out`/`attn_out`/`shexp_down` 1.404 ms at 286 GB/s, `attn_k`/`v` 0.130 ms at 171 GB/s); re-fusing `attn_qkv_gate` or wider reduction on small `N` shapes is secondary. |
| 6 | **Parallel QSA pool publish on M4** | 0.271 ms amort. (1.083 ms / 4th tok) | **~0.15–0.20 ms** (all depths) | `qwen4exp_qsa.rs:5197`: `kernel_qwen4exp_qsa_pool_publish_parallel_f16` (128 threads, no tensor ops, exact norm/rounding) already exists in-repo, gated only on `ctx.tensor_ops_status().is_available()` (M5-only). |
| 7 | **GDN controls fusion (M4/Q8_0→F32)** | 0.480 ms (alpha+beta+decay) | **~0.2–0.3 ms** (all depths) | `qwen4exp_gdn/controls.rs:49`: gated on M5 tensor-tier + `(2560, 48, 128)`. Because `ssm_alpha`/`ssm_beta` are promoted to F32 on load, small F32 matvecs (`0.170 + 0.237 ms` at 33–46 GB/s) + decay chain (`0.073 ms`) can fuse after levers 1–4. |
| 8 | **FFN projection packets** | 0.760 ms (router+shexp+dot) | **~0.1–0.2 ms** (all depths) | `qwen4exp_moe/projections.rs:101`: gated on M5 + `(2560, 640, 512, 10)` + non-Q8_0 shared. Qwen4's Q8_0 shared gate/up is already fused (`shared_swiglu_q8_0`, 0.334 ms); low M4 ceiling. |
| — | **Exact selected-row Q8 output** | N/A (correctness) | **0 ms** (exactness guard) | `qwen4exp_qsa.rs:3543`: `requires_exact_selected_q8_output` is gated on `(6144, 2560)` instead of `(4096, 2048)`; audit/extend for exactness on 2–4 row selected continuations. |

Levers 1+2 alone recover **`~14.0 ms/tok`** at 8K (`31.37 -> ~17.3 ms/tok`, `31.9 -> ~58 tok/s`) and **`~7.0 ms/tok`** at d0 (`23.10 -> ~16.1 ms/tok`, `43.3 -> ~62 tok/s`). Adding Levers 3+4+6 projects **`~14.2–15.0 ms/tok` (~67–70 tok/s)** at 8K and **`~13.0–13.8 ms/tok` (~72–77 tok/s)** at d0.

### Prefill Levers (M4 Max, Ranked by Recoverable ms on `pp4096` / `pp2048`)

| Rank | Lever | Current cost (`pp2048` / `pp4096`) | Est. recoverable (`pp2048` / `pp4096`) | Existing kernel / gate location |
| ---: | --- | ---: | ---: | --- |
| 1 | **QSA selected-range kernels at 16 heads** | 0 ms / ~780–800 ms excess | **0 ms / ~550–700 ms** | `qwen4exp_qsa/selected_value.rs:31` (`gqa12`/`split8`) & `prefill_reuse.rs:202` (`vec8`) gated on 24 heads (`(24, 2, 256, 2048, 4)`). |
| 2 | **A3B grouped-slot MoE prefill kernels** | 538.4 ms / ~1077 ms | **~200–350 ms / ~400–700 ms** | `qwen4exp_moe.rs:2296, 2495` uses `metal/moe_grouped_generic.rs`. Existing exact-shape kernels in `metal/moe.rs` & `metal_dflash.rs`: `q4_K_grouped_slots_n32`/`n16`, `q5_K_grouped_slots_n16`, `down_q5_K_grouped_slots`, `down_q6_K_grouped_slots`. |
| 3 | **M4 F32 SIMD MMA for router (+ HC inject)** | 172.5 ms router / ~345 ms | **~150–160 ms / ~300–320 ms** | `qwen4exp_prefill_tensor/small_f32_mma.rs:45,62` gated on `(2560, 512)` router & `(10240, 4)` HC inject; `PACKED_ROUTER_E8P32_STRICT` (`qwen4exp_moe.rs:174`) also gated on `2560/512`. |
| 4 | **M4 F32-activation SIMD MMA for PLE BF16** | ~162.4 ms / ~325 ms | **~130–145 ms / ~260–290 ms** | `qwen4exp_ple_metal.rs` (`8339fbd95`) uses scalar-ordered BF16-weight/F32-act matmul for `ple_key` `[2048,8192]` & `ple_value` `[2048,2048]`. Same BF16→F32 SIMD MMA pattern as `qsa_index_mma.rs` preserves F32 activations. |
| 5 | **M4 parallel stable route bucketing** | 52.0 ms / ~104 ms | **~35–42 ms / ~70–84 ms** | `qwen4exp_moe.rs:365`: `kernel_moe_route_bucket_slots_parallel_f32` already M4-qualified, gated on `(2560, 512, 10)`. |
| 6 | **M4 BF16→F32 SIMD MMA for QSA index projections** | inside 219.3 ms / ~439 ms | **~30–50 ms / ~60–100 ms** | `qwen4exp_prefill_tensor/qsa_index_mma.rs:29`: gated on `k == 2560` instead of `2048`. |
