# Qwen4 M5 Ultra Packed Prefill Census (`pp512`–`pp32K` and Monotonic `MTLEvent`-Isolated Stage Breakdown)

- **Date:** 2026-12-06
- **Model:** Qwen4-35B-A3B UD-Q4_K_XL (`qwen4exp`, 2048 hidden, 30 GDN + 10 QSA layers, 16Q/2KV, D256, 256 experts top-8, packed chunk = 2048)
- **Hardware:** Apple M5 Ultra (256 GB unified memory, 80 GPU cores, Metal 4 TensorOps, AC power)
- **Commit:** `a05d33c32` (`perf/qwen4-m5-round4`, packed prefill path identical to `main` `eb59122df`)

## 1. End-to-End Packed Prefill Throughput (`qwen-bench pp`, 3 Separate Processes per Length)

Every repetition ran in a fresh process under the canonical Metal lease (`--runs 1` with warmup, `AC Power`, `thermal_warning_recorded = false`, `performance_warning_recorded = false` on all 12 samples).

| Prompt | Rep | Thermal (`notifyutil`) | Load (1m / 5m / 15m) start -> end | Wall (ms) | Throughput (tok/s) | Median |
| --- | --- | --- | --- | --- | --- | --- |
| `pp512` | r1 | `0 -> 0` | `22.66 21.99 22.44` -> `22.66 21.99 22.44` | `303.3` | `1,687.94` | |
| `pp512` | r2 | `0 -> 0` | `22.66 21.99 22.44` -> `22.04 21.88 22.40` | `313.3` | `1,634.04` | |
| `pp512` | r3 | `0 -> 0` | `22.04 21.88 22.40` -> `22.04 21.88 22.40` | `309.9` | `1,652.01` | **`1,652.01 tok/s` (`309.9 ms`)** |
| `pp4096` | r1 | `0 -> 0` | `22.04 21.88 22.40` -> `21.87 21.85 22.38` | `2,507.1` | `1,633.79` | |
| `pp4096` | r2 | `0 -> 0` | `21.87 21.85 22.38` -> `20.86 21.64 22.30` | `2,449.4` | `1,672.28` | |
| `pp4096` | r3 | `0 -> 0` | `20.86 21.64 22.30` -> `20.34 21.50 22.25` | `2,537.2` | `1,614.36` | **`1,633.79 tok/s` (`2,507.1 ms`)** |
| `pp16384` | r1 | `0 -> 1` | `20.34 21.50 22.25` -> `16.62 20.42 21.82` | `11,156.7` | `1,468.53` | |
| `pp16384` | r2 | `1 -> 1` | `16.62 20.42 21.82` -> `18.27 20.46 21.78` | `11,505.2` | `1,424.05` | |
| `pp16384` | r3 | `1 -> 1` | `18.27 20.46 21.78` -> `21.53 20.97 21.90` | `11,527.5` | `1,421.30` | **`1,424.05 tok/s` (`11,505.2 ms`)** |
| `pp32768` | r1 | `1 -> 2` | `21.53 20.97 21.90` -> `21.64 21.10 21.87` | `24,154.2` | `1,356.62` | |
| `pp32768` | r2 | `2 -> 2` | `21.64 21.10 21.87` -> `26.44 22.67 22.39` | `26,139.0` | `1,253.61` | |
| `pp32768` | r3 | `2 -> 2` | `26.44 22.67 22.39` -> `24.53 23.17 22.62` | `24,083.9` | `1,360.57` | **`1,356.62 tok/s` (`24,154.2 ms`)** |

## 2. Working Monotonic Profiling Methodology on M5

Earlier M5 prefill profiling (`QWEN4EXP_PACKED_PREFILL_PROFILE=1`) relied on stage-boundary timestamps across multiple encoders where Apple10 overlaps independent passes across encoder boundaries, producing non-monotonic stage spans (and `qwen-bench` explicitly rejects `QWEN4EXP_PACKED_PREFILL_PROFILE=1`).

To obtain a strictly monotonic, bitwise-verified dispatch breakdown on M5, we used `fn_solo_bounds <MODEL> 0 1 prefill-nodes`, which invokes `metal::causal_node_graph_begin(&ctx, 16384)`:
- Inserts an explicit same-queue `MTLEvent` signal/wait barrier between every individual sampled compute encoder (`node_isolation = "same-queue MTLEvent signal/wait between sampled encoders"`), preventing cross-encoder overlap.
- Captures two full 2,048-row selected-QSA packed prefill chunks (`4,096` tokens spanning positions `47,104..51,200`, `scope 1` = `6,676` nodes / `1,454.28 ms`, `scope 2` = `6,676` nodes / `1,420.01 ms`), thermal `2 -> 2`, load `24.53 23.17 22.62` -> `24.29 23.36 22.72`.
- **Verification:**
  - `nodes = 13,352`, `truncated_waves = 0`
  - **`neg_or_zero_dur = 0`**, **`non_monotonic_pairs = 0`** (100% strictly monotonic `gpu_start[i] < gpu_end[i] <= gpu_start[i+1]`)
  - **`bitwise = true`** (exact bit-for-bit match against uninstrumented packed prefill continuation)
  - Isolated GPU sum = **`2,874.29 ms` / 4,096 tokens** = **`1,437.15 ms` per 2,048-row chunk** (`1,425.0 tok/s`), matching uninstrumented `pp16384` (`1,424.05 tok/s`) within `0.07%`.

## 3. Monotonic Stage & Kernel Breakdown (Per 2,048-Row Selected-QSA Chunk)

Values below report isolated GPU time for both captured chunks (`4,096` tokens) and normalized per 2,048-row chunk (`sum / 2`):

| Stage | 4,096-tok GPU ms | Per 2,048-row chunk (ms) | Share | Dispatches / chunk | Dominant kernels (per chunk) |
| --- | ---: | ---: | ---: | ---: | --- |
| **QSA attention / index / select** | `1,117.83` | `558.92` | **38.89%** | `5,140` | `qsa_attention_softmax_value_packed_gqa4_f16` (`374.2 ms`), `qsa_attention_logits_packed_gqa4_f16` (`115.3 ms`), `qsa_select_scan_f32` (`31.0 ms`), `qsa_index_tensor_f32` (`19.5 ms`), misc (`18.9 ms`) |
| **Dense `Q8_0` mat-mat** | `577.18` | `288.59` | **20.08%** | `411` | `kernel_mat_mat_q8_0_f32` (`288.6 ms`, `410` dispatches, `703.9 us` avg) |
| **MoE routed experts (generic)** | `452.27` | `226.14` | **15.73%** | `80` | `swiglu_q4_K` (`86.9 ms`, 24L), `swiglu_q5_K` (`63.4 ms`, 16L), `down_q6_K` (`43.5 ms`, 24L), `down_q5_K` (`32.4 ms`, 16L) |
| **Dense `F32` mat-mat** | `237.15` | `118.58` | **8.25%** | `180` | `kernel_mat_mat_f32_f32`: Router `40L` (`58.9 ms`), HC inject `80x` (`47.7 ms`), GDN alpha/beta `60x` (`15.3 ms`) *(scope 1 exact)* |
| **Dense `BF16` mat-mat** | `183.17` | `91.59` | **6.37%** | `22` | `kernel_mat_mat_bf16_f32`: PLE `2x` (`55.1 ms`: `44.0 + 11.2 ms`!), QSA `idx_q`/`idx_k` `20x` (`36.1 ms`) *(scope 1 exact)* |
| **GDN recurrence / prep** | `112.43` | `56.22` | **3.91%** | `180` | `gdn_prep_packed` (`25.7 ms`), `gdn_chunk_scan64` (`21.4 ms`), `precompute64` (`4.5 ms`), `rmsnorm_sigmoid` (`2.9 ms`), `l2_norm` (`1.6 ms`) |
| **MoE routing / bucketing / reduce** | `104.35` | `52.18` | **3.63%** | `130` | **Serial** `moe_route_bucket_slots_f32` (`41.9 ms`, 40L @ `1,048 us`), `weighted_sum` (`7.5 ms`), `topk_logits` (`2.6 ms`) |
| **Hyper-connections (HC)** | `45.99` | `23.00` | **1.60%** | `244` | `hc_gated_mean_packed` (`12.4 ms`), `hc_inject_packed` (`10.1 ms`), `hc_low_silu` (`0.5 ms`) |
| **PLE norms / conv / embed** | `31.51` | `15.76` | **1.10%** | `87` | `ple_grouped_rms_norm_packed` (`12.4 ms`), `ple_conv_epilogue` (`2.9 ms`), `get_rows` + `ple_gate` (`0.4 ms`) |
| **Norms / RoPE / copy / other** | `12.43` | `6.22` | **0.43%** | `202` | `copy_offset`, `axpy_rowwise`, `mat_vec_q6_K`, `silu_mul`, `scatter_kv` |
| **Total (per 2,048-row chunk)** | **`2,874.29`** | **`1,437.15`** | **100.00%** | **`6,676`** | Effective **`1,425.0 tok/s`** |

## 4. Key Finding & Ranked Exact-Order / Higher-Precision M5 Prefill Levers

**Central finding:** Out of `1,437 ms` per 2,048-row chunk, only **one** kernel (`kernel_qwen4exp_qsa_index_tensor_f32`, `19.5 ms`, **1.36%**) uses Metal 4 TensorOps, and **every** exact-order / full-F32 Qwen4 prefill acceleration landed for M4 (`L32` Q16 selected QSA, `L34` Q8_0 tiles, `small_f32_mma`, `qsa_index_mma`, `ple_mma`, `parallel_bucket_slots`) is either explicitly gated off on Apple10 (`!Apple10 && !tensor_ops`) or hardcoded to Flash-Next geometry (`H2560 / E512 / top-10`, `(10240, 4)`, `(2560, 48)`).

Note on routed expert TensorOps: The prior Metal 4 A3B expert tensor tile (`docs/bench/2026-12-06-qwen4-m5-expert-tile.md`) saved `58.2 ms` (`-6.4%`) per 2,048-row chunk but **failed v4 quality** (`dNLL = +0.051460`, `mean_kl = 0.183249` vs bar `0.005 / 0.01`) because it narrowed activations/weights to F16/BF16 operands. The levers ranked below require **zero operand narrowing** (bitwise exact or full-F32 operands/accumulation):

| Rank | Lever | Current cost / 2,048 rows | Share | Exact-order / full-F32 path | Projected savings / chunk |
| --- | --- | ---: | ---: | --- | ---: |
| **1** | **Q16 Selected QSA Value + Logits (`L32` kernels on Apple10)** | `489.5 ms` (`374.2` val + `115.3` log) | **34.1%** | Remove `!Apple10` gate on already-verified bitwise-exact `QWEN_FN_QSA_PREFILL_Q16_VALUE` (`d64_sg1_p4`, 2.70x on M4) and `QWEN_FN_QSA_PREFILL_Q16_LOGITS` (`reuse4_q16`); optionally retune `P`/SG width for 80 cores. | **`~280–330 ms`** (**~20–23%**) |
| **2** | **Dense `Q8_0` Mat-Mat** | `288.6 ms` | **20.1%** | Enable/retune bitwise-exact `64x64x32_swz` / `32x32x32` SIMD MMA tiles (`q8_prefill.rs`, currently `!Apple10`) on M5, and screen full-precision / F32-accum Metal 4 TensorOps for Q8_0 (8-bit weights exact in F16/F32; validate on v3/v4). | **`~60–150 ms`** (**~4–10%**) |
| **3** | **Dense `F32` Router + HC Inject + GDN Controls** | `118.6 ms` (`58.9 + 47.7 + 15.3` s1) | **8.25%** | Extend full-F32 `hc_dot` (`(10240, 4)` -> include `(8192, 4)`), `small_f32_mma` router `(2048, 256)` + GDN controls `(2048, 32)` (currently `!Apple10`), or Metal 4 F32-operand tiles (`small_f32.rs`). Zero narrowing. | **`~90–100 ms`** (**~6–7%**) |
| **4** | **Dense `BF16` PLE + QSA Index (`idx_q`/`idx_k`)** | `91.6 ms` (`55.1` PLE + `36.1` idx s1) | **6.37%** | Enable already-verified full-F32 `ple_mma.rs` and `qsa_index_mma.rs` on Apple10 (exact BF16->F32 widen, F32 activations/accumulation; currently `!Apple10`). Just 2 PLE dispatches currently burn `55.1 ms`! | **`~75–80 ms`** (**~5.5%**) |
| **5** | **Parallel MoE Route Bucketing** | `41.9 ms` | **2.92%** | Extend `parallel_bucket_slots` (`qwen4exp_moe.rs:412`) on tensor tier from Flash-Next `(2560, 512, 10)` to include Qwen4 `(2048, 256, 8)` (`kernel_moe_route_bucket_slots_parallel_f32`, integer-exact). | **`~35–38 ms`** (**~2.5%**) |
| **6** | **MoE Routed Experts (`Q4_K`/`Q5_K`/`Q6_K`)** | `226.1 ms` | **15.7%** | Higher-precision / full-F32-operand SIMD MMA or exact-order grouped-slots tile tuning (must avoid F16-narrowed expert TensorOps that failed v4). | **`~40–80 ms`** (after Ranks 1–5) |

**Combined non-expert exact-order / full-F32 potential (Ranks 1–5 alone):** **`~540–700 ms` saved per 2,048-row chunk** (`1,425 -> ~2,300–2,800+ tok/s`, **+60% to +95%** on long-context M5 prefill) before even revisiting routed experts.
