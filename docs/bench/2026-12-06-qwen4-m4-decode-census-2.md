# Qwen4-35B-A3B M4 Max Decode Round-2 Baseline & 8K Census

Fresh quiet-machine decode baseline (`tg128` at `0 / 8192 / 32768`) and 8K per-dispatch census (`QWEN_FN_DECODE_DISPATCHES=1`) at `main` `90b16e4c6` on Apple M4 Max. Measurement and attribution only; no kernel or default changed.

## 1. Decode Baseline (`qwen-bench suite --tg 128 --depth 0,8192,32768 --runs 3 --seed 1`)

- **Host state:** Apple M4 Max (128 GB), AC power, `thermal_warning_recorded=false`, `performance_warning_recorded=false`, `cpu_power_status_recorded=false`, load `2.84 -> 2.57 -> 2.60`.

| Shape | Depth | Reps | Mean tok/s | Stddev tok/s | ms/tok | All samples (tok/s) | All samples (ms/tok) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `tg128` | 0 | 3 | **77.595** | 0.391 | **12.888** | 77.821, 77.821, 77.144 | 12.850, 12.850, 12.963 |
| `tg128` | 8192 | 3 | **76.759** | 0.918 | **13.029** | 76.097, 77.807, 76.373 | 13.141, 12.852, 13.094 |
| `tg128` | 32768 | 3 | **74.849** | 0.638 | **13.361** | 75.341, 75.076, 74.129 | 13.273, 13.320, 13.490 |

Compared to the initial M4 baseline (`31.876 tok/s`, `31.371 ms/tok` at 8K), 8K decode is **2.41x faster** (`-18.342 ms/tok`), and the `d0 -> d8192` QSA jump dropped from `+8.271 ms/tok` to **`+0.141 ms/tok`**.

## 2. Active Byte Floor & Gap Attribution (8K)

Using the baseline packet's active payload (`3,304.029 MB` = `3,124.919 MB` resident active weights + `179.110 MB` 8K persistent state) and the live LM head streaming anchor (`kernel_mat_vec_q6_K_f32`: `417.178 MB / 0.8287 ms = 503.4 GB/s`):

- **Live 503.4 GB/s byte floor (resident weights + 8K state):** `6.563 ms/tok` (`152.4 tok/s`).
- **Uninstrumented `tg128@d8192` wall:** `13.029 ms/tok` (`76.759 tok/s`, `253.6 GB/s` effective = **50.4%** of byte floor).
- **Gap to byte floor:** **`6.466 ms/tok`** (`13.029 - 6.563 ms`).

## 3. 8K Per-Dispatch Census (`QWEN_FN_DECODE_DISPATCHES=1`)

Measured across 8 timed tokens at depth 8192 (`tg8@d8192`, `1,100.0` dispatches/tok, `0` overflow; `13.163 ms/tok` isolated kernel sum, `18.008 ms/tok` instrumented span, `23.681 ms/tok` instrumented wall).

| Role | Calls/tok | Iso GPU (ms) | Share | Payload (MB) | Floor @503.4 GB/s (ms) | Gap to floor (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8_0 projections (GDN/QSA/Shared down) | 170.0 | **3.806** | 28.91% | 1294.60 | 2.572 | **1.234** |
| Routed experts (`Q4_K`/`Q5_K`/`Q6_K`) | 80.0 | **2.423** | 18.41% | 668.47 | 1.328 | **1.095** |
| HC (`down_inject` + `up_mix` + `rms_norm` + `inject`) | 312.0 | **2.020** | 15.35% | 193.63 | 0.385 | **1.635** |
| QSA (attention + index + select/split/merge/reuse) | 90.0 | **1.258** | 9.56% | 69.47 | 0.138 | **1.120** |
| GDN (step_decay + controls + conv + norms) | 210.0 | **1.223** | 9.29% | 418.78 | 0.832 | **0.391** |
| LM head (`kernel_mat_vec_q6_K_f32`) | 1.0 | **0.829** | 6.30% | 417.18 | 0.829 | **0.000** |
| Shared expert (`swiglu` + `dot_sigmoid` + `axpy` + epilogue) | 120.0 | **0.669** | 5.08% | 89.46 | 0.178 | **0.491** |
| Router + top-k | 80.0 | **0.631** | 4.79% | 83.89 | 0.167 | **0.464** |
| BF16 projections (QSA idx Q/K + PLE K/V) | 22.0 | **0.239** | 1.81% | 68.16 | 0.135 | **0.104** |
| Other (`copy_offset` + `weighted_sum` + `get_rows` + PLE) | 15.0 | **0.065** | 0.49% | 0.27 | 0.001 | **0.064** |
| **Total isolated kernels** | **1100.0** | **13.163** | **100.00%** | **3303.91** | **6.563** | **6.600** |

## 4. Top Non-Q8_0 Levers Ranked by Gap to Byte Floor

1. **HC (`1.635 ms` gap, `2.020 ms` iso):**
   - `kernel_qwen4exp_hc_rms_norm_f32` (`84` calls, `0.387 ms`), `kernel_qwen4exp_hc_inject_f32` (`66` calls, `0.230 ms`), plus `hc_down_silu_inject_q8_k8192` (`80` calls, `0.736 ms`) and `hc_up_mix_q8_exact_k256` (`81` calls, `0.659 ms`).
2. **QSA (`1.120 ms` gap, `1.258 ms` iso):**
   - `qsa_select_scan_f32` (`10` calls, `0.265 ms`), `qsa_split_merge_f32` (`10` calls, `0.252 ms`), `qsa_split_f16` (`10` calls, `0.194 ms`), `qsa_decode_logits_reuse_f32` (`10` calls, `0.180 ms`).
3. **Routed Experts (`1.095 ms` gap, `2.423 ms` iso):**
   - `kernel_moe_down_weighted_sum_q6_K_f32` (`24` calls, `0.558 ms`, `grid=[512,1,1] tg=[64,1,1]`, `165.15 MB` = `296 GB/s`) — still 1 row/simdgroup while `Q5_K` down already uses `rows2` (`22.17 us/call`).
   - `kernel_expert_native_gate_up_q4_K_f32` (`24` calls, `0.836 ms`, `271 GB/s`) and `q5_K_f32_split` (`16` calls, `0.675 ms`, `273 GB/s`).
4. **Shared Expert + Router (`0.955 ms` combined gap):**
   - `kernel_shared_swiglu_q8_0_f32_lcpp` (`40` calls, `0.353 ms`, `252 GB/s`), `kernel_mat_vec_f32_f32_lcpp_r2` router (`40` calls, `0.314 ms`, `267 GB/s`).
