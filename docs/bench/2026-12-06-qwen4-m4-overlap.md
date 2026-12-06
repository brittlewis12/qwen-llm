# Qwen4-35B-A3B M4 Max Decode Overlap Characterization

Diagnostic characterization of Qwen4's causal wave schedule (`metal/causal.rs`, `QWEN4EXP_CAUSAL_EXECUTOR`) on Apple M4 Max (`main` `116892cef`), explaining why `qwen-bench` 8K decode (`13.029 ms/tok`, `76.76 tok/s`) appears to get almost no overlap against the `13.163 ms` isolated kernel sum while Flash-Next's M4 roofline census (`2026-11-09`) recorded `~2.9 ms` (`22.49 -> 19.45 ms`). Measurement and analysis only; no kernel or runtime code changed.

## 1. Key Finding: Qwen4 Already Overlaps in `gpu_token_loop` (`88.5 tok/s` at 8K)

Flash-Next's M4 roofline census (`2026-11-09`) ran in the **GPU token loop** (`gpu_token_loop=true`, `causal_executor=true`, matching `qwen serve`), not `qwen-bench`'s synchronous `forward_token+logits_copy` path. Measuring Qwen4 in the exact same `fn_solo_bounds` GPU token loop at depth 8192 (`thermal=0`):

| Metric (`fn_solo_bounds`, 8K, `gpu_token_loop=true`, `causal=true`) | ms/tok | Notes |
| --- | ---: | --- |
| Isolated `MTLEvent` node sum (`nodes` mode, 1,101 nodes, 41 scopes) | **12.591** | Non-overlapping per-dispatch GPU time |
| Theoretical wave critical path (`sum of max(node) per wave`, 804 waves) | **10.442** | **2.149 ms/tok** theoretical wave overlap (`17.1%`) |
| Realized `gpu_token_loop` wall (`reference_wall_ms_token`) | **11.300** | **88.5 tok/s** (`11.300, 11.389, 11.319 ms/tok`); **1.291 ms/tok** realized overlap (`10.3%`) |

Proportionally, Qwen4's `17.1%` theoretical (`10.3%` realized) overlap matches Flash-Next's `~2.9 / 22.49 = 12.9%` realized overlap.

## 2. Why `qwen-bench` (`13.029 ms/tok`) Masks the Overlap

`qwen-bench` runs `forward_token+logits_copy` (**no `gpu_token_loop`**). Every token executes synchronously on the CPU-to-GPU critical path:
- **Synchronous `qwen-bench` `tg128@d8192`:** `QWEN4EXP_CAUSAL_EXECUTOR=0` = `76.961 tok/s` (`12.994 ms/tok`, samples `[76.352, 77.570]`) vs `=1` = `75.185 tok/s` (`13.314 ms/tok`, samples `[77.592, 72.779]`).
- **Per-token breakdown (`qwen -n 64`, depth 0, 63 transitions):**
  - `QWEN4EXP_CAUSAL_EXECUTOR=0`: `decode_gpu_ms = 11.159 ms/tok`, `decode_encode_cpu_ms = 0.940 ms/tok`, `decode_outside_gpu_ms = 1.628 ms/tok`.
  - `QWEN4EXP_CAUSAL_EXECUTOR=1`: `decode_gpu_ms = 10.815 ms/tok` (**`-0.344 ms/tok`**), `decode_encode_cpu_ms = 1.278 ms/tok` (**`+0.338 ms/tok`**), `decode_outside_gpu_ms = 2.016 ms/tok` (**`+0.388 ms/tok`**).

In `forward_token`, `causal_executor` **does** save GPU time (`-0.344 ms/tok` even at `d0`), but its synchronous CPU `finish_causal_scope` work (`+0.338 ms/tok`) + `waitUntilCompleted()` + `1 MB` `logits.to_vec()` copy (`~1.73 ms/tok` total vs `gpu_token_loop`) sits directly on the wall-time critical path and masks the GPU overlap. In `gpu_token_loop` (`fn_solo_bounds`, `qwen serve`), token `N+1` CPU encoding overlaps token `N` GPU execution, recovering **`11.300 ms/tok` (`88.5 tok/s`)**.

## 3. Wave Graph Breakdown (`1,101` nodes, `41` scopes, `804` waves, `163` multi-node waves)

| Scope Type | Scopes | Nodes | Waves | Iso Sum (ms) | Critical Path (ms) | Theoretical Overlap (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GDN layers | 29 | 790 | 573 | 8.192 | 6.496 | **1.696** |
| QSA layers | 10 | 306 | 226 | 3.467 | 3.014 | **0.453** |
| Tail | 1 | 4 | 4 | 0.859 | 0.859 | 0.000 |
| Other | 1 | 1 | 1 | 0.074 | 0.074 | 0.000 |
| **Total** | **41** | **1101** | **804** | **12.591** | **10.442** | **2.149** |

- **GDN layers (29 scopes):** Already overlap all independent branches (`attn_qkv` `40.1 us` + `attn_gate` `21.8 us` + `ssm_beta` `7.9 us` + `ssm_alpha` `5.6 us` in Wave 3; `ssm_conv_silu` + `gdn_decay_chain` in Wave 4; `router` + `shared_gate_inp` + `shared_swiglu` in Wave 13; `topk` + `shared_down` in Wave 14). Every remaining edge is a true data dependency.
- **QSA layers (10 scopes):** In Wave 3, `idx_q` (`7.2 us`) and `idx_k` (`4.2 us`) share the wave with `attn_q` (`40.5 us`). Because Metal's single `MTLComputeCommandEncoder(Concurrent)` uses a global `memoryBarrierWithScope(Buffers)` between waves, `42.8 us` of `qsa_index_prepare` (`4.7 us`) -> `qsa_index_scores` (`6.5 us`) -> `qsa_select_scan` (`24.9 us`) -> `qsa_expand_ids` (`6.7 us`) is blocked behind `attn_q` (`~0.36 ms/tok` theoretical across 10 layers). Overlapping them would require separate `MTLCommandQueue` + `MTLEvent` synchronization (20 extra encoder/event boundaries per token).
- **M4 bandwidth ceiling:** Concurrent memory-bound Wave-3 mat-vecs (`439 GB/s` + `377 GB/s`) contend on M4 Max's `503 GB/s` DRAM bus, absorbing `~0.86 ms` of the `2.149 ms` theoretical overlap (`10.442 -> 11.300 ms`).
