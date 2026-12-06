# Qwen4-35B-A3B M4 Max Decode Round-2 Lever Experiments (All Reverted)

Follow-up experiments to the round-2 8K decode census (`docs/bench/2026-12-06-qwen4-m4-decode-census-2.md`) on Apple M4 Max (`main` `90b16e4c6`, Qwen4-35B-A3B UD-Q4_K_XL). Both implemented levers were bitwise exact in unit tests and A-B-B-A qualified, then **reverted** because neither beat the incumbent end-to-end.

## 1. Lever 1: `Q4_K` Expert Gate/Up `K=2048` 4-Row-Per-Simdgroup (`aab8d5029`, reverted `1287bb9ca`)

- **Hypothesis:** Specialize `kernel_expert_native_gate_up_q4_K_f32_k2048_r4` (`8` channels/TG, `grid=[64,8,1]`, `128` threads) behind `QWEN4EXP_EXPERT_Q4K_GATE_UP_R4` to reuse `input[2048]` across 4 rows/simdgroup (`24` calls, `0.836 ms` in census).
- **Isolated Screen & Parity:** `0/4096` bit mismatches vs incumbent `r1`; 24x warm-bank microbenchmark improved `0.5553 -> 0.4332 ms` (`r2`) -> `0.3560 ms` (`r4`, `-35.9%`).
- **Real-Model 8K Census (`QWEN_FN_DECODE_DISPATCHES=1`, 8 tokens):** `kernel_expert_native_gate_up_q4_K_f32_k2048_r4` ran at **`0.864 ms`** (`36.02 us/call`, `iso_ms=13.424`) vs baseline `r1` **`0.836 ms`** (`34.82 us/call`). In the cold 24-layer model (`226.49 MB` streaming from DRAM), `r4`'s 4x lower TG count (`512` vs `2048`) and higher register pressure hurt DRAM latency hiding compared to `r1`.
- **Separate-Process A-B-B-A (`tg128`, `load 3.01 -> 0.77`, `thermal_warning_recorded=false`):**
  - `d0`: `A1=75.586`, `B1=72.774`, `B2=76.756`, `A2=81.477 tok/s` | `A=78.531` -> `B=74.765 tok/s` (`+0.633 ms`, `-4.80%`).
  - `d8192`: `A1=72.205`, `B1=70.344`, `B2=71.628`, `A2=71.018 tok/s` | `A=71.612` -> `B=70.986 tok/s` (`+0.123 ms`, `-0.87%`).
  - `d32768`: `A1=68.887`, `B1=68.825`, `B2=73.112`, `A2=68.887 tok/s` | `A=68.887` -> `B=70.968 tok/s` (`-0.413 ms`, `+3.02%`).

## 2. Lever 2: `QSA` Split Merge `tg=256` (`ef2d143c1`, reverted `90d8d6e76`)

- **Hypothesis:** Widen `kernel_qwen4exp_qsa_split_merge_f32` (`10` calls, `0.252 ms`, `grid=[16,1,1] tg=[32,1,1]`) to `tg=256` (`1` thread per head dim `0..255`) behind `QWEN_FN_QSA_SPLIT_MERGE_TG256` (`kernel_qwen4exp_qsa_split_merge_tg256_f32`), preserving exact split-accumulation order.
- **Isolated Screen & Parity:** 10x isolated microbenchmark improved `2.4090 -> 1.4485 ms` (`-39.9%`); `qwen4exp_qsa` 52/52 passed.
- **Real-Model 8K Census:** `kernel_qwen4exp_qsa_split_merge_tg256_f32` ran at **`0.222 ms`** (`22.15 us/call`, `iso_ms=13.257`) vs baseline `0.252 ms` (`25.21 us/call`) — only `-0.030 ms/tok` (`0.23%` of 8K wall) because 16 TGs × 32 KB is dispatch-bound.
- **Separate-Process A-B-B-A (`tg128`, `load 9.28 -> 2.92`, `thermal_warning_recorded=false`):**
  - `d0` (does not invoke `split_merge`): `A1=81.730`, `B1=81.094`, `B2=81.338`, `A2=75.027 tok/s` | `A=78.379` -> `B=81.216 tok/s` (`-0.469 ms`, `+3.62%`).
  - `d8192`: `A1=77.602`, `B1=75.355`, `B2=72.875`, `A2=73.222 tok/s` | `A=75.412` -> `B=74.115 tok/s` (`+0.225 ms`, `-1.72%`).
  - `d32768`: `A1=74.148`, `B1=70.226`, `B2=71.251`, `A2=69.140 tok/s` | `A=71.644` -> `B=70.739 tok/s` (`+0.162 ms`, `-1.26%`).

## 3. Additional Screened Candidate (Not Implemented)

- **`HC rms_norm` (`84` calls, `0.387 ms`):** Isolated 84x microbenchmark showed incumbent `tg=1024` (`1.2014 ms`) already beats `tg=256` (`1.8762 ms`) and `tg=128` (`2.4583 ms`).
