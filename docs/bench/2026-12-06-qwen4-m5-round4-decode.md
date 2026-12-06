# Qwen4 M5 Ultra Singleton Decode (Round 4): Shallow Register-Resident QSA Selector and Routed-Expert Architectural Findings

- **Date:** 2026-12-06
- **Model:** Qwen4-35B-A3B UD-Q4_K_XL (`qwen4exp`, 2048 hidden, 30 GDN + 10 QSA layers, 16Q/2KV, D256, 256 experts top-8)
- **Hardware:** Apple M5 Ultra (256 GB unified memory, 80 GPU cores, Metal 4 TensorOps, AC power)
- **Base commit:** `eb59122df` (main after M5 round 3)
- **Shipped commit:** `a05d33c32` (default-on promotion + real-model v3/v4 corpus witness)
- **Candidate & revert commits (all losers preserved in git history):**
  - `8c11733a2` -> reverted `c3c47e0a0`: 1-SG zero-barrier vectorized `Q4_K`/`Q5_K` routed expert gate/up (`QWEN_FN_MOE_GATE_UP_M5`)
  - `63f16c2b4` (+ test shape fix `3d06ac16a`) -> reverted `5f06029a0`: vectorized `Q5_K` routed down `split_rows2` (`QWEN_FN_MOE_DOWN_Q5K_M5`)
  - `f25913e6d` -> reverted `98f9b2139`: 2-SG multi-row `Q4_K`/`Q5_K` routed expert gate/up `k2048 r2/r4` (`QWEN_FN_MOE_GATE_UP_ROWS_M5`)
  - `b6dd88330` (split-vec half) -> reverted `050bb6014`: vectorized `QSA` split value (`QWEN_FN_QSA_SPLIT_VEC_M5`)
  - `b6dd88330` + `9b47b9235` + `a05d33c32` (winner): shallow register-resident QSA decode selector (`QWEN_FN_QSA_SELECT_SHALLOW_M5`, default on, `=0` rollback)
- **Scope:** Strictly Qwen4 singleton decode on Apple10 / tensor tier (`512 <= visible < 4096` blocks, 2K–16K context). Flash-Next, pre-Apple10 (M4), and `>= 16K` context (`visible >= 4096`) are untouched. Zero new GPU buffers.

## 1. Shipped Winner: `QWEN_FN_QSA_SELECT_SHALLOW_M5` (Default On, Bitwise Exact)

At `2K–16K` context (`512 <= visible < 4096` blocks), the incumbent `wide_decode_selector` gate (`WIDE_SELECTOR_MIN_VISIBLE = 4096`) fell back to `kernel_qwen4exp_qsa_select_scan_f32`, which re-reads the scores row from global memory on every radix pass (up to 8 radix passes + 2 compaction passes).

`QWEN_FN_QSA_SELECT_SHALLOW_M5` instantiates `QSA_SELECT_DECODE(4)` and `QSA_SELECT_DECODE(8)` in `kernels/qwen4exp_qsa_selector.metal` and dispatches them strictly for Qwen4 singleton geometry when `512 <= visible < 4096` with thread count capped at `<= 768` (`<= 24` simdgroups):
- `512 <= visible <= 3072` (2K–12K context, including `d8192` + generation where `visible = 2064`): `kernel_qwen4exp_qsa_select_decode4_f32` (`544` threads at `d8192`), reading each score once into 4 registers per thread (`keys[4]`).
- `3073 <= visible < 4096` (12K–16K context): `kernel_qwen4exp_qsa_select_decode8_f32` (`<= 512` threads).
- `visible >= 4096` (`>= 16K` context): unchanged on the existing default-on `WIDE_SELECTOR_KEYS = [16, 32]` (`decode16` / `decode32`). Extending `decode8` into `d32768` (`visible = 8192`, 1024 threads) regressed `QSA_sel(10)` from `258–266 us` to `285–289 us` (+10%) due to 32-SG threadgroup barrier overhead, which determined the strict `< 4096` / `<= 768`-thread boundary.

### Primary Decode Metric: Production GPU Token Loop (`fn_solo_bounds`, 3x32 uninstrumented tokens per arm)

#### Window A: `d8192` (`visible = 2064`, `decode4` @ 544 threads, `thermal = 0`, A-B-B-A at `98f9b2139`)

| Arm | Flag | Kernel | Thermal | Load (1m / 5m / 15m) start -> end | Ref samples (ms/t) | Ref median (ms/t) | Tok/s | `QSA_sel(10)` (us) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `sel_d8_A0` | `=0` | `select_scan_f32` | 0 | `34.28 29.19 25.09` -> `32.99 29.09 25.10` | `8.193, 8.189, 7.867` | `8.189` | `122.11` | `255.6` |
| `sel_d8_B0` | `=1` | `select_decode4_f32` | 0 | `32.99 29.09 25.10` -> `32.97 29.21 25.20` | `7.566, 7.646, 7.650` | `7.646` | `130.78` | `150.9` |
| `sel_d8_B1` | `=1` | `select_decode4_f32` | 0 | `32.97 29.21 25.20` -> `33.54 29.39 25.28` | `7.523, 7.704, 7.662` | `7.662` | `130.52` | `152.0` |
| `sel_d8_A1` | `=0` | `select_scan_f32` | 0 | `33.54 29.39 25.28` -> `32.67 29.35 25.31` | `8.326, 7.770, 8.314` | `8.314` | `120.27` | `218.0` |

- **Summary (`sel_d8`, pooled 6 vs 6):** `A_med = 8.191 ms/t (122.08 tok/s)` -> `B_med = 7.648 ms/t (130.75 tok/s)`, **`+7.10%` (`-0.543 ms/t`)**, **`strict = True`** (`max(B) = 7.704 < min(A) = 7.770`). `QSA_sel(10)` dropped **`218.0–255.6 us -> 150.9–152.0 us`** (`-31%` to `-41%`).

#### Window B (earlier 512-thread cap check at `f25913e6d`, `decode8` @ 288 threads, `thermal = 0`, A-B-B-A)

| Arm | Flag | Kernel | Thermal | Load start -> end | Ref samples (ms/t) | Ref median (ms/t) | Tok/s | `QSA_sel(10)` (us) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `sel_d8_A0` | `=0` | `select_scan_f32` | 0 | `24.74 22.95 21.72` -> `26.09 23.30 21.85` | `7.538, 7.596, 7.454` | `7.538` | `132.65` | `220.5` |
| `sel_d8_B0` | `=1` | `select_decode8_f32` | 0 | `26.09 23.30 21.85` -> `25.84 23.30 21.86` | `7.422, 7.405, 7.417` | `7.417` | `134.83` | `169.2` |
| `sel_d8_B1` | `=1` | `select_decode8_f32` | 0 | `25.84 23.30 21.86` -> `27.07 23.65 22.00` | `7.551, 7.516, 7.502` | `7.516` | `133.04` | `160.5` |
| `sel_d8_A1` | `=0` | `select_scan_f32` | 0 | `27.07 23.65 22.00` -> `27.49 23.84 22.09` | `7.744, 7.636, 7.614` | `7.636` | `130.96` | `223.7` |

- **Summary:** `A_med = 7.605 ms/t (131.49 tok/s)` -> `B_med = 7.462 ms/t (134.01 tok/s)`, **`+1.92%` (`-0.143 ms/t`)**; raising the cap from `512` to `768` threads unlocked `decode4` at `d8192` (`visible = 2064`) for a further `-10 to -18 us` on `QSA_sel(10)` (`160.5–169.2 -> 150.9–152.0 us`).

#### Secondary Metric: `qwen-bench suite --tg 128 -d 8192` (synchronous `forward_token + logits_copy`, separate processes at `a05d33c32`)

| Arm | Flag | Thermal | Power/Perf Warn | Load start -> end | Tok/s | ms/t |
| --- | --- | --- | --- | --- | --- | --- |
| `tg8k_A0` | `=0` | `0 -> 0` | `false / false` (AC) | `21.15 21.74 22.41` -> `20.75 21.62 22.35` | `85.31` | `11.723` |
| `tg8k_B0` | `=1` | `0 -> 0` | `false / false` (AC) | `20.75 21.62 22.35` -> `21.26 21.68 22.36` | `81.56` | `12.261` |
| `tg8k_B1` | `=1` | `0 -> 0` | `false / false` (AC) | `21.26 21.68 22.36` -> `22.26 21.87 22.41` | `84.98` | `11.767` |
| `tg8k_A1` | `=0` | `0 -> 0` | `false / false` (AC) | `22.26 21.87 22.41` -> `22.80 22.01 22.45` | `86.89` | `11.509` |

- Under busy host load (`~21–23`), synchronous `qwen-bench` `tg128` sits at `~11.7 ms/t` (`~4 ms/t` host/CPU sync overhead above the `~7.5 ms/t` GPU loop), swamping the `-0.07 ms` GPU kernel delta (`A_med = 86.10` vs `B_med = 83.27 tok/s`, `-3.28%`, `strict = False`).

## 2. Bitwise Witness & Verification Contracts (at `a05d33c32`)

- **Real-model v3 corpus (`qwen4_decode_m5_round4_corpus`, M5):** `4,308 / 4,308` full-vocab F32 rows bitwise exact (`top1 = 4308`, `dNLL = 0.000000000`, `mean_KL = 0.000000000`, `max_abs = 0.000000000`; `split_steps = 40,530`).
- **Real-model v4 corpus (`qwen4_decode_m5_round4_corpus`, M5):** `3,941 / 3,941` full-vocab F32 rows bitwise exact (`top1 = 3941`, `dNLL = 0.000000000`, `mean_KL = 0.000000000`, `max_abs = 0.000000000`; `split_steps = 36,860`).
- **Touched-module unit tests (M5):** `qwen4exp_qsa::` **53 passed, 0 failed** (including `decode_selector::singleton_compact_selector_preserves_ids_status_and_guards` extended to cover KPT `4, 8, 16, 32` across all 7 score/tie/NaN/Inf modes and guard sentinels).
- **Contract checks:** `comparison_tripwire` **10 passed, 0 failed** (M5); `cargo fmt --check`, `uv run scripts/reference/env_knobs.py --check --output docs/ENV.md`, and `uv run scripts/reference/acceptance_inventory.py` (**196 CPU acceptance tests passed**, 0 unclassified) all pass.

## 3. Rejected & Reverted Candidates (Recorded with Exact Wave Numbers)

### 3.1 Routed Expert Gate/Up & Down (3 Candidates — All Reverted)

All three routed-expert candidates tested in the real-schedule M5 GPU loop (`d8192`, `nodes` / `graph` mode) regressed vs incumbents (`kernel_expert_native_gate_up_q4_K_f32` at `17.8–18.5 us`/layer, `kernel_expert_native_gate_up_q5_K_f32_split` at `18.7–21.0 us`/layer, `kernel_expert_native_q5_K_f32_split_rows2` at `12.8 us`/layer):

| Candidate | Commit -> Revert | Kernel / Variant | Load start -> end | Incumbent (us) | Candidate (us) | Delta | Root cause |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1-SG zero-barrier vectorized gate/up (`Q4_K`/`Q5_K`) | `8c11733a2` -> `c3c47e0a0` | `t64 / t32 / t128` | `36.81->34.50` (base `37.17->33.64`) | `GU_Q4(24) = 435`, `GU_Q5(16) = 304–305` | `GU_Q4 = 464 / 445 / 447`, `GU_Q5 = 390 / 399 / 384` | `Q4 +2.3%..+6.7%`, `Q5 +26.3%..+31.2%` | Merging gate + up into 1 SG halved active SGs (`8,192 -> 4,096`) and increased register pressure (two weight streams + `yl/yh`). |
| Vectorized `Q5_K` routed down (`split_rows2`) | `63f16c2b4` -> `5f06029a0` | `t128 / t64` | `33.64->32.47` (base `34.50->30.56`) | `DN_Q5(16) = 204–205` (`12.8/layer`) | `DN_Q5 = 239 / 241` (`15.0/layer`) | `+17.2% / +17.6%` | Holding `8 x float4` live alongside `yl[16], yh[16]` + `uint2` vectors doubled live registers vs streaming scalar `split_rows2`. |
| 2-SG multi-row gate/up (`Q4_K`/`Q5_K`, `k2048 r2/r4`) | `f25913e6d` -> `98f9b2139` | `R1 (r2/r2)`, `R2 (r4/r2)`, `R3 (r4/r4)` | `23.18->24.63` (base `A0=22.79->23.18`, `A1=24.63->24.74`) | `GU_Q4 = 426.9 / 444.2`, `GU_Q5 = 299.8 / 336.1` | `GU_Q4 = 444.5 / 490.8 / 505.2`, `GU_Q5 = 325.1 / 333.7 / 353.1` | `Q4 +2%..+16%`, `Q5 +2%..+11%` | Preserved 2-SG gate/up split, but halving/quartering active SGs (`8,192 -> 4,096 / 2,048`) degraded DRAM latency hiding across 80 cores for random top-8 expert pointers (`x` = 8 KiB already fits in L1/SLC). |

**Architectural lesson (M5 routed experts):** On 80 cores with random top-8 expert pointers, occupancy (`8,192` SGs = `102.4` SGs/core at `r1`) is the primary DRAM latency-hiding mechanism. This is the exact complement of round 2's `Q6_K` down `R1` win (which *doubled* active SGs/core): any transform that halves active SGs or inflates live registers loses on M5 routed experts.

### 3.2 Vectorized QSA Split Value (`QWEN_FN_QSA_SPLIT_VEC_M5` — Reverted `050bb6014`)

| Window | Arm | Thermal | Load start -> end | Ref median (ms/t) | Tok/s | `QSA_sp(10)` (us) |
| --- | --- | --- | --- | --- | --- | --- |
| `spv_d8` | `A0 / B0 / B1 / A1` | `0 / 1 / 1 / 1` | `32.67->25.52` | `7.388 / 7.887 / 8.019 / 7.974` | `135.35 / 126.80 / 124.70 / 125.41` | `194.6 / 189.2 / 204.6 / 196.6` |
| `spv_d32` | `A0 / B0 / B1 / A1` | `1 / 1 / 1 / 1` | `24.53->27.24` | `7.899 / 8.159 / 8.493 / 8.244` | `126.60 / 122.57 / 117.75 / 121.30` | `206.7 / 191.5 / 243.8 / 278.8` |

- `d8192`: `A_med = 7.657` -> `B_med = 8.004 ms/t` (`-4.34%`, `sp` `195.6 vs 196.9 us`).
- `d32768`: `A_med = 8.151` -> `B_med = 8.302 ms/t` (`-1.82%`). Neutral/noise; cleanly removed in `050bb6014`.
