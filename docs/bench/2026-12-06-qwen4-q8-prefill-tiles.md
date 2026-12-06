# Qwen4 Prefill Q8_0 Projection Mat-Mat Tiles (M4 Max)

- **Model:** Qwen4-35B-A3B UD-Q4_K_XL on Apple M4 Max (`7a0d95d8b` off `main` `1f2f25f7a`).
- **Scope:** Exact-order `Q8_0` prefill projection tiles gated exclusively to `qwen4exp` callers via `crates/qwen-llm/src/qwen4exp_prefill_tensor/q8_prefill.rs` (`QWEN_FN_M4_Q8_PREFILL_TILES`, default on, rollback `=0`). Non-`qwen4exp` families and generic `kernel_mat_mat_q8_0_f32` (`64x32x32`) are untouched.

## Kernel Variants & Shape Dispatch

Incumbent `kernel_mat_mat_q8_0_f32` (`64x32x32`) already runs at ~13.1-13.7 TF/s (~50% of M4 Max's ~27 TF/s F16 peak) on large shapes. Four bitwise-exact variants in `kernels/qwen4exp_q8_prefill.metal` preserve the exact K-major reduction order while matching tile geometry to Qwen4's `Q8_0` shapes:

| Kernel | TGEM / Threads | Dispatched Shapes | Isolated M=512 (per-call / total) | Isolated M=2048 (per-call / total) |
| --- | --- | --- | --- | --- |
| `64x64x32_swz` | 8192 B / 128 | `2048->8192` (40x), `2048->4096` (30x), `4096->2048` (40x @ M>=1024), `512->2048` (40x @ M>=1024) | `1.2850->1.2431 ms` (`-1.68 ms`), `0.6537->0.6362 ms` (`-0.52 ms`) | `5.0046->4.8391 ms` (`-6.62 ms`), `2.5221->2.4570 ms` (`-1.95 ms`), `2.5625->2.4703 ms` (`-3.69 ms`), `0.3278->0.3213 ms` (`-0.26 ms`) |
| `32x32x32_2sg` | 4096 B / 64 | `8192->256` (80x @ M>=1024) | — | `0.7567->0.7293 ms` (`-2.20 ms`) |
| `32x16x32` | 3072 B / 128 | `8192->256` (80x @ M<1024) | `0.2796->0.2594 ms` (`-1.62 ms`) | — |
| `32x32x32` | 4096 B / 128 | `2048->512` (100x @ M<1024) | `0.1184->0.1086 ms` (`-0.98 ms`) | — |

Combined isolated `Q8_0` projection reduction: **~4.8 ms** at `M=512` and **~14.7 ms** at `M=2048`.

Rejected during screening (not retained): non-swizzled `64x64x32`, non-swizzled `64x32x64`, `64x32x32_fast` (no `simdgroup_barrier(mem_none)`), `64x16x32_swz`, and `64x64x32_pipe` (register pressure).

## Bitwise & Quality Qualification

- **Kernel unit test (`m4_q8_prefill_tiles_are_bitwise_with_incumbent_and_guards`):** `0/32768` mismatches against incumbent `kernel_mat_mat_q8_0_f32`.
- **Full-vocabulary model quality (`qwen4_prefill_q8_tiles_quality`):**
  - `v3`: **4,308 / 4,308** exact rows (`delta_nll = 0.0`, `mean_kl = 0.0`).
  - `v4`: **3,941 / 3,941** exact rows (`delta_nll = 0.0`, `mean_kl = 0.0`).
- **Touched module tests:** `comparison_tripwire` 10/10, `qwen4exp_prefill_tensor` 12/12, `metal_forward::prefill_gemm` 12/12 (1 ignored).

## Stage Profile (2,048 Tokens)

Measured with `QWEN4EXP_PACKED_PREFILL_PROFILE=1` (`observer_accepted=true`, `raw_coverage=1.000000`) toggling `QWEN_FN_M4_Q8_PREFILL_TILES` (`0` vs `1`):

- `command_gpu_ms`: `1425.80 ms` (`1432.15 tok/s`) -> **`1413.58 ms`** (`1444.05 tok/s`), **`-12.21 ms`**.
- `L5` (`GatedDeltaNet`) `block.mixer`: `15.089 -> 14.592 ms` (**`-0.497 ms`**).
- `L7` (`QwenSparseAttention`) `block.mixer`: `19.935 -> 19.688 ms` (**`-0.247 ms`**).

## Separate-Process A-B-B-A (`qwen-bench suite`)

Clean release `qwen-bench suite --pp 512,2048,4096 --runs 1 --seed 1 -o json` under build lock and Metal lease with 15s cooldown between samples (`thermal_warning_recorded=false`, `performance_warning_recorded=false`, `cpu_power_status_recorded=false`, system load `2.20` -> `2.52`):

| Prompt | A1 (`0`) | B1 (`1`) | B2 (`1`) | A2 (`0`) | A Mean | B Mean | Delta |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pp512` | 415.94 ms (1230.95 t/s) | 411.37 ms (1244.63 t/s) | 412.93 ms (1239.92 t/s) | 417.16 ms (1227.34 t/s) | 416.55 ms (1229.15 t/s) | **412.15 ms (1242.28 t/s)** | **-4.40 ms (-1.06%)** |
| `pp2048` | 1466.82 ms (1396.21 t/s) | 1454.34 ms (1408.20 t/s) | 1454.88 ms (1407.68 t/s) | 1465.31 ms (1397.65 t/s) | 1466.07 ms (1396.93 t/s) | **1454.61 ms (1407.94 t/s)** | **-11.46 ms (-0.78%)** |
| `pp4096` | 3554.60 ms (1152.31 t/s) | 3546.67 ms (1154.89 t/s) | 3533.66 ms (1159.14 t/s) | 3558.70 ms (1150.98 t/s) | 3556.65 ms (1151.65 t/s) | **3540.17 ms (1157.01 t/s)** | **-16.48 ms (-0.46%)** |

*(Note: An initial back-to-back A-B-B-A without cooldown exhibited monotonic chassis-soak drift across all four runs: `1466.83 -> 1521.18 -> 1598.07 -> 1644.34 ms` at `pp2048` and `3554.10 -> 3739.93 -> 3905.73 -> 3949.90 ms` at `pp4096`.)*
