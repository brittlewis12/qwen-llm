# Qwen4 M5 Routed Expert Tensor Tile (Negative Result — Removed)

- **Model & Host:** Qwen4-35B-A3B UD-Q4_K_XL on Apple M5 Ultra (Metal 4 TensorOps).
- **Tested Change (Removed):** Geometry-predicate routing (`H2048 / F512 / E256 / top-8` and `Q4_K`/`Q5_K`/`Q6_K` pairs) enabling the Metal 4 A3B expert tensor tile (`metal_forward/prefill_gemm.rs`) for `qwen4exp` packed prefill (rebased onto `main` `ef96c2106` as `ea18a8ca6`, then removed after failing the quality bar).

## Unit & Parity Tests (M5)

- `qwen4exp_moe`: 39 passed, 0 failed, 5 ignored (including `a3b_prefill_tensor_matches_generic_at_released_geometry`).
- `metal_forward::prefill_gemm`: 12 passed, 0 failed, 1 ignored.

## Full-Vocabulary Quality (`qwen4_prefill_a3b_expert_tensor_quality`)

Bar: `|delta_nll| <= 0.005`, `mean_kl <= 0.01`.

| Corpus | Scored Tokens | Arm A (`generic`) Mean NLL | Arm B (`tensor tile`) Mean NLL | `delta_nll` | `mean_kl` | Exact Rows | Result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `v3` | 4,308 | 1.833552 | 1.833095 | -0.000457 | 0.009524 | 0 | Pass (borderline KL) |
| `v4` | 3,941 | 4.848097 | 4.899556 | **+0.051460** | **0.183249** | 0 | **FAIL** |

## 2,048-Row Stage Profile (`QWEN4EXP_PACKED_PREFILL_PROFILE=1`)

Measured on M5 with `observer_accepted=true`:

- Baseline: `command_gpu_ms = 903.80 ms` (`prefill_tps = 2258.33 tok/s`).
- With A3B expert tensor tile (load `5.19`): `command_gpu_ms = 845.58 ms` (`prefill_tps = 2413.28 tok/s`), **`-58.22 ms` (`-6.44%`)**.

## Disposition

Rejected and removed. Although the tensor tile saved `58.22 ms` (`-6.44%`) at 2,048 rows, its operand precision exceeded the `v4` quality tolerance by ~10x on `|dNLL|` (`0.051460` vs `0.005`) and ~18x on `mean_kl` (`0.183249` vs `0.01`). Separate-process A-B-B-A was skipped after the `v4` failure.
