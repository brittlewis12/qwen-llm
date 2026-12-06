# Qwen4 exact-order routed experts (decode)

Qwen4-35B-A3B UD-Q4_K_XL, M4 Max, 128 GB. Base: main `0a23c9924` (HC decode and
router tail already landed, so the decode baseline here is ~75-77 tok/s, not
the ~60 of the earlier expert packet). One clean release `qwen-bench` built at
`5319e62e6` (`build_dirty` 0) served the L1* windows; after the geometry gate
`885985043` (no change at the released geometry) a second clean build served the
C1all confirmation windows. Each window is four separate processes in A B B A order under the build lock and
the Metal lease, A and B differing only in the environment knobs listed, so the
binary-versus-checkout identity check passes. Thermal status nominal before and
after every run (recorded in the run host files). Machine shared; the load
average at the start of every run is in the table.

## What changed

Three exact-order routed-expert levers. Each keeps `expert_native`'s per-row
arithmetic and reduction order, so the outputs are bitwise those of the
incumbent two-dispatch / one-row kernels; they differ only in how rows and
dispatches map onto the GPU. All are Qwen4-only entry points
(`encode_all_slots_gate_up_swiglu_native_fused_qwen4exp`,
`encode_all_slots_down_native_qwen4exp`); `fused_gate_up_name`, the generic
`_fused`/`_fused_tokens` entry points and every existing kernel body are
untouched (the diff of `expert_native.rs`, `expert_native.metal` has no deleted
line, and a test asserts the generic fused entry still emits two Q5_K
dispatches).

| lever | commit | knob (default on, 0 rolls back) |
|---|---|---|
| Q4_K gate/up in one dispatch (existing `kernel_expert_native_gate_up_q4_K_f32`) | `7d5cdd8d9` | `QWEN4EXP_EXPERT_FUSED_GATE_UP` |
| Q5_K gate/up in one dispatch (`kernel_expert_native_gate_up_q5_K_f32_split`, the Q5_K split row dot in the fused layout) | `62fa6667e` | `QWEN4EXP_EXPERT_FUSED_GATE_UP_Q5K` |
| Q5_K down, two channels per simdgroup (`kernel_expert_native_q5_K_f32_split_rows2`) | `034369ec8` | `QWEN4EXP_EXPERT_Q5K_DOWN_ROWS2` |

The Q5_K down rows have two blocks (K=512), so the one-row split kernel leaves
lanes with `lane % 4 >= 2` without work. The paired kernel gives those lanes
the next channel's blocks, shuffles their partials (`simd_shuffle_xor(.., 2)`)
to the lane position the one-row kernel would have used, and reduces each
channel with its own `simd_sum` over a vector that is lane for lane the
one-row kernel's (partials in lanes `% 4 < 2`, +0.0 elsewhere). Layers: Q4_K
gate/up 24, Q5_K gate/up 16, Q5_K down 16 (Q6_K down, 24 layers, already runs
the A3B fused kernel).

Later commits: `5319e62e6` the real-model witness below, `885985043` limits the
three routes to the released H2048/F512/E256/top-8 geometry so other `qwen4exp`
models keep the generic dispatches (unit test
`exact_expert_routes_are_inert_outside_the_released_geometry`).

## Bitwise evidence

- Kernel tests (`metal::expert_native::tests`, 43 pass / 11 ignored):
  `native_qwen4_fused_gate_up_is_qwen4_only_and_bitwise` (Q5_K at K=768/2048,
  Q4_K, odd and half-filled channel counts, ready and rejected routes, invalid
  ids; generic fused entry keeps two Q5_K dispatches) and
  `native_q5_k_down_rows2_equals_one_row_bitwise` (K=256/512, m = 7/8/513/2048,
  duplicate and invalid experts, rejected route; K=768 keeps the one-row
  dispatch). All outputs compared as bits.
- Real model, teacher-forced decode, all three routes off versus on, every
  full-vocabulary row (`qwen4_decode_exact_experts_corpus`, a control arm
  repeats the reference): **v3 4,308/4,308 rows bitwise, v4 3,941/3,941
  bitwise** (dNLL, KL and max abs difference exactly 0; mean NLL 1.835140 /
  4.857892). The Q6_K A3B down route is on in all arms.
- `qwen4exp_moe` lib tests 38 pass (5 ignored), `comparison_tripwire` 10/10,
  `cargo fmt --check` clean. The new entry points are reached only by the Qwen4 singleton route at the
  released geometry; the ordinary Qwen MoE path and Flash-Next are not.

## Census (8K decode, isolated kernel ms/token, 32 rows)

| arm | routed-expert kernels (calls/token, ms) | gate/up + Q5_K down ms | all kernels ms | dispatches/token |
|---|---|---:|---:|---:|
| all off | `expert_native_q5_K_f32_split` 48 1.214; `expert_native_q4_K_f32` 48 0.912 | 2.126 | 12.690 | 1129.1 |
| Q4_K gate/up | `expert_native_q5_K_f32_split` 48 1.230; `gate_up_q4_K_f32` 24 0.784 | 2.014 | 12.597 | 1105.1 |
| + Q5_K gate/up | `gate_up_q4_K` 24 0.789; `gate_up_q5_K_f32_split` 16 0.633; `q5_K_f32_split` 16 0.487 | 1.909 | 12.638 | 1089.1 |
| + Q5_K down (default) | `gate_up_q4_K` 24 0.788; `gate_up_q5_K_f32_split` 16 0.633; `q5_K_f32_split_rows2` 16 0.329 | 1.750 | 12.420 | 1089.1 |

The three levers move **0.376 ms/token (17.7%) of the routed-expert gate/up and
Q5_K down kernels** and remove 40 dispatches per token; Q6_K down is 0.53 ms in
every arm. Whole-census totals carry about +/-0.1 ms of run-to-run drift in
other kernels, so only the expert rows are attributed.

## tg128 samples (tokens/s; every sample)

| window | test | A1 | B1 | B2 | A2 | mean A | mean B | B/A | load avg at start of each run |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| L1a Q4_K gate/up fused (A: all routes off; B: Q4_K only) | tg128 | 77.19 | 77.83 | 76.53 | 74.95 | 76.07 | 77.18 | 1.0146 | 3.40 4.43 6.57 / 3.21 4.37 6.53 / 3.03 4.31 6.50 / 2.95 4.27 6.47 |
| L1a  | tg128@d8192 | 70.86 | 72.40 | 72.51 | 70.48 | 70.67 | 72.46 | 1.0253 | 2.95 4.27 6.47 / 2.56 4.07 6.34 / 2.32 3.92 6.23 / 2.15 3.78 6.12 |
| L1a  | tg128@d32768 | 69.37 | 71.29 | 70.02 | 69.54 | 69.45 | 70.65 | 1.0173 | 2.03 3.62 6.00 / 1.88 3.25 5.66 / 3.29 3.37 5.48 / 2.62 3.18 5.22 |
| L1b Q5_K gate/up fused (A: Q4_K only; B: + Q5_K gate/up) | tg128 | 76.81 | 76.28 | 77.75 | 75.81 | 76.31 | 77.01 | 1.0092 | 2.52 3.04 4.99 / 2.72 3.07 4.99 / 2.82 3.09 4.99 / 2.82 3.09 4.99 |
| L1b  | tg128@d8192 | 71.84 | 74.27 | 72.60 | 75.57 | 73.71 | 73.43 | 0.9963 | 2.76 3.07 4.97 / 2.60 3.02 4.91 / 3.46 3.21 4.92 / 3.15 3.15 4.86 |
| L1b  | tg128@d32768 | 71.54 | 70.80 | 68.77 | 71.56 | 71.55 | 69.78 | 0.9753 | 2.76 3.06 4.79 / 2.34 2.92 4.59 / 1.80 2.60 4.32 / 1.95 2.49 4.14 |
| L1b-r2 Q5_K gate/up fused, repeat 2 | tg128 | 77.32 | 76.83 | 76.89 | 76.11 | 76.72 | 76.86 | 1.0018 | 5.59 2.90 3.11 / 6.07 3.20 3.21 / 5.90 3.21 3.22 / 5.51 3.17 3.20 |
| L1b-r2  | tg128@d8192 | 72.06 | 72.36 | 74.37 | 72.61 | 72.33 | 73.36 | 1.0142 | 5.15 3.14 3.19 / 4.10 3.03 3.15 / 3.50 2.96 3.12 / 2.91 2.87 3.08 |
| L1b-r2  | tg128@d32768 | 70.82 | 70.83 | 71.91 | 70.35 | 70.58 | 71.37 | 1.0112 | 2.59 2.79 3.05 / 3.03 2.88 3.06 / 3.19 2.94 3.06 / 2.27 2.71 2.97 |
| L1b-r3 Q5_K gate/up fused, repeat 3 | tg128 | 76.35 | 76.13 | 77.79 | 75.70 | 76.03 | 76.96 | 1.0123 | 1.90 2.50 2.86 / 1.99 2.51 2.87 / 2.07 2.52 2.87 / 2.07 2.51 2.86 |
| L1b-r3  | tg128@d8192 | 72.65 | 72.57 | 72.19 | 71.14 | 71.90 | 72.38 | 1.0067 | 2.06 2.50 2.85 / 2.07 2.47 2.83 / 1.96 2.42 2.81 / 1.75 2.34 2.77 |
| L1b-r3  | tg128@d32768 | 69.90 | 70.53 | 70.29 | 69.91 | 69.91 | 70.41 | 1.0071 | 1.53 2.25 2.73 / 2.34 2.30 2.70 / 2.18 2.27 2.65 / 1.86 2.14 2.57 |
| L1c Q5_K down paired rows (A: without; B: with) | tg128 | 76.30 | 77.20 | 78.08 | 77.49 | 76.90 | 77.64 | 1.0097 | 2.84 2.61 4.05 / 2.77 2.60 4.03 / 2.63 2.57 4.02 / 2.50 2.54 4.00 |
| L1c  | tg128@d8192 | 74.23 | 75.99 | 72.74 | 73.15 | 73.69 | 74.37 | 1.0092 | 2.46 2.54 3.99 / 2.40 2.52 3.94 / 2.26 2.48 3.90 / 2.75 2.56 3.89 |
| L1c  | tg128@d32768 | 70.63 | 71.20 | 71.40 | 70.73 | 70.68 | 71.30 | 1.0088 | 2.53 2.53 3.85 / 2.20 2.46 3.71 / 1.73 2.25 3.52 / 1.69 2.15 3.38 |
| L1all All three (A: all off; B: default) | tg128 | 75.31 | 77.19 | 77.17 | 76.15 | 75.73 | 77.18 | 1.0191 | 2.12 2.19 3.30 / 2.11 2.19 3.29 / 2.18 2.20 3.29 / 2.25 2.22 3.28 |
| L1all  | tg128@d8192 | 72.66 | 74.06 | 73.45 | 71.58 | 72.12 | 73.75 | 1.0227 | 2.15 2.20 3.27 / 2.22 2.21 3.25 / 2.34 2.23 3.23 / 2.16 2.20 3.20 |
| L1all  | tg128@d32768 | 69.12 | 71.70 | 71.88 | 69.22 | 69.17 | 71.79 | 1.0379 | 1.96 2.15 3.16 / 2.24 2.20 3.09 / 2.07 2.12 2.98 / 2.14 2.13 2.91 |
| C1all All three again on the final HEAD binary (geometry gate added) | tg128 | 75.74 | 77.57 | 77.44 | 77.64 | 76.69 | 77.51 | 1.0107 | 4.42 6.38 4.64 / 3.88 6.16 4.60 / 4.29 6.21 4.62 / 4.29 6.21 4.62 |
| C1all  | tg128@d8192 | 70.81 | 72.76 | 73.33 | 70.64 | 70.72 | 73.04 | 1.0328 | 4.11 6.14 4.61 / 3.51 5.87 4.54 / 2.87 5.53 4.46 / 2.63 5.30 4.40 |
| C1all  | tg128@d32768 | 69.81 | 70.94 | 71.17 | 69.40 | 69.61 | 71.06 | 1.0208 | 2.59 5.07 4.34 / 2.44 4.47 4.17 / 2.07 3.88 3.97 / 2.02 3.47 3.81 |

Per-lever means of B/A over the windows above (d0 / 8K / 32K): Q4_K gate/up
1.0146 / 1.0253 / 1.0173; Q5_K gate/up (three windows each) 1.0078 / 1.0057 /
0.9979, 7 of 9 windows above 1 and the first 32K window 0.9753 with a low B2
sample; Q5_K down 1.0097 / 1.0092 / 1.0088; all three together
**1.0191 / 1.0227 / 1.0379**, and **1.0107 / 1.0328 / 1.0208** again on the
final HEAD binary (two-window means 1.015 / 1.028 / 1.029). Absolute run-to-run noise (A1 vs A2) is 1-4%
in this shared-machine setting, so the per-lever 8K and 32K figures other than
Q4_K gate/up and the combined window are within noise; the isolated census is
the sharper evidence for them.

## Tried and rejected (no code kept)

Census-only experiments on dirty-tree builds, ms/token of the Q4_K gate/up
kernel unless noted, patch files kept with the run artifacts:

- **16-byte quant loads for Q4_K** (`expert_dequantize_q4_K`, decoded values
  bitwise equal): 0.783 vs 0.789 ms, neutral.
- **K=2048 specialization that issues all four fragment loads before the FMA
  chain** (same FMA order): decoded floats up front 1.517 ms, raw fragments up
  front 1.318 ms, against 0.78 ms. Worse; the fused Q4_K kernel is not
  load-instruction bound. Per-call time (~33 us for 9.4 MB, 285 GB/s) looks
  like a ~8 us fill/drain on top of a ~19 us byte floor.
- **Single-simdgroup guarded top-k twin** (each lane holds N/32 logits, no
  barriers, selection/ties/nonfinite fallback/softmax bitwise the SIMD
  threadgroup kernel's in the unit tests): two-reduction form 0.431 ms vs 0.292
  ms for the incumbent over 40 calls, ballot form 0.356 vs 0.291 ms. The
  8-round selection is latency-bound on cross-lane reductions; the barrier
  version is faster. Not committed.
- **Router GEMV with a running top-k** and the fused top-k + shared-gate dot:
  not built. The top-k stage is ~7 us per call with 8 sequential reductions
  either way, and the singleton router order (router, top-k, gate) was just
  restored on main; L27 found launch removal alone did not pay on the M4.

## Not covered

The batched route (`decode_batch`, `_fused_tokens`) is untouched and unmeasured:
it keeps two Q5_K dispatches. Prefill, the MoE epilogue (weighted sum, axpy)
and the M5 are out of scope.
