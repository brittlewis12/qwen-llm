# Qwen4 singleton Q8 projection bandwidth on M4

## Scope and diagnosis

M4 Max, 128 GB, macOS 15, no TensorOps; Qwen4-35B-A3B UD-Q4_K_XL,
both shards. Base `02ebe78a5` (including the landed decode and prefill
gates), candidate `f31f7ceee`. The
[prior census](../2026-12-05-qwen4-m4-baseline/README.md) identifies
332 Q8_0 singleton matvecs and 1,497.38 MB of their weights per token.
They take about 7.07 ms at 8K, far from the LM head's streaming roof.

The ordinary LCPP route schedules 128 threads / two output rows. Each of
four 32-lane SIMDgroups owns an eight-block K stripe, with eight quants per
lane per block. K256 has eight blocks: three SIMDgroups are idle. K512 has
sixteen: two are idle. At HC-up K256/N8192 the incumbent grid is 4096
threadgroups (524,288 threads), to read only 2.23 MB. At shared-down
K512/N2048 it is 1024 threadgroups. The large K2048 projections also launch
more threadgroups than needed for their weight traffic.

The existing generic short-K Q8 kernel changes the reduction order; the
previous HC-up experiment demonstrated why preserving order matters to
Qwen4. The existing FFN projection packet is tensor-tier and excludes the
Q8 shared pair. The existing exact Q8 x3 packet uses the old two-row body;
the wide QSA query benefits from the new tile, so replacing it with x3 was
not chosen. This lane adds a layout-only variant rather than broadening
these numerically or geometrically incompatible paths.

- R4/G1: four rows per SIMDgroup, 16 per threadgroup for K256, grid 512
  instead of 4096.
- R4/G2: four rows per two-SIMDgroup logical group, eight per TG for K512,
  grid 256 instead of 1024.
- R4/G4: four rows per four-SIMDgroup group for K2048, half the grid.
  Same per-lane dot, block scale, K32-block step and both 32-lane
  reductions; absent stripe partials are explicit +0. The G1 case has
  no intergroup barrier; G2/G4 have one instead of two.

No new runtime buffers. The original Q8 dispatcher and shader are
untouched. Call sites are Qwen4 singleton HC up, shared down, GDN
qkv/gate and QSA query only, gated to the measured shape and pre-Apple10
SIMD devices, respecting `QWEN_MATVEC_Q8_0_LCPP=0`. The M5, Flash-Next,
other families, dedicated batched paths and routed-expert paths are not
changed.

## Shape screen (directional, not native speed evidence)

Before model qualification, screened the R2/R4/R8 layouts under both locks,
same-process alternating GPU command timings over independent weight
buffers (~68–136 MiB per cohort), with warmups. Values below are microseconds
per dispatch, both chronological samples for each variant. This synthetic
stream does not replicate the model's cache/command context; the separate
native ABBA and census below are the speed evidence.

| K × N | buffers | LCPP R0 | R2 | R4 | R8 | Decision |
|---|---:|---:|---:|---:|---:|---|
| 256 × 8192 | 45 | 90.864/89.773 | 27.464/27.203 | 19.655/19.928 | 22.332/22.714 | R4 |
| 512 × 2048 | 64 | 27.037/27.172 | 16.676/16.747 | 15.277/15.299 | 18.667/18.572 | R4 |
| 8192 × 256 | 45 | 24.795/21.634 | 24.769/25.122 | 37.138/35.192 | 68.836/56.057 | incumbent |
| 2048 × 8192 | 8 | 98.094/91.807 | 60.458/92.703 | 51.078/85.047 | 57.156/54.365 | R4 |
| 2048 × 4096 | 11 | 46.750/47.864 | 33.231/29.913 | 28.708/28.341 | 31.731/32.216 | R4 |
| 2048 × 512 | 64 | 14.409/6.861 | 12.482/6.855 | 9.289/7.383 | 15.363/13.829 | incumbent |
| 4096 × 2048 | 11 | 21.163/21.004 | 21.000/20.886 | 21.860/21.568 | 22.958/22.432 | incumbent |

K8192/N256 (HC down) loses occupancy with larger row tiles, K4096/N2048
is already near its practical streaming bandwidth in this screen, and
K2048/N512 is inconclusive. Those call sites are unchanged. Screen drift is
visible in the K2048/N8192 and N512 pairs. Only R4 at the four winning
cohorts enters native qualification; all R2/R8 screen variants and the
temporary microbench were removed from the product. No screen-only speed
claim.

## Correctness and procedure

The screen primitive matched incumbent LCPP **bitwise** for every tested
K/N/row tile (including K32, K256, K288, K512, K544, odd/tail output widths,
signed-zero inputs, two-byte weight and shifted F32 buffers with guards).
The final R4 parity and invalid-binding/alias-before-dispatch tests passed
2/2. No F32 arithmetic change or tolerance relaxation.

Reused the established full-vocabulary teacher-forced singleton replay
(the landed guarded top-k and split decode enabled in **both** arms).
Every candidate row actually exercised 191 tiled projections; the control
exercised zero. No packed-prefill comparison.

| Corpus | Targets | Candidate tile calls | Bitwise rows | dNLL | mean KL |
|---|---:|---:|---:|---:|---:|
| v3 | 4308 | 822828 | 4308 | 0 | 0 |
| v4 | 3941 | 752731 | 3941 | 0 | 0 |

Built with `cargo test -p qwen-llm --lib --no-run` and
`cargo build --release -p qwen-cli --bin qwen-bench` under the build lock.
The saved test executable uses the production Metal lease;
`q8_0_exact_tile_` filter (2 passed), then
`qwen4_decode_gate_q8_tiles_corpus --ignored --nocapture --test-threads=1`
with `FLASH_PREFILL_MODEL` and `QWEN_QWEN4_REPLAY_IDS` (v3/v4 both pass).

Native performance: one clean candidate binary `f31f7ceee`,
`qwen-bench suite -m MODEL --tg 128 --depth 0,8192,32768 --runs 1 --seed 1`,
default warmups, untimed packed prefixes, timed forward_token+logits_copy.
Separate processes ABBA, nice0, both the build lock and Metal lease.
A sets `QWEN_FN_Q8_0_EXACT_TILES=0`; B sets 1. All build identities match,
AC/power mode 2, no recorded thermal/performance/CPU-power warnings.
Load averages are given with every arm; no samples discarded. The census
is separate from performance: `QWEN_FN_DECODE_DISPATCHES=1` with
`--tg 8 --depth 8192 --runs 1 --seed 1`, last eight timed rows, isolated
kernel sum, not a second wall-time claim.

## Timing: all samples (tokens/s, wall ms/token in parentheses)

| Arm | d0 | d8192 | d32768 | load 1/5/15 start → end |
|---|---:|---:|---:|---|
| A1 | 61.551 (16.247) | 57.994 (17.243) | 56.303 (17.761) | 7.37/7.73/8.04 → 4.93/6.91/7.69 |
| B2 | 69.935 (14.299) | 65.092 (15.363) | 63.026 (15.867) | 4.93/6.91/7.69 → 4.29/6.20/7.33 |
| B3 | 69.857 (14.315) | 64.651 (15.468) | 62.017 (16.125) | 4.29/6.20/7.33 → 4.82/5.70/7.00 |
| A4 | 61.629 (16.226) | 57.623 (17.354) | 56.565 (17.679) | 4.82/5.70/7.00 → 4.63/5.28/6.68 |

| Depth | mean A | mean B | B/A |
|---:|---:|---:|---:|
| 0 | 61.590 | 69.896 | 1.1349x |
| 8192 | 57.808 | 64.872 | 1.1222x |
| 32768 | 56.434 | 62.521 | 1.1079x |

## 8K dispatch census

A: 8 timed rows, overflow 0, 1464.50 dispatches/token; isolated kernel sum 17.1018 ms.

Top five:
- `kernel_mat_vec_q8_0_f32_lcpp`: 7.0281 ms, 332.00 calls/token.
- `kernel_expert_native_q5_K_f32_split`: 1.2272 ms, 48.00 calls/token.
- `kernel_expert_native_q4_K_f32`: 0.9060 ms, 48.00 calls/token.
- `kernel_mat_vec_q6_K_f32`: 0.8439 ms, 1.00 calls/token.
- `kernel_qwen4exp_qsa_attention_logits_f16`: 0.6339 ms, 10.00 calls/token.

All Q8 singleton matvecs: 332.00 calls/token, 7.0281 ms, 213.1 GB/s (same logical 1497.38 MB/token).

| Q8 kernel | Grid | Threads | Calls/token | ms/token |
|---|---|---|---:|---:|
| `kernel_mat_vec_q8_0_f32_lcpp` | (128, 1, 1) | (128, 1, 1) | 81.00 | 0.8243 |
| `kernel_mat_vec_q8_0_f32_lcpp` | (256, 1, 1) | (128, 1, 1) | 20.00 | 0.1225 |
| `kernel_mat_vec_q8_0_f32_lcpp` | (1024, 1, 1) | (128, 1, 1) | 80.00 | 1.4380 |
| `kernel_mat_vec_q8_0_f32_lcpp` | (2048, 1, 1) | (128, 1, 1) | 30.00 | 0.6538 |
| `kernel_mat_vec_q8_0_f32_lcpp` | (4096, 1, 1) | (128, 1, 1) | 121.00 | 3.9895 |

B: 8 timed rows, overflow 0, 1464.50 dispatches/token; isolated kernel sum 15.1299 ms.

Top five:
- `kernel_mat_vec_q8_0_exact_r4_g4`: 2.3050 ms, 70.00 calls/token.
- `kernel_mat_vec_q8_0_f32_lcpp`: 1.9490 ms, 141.00 calls/token.
- `kernel_expert_native_q5_K_f32_split`: 1.2105 ms, 48.00 calls/token.
- `kernel_expert_native_q4_K_f32`: 0.8977 ms, 48.00 calls/token.
- `kernel_mat_vec_q6_K_f32`: 0.8497 ms, 1.00 calls/token.

All Q8 singleton matvecs: 332.00 calls/token, 5.1730 ms, 289.5 GB/s (same logical 1497.38 MB/token).

| Q8 kernel | Grid | Threads | Calls/token | ms/token |
|---|---|---|---:|---:|
| `kernel_mat_vec_q8_0_exact_r4_g1` | (512, 1, 1) | (128, 1, 1) | 81.00 | 0.6587 |
| `kernel_mat_vec_q8_0_exact_r4_g2` | (256, 1, 1) | (128, 1, 1) | 40.00 | 0.2603 |
| `kernel_mat_vec_q8_0_exact_r4_g4` | (1024, 1, 1) | (128, 1, 1) | 30.00 | 0.6807 |
| `kernel_mat_vec_q8_0_exact_r4_g4` | (2048, 1, 1) | (128, 1, 1) | 40.00 | 1.6243 |
| `kernel_mat_vec_q8_0_f32_lcpp` | (128, 1, 1) | (128, 1, 1) | 81.00 | 0.8249 |
| `kernel_mat_vec_q8_0_f32_lcpp` | (256, 1, 1) | (128, 1, 1) | 20.00 | 0.1196 |
| `kernel_mat_vec_q8_0_f32_lcpp` | (1024, 1, 1) | (128, 1, 1) | 40.00 | 1.0045 |

The per-token shape list is capped by the bench reporter: G2 is absent
from two top-shape lists, but its kernel aggregate has one admitted shape
(grid 256), so the full kernel count and time are assigned to that grid.

## Decision

Retain the exact tiles, default on with `QWEN_FN_Q8_0_EXACT_TILES=0`
rollback. The global LCPP rollback still has priority. All B throughput
samples exceed both corresponding A samples. At 8K the mean wall gain is
1.1222x, while the isolated sum falls 17.102→15.130 ms/token. The Q8
projection subtotal falls **7.028→5.173 ms**, recovering 1.855 ms of the
1.972 ms isolated improvement at unchanged bytes and dispatch count.
Effective logical Q8 bandwidth rises 213.1→289.5 GB/s; the K2048 R4/G4
cohort alone reads about 980.4 MB in 2.305 ms (~425 GB/s), HC up reads
180.5 MB in 0.659 ms (~274 GB/s). HC down and the other unchanged shapes
still leave room. The remaining top-five census is shown above.

Final `cargo fmt --check`, `git diff --check` and build-locked
`cargo test -p qwen-llm --test comparison_tripwire` (10 passed, 0 failed).
No new runtime buffers, no other-family dispatch change, no M5 or
batched performance claim, no routed-expert changes. Final source differs
from measured B only in the enabled default and documentation; the old
kernels and fallback semantics remain intact.
