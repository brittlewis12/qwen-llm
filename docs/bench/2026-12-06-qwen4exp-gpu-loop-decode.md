# qwen4exp decode on the production GPU token loop, and the bridge to the synchronous series (M4 Max)

`qwen-bench suite` now times `tg` rows of the `qwen4exp` family (Qwen4, Flash-Next) on the production
GPU token loop by default (`--decode-mode gpu-loop`, `Qwen4ExpTextRunner::generate_gpu_tokens` with a
greedy sampler, as `fn_solo_bounds`, `qwen run` and `qwen serve` run it) and keeps the synchronous
`forward_token` plus logits copy as `--decode-mode sync`. This packet is the one-time bridge between the two
series: the same release binary (built from the clean tree at `ce15f0792`), every sample, both models on this
Mac. Both artifacts are local (Qwen4-35B-A3B UD-Q4_K_XL; Qwen3.8-Flash-Next UD-Q3_K_XL, the registered
`flash-next` entry), so the M5 was not used. Windows hold the build lock and the Metal lease; other lanes
shared the host (load average below).

Method: `qwen-bench suite -m MODEL --tg 128 -d 0,8192 --runs 5 --decode-mode MODE -o json`, one process per
arm, ABBA (sync, gpu, gpu, sync) per model; the default untimed warm-up row and model warm-up apply. `n`
timed steps are `n` forwarded tokens in both modes (`generate_gpu_tokens` with `n + 1` sampled tokens,
no stop tokens, checked against `forwarded_tokens`); depth-0 GPU rows start from one untimed token.

## Result

| model, shape | sync (`forward_token+logits_copy`) | GPU loop (`gpu_token_loop+gpu_sampling`) | gpu / sync |
| --- | ---: | ---: | ---: |
| Qwen4 tg128 d0 | 77.51 (median 77.98, n=10) | **92.21** (92.26, n=10) | **1.190** |
| Qwen4 tg128 d8192 | 72.55 (72.16, n=10) | **81.88** (82.01, n=10) | **1.129** |
| Qwen4 tg128 d32768 | 70.61 (n=6) | **77.39** (n=6) | **1.096** |
| Flash-Next tg128 d0 | 43.70 (44.15, n=20) | **50.71** (50.80, n=20) | **1.160** |
| Flash-Next tg128 d8192 | 42.07 (41.81, n=20) | 38.09 (42.01, n=20) | 0.905 mean, 1.005 median |

The synchronous mode understates what users get by 19% at depth 0, 13% at 8K and 10% at 32K for Qwen4
(the L40 estimate was 13% at 8K), and by 16% at depth 0 for Flash-Next. **Flash-Next at 8K gains
nothing in the loop and its mean is lower:** the loop's steady rate (about 42 tok/s) equals the synchronous one,
and 5 of its 20 samples dip to 25 to 38 tok/s (B1: 24.55, 27.58, 30.77, 40.13; B3: 25.19; B4: 37.68,
24.78); the synchronous arm has no such dip at 8K (0 of 20; one at depth 0, 33.31). The dips are not
explained (no warning in the logs, other lanes on the host, thermal level 0 to 2) and were not chased; they
are why the mean differs from the median. Treat the Flash-Next 8K GPU-loop number as 42 tok/s steady with
intermittent dips pending a quiet-host rerun.

## The causal executor changes sign (Qwen4, 8K, 2x2, two arms per cell, 5 samples each)

| | causal executor off | on | on / off |
| --- | ---: | ---: | ---: |
| sync | 76.53 | 72.55 | **0.948** |
| GPU loop | 75.68 | 79.85 | **1.055** |

This is the case the charter warns about: a scheduling lever that looks negative in the synchronous
series wins in the loop users run. Samples are in the last table.

## Every sample

Qwen4 tg128, depth 0 and 8192 (tok/s):

| arm | mode | samples (tok/s) | mean |
| --- | --- | --- | ---: |
| q4_sync_A1 | forward_token+logits_copy | 78.47, 78.68, 78.63, 77.97, 77.99 | 78.35 |
| q4_gpu_B1 | gpu_token_loop+gpu_sampling | 92.26, 90.50, 91.26, 91.48, 93.41 | 91.78 |
| q4_gpu_B2 | gpu_token_loop+gpu_sampling | 92.15, 93.69, 92.75, 92.25, 92.34 | 92.64 |
| q4_sync_A2 | forward_token+logits_copy | 75.40, 79.45, 76.17, 76.27, 76.07 | 76.67 |

| arm | mode | samples (tok/s) | mean |
| --- | --- | --- | ---: |
| q4_sync_A1 | forward_token+logits_copy | 73.18, 71.48, 71.49, 71.49, 72.95 | 72.12 |
| q4_gpu_B1 | gpu_token_loop+gpu_sampling | 80.59, 82.15, 81.87, 81.77, 82.66 | 81.81 |
| q4_gpu_B2 | gpu_token_loop+gpu_sampling | 81.91, 82.12, 80.80, 82.37, 82.58 | 81.96 |
| q4_sync_A2 | forward_token+logits_copy | 74.87, 71.73, 71.64, 72.59, 74.07 | 72.98 |

Qwen4 tg128 at depth 32768 (3 runs per arm):

| arm | mode | samples (tok/s) | mean |
| --- | --- | --- | ---: |
| q4d32k_sync_A1 | forward_token+logits_copy | 71.65, 72.27, 70.91 | 71.61 |
| q4d32k_gpu_B1 | gpu_token_loop+gpu_sampling | 78.43, 76.49, 78.26 | 77.73 |
| q4d32k_gpu_B2 | gpu_token_loop+gpu_sampling | 76.59, 77.72, 76.82 | 77.04 |
| q4d32k_sync_A2 | forward_token+logits_copy | 69.55, 69.19, 70.10 | 69.62 |

Flash-Next tg128 depth 0:

| arm | mode | samples (tok/s) | mean |
| --- | --- | --- | ---: |
| fn_sync_A1 | forward_token+logits_copy | 43.33, 43.97, 44.41, 44.11, 44.20 | 44.00 |
| fn_gpu_B1 | gpu_token_loop+gpu_sampling | 50.66, 50.95, 50.52, 51.16, 50.56 | 50.77 |
| fn_gpu_B2 | gpu_token_loop+gpu_sampling | 49.48, 50.15, 51.66, 51.89, 51.82 | 51.00 |
| fn_sync_A2 | forward_token+logits_copy | 43.43, 43.71, 44.22, 43.73, 43.17 | 43.65 |
| fn_gpu_B3 | gpu_token_loop+gpu_sampling | 49.96, 49.23, 48.88, 49.57, 48.72 | 49.27 |
| fn_sync_A3 | forward_token+logits_copy | 43.45, 45.43, 45.49, 45.22, 44.62 | 44.84 |
| fn_sync_A4 | forward_token+logits_copy | 45.29, 44.66, 33.31, 44.09, 44.20 | 42.31 |
| fn_gpu_B4 | gpu_token_loop+gpu_sampling | 51.93, 51.55, 51.87, 51.75, 51.98 | 51.81 |

Flash-Next tg128 depth 8192:

| arm | mode | samples (tok/s) | mean |
| --- | --- | --- | ---: |
| fn_sync_A1 | forward_token+logits_copy | 42.46, 42.08, 41.70, 43.15, 41.50 | 42.18 |
| fn_gpu_B1 | gpu_token_loop+gpu_sampling | 24.55, 27.58, 30.77, 40.13, 42.59 | 33.12 |
| fn_gpu_B2 | gpu_token_loop+gpu_sampling | 42.39, 43.37, 42.72, 42.77, 42.68 | 42.78 |
| fn_sync_A2 | forward_token+logits_copy | 43.95, 41.79, 41.35, 41.84, 41.83 | 42.15 |
| fn_gpu_B3 | gpu_token_loop+gpu_sampling | 42.52, 25.19, 43.11, 42.87, 40.38 | 38.81 |
| fn_sync_A3 | forward_token+logits_copy | 40.98, 41.52, 41.39, 42.35, 42.63 | 41.77 |
| fn_sync_A4 | forward_token+logits_copy | 43.40, 43.16, 41.09, 41.70, 41.46 | 42.16 |
| fn_gpu_B4 | gpu_token_loop+gpu_sampling | 42.25, 41.78, 41.62, 37.68, 24.78 | 37.62 |

Qwen4 causal executor 2x2 at depth 8192 (`QWEN4EXP_CAUSAL_EXECUTOR=0` or `1`; the name carries the setting):

| arm | mode | samples (tok/s) | mean |
| --- | --- | --- | ---: |
| q4causal0_gpu-loop_10421 | gpu_token_loop+gpu_sampling | 76.69, 77.22, 76.48, 76.52, 76.58 | 76.70 |
| q4causal0_gpu-loop_108 | gpu_token_loop+gpu_sampling | 74.17, 74.80, 74.88, 75.19, 74.27 | 74.66 |
| q4causal0_sync_28286 | forward_token+logits_copy | 76.51, 76.04, 75.92, 75.69, 75.53 | 75.94 |
| q4causal0_sync_9570 | forward_token+logits_copy | 77.65, 79.42, 75.50, 76.48, 76.47 | 77.11 |
| q4causal1_gpu-loop_25821 | gpu_token_loop+gpu_sampling | 78.88, 79.46, 78.76, 78.64, 79.60 | 79.07 |
| q4causal1_gpu-loop_63 | gpu_token_loop+gpu_sampling | 82.48, 83.03, 78.94, 79.04, 79.67 | 80.63 |
| q4causal1_sync_23202 | forward_token+logits_copy | 74.14, 72.95, 73.08, 72.39, 72.53 | 73.02 |
| q4causal1_sync_6716 | forward_token+logits_copy | 71.97, 71.37, 72.53, 72.43, 72.15 | 72.09 |

Window log (load average 1/5/15 min, thermal level):

```
q4_sync_A1 before 10:44:17 loadavg= 14.27 10.36 8.54 thermal=0
q4_sync_A1 after 10:45:26 loadavg= 5.06 8.40 7.94 thermal=0
q4_gpu_B1 before 10:45:26 loadavg= 5.06 8.40 7.94 thermal=0
q4_gpu_B1 after 10:46:25 loadavg= 4.14 7.44 7.60 thermal=2
q4_gpu_B2 before 10:46:25 loadavg= 4.14 7.44 7.60 thermal=2
q4_gpu_B2 after 10:47:26 loadavg= 2.30 6.37 7.19 thermal=2
q4_sync_A2 before 10:47:26 loadavg= 2.30 6.37 7.19 thermal=2
q4_sync_A2 after 10:48:28 loadavg= 2.10 5.56 6.83 thermal=2
fn_sync_A1 before 10:48:28 loadavg= 2.10 5.56 6.83 thermal=2
fn_sync_A1 after 10:51:44 loadavg= 3.17 4.45 6.09 thermal=2
fn_gpu_B1 before 10:51:44 loadavg= 3.17 4.45 6.09 thermal=2
fn_gpu_B1 after 10:54:17 loadavg= 2.65 3.80 5.55 thermal=2
fn_gpu_B2 before 10:54:17 loadavg= 2.65 3.80 5.55 thermal=2
fn_gpu_B2 after 10:56:22 loadavg= 2.11 3.18 5.06 thermal=2
fn_sync_A2 before 10:56:22 loadavg= 2.11 3.18 5.06 thermal=2
fn_sync_A2 after 10:58:28 loadavg= 0.90 2.33 4.46 thermal=1
q4d32k_sync_A1 before 10:58:28 loadavg= 0.90 2.33 4.46 thermal=1
q4d32k_sync_A1 after 11:00:52 loadavg= 2.58 2.41 4.15 thermal=0
q4d32k_gpu_B1 before 11:00:52 loadavg= 2.58 2.41 4.15 thermal=0
q4d32k_gpu_B1 after 11:02:52 loadavg= 1.81 2.09 3.79 thermal=1
q4d32k_gpu_B2 before 11:02:52 loadavg= 1.81 2.09 3.79 thermal=1
q4d32k_gpu_B2 after 11:04:53 loadavg= 2.14 2.14 3.58 thermal=1
q4d32k_sync_A2 before 11:04:53 loadavg= 2.14 2.14 3.58 thermal=1
q4d32k_sync_A2 after 11:06:53 loadavg= 1.59 1.87 3.29 thermal=1
q4causal1_gpu-loop_25821 before 11:06:53 loadavg= 1.59 1.87 3.29 thermal=1
q4causal1_gpu-loop_25821 after 11:07:44 loadavg= 1.36 1.75 3.15 thermal=1
q4causal1_sync_6716 before 11:07:44 loadavg= 1.36 1.75 3.15 thermal=1
q4causal1_sync_6716 after 11:08:35 loadavg= 1.38 1.68 3.04 thermal=1
q4causal0_gpu-loop_108 before 11:08:35 loadavg= 1.38 1.68 3.04 thermal=1
q4causal0_gpu-loop_108 after 11:09:26 loadavg= 1.22 1.60 2.94 thermal=1
q4causal0_sync_28286 before 11:09:26 loadavg= 1.22 1.60 2.94 thermal=1
q4causal0_sync_28286 after 11:10:17 loadavg= 1.52 1.62 2.86 thermal=1
q4causal0_gpu-loop_10421 before 11:10:17 loadavg= 1.52 1.62 2.86 thermal=1
q4causal0_gpu-loop_10421 after 11:11:09 loadavg= 1.70 1.66 2.81 thermal=1
q4causal0_sync_9570 before 11:11:09 loadavg= 1.70 1.66 2.81 thermal=1
q4causal0_sync_9570 after 11:12:00 loadavg= 2.52 1.96 2.85 thermal=1
q4causal1_gpu-loop_63 before 11:12:00 loadavg= 2.52 1.96 2.85 thermal=1
q4causal1_gpu-loop_63 after 11:12:51 loadavg= 3.22 2.24 2.90 thermal=1
q4causal1_sync_23202 before 11:12:51 loadavg= 3.22 2.24 2.90 thermal=1
q4causal1_sync_23202 after 11:13:42 loadavg= 2.35 2.17 2.84 thermal=1
fn_gpu_B3 before 11:21:09 loadavg= 2.93 2.54 2.68 thermal=0
fn_gpu_B3 after 11:24:25 loadavg= 2.22 2.29 2.53 thermal=1
fn_sync_A3 before 11:24:25 loadavg= 2.22 2.29 2.53 thermal=1
fn_sync_A3 after 11:26:41 loadavg= 2.83 2.53 2.59 thermal=2
fn_sync_A4 before 11:26:41 loadavg= 2.83 2.53 2.59 thermal=2
fn_sync_A4 after 11:28:55 loadavg= 1.94 2.50 2.58 thermal=1
fn_gpu_B4 before 11:28:55 loadavg= 1.94 2.50 2.58 thermal=1
fn_gpu_B4 after 11:31:12 loadavg= 2.18 2.29 2.48 thermal=1
```

An earlier launch of the same campaign aborted after its first arm: the binary refuses a dirty tree and the
tree was committed mid-run. That arm is not used; the campaign was rerun from a clean tree and the
Flash-Next arms were repeated once (A3, B3, A4, B4) to check the 8K dips.

## Not measured

- The M5 (both artifacts were available here).
- GPU-loop decode with sampling (temperature above 0) and at Flash-Next depths beyond 8K.
- The cause of the Flash-Next 8K GPU-loop dips.
