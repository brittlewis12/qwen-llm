# Qwen4-35B-A3B routed experts through the ordinary A3B MoE kernels

M4 Max, 128 GB, UD-Q4_K_XL (2-shard `qwen4exp`). Every timing window ran under
the build lock and the Metal lease at `nice -n 0`, four separate processes in
A B B A order, thermal/performance/CPU-power status unrecorded (nominal)
before and after each run. Host load average at the start of every run is in
the table (the machine is shared; a few windows saw load spikes and are
marked). Binaries are clean (`build_dirty` 0) and report the commit shown.

## What changed

- `2070b6da9` lifts the ordinary Qwen MoE decode recipes
  (`encode_routed_gate_up_decode`, `encode_routed_down_decode`) and gives the
  grouped prefill entry a raw-banks form
  (`encode_prefill_moe_grouped_swiglu_banks`,
  `encode_prefill_moe_grouped_down_kernel`). Same kernels, arguments and
  dispatch order; the old entry points are wrappers.
- `c2e682fc3` adds per-dtype stages for Qwen4 at exactly H2048/F512/E256/top-8
  (`crates/qwen-llm/src/qwen4exp_moe/a3b_experts.rs`); `expert_native` stays the
  parity reference and the rollback.
- Kept: decode Q6_K down (default on, `QWEN4EXP_A3B_DECODE_DOWN_Q6K=0` rolls back).
- Rejected at the v4 teacher-forced bound and removed: decode Q4_K gate/up and
  Q5_K down (measured below; the code and switches no longer exist).
  Follow-up is exact-order variants, not opt-in use.
- Removed as neutral: decode Q5_K gate/up and all four packed-prefill stages.
- Commit hashes below (`c2e682fc3`, `769564ced`, ...) name the builds that
  produced each window; the branch was later rebased, so the final history
  carries different hashes. The windows' stage switches exist only in those builds.

## Ordinary path unchanged

- Same dispatch sequence by construction (mechanical move, reviewed diff). The
  Qwen3.6-35B-A3B Q4_K_S model greedy-decodes 160 tokens after a 2,048-token
  packed prefill with identical output text (md5 `1491216f...`) on the base
  binary (`02ebe78a5`) and the candidate; all 221 non-ignored lib tests whose
  names contain `moe` pass.
- A/B/B/A on that model, base binary vs candidate, no flags (last block of
  the table): pp512 0.9986, tg128 0.9974, tg128@d8192 0.9968, pp512@d8192
  1.0117, pp2048@d8192 1.0109 (pp2048 1.0639 is a cold first-A sample).
  No dispatch or arithmetic difference is expected; speed is the same within
  noise.

## Route equivalence

GPU tests (`qwen4exp_moe::a3b_tests`, released geometry, 8 distinct synthetic
experts tiled over 256, router pinned to experts 0, 1, 17, 100, 128, 200, 254,
255, zero shared experts so the output is the routed sum): each stage changes
the dispatched kernels (census), decode matches `expert_native` and an F64
reference of the same quantized weights at relative L2 <= 1e-4 declared
(measured 1.1e-7..3.9e-7). Packed prefill (512 rows, one expert selected by
every token so the hot n32 path runs): all four ordinary grouped kernels are
**bitwise equal** to the generic grouped kernels Qwen4 already runs.

Real-model teacher-forced decode against `expert_native`, forced-ID corpora
(`qwen4_decode_a3b_experts_corpus`, every full-vocabulary row, `exact` counts
bitwise rows; control = the same route again, 4308/4308 and 3941/3941 exact):

| arm | corpus | targets | exact | top-1 same | dNLL (se) | mean KL |
|---|---|---:|---:|---:|---:|---:|
| Q4_K gate/up | v3 | 4308 | 0 | 4281 | +0.000274 | 0.000650 |
| Q5_K down | v3 | 4308 | 0 | 4238 | -0.000401 | 0.002618 |
| Q6_K down | v3 | 4308 | 0 | 4308 | +0.000053 | 0.000005 |
| all three | v3 | 4308 | 0 | 4251 | -0.000190 | 0.001594 |
| Q4_K gate/up | v4 | 3941 | 0 | 3794 | +0.008372 (0.007154) | **0.038563** |
| Q5_K down | v4 | 3941 | 0 | 3788 | **+0.012539** (0.008398) | **0.043681** |
| Q6_K down | v4 | 3941 | 0 | 3925 | -0.001150 (0.001157) | 0.001352 |
| all three | v4 | 3941 | 0 | 3798 | -0.002595 (0.005895) | **0.024037** |

(v3 mean NLL 1.835087 reference; v4 4.859043. v3 standard errors were not
printed by the first witness binary; the v4 table is from the final binary.)
Q6_K down is inside |dNLL| <= 0.005 and KL <= 0.01 on both corpora and is the
only stage kept. Q4_K gate/up and Q5_K down change inner products in all of
their layers, so near-tie router flips (3-4% of v4 top-1s) push v4 KL past
0.01 even though dNLL stays within about 1.5 standard errors of zero; they
are **rejected at the bound** and removed (+4.5%/+5.0% combined at d0/8K,
v4 KL 0.0386/0.0437). Raw logs:
`decode-corpus3-v3.log`, `decode-corpus5-v4.log` under the run directory.

## Census (8K decode, isolated kernel ms/token)

| arm | routed-expert kernels (calls/token, ms/token) | experts total ms | all kernels ms | dispatches/token |
|---|---|---:|---:|---:|
| A (all off) | `kernel_expert_native_q5_K_f32_split` 48 calls 1.241; `kernel_expert_native_q4_K_f32` 48 calls 0.914; `kernel_expert_native_q6_K_f32` 24 calls 0.561; `kernel_moe_weighted_sum_f32` 40 calls 0.190 | 2.906 | 16.701 | 1453.6 |
| default (Q6_K down) | `kernel_expert_native_q5_K_f32_split` 48 calls 1.234; `kernel_expert_native_q4_K_f32` 48 calls 0.909; `kernel_moe_down_weighted_sum_q6_K_f32` 24 calls 0.525; `kernel_moe_weighted_sum_f32` 16 calls 0.078 | 2.746 | 16.474 | 1429.6 |
| Q4_K gate/up + Q5_K down + Q6_K down | `kernel_expert_native_q5_K_f32_split` 32 calls 0.748; `kernel_moe_swiglu_q4_K_f32` 24 calls 0.656; `kernel_moe_down_weighted_sum_q6_K_f32` 24 calls 0.524; `kernel_moe_down_weighted_sum_q5_K_f32_packed_slots_k512_r2` 16 calls 0.329 | 2.258 | 15.964 | 1389.6 |

## Decode and prefill samples (tokens/s; every sample)

| window | commit | test | A1 | B1 | B2 | A2 | B/A mean | load avg at start of each run |
|---|---|---|---:|---:|---:|---:|---:|---|
| dec-all — all four decode stages incl. Q5_K gate/up (A: none) | c2e682fc3 | tg128 | 61.89 | 65.00 | 65.11 | 61.71 | 1.0527 | 4.62 7.84 8.78 / 6.80 8.08 8.84 / 5.41 7.65 8.66 / 4.90 7.32 8.51 |
|  |  | tg128@d8192 | 57.98 | 60.74 | 60.87 | 57.52 | 1.0530 |  |
| dec-GATE_UP_Q4K — Q4_K gate/up | c2e682fc3 | tg128@d8192 | 57.78 | 57.43 | 58.67 | 57.81 | 1.0044 | 3.87 6.64 8.18 / 4.54 6.60 8.12 / 4.49 6.41 8.01 / 4.07 6.19 7.89 |
| dec-GATE_UP_Q4K-r2 — Q4_K gate/up repeat 2 | c2e682fc3 | tg128 | 61.80 | 62.76 | 62.94 | 61.40 | 1.0202 | 41.65 21.45 13.12 / 27.39 19.92 12.85 / 19.24 18.60 12.58 / 14.23 17.45 12.37 |
|  |  | tg128@d8192 | 57.78 | 58.97 | 56.08 | 56.74 | 1.0046 |  |
| dec-GATE_UP_Q4K-r3 — Q4_K gate/up repeat 3 | c2e682fc3 | tg128 | 61.71 | 63.04 | 63.04 | 61.51 | 1.0232 | 9.55 16.00 12.02 / 7.27 14.84 11.74 / 6.68 14.08 11.55 / 5.23 13.04 11.26 |
|  |  | tg128@d8192 | 57.72 | 58.69 | 58.60 | 57.52 | 1.0178 |  |
| dec-GATE_UP_Q5K — Q5_K gate/up (removed) | c2e682fc3 | tg128@d8192 | 57.36 | 57.67 | 57.09 | 57.35 | 1.0004 | 5.62 6.43 7.93 / 4.84 6.19 7.80 / 5.32 6.17 7.75 / 5.07 6.04 7.66 |
| dec-DOWN_Q5K — Q5_K down | c2e682fc3 | tg128@d8192 | 57.42 | 59.04 | 58.37 | 57.55 | 1.0212 | 4.33 5.81 7.54 / 6.73 6.36 7.69 / 5.81 6.19 7.59 / 4.65 5.88 7.43 |
| dec-DOWN_Q6K — Q6_K down | c2e682fc3 | tg128@d8192 | 57.83 | 58.52 | 58.26 | 57.58 | 1.0119 | 5.32 5.95 7.42 / 4.89 5.79 7.32 / 4.92 5.74 7.27 / 5.59 5.88 7.27 |
| fin-q6k — Q6_K down default vs rollback, DISTURBED host (repeated below) | 769564ced | tg128 | 61.75 | 62.04 | 62.05 | 58.11 | 1.0353 | 6.81 6.20 5.50 / 5.40 5.94 5.44 / 5.06 5.81 5.41 / 4.91 5.69 5.38 |
|  |  | tg128@d8192 | 57.77 | 57.82 | 56.09 | 47.34 | 1.0837 |  |
| fin-all3 — Q4_K gate/up + Q5_K down (rejected stages) on top of default, DISTURBED host | 769564ced | tg128 | 43.37 | 47.37 | 64.28 | 61.14 | 1.0684 | 8.72 6.42 5.65 / 9.72 7.00 5.90 / 8.80 7.13 5.99 / 8.01 7.12 6.03 |
|  |  | tg128@d8192 | 49.76 | 60.17 | 59.54 | 56.71 | 1.1243 |  |
| fin2-q6k — Q6_K down default (B) vs QWEN4EXP_A3B_DECODE_DOWN_Q6K=0 (A) | 769564ced | tg128 | 59.28 | 62.34 | 62.22 | 61.67 | 1.0300 | 6.15 6.76 5.94 / 5.25 6.48 5.86 / 4.86 6.28 5.81 / 5.22 6.26 5.82 |
|  |  | tg128@d8192 | 57.83 | 58.24 | 57.65 | 56.81 | 1.0109 |  |
| fin2-all3 — all three stages (B) vs all off (A) | 769564ced | tg128 | 61.78 | 64.63 | 64.84 | 62.08 | 1.0453 | 5.47 6.19 5.81 / 4.80 5.95 5.73 / 4.13 5.70 5.65 / 3.96 5.51 5.58 |
|  |  | tg128@d8192 | 57.04 | 60.27 | 59.76 | 57.33 | 1.0495 |  |
| pre-all — all four packed-prefill stages (removed) | d0f324727 | pp512 | 1220.37 | 1221.16 | 1120.16 | 1108.05 | 1.0055 | 5.08 5.12 5.24 / 5.17 5.15 5.24 / 4.69 5.04 5.20 / 4.40 4.96 5.17 |
|  |  | pp2048 | 1369.84 | 1335.15 | 1236.73 | 1215.25 | 0.9949 |  |
|  |  | pp4096 | 1093.71 | 1053.51 | 1028.47 | 961.81 | 1.0129 |  |
| pre-GATE_UP_Q4K — prefill Q4_K gate/up (removed) | d0f324727 | pp512 | 1219.46 | 1221.04 | 1220.99 | 1218.75 | 1.0016 | 3.47 4.58 5.01 / 3.67 4.61 5.02 / 3.71 4.59 5.00 / 3.58 4.54 4.99 |
|  |  | pp2048 | 1369.16 | 1388.61 | 1309.69 | 1361.11 | 0.9883 |  |
| pre-GATE_UP_Q5K — prefill Q5_K gate/up (removed) | d0f324727 | pp512 | 1217.34 | 1212.11 | 1210.81 | 1209.55 | 0.9984 | 3.85 4.58 5.00 / 3.86 4.57 4.99 / 3.71 4.53 4.97 / 3.58 4.49 4.96 |
|  |  | pp2048 | 1336.25 | 1325.18 | 1324.54 | 1328.05 | 0.9945 |  |
| pre-DOWN_Q5K — prefill Q5_K down (removed) | d0f324727 | pp512 | 1216.83 | 1217.32 | 1217.89 | 1218.15 | 1.0001 | 3.69 4.50 4.96 / 3.55 4.46 4.94 / 3.67 4.46 4.94 / 3.62 4.44 4.93 |
|  |  | pp2048 | 1334.74 | 1338.14 | 1314.64 | 1359.62 | 0.9846 |  |
| pre-DOWN_Q6K — prefill Q6_K down (removed) | d0f324727 | pp512 | 1216.82 | 1218.15 | 1215.84 | 1210.15 | 1.0029 | 3.73 4.45 4.93 / 3.61 4.40 4.90 / 3.56 4.38 4.89 / 3.52 4.35 4.88 |
|  |  | pp2048 | 1365.56 | 1366.32 | 1356.60 | 1285.93 | 1.0269 |  |
| a3b-ord — ordinary Qwen3.6-35B-A3B Q4_K_S, base binary vs candidate, no flags | 02ebe78a5 (A) / 769564ced (B) | pp512 | 1550.28 | 1549.48 | 1549.48 | 1553.11 | 0.9986 | 3.65 4.97 5.36 / 3.80 4.80 5.27 / 4.51 4.83 5.25 / 3.91 4.62 5.15 |
|  |  | pp2048 | 1623.17 | 1843.24 | 1842.84 | 1841.51 | 1.0639 |  |
|  |  | tg128 | 114.99 | 114.44 | 114.15 | 114.19 | 0.9974 |  |
|  |  | pp512@d8192 | 1240.41 | 1267.47 | 1286.18 | 1283.64 | 1.0117 |  |
|  |  | pp2048@d8192 | 1382.69 | 1390.31 | 1414.61 | 1392.09 | 1.0109 |  |
|  |  | tg128@d8192 | 102.16 | 101.54 | 99.93 | 99.94 | 0.9968 |  |


Notes on windows: `fin-*` (first final pair) saw load-average spikes from
other work (A2 47.3 and 43.4 tok/s outliers) and were repeated as `fin2-*`;
`dec-GATE_UP_Q4K-r2` started at load 41. `dec-*` rows ran on `c2e682fc3`,
where the "A" arm (`QWEN_X=0`) had every stage off; `fin2-*` ran the final
build with the default Q6_K stage, so its A arm sets
`QWEN4EXP_A3B_DECODE_DOWN_Q6K=0`.

## Prefill stage profile (L5 detail, exact 2048 rows, `QWEN4EXP_PACKED_PREFILL_PROFILE=1`)

| arm | L5 routed_gate_up ms | L5 routed_down ms | command GPU ms |
|---|---:|---:|---:|
| A1 | 8.306 | 4.627 | 1552.6 |
| B1 | 7.596 | 4.664 | 1568.7 |
| B2 | 7.751 | 4.892 | 1658.7 (observer rejected) |
| A2 | 8.867 | 4.739 | 1627.3 |

The Q4_K gate/up gain is about 0.7-1.1 ms per layer, roughly 1% of a chunk;
whole-prefill windows drift by more than that.
