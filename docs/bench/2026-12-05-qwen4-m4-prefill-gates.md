# Qwen4-35B-A3B M4 SIMD packed prefill gates

## Scope and provenance

M4 Max, 128 GB unified memory, no TensorOps. UD-Q4_K_XL first/second shard
(2-shard qwen4exp, H2048/E256/top8, QSA 16Q/2KV). Starting base
`646fa8cfc` includes the landed decode gates and serve concurrency. Selected
QSA at 16 heads and A3B grouped expert kernels are not changed here.

All uninstrumented rows were `qwen-bench suite -m MODEL --pp 512,2048,4096
--runs 1 --seed 1`, default row warmups, production packed prefill, ABBA
separate processes under both the build lock and the Metal lease at nice 0.
AC, performance mode 2; no recorded thermal, performance or CPU power warning
in the JSON power snapshots. There was still substantial drift in some
windows (notably F32's first one and the bucket window); do not compare
unpaired absolute throughputs across windows. All completed samples are
retained, including the initial F32 window.

- F32 windows: `56a263f9a`. A disables both
  `QWEN_FN_M4_ROUTER_MMA` and `QWEN_FN_PREFILL_F32_MMA`; B uses default.
- Subsequent windows: `018a42433`, one clean binary with the independently
  switchable candidates. Prior qualified levers on; later levers off.
  PLE toggles `QWEN_FN_M4_PLE_F32_MMA`, bucket toggles
  `QWEN_FN_M4_PARALLEL_BUCKET`, index toggles `QWEN_FN_M4_QSA_INDEX_MMA`.
  In the combined window A has all four levers (five flags) off, B all on.
  Every bench row's build identity is `match`.
- The stage profiles use the same switches and a 2048-token raw prompt (512 tokens for the final short-profile controls),
  `QWEN4EXP_PACKED_PREFILL_PROFILE=1`, one packed command. These are encoder
  stage timestamps (dispatch-boundary counters unavailable on the M4).
  Profiles with rejected observer ratios are shown but only indicative;
  no rejected profile is treated as qualified GPU timing.

## Correctness

Each MMA uses F32 input and accumulation; BF16 operands are widened exactly.
The F32 router/HC, PLE and index routes were tested against the preceding
packed route using the existing forced-ID frontier corpus method, with all
row logits compared (including the final 64 causal inputs). The reference
is streamed through an unlinked scratch file to retain the existing CPU
diagnostic memory bound; no logits artifact is retained. All these witnesses
on the rebased combined binary are bitwise, not merely within tolerance:

| Lever | v3 exact rows | v4 exact rows | dNLL (v3/v4) | mean KL (v3/v4) |
|---|---:|---:|---:|---:|
| F32 router/HC | 4308/4308 | 3941/3941 | 0 / 0 | 0 / 0 |
| BF16 PLE/F32 activation | 4308/4308 | 3941/3941 | 0 / 0 | 0 / 0 |
| BF16 QSA index/F32 activation (PLE and bucketing on) | 4308/4308 | 3941/3941 | 0 / 0 | 0 / 0 |

Packed NLL in every arm: v3 1.8308641616, v4 4.8595658178 (historical serial
reference before rebasing: 1.8345046510, 4.8625366948; not re-run here).
The prior-to-rebase F32 witness also had all rows bitwise.

The bucket is integer-only: at E256/top8 and M512/2045/2048, complete
sentinel-initialized slot buffers, counts and status words matched serial
bitwise, including empty/hot experts and deliberately overflowing malformed
routes. The F64/offset/alignment/partial-row/alias tests for the F32, PLE and
QSA-index primitives passed (3 + 1 + 1 tests), as did the bucket test (1).
Flash-Next's original router strict/tensor admission, HC route, tensor-tier
bucket scope and K2560 index route retain their precision and dispatch choices.

Builds used `cargo test -p qwen-llm --lib --no-run` and
`cargo build --release -p qwen-cli --bin qwen-bench --bin qwen` under the
build lock. Saved test executable, leased correctness filters
(`--nocapture --test-threads=1`):
- `qwen4exp_prefill_tensor::small_f32` (3 passed)
- `m4_ple_mma_preserves_f32_and_partial_tiles` (1 passed, PLE opt-in)
- `qwen4_parallel_bucket_matches_serial_slots_and_status` (1 passed)
- `m4_qsa_index_mma_keeps_f32_precision_and_partial_tile_guards` (1 passed)
- `qwen4_prefill_{f32,ple,index}_mma_quality` (each filter once per corpus,
  `--ignored`, `FLASH_PREFILL_MODEL`, `QWEN_QWEN4_REPLAY_IDS` and fresh
  `FLASH_PREFILL_OUT`; all six passed).

## Measurements

### All uninstrumented prefill samples (tokens/s; wall ms in parentheses)

| Lever/window | Width | A1 | B1 | B2 | A2 | mean B/A |
|---|---:|---:|---:|---:|---:|---:|
| f32 | pp512 | 932.01 (549.4) | 1015.30 (504.3) | 955.14 (536.0) | 843.19 (607.2) | 1.1100x |
| f32 | pp2048 | 1074.35 (1906.3) | 1050.40 (1949.7) | 1012.23 (2023.3) | 911.09 (2247.9) | 1.0389x |
| f32 | pp4096 | 835.72 (4901.2) | 840.12 (4875.5) | 850.49 (4816.1) | 791.14 (5177.4) | 1.0392x |
| f32-repeat | pp512 | 860.21 (595.2) | 1046.90 (489.1) | 1024.75 (499.6) | 900.87 (568.3) | 1.1763x |
| f32-repeat | pp2048 | 839.72 (2438.9) | 1048.32 (1953.6) | 1100.73 (1860.6) | 972.15 (2106.7) | 1.1861x |
| f32-repeat | pp4096 | 756.51 (5414.3) | 868.99 (4713.5) | 866.41 (4727.6) | 787.49 (5201.3) | 1.1240x |
| ple | pp512 | 1075.91 (475.9) | 1121.50 (456.5) | 1147.07 (446.4) | 1049.30 (487.9) | 1.0675x |
| ple | pp2048 | 1177.42 (1739.4) | 1284.92 (1593.9) | 1278.75 (1601.6) | 1166.34 (1755.9) | 1.0938x |
| ple | pp4096 | 956.88 (4280.6) | 1011.37 (4050.0) | 1019.44 (4017.9) | 944.80 (4335.3) | 1.0679x |
| bucket | pp512 | 1172.00 (436.9) | 1204.19 (425.2) | 1120.21 (457.1) | 1087.31 (470.9) | 1.0288x |
| bucket | pp2048 | 1308.32 (1565.4) | 1332.73 (1536.7) | 1211.95 (1689.8) | 1183.18 (1730.9) | 1.0213x |
| bucket | pp4096 | 1028.84 (3981.2) | 1023.29 (4002.8) | 981.34 (4173.9) | 974.18 (4204.6) | 1.0008x |
| index | pp512 | 1205.65 (424.7) | 1218.13 (420.3) | 1216.30 (420.9) | 1204.32 (425.1) | 1.0102x |
| index | pp2048 | 1352.40 (1514.3) | 1367.35 (1497.8) | 1351.54 (1515.3) | 1312.16 (1560.8) | 1.0204x |
| index | pp4096 | 1065.28 (3845.0) | 1116.38 (3669.0) | 1065.38 (3844.6) | 1039.04 (3942.1) | 1.0368x |
| combined | pp512 | 919.94 (556.6) | 1217.70 (420.5) | 1217.91 (420.4) | 925.63 (553.1) | 1.3197x |
| combined | pp2048 | 985.21 (2078.7) | 1322.85 (1548.2) | 1361.18 (1504.6) | 938.30 (2182.7) | 1.3954x |
| combined | pp4096 | 880.17 (4653.7) | 1081.05 (3788.9) | 978.17 (4187.4) | 807.13 (5074.8) | 1.2204x |

### Stage profile samples (GPU ms; all exact 2048-row commands unless marked otherwise)

| Window | Arm | First/warm/profile GPU total | Observer GPU/wall ratio, accepted? | Bootstrap L0+L1+PLE | L5 router | L5 bucket | L5 attention/FFN bridge | L7 QSA mixer |
|---|---|---:|---|---:|---:|---:|---:|---:|
| f32 | A | 2118.45/2145.74/2342.11 | 1.0915/1.0917, false | 290.657 | 4.456 | 1.556 | 1.239 / 1.251 | 24.401 |
| f32 | B | 2382.67/2535.36/2504.86 | 0.9880/0.9882, true | 404.025 | 0.541 | 1.828 | 0.828 / 0.856 | 30.634 |
| f32-repeat | A | 2012.86/2089.11/2157.35 | 1.0327/1.0328, false | 291.387 | 4.454 | 1.461 | 1.198 / 1.248 | 23.753 |
| f32-repeat | B | 1885.64/2060.56/2042.07 | 0.9910/0.9909, true | 315.005 | 0.418 | 1.556 | 0.775 / 0.780 | 25.052 |
| ple | A | 1780.38/1787.54/1784.86 | 0.9985/0.9988, true | 262.837 | 0.369 | 1.308 | 0.732 / 0.772 | 22.137 |
| ple | B | 1633.07/1622.14/1649.56 | 1.0169/1.0168, false | 95.643 | 0.368 | 1.309 | 0.736 / 0.762 | 22.258 |
| bucket | A | 1711.61/1735.69/1740.88 | 1.0030/1.0023, true | 100.771 | 0.417 | 1.560 | 0.752 / 0.790 | 23.672 |
| bucket | B | 1661.44/1679.31/1683.76 | 1.0026/1.0029, true | 98.408 | 0.396 | 0.034 | 0.749 / 0.782 | 23.750 |
| index | A | 1561.12/1580.47/1633.05 | 1.0333/1.0329, false | 95.971 | 0.401 | 0.035 | 0.729 / 0.769 | 22.851 |
| index | B | 1554.47/1590.09/1624.25 | 1.0215/1.0214, false | 97.008 | 0.393 | 0.035 | 0.739 / 0.770 | 21.058 |
| index-retry | A | 1549.97/1541.78/1543.31 | 1.0010/1.0010, true | 91.921 | 0.366 | 0.032 | 0.731 / 0.772 | 21.693 |
| index-retry | B | 1536.89/1534.74/1668.57 | 1.0872/1.0870, false | 97.833 | 0.366 | 0.033 | 0.736 / 0.760 | 21.528 |
| combined | A | 1939.55/1926.86/1999.70 | 1.0378/1.0377, false | 262.546 | 3.902 | 1.307 | 1.152 / 1.163 | 21.684 |
| combined | B | 1579.29/1699.40/1814.57 | 1.0678/1.0676, false | 106.460 | 0.438 | 0.038 | 0.764 / 0.806 | 23.356 |
| combined-512 | A | 572.22/565.24/564.96 | 0.9995/0.9972, true | 61.678 | 1.229 | 0.327 | 0.806 / 0.799 | 4.121 |
| combined-512 | B | 445.85/436.15/436.26 | 1.0002/1.0013, true | 26.768 | 0.105 | 0.011 | 0.367 / 0.361 | 3.557 |
| index-512 | A | 454.07/441.43/441.88 | 1.0010/1.0025, true | 26.766 | 0.104 | 0.011 | 0.361 / 0.353 | 4.122 |
| index-512 | B | 450.40/435.95/437.01 | 1.0024/1.0038, true | 26.665 | 0.104 | 0.011 | 0.368 / 0.362 | 3.551 |

## Decision

Retain all four independently qualified levers. The combined A/B means are
922.79→1217.80, 961.76→1342.01 and 843.65→1029.61 tok/s at pp512/2048/4096
(1.3197x/1.3954x/1.2204x). All B samples exceed both A samples in that window.
The first F32 window was noisy; its repeat and combined window support
retention. PLE has a consistent win at every width. Bucketing has a small
wall-time win at 512/2048 and neutral pp4096 within drift; the accepted
2048-row profile isolates L5 bucket 1.560→0.034 ms, with total 1740.88→1683.76
ms. The index route's wall effect is modest, and its long profiles were
observer-rejected; the short accepted index-only pair isolates L7 QSA mixer
4.122→3.551 ms.

Because the 2048-row final combined profiles drifted (observer rejected),
the final 512-row controls provide the clean stage reconciliation:
564.96→436.26 ms (both accepted), bootstrap 61.678→26.768 ms, L5 router
1.229→0.105 ms, L5 bucket 0.327→0.011 ms, L5 two HC bridge/combine stages
0.806+0.799→0.367+0.361 ms, L7 mixer 4.121→3.557 ms. At 2048 rows the
PLE-disabled accepted bootstrap is 262.837 ms; with PLE on and bucket
still off the later accepted bootstrap is 100.771 ms. These two later
profiles corroborate the PLE localization despite the rejected first PLE B
observer. No precision cost is implied by any of these speed measurements.

Code commits:
- `56a263f9a`: F32 router/HC aligned SIMD.
- `ec61987d8`: independent opt-in BF16-weight/F32-activation PLE MMA.
- `06bac16f0`: stable parallel bucketing.
- `018a42433`: K128-aligned QSA index MMA.

The final qualification commit changes the PLE switch from default-off to
default-on, equivalent to the measured explicit B setting, regenerates ENV,
and records these results. Each route retains its own rollback (above).
Final `cargo fmt --check` and `git diff --check` pass; build-locked
`cargo test -p qwen-llm --test comparison_tripwire`: 10 pass, 0 fail.
No new Metal kernels or allocations, no decode change, no M5 or grouped
expert claim. The selected-QSA frontier optimization is separate.
