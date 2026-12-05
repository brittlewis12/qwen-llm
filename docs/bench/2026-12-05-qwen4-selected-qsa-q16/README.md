# Qwen4 selected QSA at sixteen query heads

## Scope and method

Qwen4-35B-A3B UD-Q4_K_XL, both shards, base `646fa8cfc`. Q16/KV2/D256,
GQA8, selection budget 2048, compression ratio 4. This is the selected
prefill lever, not the indexer MMA, PLE, router or MoE bucketing work.

- M4 Max 128 GB (ordinary Metal SIMD), M5 Ultra 256 GB (TensorOps, other
  CPU work). Release `qwen-bench suite -m MODEL --pp 4096,8192 --runs 1
  --seed 1`, normal warmup, A/B/B/A separate processes, both machine
  build lock and Metal lease. Every sample and the 1/5/15-minute load
  brackets are below; M5 absolute timings are indicative. A rolls back
  only the candidate (`QWEN_FN_QSA_PREFILL_GQA8=0` for chronological,
  `QWEN_FN_QSA_PREFILL_GQA8_LOGITS=0` for logits reuse).
- Stage witness uses the same native packed planner, v3's first 4096 IDs,
  warm and profiled runs via the existing private stage observer. The
  current merged-boundary plan issues [0,2048] and [2048,4096], the latter
  including the three-row dense shoulder and 2,045 selected rows. Timing
  uses command GPU intervals, plus representative layer-7 QSA mixer detail
  where timestamp telemetry is valid. Nested stage spans are not added.
- Quality: compare identical packed prefill plans against the preceding
  route on full v3/v4 teacher-forced next-token targets, same F32 PLE staging
  and last 64 causal singleton rows. The incumbent's full-vocabulary F32
  reference rows are corpus-hash bound, compared in a separate process,
  then removed; compact NLL/KL/bitwise counts retained. Existing
  `frontier_quality` metrics, |dNLL|<=0.005, mean KL<=0.01; no new tolerance.

## Value experiments: negative results

1. Chronological GQA8 (`b9904e9c2`): separate GQA4 softmax and a
   chronological value pass reuses each F16 value across all eight heads.
   No precision or sum-order change. Full packet Q24/Q16 and invalid ID,
   metadata and all-masked cases pass; v3/v4 4,308/3,941 full rows bitwise
   on **both** devices. But extra dispatch/mass traffic and the longer
   scalar value loop lose to incumbent combined GQA4. M4 representative
   selected L7 mixer 95.582→136.935 ms, selected command warm GPU
   2698.317→3097.575 ms (profiled 2735.394→3131.342, selected observer
   accepted both). M5 selected command warm GPU 1300.336→1483.661 ms;
   detailed stage timestamps are nonmonotonic on M5, so no detail claim.
   A/B timings below. Chronological code removed in `348efbb9f`.
2. Parallel GQA8 split8/vector at the selection frontier: 8 split SIMD
   groups, eight query heads per KV, F32 partials and reduction; unchanged
   F16 cache and softmax. The full packet tolerance passes, scalar/vector
   split bits and guards agree at depths 2051, 32768, 131072 for Q16/Q24.
   Real v3 meets the brief's quality bounds but v4 fails both. **Reject**;
   candidate product/test code removed, not timed. No M4 32K threshold
   re-gating based on failed precision. Flash-Next kernels and routes
   are unchanged.

| Experiment | Device | Corpus | Targets | Exact rows | Same top1 | signed dNLL | mean KL |
|---|---|---|---:|---:|---:|---:|---:|
| chronological | M4 | v3 | 4308 | 4308 | 4308 | 0 | 0 |
| chronological | M4 | v4 | 3941 | 3941 | 3941 | 0 | 0 |
| chronological | M5 | v3 | 4308 | 4308 | 4308 | 0 | 0 |
| chronological | M5 | v4 | 3941 | 3941 | 3941 | 0 | 0 |
| parallel split8 | M4 | v3 | 4308 | 2051 | 4263 | +0.000660170 | 0.001744718 |
| parallel split8 | M4 | v4 | 3941 | 2051 | 3756 | +0.014440211 | 0.102127187 |

The first 2051 split8 rows are bitwise, so divergence starts at admission,
not earlier packed or decode behavior. Existing sum-order sensitivity
propagates through routing; no precision downgrade was introduced.

## Exact logits reuse: negative performance decision

The existing selected logits-reuse shader already supports Q16 dynamically:
four F32 query heads per group, eight keys per SIMDgroup, unchanged F16 keys
and dimension/FMA/reduction order. Only the host qualification was widened
in the experiment (`cd2bc279a`), full N32 bands from 2051; Flash-Next's
32768 depth boundary and the Q24 decoder/batched-attention predicates were
left intact. No new shader or precision change. At Q16, the raw logits
and guards match the existing GQA4 logits kernel bitwise at 2051, 32768
and 131072. The selected packet matched its repeated scalar reference
and actual dispatch census. Full packed-vs-packed v3/v4 replays on M4
**and M5** were bitwise (4308/3941 rows, zero dNLL and KL); M4 reference
NLLs 1.8308641616/4.8595658178, M5 1.8335519928/4.8480965038.

The first M4 timing window had substantial A-arm drift (A4 much slower
than A1). The selected command's valid representative profile showed a
local improvement, L7 mixer 125.396→111.390 ms and warm command GPU
3488.644→3365.824 ms. However the reversed independent BAAB window did not
confirm a whole-prefill win: PP8192 changed from a +7.7% arm-mean ratio
in the first window to -3.7% in the repeat. PP4096 was +0.5%/+2.6% with
overlapping samples. The initial M5 PP8192 gain (+6.4%) also did not
reliably reproduce: repeat PP8192 +1.2% and PP4096 -0.9%, last B below
both A samples. The loaded M5 detailed stage timestamps remain
nonmonotonic and the logits selected observer fails, so no stage gain
is claimed there. Retain every sample; no quiet-machine or durable
speedup claim.

**Decision:** withdraw the new Q16 logits path as unqualified on both
devices (`b375fd022`). All experimental production kernels, host gates,
new test helpers and knobs are absent from the final source diff. There is
no accepted new route to combine on M5; its independent experiments above
cover both exact candidates. Parallel split8 was not attempted on M5
after failing the M4 real-corpus quality check. No decoder reuse or
batched-attention extension/timing claim: keep their incumbent qualification
independent; the dynamic decode logits shader would still need the checked
Q16 launch and separate evidence.

## Every timing sample

First windows ABBA; independent logits repeats BAAB, both kept. Every
process measured both prompt lengths. All build identities match and no
recorded thermal/performance/CPU-power warnings. Loaded-host changes and
within-window drift prevent claiming a durable small gain.

| Device | Experiment/window | Arm | pp4096 tok/s | pp8192 tok/s | 1/5/15-minute load start → end |
|---|---|---|---:|---:|---|
| M4 | chrono | A1 | 848.219 | 784.615 | 5.69/7.76/8.29 → 5.18/7.39/8.13 |
| M4 | chrono | B2 | 820.483 | 729.978 | 5.18/7.39/8.13 → 3.80/6.76/7.87 |
| M4 | chrono | B3 | 808.311 | 712.635 | 3.80/6.76/7.87 → 4.65/6.59/7.75 |
| M4 | chrono | A4 | 862.744 | 795.013 | 4.65/6.59/7.75 → 3.94/6.21/7.56 |
| M4 | logits | A1 | 881.556 | 735.158 | 8.15/8.71/7.94 → 5.67/7.96/7.70 |
| M4 | logits | B2 | 789.305 | 763.562 | 5.67/7.96/7.70 → 4.94/7.48/7.53 |
| M4 | logits | B3 | 831.060 | 715.068 | 4.94/7.48/7.53 → 5.02/7.21/7.43 |
| M4 | logits | A4 | 731.218 | 637.311 | 5.02/7.21/7.43 → 4.17/6.67/7.22 |
| M4 | logits-repeat | B1 | 890.982 | 752.388 | 6.79/6.41/6.97 → 5.08/6.01/6.80 |
| M4 | logits-repeat | A2 | 812.229 | 760.244 | 5.08/6.01/6.80 → 4.90/5.86/6.71 |
| M4 | logits-repeat | A3 | 829.458 | 759.809 | 4.90/5.86/6.71 → 4.56/5.68/6.61 |
| M4 | logits-repeat | B4 | 793.059 | 711.559 | 4.56/5.68/6.61 → 4.25/5.47/6.49 |
| M5 | chrono | A1 | 1863.505 | 1681.087 | 28.96/30.65/28.37 → 24.11/29.43/27.98 |
| M5 | chrono | B2 | 1686.472 | 1501.668 | 24.11/29.43/27.98 → 24.10/29.06/27.89 |
| M5 | chrono | B3 | 1712.479 | 1502.819 | 24.10/29.06/27.89 → 26.02/29.19/27.96 |
| M5 | chrono | A4 | 1867.092 | 1680.639 | 26.02/29.19/27.96 → 25.89/29.00/27.91 |
| M5 | logits | A1 | 1814.593 | 1630.377 | 34.06/28.27/26.65 → 32.14/28.19/26.66 |
| M5 | logits | B2 | 1872.149 | 1709.833 | 32.14/28.19/26.66 → 30.69/28.11/26.67 |
| M5 | logits | B3 | 1849.224 | 1706.273 | 30.69/28.11/26.67 → 29.38/27.96/26.64 |
| M5 | logits | A4 | 1851.547 | 1579.311 | 29.38/27.96/26.64 → 27.85/27.71/26.58 |
| M5 | logits-repeat | B1 | 1900.931 | 1721.402 | 22.14/25.92/26.10 → 21.96/25.69/26.02 |
| M5 | logits-repeat | A2 | 1846.792 | 1658.513 | 21.96/25.69/26.02 → 23.69/25.83/26.06 |
| M5 | logits-repeat | A3 | 1860.469 | 1566.752 | 23.69/25.83/26.06 → 23.50/25.68/26.00 |
| M5 | logits-repeat | B4 | 1772.335 | 1542.178 | 23.50/25.68/26.00 → 25.25/25.94/26.08 |

| Device | Experiment/window | pp4096 mean A→B | pp8192 mean A→B |
|---|---|---:|---:|
| M4 | chrono | 855.48→814.40 | 789.81→721.31 |
| M4 | logits | 806.39→810.18 | 686.23→739.31 |
| M4 | logits-repeat | 820.84→842.02 | 760.03→731.97 |
| M5 | chrono | 1865.30→1699.48 | 1680.86→1502.24 |
| M5 | logits | 1833.07→1860.69 | 1604.84→1708.05 |
| M5 | logits-repeat | 1853.63→1836.63 | 1612.63→1631.79 |

| Device | Experiment | Arm | selected command warm GPU ms | profiled GPU ms | layer-7 mixer ms | selected observer | raw coverage |
|---|---|---|---:|---:|---:|---|---:|
| M4 | chrono | A | 2698.317 | 2735.394 | 95.582 | accepted | 1.000000 |
| M4 | chrono | B | 3097.575 | 3131.342 | 136.935 | accepted | 1.000000 |
| M4 | logits | A | 3488.644 | 3538.142 | 125.396 | accepted | 1.000000 |
| M4 | logits | B | 3365.824 | 3315.909 | 111.390 | accepted | 1.000000 |
| M5 | chrono | A | 1300.336 | 1303.424 | unavailable | accepted | unavailable |
| M5 | chrono | B | 1483.661 | 1484.633 | unavailable | rejected | unavailable |
| M5 | logits | A | 1314.073 | 1374.868 | unavailable | rejected | unavailable |
| M5 | logits | B | 1437.746 | 1510.990 | unavailable | rejected | unavailable |

The selected observer is accepted on both M4 arms for both experiments.
The dense first-command observer rejected (warm/profile wall drift, or
GPU drift for the logits window); do not treat its profile as a second
speed claim. On M5 the profile timestamp resolution reported nonmonotonic
timestamps for all commands, so layer detail and raw coverage are
unavailable. Command GPU intervals are recorded for transparency.

## Verification

Focused M4 selected-attention packet/reference, value scope/allocation,
Q16 invalid metadata/IDs, raw logits and split/vector parity tests passed
where applicable. The split8 corpus v4 failure is intentional evidence,
not a passed quality test. M5 selected packet, reused attention and
scope tests passed; full exact corpus replays above, both release
bench builds. `cargo test -p qwen-llm --test comparison_tripwire` 10/10,
`cargo fmt --all --check` and diff checks pass; no full suite/contracts
run. The new experimental tests were outside the acceptance inventory
scopes, and no new tests remain in the final source diff. The ENV
inventory is regenerated after removing the experimental knobs.
