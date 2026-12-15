# DeepSeek V4.1 1214 routed decode GEMVs on M5 Ultra

Baseline `3adf51c6a` and the landed mixed-bank route. Raw data, probe
sources, hashes, and monitors are in
`metagross:~/qwen-runs/2026-12-15-v41-decode-gemv/`.
The [previous 1214 ledger](2026-12-15-v41-1214-decode.md) measured
1,130 GB/s on the output head. The
[Qwen4 decode study](2026-12-06-qwen4-m5-decode-round3.md) tested exact
geometry and production overlap together. The
[Qwen4 routed study](2026-12-06-qwen4-exact-experts.md) used accumulator
shuffles to keep paired tails exact.

## Isolated pricing

Two retained Metal probe processes used real 1214 packed weights. Each
routed timing sample ran 12 dispatches over disjoint sets of six experts.
Shared commands rotated across the 40 real layer weights. Each sample is
GPU command time divided by the 12 calls. The table averages the two
medians. Stream controls read the same selected weight spans into a
checksum. GB/s refers to useful compressed bytes divided by GPU time.
The variant table is in `price-summary-cd.json`.

Exact shape entries report channels per threadgroup and threads per
threadgroup as `channels × threads`. Every SIMD dot uses 32 lanes.
Shared gate/up timing charges two separate projections and SwiGLU. The
stream controls and isolated shared fusion omit production overlap.

| Case | K × outputs | Calls/token | Main geometry | Main µs / GB/s | Read-only GB/s | Best bitwise geometry | Best bitwise µs / GB/s |
|---|---|---:|---|---:|---:|---|---:|
| Q3_K gate/up | 5120 × 2304 | 11 | 8 × 128 | 99.11 / 614 | 1090 | 4 × 64 | 87.00 / 699 |
| Q3_K down | 2304 × 5120 | 6 | 16 × 128 | 51.81 / 587 | 1063 | 16 × 128 | 46.48 / 654 |
| MXFP4 down | 2304 × 5120 | 30 | 16 × 128 | 49.61 / 758 | 1086 | 4 × 64 | 42.50 / 885 |
| IQ3_XXS gate/up | 5120 × 2304 | 14 | 8 × 128 | 58.58 / 925 | 1082 | 2 × 64 | 56.24 / 964 |
| IQ3_S down | 2304 × 5120 | 4 | 4 × 128 | 46.08 / 660 | 1063 | 8 × 64 | 34.70 / 876 |
| IQ2_S gate/up | 5120 × 2304 | 10 | 8 × 128 | 55.89 / 811 | 1065 | 8 × 128 | 53.91 / 841 |
| IQ2_XS gate/up | 5120 × 2304 | 2 | 8 × 128 | 55.20 / 741 | 1055 | 4 × 64 | 52.87 / 774 |
| IQ2_XXS gate/up | 5120 × 2304 | 3 | 4 × 128 | 52.02 / 702 | 1060 | 4 × 128 | 52.02 / 702 |
| Shared Q8_0 gate/up | 5120 × 2304 | 40 | 4 × 128 | 32.74 / 766 | 994 | 2 × 64 | 25.70 / 975 |
| Shared Q8_0 down | 2304 × 5120 | 40 | 4 × 128 | 13.74 / 912 | 978 | 4 × 64 | 13.44 / 933 |

The window sizes are K=5120 for gate/up and K=2304 for down. In the
incumbent generic lane map each lane takes a 16-weight fragment. Gate/up
fills ten 512-weight passes. Down fills four passes and leaves half the
lanes idle on the fifth. The specialized IQ2_XXS gate/up uses five passes
with 32 weights per lane and stages grid and sign lookups in threadgroup
memory. The other
decoders use per-lane FMA chains. The arithmetic density is 2.33 FMA per
compressed byte for Q3_K and IQ3_S, 2.61 for IQ3_XXS, 1.88 for MXFP4, and
0.94 for Q8_0, before unpacking. Compared with checksum streaming, main
spends 43.3 µs more on Q3_K gate/up, 23.2 µs on Q3_K down, 15.0 µs on
MXFP4 down, 8.5 µs on IQ3_XXS gate/up, and 17.5 µs on IQ3_S down per
dispatch. These differences include unpacking, dot products and launch
mapping. The probe records launch geometry and GPU time.

- **Q3_K** carries 110 bytes per 256 weights. Packed four-byte operations
  combine the two-bit payload and high mask before widening. The fused
  gate/up shares activation fragments within each SIMD group and keeps
  separate F32 chains. Repacking plus that schedule moves 614 to 699
  GB/s. Packed down with paired tails moves 587 to 654 GB/s.
- **MXFP4** carries 17 bytes per 32 weights. Nibble table loads and scaling
  continue to run for every coefficient. Geometry alone moved about
  748 to 830 GB/s in A/B pricing. Pairing the K tail moved about 758 to
  885 GB/s in C/D. The high 16 lanes borrow the second row's accumulator,
  run its remaining fragment, and return it to its original lane before
  the SIMD sum. The low-exponent path keeps the incumbent input rescaling.
- **IQ3_XXS and IQ3_S** carry 98 and 110 bytes per 256 weights. Each
  16-weight fragment uses four grid lookups plus sign and scale decode.
  IQ3_XXS widens each packed four-element grid word and applies the
  original F32 scale and signs. IQ3_S benefits from sharing activation
  fragments across four channels and pairing tails. The throughput gains
  are 925 to 964 and 660 to 876 GB/s.
- **IQ2** uses packed grid lookups and sign bits. IQ2_S and IQ2_XS already
  share activations across four output rows. Their sampled geometry gains
  total about 0.025 ms/token in isolation. IQ2_XXS remains on the landed
  split schedule.
- **Shared Q8_0** uses 34 bytes per 32 weights plus the ordinary F32 dot
  and scaling. A fused exact gate/up reaches about 975 GB/s in isolation.
  Main's independent projections already overlap in the causal schedule.

## Ranked options

The landed sparse waveform sampled one layer scope at a time. The
captured trajectories reproduced all 64 full-vocabulary rows at each
depth from the previous stage's enabled route. The wave estimate replaces
isolated node spans with the observed microbenchmark speed ratios and
takes the maximum per wave. It sizes a throughput opportunity for
full-model A/B.

At d0 the routed GEMVs move 3.505 GB/token in 5.021 ms of summed node
time (698 GB/s), and the shared GEMVs move 1.504 GB in 2.065 ms
(728 GB/s). At 950 GB/s these sums would be 3.689 and 1.583 ms. Deleting
every shared projection and its SwiGLU in the wave simulation saves
only 0.196 ms at d0 and 0.189 ms at d32K because the GPU overlaps them
with routed work.

| Option | Exactness class | Estimated saving at d0 / d32K | Disposition |
|---|---|---:|---|
| Five routed packed, vector and paired-tail kernels | Bitwise with incumbent SIMD/FMA order | 0.482 / 0.481 ms | Measured as one route, near 3% of the landed token latency. |
| Extra IQ2 geometry changes | Bitwise in the fixture | +0.026 / +0.027 ms over the five-route estimate | Kept the tuned IQ2 paths. |
| Shared Q8_0 gate/up fusion | Bitwise in the fixture | −0.482 / −0.475 ms | Kept independent projections. The serial sum overstates the benefit of fusion. |
| Shared Q8_0 down tail | Bitwise in the fixture | 0.000 / 0.000 ms | Its isolated improvement is hidden in the measured waves. |
| Repartition K into 32-value lane fragments | Changes F32 order | Best Q3_K gate/up reached 689 GB/s in isolation | The exact route reached 699 GB/s. The reordered variants stayed in the microbenchmark. |

Pure weight streaming reaches 1,050–1,090 GB/s on the routed cases. The
chosen exact route recovers part of that headroom. Q3_K still spends the
most time per compressed byte among the measured large cohorts.

## Routed candidate and exactness

`fc7d1f8f3` adds `QWEN_V41_EXACT_ROUTED_GEMV` for Apple10 singleton
decode at the V4.1 384-expert, top-6 geometry. It uses the preceding
mixed-specialization setting as a prerequisite. The route covers Q3_K
and IQ3_XXS gate/up and MXFP4, Q3_K, and IQ3_S down. It preserves each
output's F32 partials, final SIMD sum, and epilogue. The census counted
11, 14, 30, 6, and 4 candidate dispatches respectively per token.

The Metal unit test covered packed decoding, the paired tails, invalid
and pending routes, partial threadgroups, and MXFP4 subnormal scales
in both the body and tail. It checked output bits against the incumbent
and values against the GGML codec. The metagross witness compared
64 greedy steps at each of d0 and d32K and matched all 129,280 logits
per step in both arms and against the landed main reference. The
full-logit SHA-256 digests are in `exact.jsonl`.

The timed release `qwen-bench` had no extra features, reported matching
clean build and runtime identities, and had SHA-256
`a379cba6a7c0c07d1db3b32a8a1cc677a5f3955b5a0bfa51dd8a24258f30821c`.

## Same-binary A/B

A used flag `0`, B used flag `1`. Each arm ran a fresh
`qwen-bench suite --tg 64 --depth D --runs 1 --seed 1` process after a
page-cache read of the backbone ranges in every GGUF shard, 233.45 GB
for 1214 and 155.23 GB for GSQ. Engram lookup pages were read on demand.
The 1214 schedule was `ABBAAB` at each depth. Spread is
`(max − min) / median` within each arm. Pair deltas follow the run
order. The lease monitor sampled thermal pressure and checked that
every measurement child ran at nice 0.

| Artifact and depth | A tok/s | B tok/s | Median change | Spread A / B | Paired changes |
|---|---|---|---:|---:|---|
| 1214 0 | 62.67, 63.06, 61.89 | 64.89, 64.87, 65.01 | +3.55% | 1.86% / 0.22% | +3.55%, +2.87%, +5.05% (3/3) |

The d0 median token time fell by 0.547 ms. All d0 warm and timed
processes recorded thermal pressure 0. The largest timed-process
physical read was 106 MB and the largest page-in count was four.

### Rejected 32K windows

- `unstable-32k-first/` contains three complete arms during the onset of
  graphics activity. One arm read 367.39 GB from disk and recorded
  368,725 page-ins.
- `unstable-32k-second/` includes an arm with 15.86 GB of physical reads
  and 16,923 page-ins. The next warmup reached thermal pressure 2.
- `unstable-32k-third/` includes 242.86 GB of physical reads and
  232,726 page-ins after four idle-GPU samples. GPU activity had resumed
  at the end of the arm.

`d32k-diagnostic-3.summary.json` records 17.22 ms/token median wall time
and zero page-ins in its last 14 decode steps. The quiet interval ended
during the subsequent measured alternation. A mapped read of the same
backbone ranges found 275 of 1,744 sampled pages resident at the end of
the read. Later attempts in `unstable-32k-guarded/` were gated by thermal
pressure, physical paging and graphics activity. Rendering resumed
during some timed processes. Another arm exceeded 12 GB of physical
reads after a cache-speed warmup.

GSQ has no matching routed shape and format. Its IQ3_XXS tensor is a
down bank at K=2304. The control started in a short quiet window and
the GPU tiler became active during its first process. Graphics activity
also blocked the second process. The traces are in
`unstable-gsq-guarded/` and `paired-gsq.log`.

The cross-process campaign left the route default off pending a
resident 32K timing. Its d0 result qualified and its 32K logit witness
matched bitwise. Zekrom passed formatting, contracts and the full
`qwen-llm` library and `qwen-cli` suites on the candidate.

## In-process snapshot qualification

`v41_decode_ab` uses the same production `Forward::step` GPU path as
`suite` and greedily samples the returned F32 logits. The timing includes
the logits copy and greedy selection. Across arms, both use the same
prompt, position, and KV state. The example loads the weights once,
prefills the seeded 32K prefix once, and captures an exact causal
snapshot. For d0 it captures the empty state and starts from the earlier
witness's seed token 100. Snapshot restore, dispatch census, and logit
hashing run outside the timed interval.

Each arm warms the exact continuation before timing. The benchmark
restores the snapshot before each 64-token round in `ABBA BAAB` order.
`env_flag::scope_bools` applies repeatable `--knob` overrides on the
synchronous decode encoder thread. Every round compares all generated
IDs and the final complete F32 logit row's BLAKE3 digest. The untimed
first-token census verifies which kernels each arm actually dispatched.
The output includes per-round latency, throughput, process physical reads
and page-ins, thermal pressure, and one-minute load. Block signs use the
two-arm mean latencies within each four-round block.

### Measurement checks

The first in-process run exposed a repeatable first-round idle interval
after the thermal pause. Both depths had roughly two seconds of zero GPU
utilization at the start of the first A round. The `--settle-s 0` repeat
avoided it. The harness now settles before warming the two arms.

`qualification-3` exercised the revised harness and passed its witness.
Concurrent graphics activity compromised its timings. The 32K timed
intervals reached 36% tiler utilization and one round recorded 4.39 GB
of physical reads and 12,870 page-ins. That run is retained as a diagnostic.

### Resident results

The accepted `qualification-2` ran both depths in one process on binary
`6fcda2139`, SHA-256
`35a3aa51cb41e50b064bc3a9ffbb2507619d94904444fea81c4a8b1b3a19deec`.
It used `--depth 32768 --depth 0 --tokens 64 --rounds 8 --settle-s 0`
and `--knob QWEN_V41_EXACT_ROUTED_GEMV`. The enclosing Metal lease
checked nice 0 and settled thermal pressure before launching the harness.
The 32K prefill took 56.4 seconds once. Its causal snapshot was
220,217,344 bytes. The d0 snapshot was 10,502,144 bytes.

| Depth | A tok/s | B tok/s | Median change | Spread A / B | ABBA / BAAB |
|---|---|---|---:|---:|---:|
| 0 | 57.63, 56.97, 56.34, 56.29 | 58.91, 58.30, 58.48, 58.16 | +3.06% | 2.38% / 1.28% | +2.28% / +3.56% |
| 32K | 54.23, 54.12, 53.81, 53.91 | 55.12, 55.35, 55.48, 55.20 | +2.33% | 0.77% / 0.64% | +1.96% / +2.75% |

All 16 timed rounds reported zero physical disk reads and zero page-ins.
Thermal pressure stayed at 0, sampled tiler utilization was 0 in the
measured intervals, and one-minute load before rounds ranged from 27.0
to 28.3. Each first-token census found zero candidate launches in A and
65 in B. Both depths matched all greedy IDs and final-logit hashes in
all eight rounds. The earlier separate-process witness matched all
128 complete rows across depths. GSQ has no eligible banks for this route.

`qualification-4` confirmed the result on the rebuilt harness
`0a8f1d655`, SHA-256
`c9dc5db21e83e06b45e41dec24df53e529d351abee74dd72aff9b275cd496227`.

| Depth | A tok/s | B tok/s | Median change | Spread A / B | ABBA / BAAB |
|---|---|---|---:|---:|---:|
| 0 | 56.63, 58.62, 58.75, 56.54 | 57.40, 59.82, 59.84, 57.58 | +1.86% | 3.84% / 4.15% | +1.69% / +1.84% |
| 32K | 53.36, 54.19, 53.86, 54.73 | 54.48, 54.90, 55.25, 56.52 | +1.95% | 2.52% / 3.69% | +1.71% / +2.92% |

The repeat also reported zero physical reads and page-ins in all 16
rounds and matched the earlier final-logit digests. Thermal pressure
was 1 and pre-round one-minute load ranged from 35.6 to 39.8. All
four blocks per depth across the two resident campaigns favored B.

A `--prompt-file` smoke run used a 32-token prefix and four rounds of
four decode tokens. It also matched all greedy IDs and final-logit hashes.

The binary digests, matching `qwen-bench build-info`, per-round JSONL,
and host samples are in the `in-process/` subdirectory of the raw run.

## Disposition

`5322a0daf` enables `QWEN_V41_EXACT_ROUTED_GEMV` by default on the
qualified Apple10 singleton path. `QWEN_V41_EXACT_ROUTED_GEMV=0`
restores the prior kernels. The resident A/B had positive signs in both
blocks at both depths.
