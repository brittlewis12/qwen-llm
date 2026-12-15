# DeepSeek V4.1 sorted experts: unconditional IQ fast decode and default-on mixed banks

Status: **landing ready; bitwise exact, route equivalence proven, in-process GPU
A/B confirms the default.** Branch `perf/v41-iq-fast-decode` rebased onto
`main` `8993ac7d0`. `QWEN_V41_SORTED_EXTENDED` is now default-on with `=0`
rollback; the old sorted IQ decoders and `QWEN_V41_IQ_FAST_DECODE` are deleted,
not flagged. Raw: `metagross:~/qwen-runs/2026-12-15-v41-iq-decode/`.

## Decision basis (plain)

1. **Exact.** All IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS fast decoders were exhaustively
   CPU-checked bit-for-bit against a test-only reference of the old arithmetic
   over every grid index, every sign byte, all 16 scales and representative
   halves including subnormals and max-magnitude values. The new Q3_K/IQ3_S/
   MXFP4 schedules call the generic tiles' own DEQ functions with identical
   block/`il` progression over K=256/2304/5120. Model runs are verified bitwise
   every round.
2. **Route equivalence proven.** Generic rectangular tensor tiles and sorted
   tiles gave identical endpoint logits, stored snapshot payload and following
   teacher-step logits on GSQ (`paired-sorted-expert`) and on 1214
   (`paired-sorted-extended`), so routing a bank by measured speed is
   numerically free.
3. **In-process A/B.** Results below.

## Earlier evidence retained

- **Fast decode isolated tile (pre-landing):** warmup + 3 interleaved pairs at
  production geometry, base vs fast decoder, all 8 format/row cells positive in
  every pair: IQ2_S 512/4096 `1.0068x`/`1.0166x`, IQ2_XS `1.0172x`/`1.0107x`,
  IQ2_XXS `1.0290x`/`1.0192x`, IQ3_XXS `1.1549x`/`1.1378x` (gate/up+down
  chain, nice 0, thermal 0).
- **Earlier GSQ pp49152 A/B (then knob `QWEN_V41_IQ_FAST_DECODE`):** not
  promoted; `15,737.9 -> 16,045.9 ms` mean (`0.981x`), median `0.962x`,
  0/2 blocks positive, spreads 7.02%/8.46%; same logits hash all 8 rounds. The
  isolated tile gains were small relative to that packet's spread.
- **1214 pricing vs measured gap (4K CED chunk at 40960):** 1214 had 0/40
  sorted layers. Generic routed gate/up 862.84 ms (53.76 TFLOP/s) + down
  509.72 ms (45.50) = 1,372.56 ms of 3,810.35 ms sampled kernel sum. GSQ sorted
  gate/up 686.23 ms (67.59 TFLOP/s) + down 345.98 ms (67.04). Scaling 1214's
  69.579 TFLOP to GSQ's 67.4 TFLOP/s predicted 340.6 ms (**8.9%**). The built
  extended route reached 55.88 TFLOP/s: routed 1,245.06 ms, **-127.5 ms
  (3.3% of the kernel sum; 4.0% in the paired native cell)**; at pp49152 the
  sorted-only A/B was **+1.94%** (2/2 blocks; 3.28%/2.91% spreads), and stacked
  with the fast decoders **+5.85%** (2/2 blocks), which the lead accepted as
  the full change against current 1214 behavior.
- **1214 sorted-only per format (generic -> sorted, ms):** gate/up IQ3_XXS
  282.05 -> 314.40, Q3_K 257.81 -> 261.86, IQ2_S 227.29 -> 180.37, IQ2_XXS
  57.37 -> 48.11, IQ2_XS 38.32 -> 34.48; down MXFP4 373.05 -> 289.81, Q3_K
  85.20 -> 68.71, IQ3_S 51.47 -> 47.32. Sorted wins on all three new down
  decoders; fast IQ3_XXS/ IQ2 gate/up now removes the remaining sorted gate/up
  losses without a new knob.

## Final change

- `kernels/tensor/v41_sorted_experts.metalh`: deleted the old IQ2/IQ3_XXS
  decoders and `_fast_` pipeline instantiations. `v41_iq_unit` is the IQ2
  `as_type<uchar4>` decoder; IQ3_XXS uses `v41_dequantize_iq3_xxs_fast` (sign
  XOR) via the ordinary `v41_sorted_{gu,down}_iq3_xxs` pipeline. Q3_K, IQ3_S
  and MXFP4 decoders remain the generic `qt_dequantize_*` functions; MXFP4 uses
  `QBLOCK=32`/`FORMAT=4`.
- `sorted_tensor.rs`: removed `QWEN_V41_IQ_FAST_DECODE`; changed
  `QWEN_V41_SORTED_EXTENDED` to default-on (`=0` rollback). All supported banks
  route through the sorted path by default: IQ2_XXS/XS/S, IQ3_XXS, Q3_K
  gate/up; down additionally Q3_K, IQ3_S, MXFP4. Removed the retired
  `v41_sorted_tile_ab` example and the public test-only exports it needed.
- Tests kept/updated: `iq_fast_decode` exhaustive CPU bit-equality tests
  against the old arithmetic reference; `sorted_extended` host-instantiation
  and generic-tile schedule equivalence tests, now also asserting the old
  `_fast_` pipelines are gone.
- `docs/ENV.md` regenerated: `QWEN_V41_SORTED_EXTENDED` is `bool default-on`;
  no `QWEN_V41_IQ_FAST_DECODE` row.

## Exactness evidence

- CPU exhaustive decoder tests: all four IQ formats, every grid index x every
  possible sign byte (128 table outputs for IQ2_XXS/IQ2_XS/IQ3_XXS, 256 for
  IQ2_S) x all 16 scales x 9 halves (`0, -0, min/max subnormal, min normal,
  1.0, +max, -min subnormal, -max`) bit-equal to the test-only old decoder
  reference. `sorted_extended`: host instantiations + generic vs sorted DEQ
  block/`il` schedules over K=256/2304/5120 for Q3_K, IQ3_S, MXFP4, old
  `_fast_` pipelines absent.
- Route equivalence complete signatures (endpoint logits, stored snapshot
  payload, following teacher step): GSQ generic vs sorted identical in both
  arms (`779f720d...`, `7cb6cda5...`, `09ba2c82...`); 1214 generic vs extended
  sorted identical (`fa953934...`, `f5f828e0...`, `04109b5e...`).
- Final A/B witnesses: all 8/8 rounds exact on every cell, hashes below; no
  mismatch or early stop. Census dispatch captures had zero overflow.

## Final in-process A/B (default-on confirmation)

Binary `v41_root_prefill_ab` built on M5 at `8ef79da2f` with
`--features perf-ablations` (SHA256
`a59e390e77a6a8c5962890a0eb780e00a56ebfdbb7a878ba80704bc382abeeb0`;
`v41_prefill_census` `ec821b77...`; `qwen-bench-s3` `3ae4bcf2...`;
`qwen-bench build-info`: commit `8ef79da2f`, dirty false, status match).
`--engram warm`, ABBA+BAAB, 4 rounds/arm, nice 0 verified in `.env` files,
thermal 0-1 every round, `QWEN_V41_SORTED_EXTENDED` arm A forced off vs arm B
default on.

| cell | A mean ms | B mean ms | mean ratio | A/B median ratio | spread | blocks (ratio) | positive | exact rounds / hash |
|---|---:|---:|---:|---:|---|---|---:|---|
| 1214 pp49152 | 18,310.8 | 17,548.5 | **1.04344x** (+4.34%, -762.3 ms) | 1.04548x | 0.53% / 0.43% | 1.04314 / 1.04373 | 2/2 | 8/8, `8fadee382791d13016656366b52e54ff7acb04a5c531c15d894c752f6eab7825` |
| 1214 pp131072 | 49,659.2 | 47,705.1 | **1.04096x** (+4.10%, -1,954.1 ms) | 1.04021x | 0.08% / 0.46% | 1.04027 / 1.04166 | 2/2 | 8/8, `3420f341861806bcf85b98abb991ef7adb7760aadbbd2da2a482ee141ddc7ac5` |
| GSQ pp49152 | 15,092.1 | 15,099.7 | 0.99949x (-7.6 ms) | 0.99828x | 0.43% / 0.28% | 0.99964 / 0.99934 | 0/2 | 8/8, `a18e9290c0adee9cfc2a1dc42743b8bec1e0e62a5e9b53e557c8fb49e53ef406` |

**1214 decision:** 128K agrees with 48K in sign and magnitude (2/2 blocks each,
spreads under 0.6% at both lengths); default-on confirmed. **GSQ check is
honest no-regression caveat:** with the decoders now unconditional and the
only remaining knob (`QWEN_V41_SORTED_EXTENDED`) not selecting formats on GSQ,
both A/B arms execute the same code; the ~0.05% delta is noise, not a decoder
comparison. Decoder replacement is covered by the exhaustive CPU equality and
the earlier all-pairs-positive isolated tile packet; the earlier GSQ
old-vs-fast pp49152 A/B was `0.981x` (not promoted at that time), retained in
"Earlier evidence" above.

## Landing preparation

`cargo fmt --all --check`, `scripts/check-contracts.sh`, full `qwen-llm --lib`
and `qwen-cli` suites pass on the final tree. `QWEN_V41_SORTED_EXTENDED=0`
is the rollback to the generic route for the mixed 1214 bank formats; old IQ
decoder pipelines are deleted. M5 worktree removed; no stage processes remain;
raw run directory kept at `metagross:~/qwen-runs/2026-12-15-v41-iq-decode/`.
