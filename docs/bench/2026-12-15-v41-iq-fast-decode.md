# DeepSeek V4.1 IQ fast decode in sorted expert tiles (`QWEN_V41_IQ_FAST_DECODE`)

Status: **bitwise exact; isolated sorted tile positive for all four formats;
end-to-end GSQ pp49152 not positive; default off this stage.** Branch
`perf/v41-iq-fast-decode` from `main` `8ea98e806`, final commit `5b3196d7d`.
M5 Ultra. Raw: `metagross:~/qwen-runs/2026-12-15-v41-iq-decode/`.

## Census (header-only reads)

Sorted-path eligibility in `forward/ffn_gpu.rs` requires same gate/up dtype and
all three banks in `{IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS}`. Expert byte shares use
the production tensor shape `5120 x 2304 x 384` per bank.

GSQ file A (`DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS`): **all 40 layers** use
the sorted tile.

| format | tensors | expert GB | share |
|---|---:|---:|---:|
| IQ2_XXS | 76 | 88.76 | 59.5% |
| IQ2_XS | 27 | 35.35 | 23.7% |
| IQ2_S | 16 | 23.22 | 15.6% |
| IQ3_XXS | 1 | 1.73 | 1.2% |
| total | 120 | 149.06 | 100% |

1214 UD-IQ3_XXS (`DeepSeek-V4.1-Flash-1214-UD-IQ3_XXS`): **0 of 40 layers**
are sorted-path eligible, because every layer's down bank is MXFP4 (30), Q3_K
(6) or IQ3_S (4). Those layers use the generic grouped/f32x tiles, not
`v41_sorted_gu`/`v41_sorted_down`, so this knob covers none of 1214.

| format | tensors | expert GB | share | gate/up layers | down layers |
|---|---:|---:|---:|---:|---:|
| MXFP4 | 30 | 72.20 | 32.2% | 0 | 30 |
| Q3_K | 28 | 54.50 | 24.3% | 11 | 6 |
| IQ3_XXS | 28 | 48.55 | 21.7% | 14 | 0 |
| IQ2_S | 20 | 29.02 | 12.9% | 10 | 0 |
| IQ3_S | 4 | 7.79 | 3.5% | 0 | 4 |
| IQ2_XXS | 6 | 7.01 | 3.1% | 3 | 0 |
| IQ2_XS | 4 | 5.24 | 2.3% | 2 | 0 |
| total | 120 | 224.30 | 100% | 40 | 40 |

## Design

- **IQ2_XXS / IQ2_XS / IQ2_S:** the cheaper path changes only the grid-byte
  unpack from `uint4(word, word >> 8, word >> 16, word >> 24) & 255` to
  `as_type<uchar4>(word)` -> `float4`; it keeps the incumbent arithmetic sign
  multiply. The review's level-select / sign-XOR forms were measured slower on
  this sorted tile (sign-XOR IQ2: 0.93-0.97x; old unpack plus sign-XOR:
  0.94-0.97x), consistent with the 2026-11-12 GLM generic-tile result.
- **IQ3_XXS:** replaces the scalar `qt_dequantize_iq3_xxs` DEQ loop with a
  vectorized `as_type<uchar4>` grid unpack, one F32 multiply by the shared
  `dl`, then a Half sign-bit XOR. `dl * mag` is exact in F32 (11 + 5 + 8 bits)
  and round-to-nearest-even is sign-symmetric, so the XOR is bit-equal to the
  incumbent float sign multiply.
- Host side `SortedExperts::prepare` selects `v41_sorted_{gu,down}_fast_*`
  pipeline names when the default-off `crate::env_flag!` knob
  `QWEN_V41_IQ_FAST_DECODE` is on. The incumbent pipeline names and decoder
  bodies remain the default path.

## Exactness

- Pure-CPU unit tests (`metal::moe_grouped_generic::tests::iq_fast_decode::*`,
  non-ignored, 0.35 s): one test per changed format decodes every grid index x
  every possible sign byte (128 table outputs for IQ2_XXS/IQ2_XS/IQ3_XXS, all
  256 bytes for IQ2_S) x all 16 scales x representative halves `0, -0, min
  subnormal, max subnormal, min normal, 1.0, +max, -min subnormal, -max`, and
  asserts output bits equal the incumbent decoder. IQ2 compares the shift/mask
  unpack against `u64::to_le_bytes` (`as_type<uchar4>` order); IQ3_XXS checks
  the sign-XOR form.
- Isolated sorted tile witness (`v41_sorted_tile_ab`): inner and down output
  buffers bitwise equal for all 4 formats x 2 row counts (8/8).
- In-process GSQ A/B: all 8 rounds matched logits hash
  `a18e9290c0adee9cfc2a1dc42743b8bec1e0e62a5e9b53e557c8fb49e53ef406`. No
  mismatches; campaign did not stop early.
- Zekrom checks passed on final tree: `cargo fmt --all --check`,
  `scripts/check-contracts.sh`, full `qwen-llm --lib` and `qwen-cli` suites.

## Isolated sorted tile

`v41_sorted_tile_ab` (`--features perf-ablations`), production geometry
hidden 5120 / inner 2304 / experts 384 / topk 6, synthetic nonzero banks and
routing, chain = plan + pack + gate/up + down, 4 dispatch repetitions per
sample, warmup pair then 3 interleaved pairs (AB, BA, AB), nice 0 (`ps` = 0),
thermal pressure 0. Raw: `tile-ab-v3.jsonl`. Binary built at `444787892`; its
kernel code is identical to final `5b3196d7d` (comment-only difference).

| format | rows | base ms | fast ms | ratio | pair ratios |
|---|---:|---:|---:|---:|---|
| IQ2_S | 512 | 13.101 | 13.012 | 1.0068 | 0.9996, 1.0111, 1.0098 |
| IQ2_S | 4096 | 27.210 | 26.766 | 1.0166 | 1.0138, 1.0099, 1.0262 |
| IQ2_XS | 512 | 12.038 | 11.834 | 1.0172 | 1.0177, 1.0171, 1.0168 |
| IQ2_XS | 4096 | 25.007 | 24.742 | 1.0107 | 1.0098, 1.0104, 1.0119 |
| IQ2_XXS | 512 | 10.551 | 10.254 | 1.0290 | 1.0211, 1.0279, 1.0381 |
| IQ2_XXS | 4096 | 24.378 | 23.920 | 1.0192 | 1.0165, 1.0231, 1.0178 |
| IQ3_XXS | 512 | 17.189 | 14.884 | 1.1549 | 1.1656, 1.1537, 1.1456 |
| IQ3_XXS | 4096 | 33.477 | 29.423 | 1.1378 | 1.1438, 1.1343, 1.1353 |

All four formats and all pairs are positive. IQ2 gains are small (0.7-2.9%);
IQ3_XXS gains 14-16% because its incumbent sorted path was the scalar DEQ
loop.

## End-to-end A/B (GSQ file A, pp49152)

`v41_root_prefill_ab` with `--features perf-ablations`, `--rounds 8` (ABBA +
BAAB = 4 rounds/arm), `--seed 1 --settle-s 60 --engram warm --knob
QWEN_V41_IQ_FAST_DECODE`, nice 0 (`load.nice = 0`), thermal 0-1, `pageins = 0`
all rounds, 8/8 logits hashes exact. Final binaries SHA256:
`v41_root_prefill_ab 28612dc10fbcc41eede2cfc233551320a690ede648f844c0fa16a5476aaaa6a3`,
`v41_sorted_tile_ab de7666e099a7e45098297d30293f7da8a955a930027c828abf7adae16f2a1bef`,
`qwen-bench cdaecd8446d69a712008f926c88403c57175040bcb2a6705136cef0f44fb1c94`;
`qwen-bench build-info`: commit `5b3196d7d`, dirty false, status match.

| arm | GPU mean ms | GPU median ms | spread % |
|---|---:|---:|---:|
| A (knob off) | 15,737.9 | 15,572.4 | 7.02 |
| B (knob on) | 16,045.9 | 16,194.3 | 8.46 |

Mean ratio `0.981x` (`-308.0 ms`), median ratio `0.962x` (`-621.9 ms`),
block ratio ABBA `0.963x` / BAAB `0.999x`; **0/2 blocks positive**. Expected
isolated effect on GSQ's mixed routed tiles is only about +1.3% of routed
tile time (IQ2 weighted ~1.1-1.6%, IQ3_XXS 1.2% of bytes x 14%), roughly
+0.2-0.4% of a 4K chunk — below the 7-8.5% within-arm spread. The observed
mean is therefore not a real gain and the sign is not established either way;
block 0 thermal 1->0 and host load ~29 drove the spread. Wall spread was
45.9%/77.6% and is not used.

1214 A/B was not run: the census above shows zero sorted-path layers, so the
knob cannot change 1214's expert decode.

## Recommendation

Do not promote; keep `QWEN_V41_IQ_FAST_DECODE` default off. The bitwise premise
holds and every sorted format improves in isolation, but IQ2 gains are
sub-percent at chunk scale and the end-to-end GSQ packet is not positive.
IQ3_XXS's 14-16% sorted-tile gain is real but GSQ has only 1 of 120 routed
tensors as IQ3_XXS, and 1214 never enters the sorted path. The larger 1214
opportunity is outside this stage: it uses the generic grouped/f32x tiles with
MXFP4/Q3_K/IQ3_S down banks, or would need those formats admitted to the sorted
path.
