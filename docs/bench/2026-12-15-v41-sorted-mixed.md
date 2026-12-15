# DeepSeek V4.1 mixed-bank sorted experts (`QWEN_V41_SORTED_EXTENDED`)

Status: **bitwise exact; extended sorted path built behind a default-off
knob.** Pricing predicted an 8.9% chunk-time saving at GSQ's sorted TFLOP/s,
but the built path reaches 55.9 TFLOP/s and saves 3.3% of the sampled kernel
sum (4.0% in the one native paired cell). At pp49152 the in-process A/B is
+1.94% with the IQ fast decoder off (below the 5% materiality mark) and +5.85%
with it on (`QWEN_V41_IQ_FAST_DECODE=1`). Recommendation: do not promote;
keep default off. Branch `perf/v41-iq-fast-decode` from `main` `8ea98e806`.
Raw: `metagross:~/qwen-runs/2026-12-15-v41-iq-decode/`.

## Step 1 pricing (one 4096-row chunk at 40960..45056, dispatch census)

`v41_prefill_census MODEL CORPUS 40960 4096 dispatch 1 baseline`;
nice 0, `QWEN_CENSUS_SETTLE_S=60`, zero dispatch overflow, corpus
`rust-agent-corpus.txt` (164,054 tokens). Rates use the same 69.579 TFLOP of
routed matrix work on both models. Note the 1214 census's total isolated
kernel sum was 3810.35 ms and GSQ's 3286.27 ms (different routing/format
kernels, same attention/dense mix apart from per-model format choices).

| model / route | stage | kernels (dispatches, ms) | total ms | TFLOP/s |
|---|---|---|---:|---:|
| 1214 generic | gate/up | `moe_wide_probe_iq3_xxs` 28/282.05; `q3_K` 22/257.81; `iq2_s` 20/227.29; `iq2_xxs` 6/57.37; `iq2_xs` 4/38.32 | 862.84 | 53.76 |
| 1214 generic | down | `moe_down_mxfp4` 30/373.05; `q3_K` 6/85.20; `iq3_s` 4/51.47 | 509.72 | 45.50 |
| GSQ sorted | gate/up | `v41_sorted_gu_iq2_xxs` 29/487.62; `iq2_xs` 8/140.54; `iq2_s` 3/58.07 | 686.23 | 67.59 |
| GSQ sorted | down | `v41_sorted_down_iq2_xxs` 18/147.93; `iq2_xs` 11/93.51; `iq2_s` 10/91.65; `iq3_xxs` 1/12.89 | 345.98 | 67.04 |

Per-format effective rates: 1214 generic gate/up IQ3_XXS 57.56, Q3_K 49.48,
IQ2_S 51.02, IQ2_XXS 60.64, IQ2_XS 60.52 TFLOP/s; down MXFP4 46.63, Q3_K
40.83, IQ3_S 45.06. GSQ sorted gate/up 68.97 / 66.01 / 59.91; down 70.55 /
68.21 / 63.26 / 44.98 (the lone IQ3_XXS layer).

**Pricing answer:** 1214's generic routed stages cost 1372.56 ms of 3810.35
ms isolated kernel time (36.0%). Moving 69.579 TFLOP to GSQ's sorted aggregate
67.4 TFLOP/s would take 1032.2 ms, saving **340.6 ms (8.9% of the sampled
kernel sum)**. That is why the extension was built. The measured extension is
slower than that ideal: 1245.06 ms (55.9 TFLOP/s), saving **127.5 ms (3.3%)**
because sorted gate/up IQ3_XXS/Q3_K and down Q3_K/IQ3_S sit at 48-52 TFLOP/s.
The paired native single-cell check (below) measured 3312.9 -> 3181.1 ms
(-131.8 ms, 4.0% of the 3312.9 ms cell).

## Route equivalence (decides exactness)

Complete signatures are endpoint logits BLAKE3, the entire stored snapshot
payload (`diagnostic_digest`), and the following teacher-step logits.

- GSQ forced generic vs sorted (`paired-sorted-expert`, depth 40960 rows 4096,
  mode native): **identical in both arms**, all three digests
  `779f720d919c5b0bb8298d4dc1f1ec2f03ddaf9b08f39a46db4541f61c694d92`,
  `7cb6cda51a233350a56586d36e4032b9b538fa2dedabbc5f345551b6688c3d1c`,
  `09ba2c822e56847e2ae556feb18a42bd7262e055a1a8196ca93bbda6caf5041a`.
- 1214 generic vs extended sorted (`paired-sorted-extended`, same shape):
  **identical in both arms**, all three digests
  `fa95393497181d1ba8ecf73f395839447d355ca8f3189be78d659f2a3a3c3207`,
  `f5f828e09a17847a383968ecdf15192e4c9fef21376fd4e31856bee634fecbf9`,
  `04109b5e3115871b01162e3a2c1ba7a25accce15b090482675bfd3e465a89091`.

The generic wide/narrow tensor tiles and the sorted K64 tile are therefore
bitwise equivalent across the complete chain for these artifacts.

## Extension design

- `QWEN_V41_SORTED_EXTENDED` (default-off `crate::env_flag!`) admits Q3_K
  gate/up and Q3_K / IQ3_S / MXFP4 down banks alongside the incumbent sorted
  IQ2/IQ3_XXS banks. `QWEN_V41_SORTED_EXPERT` remains the default-on route
  switch; gate/up still share one dtype (all 1214 layers do), while gate/up
  and down are selected independently.
- Q3_K and IQ3_S reuse the generic tiles' exact `qt_dequantize_q3_K` and
  `qt_dequantize_iq3_s` DEQ functions. MXFP4 adds `QBLOCK=32`/`FORMAT=4` slab
  handling: each K64 step walks two 32-value blocks, both `il` nibble halves
  in order, matching the generic tile's block pointer/`il` progression.
- `QWEN_V41_IQ_FAST_DECODE` swaps only formats that have a fast pipeline
  (IQ2_XXS/XS/S, IQ3_XXS); the new Q3_K/IQ3_S/MXFP4 pipelines keep the
  incumbent decoders.
- New non-ignored CPU tests:
  `metal::moe_grouped_generic::tests::sorted_extended::*` check the host
  instantiations against the generic DEQ/BYTES macros and exhaustively compare
  the generic tile's block-pointer/`il` schedule with the sorted slab for
  Q3_K, IQ3_S and MXFP4 over K=256/2304/5120. The actual device bits are
  covered by the complete-signature census and model A/B below.

## 1214 isolated dispatch after extension (4096-row chunk at 40960)

| stage | format | generic ms | sorted ms | saved | sorted TFLOP/s |
|---|---|---:|---:|---:|---:|
| gate/up | IQ3_XXS | 282.05 | 314.40 | -32.35 | 51.64 |
| gate/up | Q3_K | 257.81 | 261.86 | -4.05 | 48.71 |
| gate/up | IQ2_S | 227.29 | 180.37 | +46.92 | 64.29 |
| gate/up | IQ2_XXS | 57.37 | 48.11 | +9.26 | 72.31 |
| gate/up | IQ2_XS | 38.32 | 34.48 | +3.84 | 67.26 |
| down | MXFP4 | 373.05 | 289.81 | +83.24 | 60.02 |
| down | Q3_K | 85.20 | 68.71 | +16.49 | 50.63 |
| down | IQ3_S | 51.47 | 47.32 | +4.15 | 49.01 |
| **routed total** | | **1372.56** | **1245.06** | **+127.50** | **55.88** |

The sorted high-throughput IQ2_S/XXS/XS gains drive gate/up; IQ3_XXS and Q3_K
gate/up are slower on the sorted path and partly cancel them. Sorted down wins
on all three new down decoders, dominated by MXFP4's 83 ms.

## In-process A/B on 1214 (pp49152)

`v41_root_prefill_ab --features perf-ablations --rounds 8 --seed 1
--settle-s 60 --engram warm --knob QWEN_V41_SORTED_EXTENDED` (ABBA + BAAB,
4 rounds/arm), nice 0, thermal 0-1, all 8/8 rounds exact with logits hash
`8fadee382791d13016656366b52e54ff7acb04a5c531c15d894c752f6eab7825`.
Final binaries at `ecf814108`: `v41_prefill_census` SHA256 `0d887972...`,
`v41_root_prefill_ab` `7b6058ea...`, `qwen-bench-s2` `ec828bcf...`;
`qwen-bench build-info`: commit `ecf814108`, dirty false, status match.

| arm configuration | A mean ms | B mean ms | mean ratio | A / B spread | blocks (ratio) | positive |
|---|---:|---:|---:|---|---|---:|
| extended, IQ fast off | 18737.1 | 18381.1 | **1.01937x** (+1.94%, -356 ms) | 3.28% / 2.91% | 1.0277 / 1.0111 | 2/2 |
| extended + `QWEN_V41_IQ_FAST_DECODE=1` in both arms | 18886.9 | 17843.8 | **1.05845x** (+5.85%, -1043 ms) | 6.28% / 3.63% | 1.0506 / 1.0665 | 2/2 |

Medians: fast-off `18658.2 -> 18342.7 ms` (`1.0172x`); fast-on `18798.9 ->
17818.1 ms` (`1.0551x`). Both arms had nonzero page-ins under shared-host
memory pressure (11,396-47,082 per round), so the fast-on arm's 6.28% spread
is not a clean paired estimate of the fast decoder alone; arm-B means differ
by 537 ms (3.0%) between the two campaigns. The clean fast-off packet is the
decision basis for the extended route and is +1.94%, below the 5% mark.
Wall spread was large and is not used.

## Recommendation

Do not promote; keep `QWEN_V41_SORTED_EXTENDED` default off. Exactness is
settled (complete signatures and every A/B round bitwise), the switch is
materially cheaper than generic down (MXFP4 +83 ms, total routed +127.5 ms),
but the complete extended route moves pp49152 GPU time by only 1.94% alone
and fails the predeclared 5% materiality screen. The +5.85% stacked result
with the existing IQ3_XXS fast decoder is encouraging but has a wider spread
and needs a paired screen that isolates the fast decoder before promotion.
The remaining upside is making sorted gate/up IQ3_XXS/Q3_K match the generic
tiles' or GSQ sorted tiers, and down Q3_K/IQ3_S approach the MXFP4 rate.
