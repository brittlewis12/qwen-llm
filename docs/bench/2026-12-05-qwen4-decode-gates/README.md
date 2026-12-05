# Qwen4-35B-A3B decode gate admission

## Verdict and provenance

Two large geometry misses are qualified and enabled: exact guarded SIMD top-k
and split QSA value accumulation. The Q8 HC up-mix candidate failed the real
v4 distribution check and was removed. The exact small selected Q8 output
guard is widened for correctness; it is not a speed lever. The Flash-Next
24-query-head split and N512/K10 top-k reductions are preserved; independent
batch attention keeps its existing GQA12-specific logits launch, independent
of the selected-prefill geometry predicate. The shared M4 pool device gate
remains unchanged.

- Artifact: Qwen4-35B-A3B UD-Q4_K_XL, both GGUF shards (same as the
  [baseline census](../2026-12-05-qwen4-m4-baseline/README.md)).
- Base `900921fd4`; top-k `49480bc68`; split `0049278c8`; exact output
  `a367d4fbf`; diagnostic description `bb3f970ae`; combined witness
  `b82166e18`.
- M4 Max (128 GB, macOS 15, MSL SDK 26.2, no TensorOps); M5 Ultra
  (256 GB, Metal 4 TensorOps, unrelated CPU workload).
- `qwen-bench suite -m MODEL --tg 128 --depth 0,8192,32768 --runs 1 --seed 1`
  (M5 uses each depth in a separate process), ordinary warmup and untimed
  packed prefix; timed `forward_token+logits_copy`. Separate processes
  A/B/B/A; both the build lock and Metal lease, nice0, nominal recorded
  thermal/power pressure. A rolls back **only the lever in that stage**:
  `QWEN4EXP_GUARDED_TOPK=0` then `QWEN_FN_QSA_SPLIT_DECODE=0`.
  M5 combined A sets both to 0; B defaults. Load brackets are the 1/5/15-minute
  load averages before/after each process; the M5 numbers are indicative.
- Census is separate from speed: `QWEN_FN_DECODE_DISPATCHES=1` with
  `--tg 8 --depth 8192 --runs 1 --seed 1`. Last eight timed rows, no overflow;
  times are isolated kernel micro-profiles, not a second wall-time claim.

## Exactness and quality

Teacher-forced full-vocabulary decode with the same tokens, initial state,
causal executor and preceding routes, no packed-prefill precision comparison.
Target counts exclude the last input ID. Comparison is candidate minus
reference NLL; KL is reference-to-candidate. For nonexact routes the brief's
per-corpus criteria are |dNLL| <= 0.005 nats and mean KL <= 0.01.

| Lever | Corpus | Targets | Bitwise rows | Same top-1 | signed dNLL | mean KL | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| top-k | v3 | 4308 | 4308 | 4308 | 0 | 0 | exact |
| split QSA | v3 | 4308 | 255 | 4286 | +0.000582465 | 0.000572080 | pass |
| split QSA | v4 | 3941 | 255 | 3874 | -0.003493997 | 0.009614981 | pass (narrow KL margin) |
| HC Q8 up-mix (rejected) | v3 | 4308 | 0 | 4268 | -0.000299688 | 0.001011999 | pass |
| HC Q8 up-mix (rejected) | v4 | 3941 | 0 | 3849 | +0.012013528 | 0.031294508 | **fail** |
| M5 combined top-k + split | v4 | 3941 | 255 | 3874 | -0.003493997 | 0.009614981 | pass |

- Top-k: N is a power of two in 32..512, K in 1..16; the checked TG
  contains one lane per expert and the tree rollback halves its active range.
  SIMD/tree/scalar finite parity, signed zero/ties/nonfinite fallback,
  N256 member-axis and unchanged Flash-Next incumbent parity pass. The
  actual 29-ID v1 replay's logits and captures are bitwise identical to the
  pre-admission replay, and the full v3 witness is exact.
- Split: kernel permits four SIMDgroups per KV head, 1..3 query heads
  per group, 2 KV heads, 256 dimensions; budget2048/ratio4 retained.
  Templated value accumulation preserves the GQA12 specialization; GQA8
  uses two heads per SIMDgroup. The existing global softmax and F16 cache
  staging are unchanged; the summation order of F32 values and merge differs.
  The 24/16/8-head F64 primitive witness (including invalid IDs and
  boundaries) passes without bound changes; both real arms observe
  40,530/36,860 eligible QSA steps respectively. First 255 rows are
  exact, prior to MIN_IDS=256. Full-logit max-abs diagnostics v3/v4
  3.833865/11.000956 reflect the amplified downstream routing differences;
  distribution quality, not long-context pointwise equality, is the
  nonexact-route criterion. The M5 combined v4 run reproduces every
  reported M4 v4 metric exactly.
- HC: dynamic Q8 full-row geometry at H2048/K256 using the existing
  eight-lane branch reduction passed the F64 operator screen at
  H2560/K320, H2048/K256 and H64/K32 and the existing BF16 control.
  Reordering the HC projection's F32 sums perturbed the full model
  distribution on v4 above both limits. No qualifying throughput claim
  or timing run; all candidate code removed. The incumbent Q8 matvec /
  gated mean and BF16 up/read routes stay as they were.
- Exact Q8 guard: selected N2..4 uses the existing exact independent
  row path for aligned Q8 input dimensions, not a Flash-Next width literal.
  Qwen4 K4096/H2048 batch output is bitwise against 2, 3 and 4 independent
  matvecs; mixed 2050+2, selected, dense, N5 and F32 controls pass.
- Pool: existing parallel publication primitive is bitwise on M4
  (shifted buffers and geometry controls). Its current device gate is
  common to both models; enabling M4 globally would change Flash-Next's
  route, so no policy change or timing claim in this lane.

Focused verification: M4 guarded-topk/member-axis and split boundary tests,
existing split primitive F64 screen, both exact-output witnesses and
`cargo test -p qwen-llm --test comparison_tripwire` (10/10), `cargo fmt
--all --check`, `cargo check -p qwen-cli --bins --tests`, and diff check pass.
The real corpus witnesses are ignored tests in
`qwen4exp_runtime/tests/split_decode.rs`, using the established forced-ID
corpora (`QWEN_QWEN4_REPLAY_IDS`, `FLASH_PREFILL_MODEL`); run with filter
`qwen4_decode_gate_topk_corpus`, `qwen4_decode_gate_split_corpus`, or
`qwen4_decode_gate_combined_corpus` and `--ignored --nocapture`.
M5 focused 10/10 pass, including `decode_batch_parity` at unequal Qwen4
histories (B=4 max absolute error <= 5.83e-10), the guarded selector,
split boundaries and exact output. Both release bench builds pass.
Full suites/contracts not run.

## Every timing sample

M4: each row is one process (all three depths). M5: each row is one
depth-specific process. Units tok/s; no samples silently discarded.

### M4 incremental levers

| Lever | Arm | d0 t/s | d8192 t/s | d32768 t/s | 1/5/15 load start → end |
|---|---|---:|---:|---:|---|
| topk | A1 | 40.561 | 31.784 | 30.804 | 12.79/10.21/8.83 → 3.53/7.67/8.09 |
| topk | B2 | 60.007 | 40.005 | 39.448 | 3.53/7.67/8.09 → 3.15/5.83/7.26 |
| topk | B3 | 61.863 | 40.542 | 39.309 | 3.15/5.83/7.26 → 2.68/4.71/6.59 |
| topk | A4 | 43.239 | 31.432 | 30.990 | 2.68/4.71/6.59 → 2.15/3.75/5.91 |
| split | A1 | 61.901 | 40.868 | 39.900 | 5.93/5.08/5.09 → 3.31/4.39/4.81 |
| split | B2 | 61.880 | 56.541 | 55.076 | 3.31/4.39/4.81 → 2.07/3.55/4.41 |
| split | B3 | 61.565 | 57.264 | 56.017 | 2.07/3.55/4.41 → 3.49/3.54/4.28 |
| split | A4 | 61.115 | 40.409 | 39.555 | 3.49/3.54/4.28 → 3.84/3.49/4.14 |

### M5 combined

| Depth | Arm | t/s | 1/5/15 load start → end |
|---:|---|---:|---|
| 0 | A1 | 55.726 | 41.09/37.10/31.69 → 44.29/37.83/31.98 |
| 0 | B2 | 79.165 | 44.29/37.83/31.98 → 43.06/37.69/31.97 |
| 0 | B3 | 78.525 | 43.06/37.69/31.97 → 41.78/37.51/31.94 |
| 0 | A4 | 54.956 | 41.78/37.51/31.94 → 41.31/37.48/31.96 |
| 8192 | A1 | 38.559 | 41.31/37.48/31.96 → 37.94/36.98/31.91 |
| 8192 | B2 | 74.522 | 37.94/36.98/31.91 → 35.27/36.44/31.80 |
| 8192 | B3 | 75.874 | 35.27/36.44/31.80 → 34.59/36.23/31.81 |
| 8192 | A4 | 38.133 | 34.59/36.23/31.81 → 32.81/35.74/31.74 |
| 32768 | A1 | 39.630 | 32.81/35.74/31.74 → 25.90/33.41/31.10 |
| 32768 | B2 | 81.680 | 25.90/33.41/31.10 → 25.45/32.10/30.75 |
| 32768 | B3 | 74.259 | 25.45/32.10/30.75 → 26.01/31.37/30.55 |
| 32768 | A4 | 31.843 | 26.65/31.41/30.57 → 39.47/34.10/31.61 |

## 8K dispatch census: top five kernels per arm

topk A: 8 profiled timed rows; overflow 0; 1444.50 dispatches/token; isolated GPU sum 33.3236 ms.
- `kernel_qwen4exp_qsa_attention_softmax_value_f16`: 8.3653 ms, 10.00 calls/token.
- `kernel_topk_logits_softmax_f32`: 8.0805 ms, 40.00 calls/token.
- `kernel_mat_vec_q8_0_f32_lcpp`: 7.0770 ms, 332.00 calls/token.
- `kernel_expert_native_q5_K_f32_split`: 1.3134 ms, 48.00 calls/token.
- `kernel_expert_native_q4_K_f32`: 0.9699 ms, 48.00 calls/token.
topk B: 8 profiled timed rows; overflow 0; 1444.50 dispatches/token; isolated GPU sum 25.7032 ms.
- `kernel_qwen4exp_qsa_attention_softmax_value_f16`: 8.4025 ms, 10.00 calls/token.
- `kernel_mat_vec_q8_0_f32_lcpp`: 7.1481 ms, 332.00 calls/token.
- `kernel_expert_native_q5_K_f32_split`: 1.3249 ms, 48.00 calls/token.
- `kernel_expert_native_q4_K_f32`: 0.9737 ms, 48.00 calls/token.
- `kernel_mat_vec_q6_K_f32`: 0.8378 ms, 1.00 calls/token.
split A: 8 profiled timed rows; overflow 0; 1444.50 dispatches/token; isolated GPU sum 25.1228 ms.
- `kernel_qwen4exp_qsa_attention_softmax_value_f16`: 8.1933 ms, 10.00 calls/token.
- `kernel_mat_vec_q8_0_f32_lcpp`: 7.0414 ms, 332.00 calls/token.
- `kernel_expert_native_q5_K_f32_split`: 1.2849 ms, 48.00 calls/token.
- `kernel_expert_native_q4_K_f32`: 0.9346 ms, 48.00 calls/token.
- `kernel_mat_vec_q6_K_f32`: 0.8271 ms, 1.00 calls/token.
split B: 8 profiled timed rows; overflow 0; 1464.50 dispatches/token; isolated GPU sum 17.5093 ms.
- `kernel_mat_vec_q8_0_f32_lcpp`: 7.0715 ms, 332.00 calls/token.
- `kernel_expert_native_q5_K_f32_split`: 1.2948 ms, 48.00 calls/token.
- `kernel_expert_native_q4_K_f32`: 0.9450 ms, 48.00 calls/token.
- `kernel_mat_vec_q6_K_f32`: 0.8320 ms, 1.00 calls/token.
- `kernel_qwen4exp_qsa_attention_logits_f16`: 0.6447 ms, 10.00 calls/token.
M5 combined A: 8 profiled timed rows; overflow 0; 1444.50 dispatches/token; isolated GPU sum 27.9716 ms.
- `kernel_qwen4exp_qsa_attention_softmax_value_f16`: 8.8426 ms, 10.00 calls/token.
- `kernel_topk_logits_softmax_f32`: 6.1533 ms, 40.00 calls/token.
- `kernel_mat_vec_q8_0_f32_lcpp`: 5.0587 ms, 332.00 calls/token.
- `kernel_expert_native_q5_K_f32_split`: 0.7487 ms, 48.00 calls/token.
- `kernel_expert_native_q4_K_f32`: 0.6354 ms, 48.00 calls/token.
M5 combined B: 8 profiled timed rows; overflow 0; 1464.50 dispatches/token; isolated GPU sum 13.4639 ms.
- `kernel_mat_vec_q8_0_f32_lcpp`: 4.8254 ms, 332.00 calls/token.
- `kernel_expert_native_q5_K_f32_split`: 0.7143 ms, 48.00 calls/token.
- `kernel_expert_native_q4_K_f32`: 0.6301 ms, 48.00 calls/token.
- `kernel_mat_vec_f32_f32_lcpp_r2`: 0.5856 ms, 70.00 calls/token.
- `kernel_qwen4exp_hc_combine_f32`: 0.5525 ms, 80.00 calls/token.


## Interpretation

| Incremental M4 lever | d0 mean A→B | d8192 mean A→B | d32768 mean A→B |
|---|---:|---:|---:|
| Top-k | 41.90→60.93 | 31.61→40.27 | 30.90→39.38 |
| Split (top-k on) | 61.51→61.72 | 40.64→56.90 | 39.73→55.55 |
| M5 combined | 55.34→78.85 | 38.35→75.20 | 35.74→77.97 |

- M4 guarded top-k replaces 8.0805ms of scalar selection with
  0.3182ms (40 calls/token unchanged). Isolated sum 33.3236→25.7032ms.
  Split replaces 8.1933ms of unsplit softmax/value with 0.0676ms softmax,
  0.1914ms split value and 0.2334ms merge; isolated sum 25.1228→17.5093ms.
  The extra two launches/QSA layer are priced in the wall samples. The
  depth-0 split control is inactive and stable. The new 8K throughput is
  about 1.78x the earlier 31.876 tok/s baseline, about 37% of the live
  152 tok/s active-payload ceiling.
- M5 combines both: scalar top-k 6.1533→0.3062ms; unsplit
  softmax/value 8.8426→0.5166ms (the three split kernels).
  Isolated sum 27.9716→13.4639ms; mean 8K throughput 1.96x.
  Host load is not controlled outside the two engine locks: in particular,
  the final 32K A arm's one-minute load rose 26.65→39.47 and its throughput
  was 31.843 vs 39.630 for A1. Treat the 2.18x 32K ratio as indicative,
  not a quiet-machine scaling claim. All builds report match and no
  recorded thermal/performance/CPU-power warning; every sample retained.
- Next: Q8 projection bandwidth (now the largest kernel), A3B routed
  expert recipes, and the separate prefill work. An exact-order HC
  implementation or a family-wide M4 pool device policy would be a new
  performance experiment; neither was attempted here.
