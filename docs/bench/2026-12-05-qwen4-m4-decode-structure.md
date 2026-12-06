# Qwen4 M4 singleton GDN/QSA structure

## Scope and provenance

Qwen4-35B-A3B UD-Q4_K_XL (both shards), M4 Max, macOS 15, no TensorOps.
Base `6a4ded7f2` includes the landed Q8 tiles and batch/decode/prefill
qualifications. Candidate source `9b459ec1b` contains six independently
default-off M4 singleton experiments. No speculative decode, HC arithmetic,
routed-expert, prefill or dedicated batched path change. New singleton
admissions exclude Apple10/tensor devices; the prior Flash-Next and M5
routes and shader bodies are retained.

The six candidates:

| Switch | Change |
|---|---|
| `QWEN_FN_GDN_QWEN4_PREP_M4` | Existing F32 controls + narrower convolution/L2 prep twin (Qwen4 H2048/K16/V32, width8192) |
| `QWEN_FN_QSA_POOL_PAR_M4` | Existing parallel pool publication, exact serial norm/half rounding |
| `QWEN_FN_QSA_LOGITS_REUSE_Q16_M4` | Existing four-head reuse shader, Q16 singleton dispatch width 2×slot tiles; no batch predicate edit |
| `QWEN_FN_QWEN4_DECODE_PACKETS` | GDN Q8 qkv+gate, QSA Q8 q/k/v and BF16 index q+k share a dispatch, retain Q8 R4/R2 and BF16 split-K row arithmetic |
| `QWEN_FN_QWEN4_QSA_PREP_M4` | Index query norm + pending write (+ parallel pool on closing block if pool switch on); main Q/K norm + F16 KV publication. Serial-order norm computed once per head, shared with lanes |
| `QWEN_FN_QWEN4_GDN_DIRECT_OUTPUT` | GDN output directly into validated mixer bridge, no separate copy, including both bootstrap layers |

Each switch is independent; old upstream rollback flags retain priority.
The projection packet candidate honors the landed Q8 tile/LCPP and BF16
split-K switches. QSA prep only folds pool publication if the pool switch
and prior pool rollback permit it. Otherwise the previous separately
published pool remains. Device-memory barriers for the fused pending/pool
are local to its one owner threadgroup; no intergroup spin or new buffers.

## GDN head-owned recurrence/norm screen (not admitted)

A separate prototype reused the incumbent SIMD row-local recurrence, one
TG per V head, and normalized after its own device-memory barrier. State,
recurrence and norm were bitwise at 128/256/512/1024 threads/TG.
Directional GPU command screen, 30 distinct states, both locks; every
sample in us/layer (only this screen used same-process order):

| Threads/TG | First | Second |
|---:|---:|---:|
| incumbent (two launches) | 39.433 | 15.463 |
| 128 | 30.601 | 28.021 |
| 256 | 19.942 | 18.604 |
| 512 | 15.386 | 13.994 |
| 1024 | 14.368 | 13.999 |

The first incumbent sample drifted; the stable end incumbent and best
candidate differ only ~1.5us/layer, with an occupancy cost (32 head
threadgroups instead of 4096 row groups). No reliable native throughput
claim or admission. A repeat was canceled before lease acquisition to
avoid holding the build lock during another lane's correctness. Prototype
source and screen test removed before the candidate commit.

## Exactness

The candidate operator tests all passed:
- GDN controls/prep with shifted buffers, cancellation, large decay
  logits, state/conv/L2 comparison.
- Existing parallel pool with shifted buffers, varying rotary width,
  block positions and signed zeros; bitwise half cache publication.
- Logits reuse Q24 and Q16, invalid IDs and padding at 256/257/2048/2051.
- Q8/BF16 packets: all projections bitwise against their respective
  incumbent row tiles (large R4, small LCPP R2, BF16 split-K).
- QSA prepare: bitwise raw gate, normalized queries/keys, pending
  and complete cache buffers across positions including closing blocks.

The established full-vocabulary teacher-forced singleton replay ran
all six candidate switches vs none (guarded top-k and split enabled in
both arms). v3 4308/4308 and v4 3941/3941 rows bitwise; dNLL, mean KL
and max-abs all zero. No packed-prefill precision comparison. The direct
bridge is covered by this end-to-end replay (no arithmetic change).

Builds: `cargo test -p qwen-llm --lib --no-run` and
`cargo build --release -p qwen-cli --bin qwen-bench` under build lock;
saved test executable under the Metal lease, focused filters
`fused_controls_match_separate_projections_and_decay_with_offsets_and_guards`,
`parallel_pool_matches_scalar_with_shifted_buffers`,
`scalar_query_reuse_preserves_bits_invalid_ids_and_padding`,
`qwen4_projection_packets_match_separate_bits`,
`qwen4_qsa_preparation_packets_match_separate_bits` (5/5).
Real test `qwen4_decode_structure_corpus --ignored --nocapture
--test-threads=1` with `FLASH_PREFILL_MODEL` and `QWEN_QWEN4_REPLAY_IDS`,
v3/v4 both pass.

## Native timing protocol

All timing windows used nice0, both the per-machine build lock and Metal
lease, one clean candidate binary, separate processes
`qwen-bench suite -m MODEL --tg 128 --depth 0,8192,32768 --runs 1 --seed 1`,
default warmups, untimed packed prefixes, timed forward_token+logits_copy.
Each candidate B sets **only its own** switch to 1 (all others 0); A has
all six 0. Groups share the intermediate A process as previous A2 and
next A1, so every lever remains A-B-B-A at all three depths. The final
combined window uses only retained switches in B. All builds match.
Host load is recorded; the second group had a transient high load
average, and all samples are retained. Census windows are separate:
`QWEN_FN_DECODE_DISPATCHES=1`, `--tg 8 --depth 8192 --runs 1 --seed 1`,
last 8 timed rows, isolated GPU time not a second wall-time claim.

## g1: gdn / prep

### gdn

| Sample | d0 | d8192 | d32768 | 1/5/15 load before → after |
|---|---:|---:|---:|---|
| g1-A0 | 69.943 (14.297 ms/tok) | 65.088 (15.364 ms/tok) | 63.316 (15.794 ms/tok) | 7.46/8.89/9.34 → 3.69/7.20/8.63 |
| gdn-B1 | 70.456 (14.193 ms/tok) | 65.427 (15.284 ms/tok) | 63.530 (15.741 ms/tok) | 3.69/7.20/8.63 → 3.56/6.09/8.03 |
| gdn-B2 | 70.312 (14.222 ms/tok) | 64.861 (15.418 ms/tok) | 63.603 (15.723 ms/tok) | 3.56/6.09/8.03 → 3.83/5.49/7.58 |
| g1-A1 | 69.925 (14.301 ms/tok) | 65.230 (15.330 ms/tok) | 63.096 (15.849 ms/tok) | 3.83/5.49/7.58 → 3.87/5.02/7.16 |

| Depth | mean A | mean B | ratio |
|---:|---:|---:|---:|
| 0 | 69.934 | 70.384 | 1.0064x |
| 8192 | 65.159 | 65.144 | 0.9998x |
| 32768 | 63.206 | 63.567 | 1.0057x |

Census 8K: A 1464.50 launches, 15.1994 ms; B 1344.50 launches, 15.0555 ms; overflow 0/0.

Largest changed kernel times (A→B):

| Kernel | calls/token A→B | ms/token A→B |
|---|---:|---:|
| `kernel_qwen4exp_gdn_controls_prep_qwen4_f32` | 0.00→30.00 | 0.0000→0.2591 |
| `kernel_mat_vec_f32_f32_sigmoid` | 30.00→0.00 | 0.2314→0.0000 |
| `kernel_mat_vec_f32_f32_lcpp_r2` | 70.00→40.00 | 0.4820→0.3124 |
| `kernel_ssm_conv_silu_f32` | 30.00→0.00 | 0.1093→0.0000 |
| `kernel_l2_norm_pair_hd128_r4_f32` | 30.00→0.00 | 0.0922→0.0000 |
| `kernel_gdn_decay_chain_f32` | 30.00→0.00 | 0.0729→0.0000 |
| `kernel_expert_native_q5_K_f32_split` | 48.00→48.00 | 1.2140→1.2620 |
| `kernel_expert_native_q4_K_f32` | 48.00→48.00 | 0.9042→0.9375 |
| `kernel_qwen4exp_qsa_norm_rope_f32` | 20.00→20.00 | 0.2903→0.3197 |
| `kernel_mat_vec_q8_0_f32_lcpp` | 141.00→141.00 | 1.9483→1.9718 |

B top five:
- `kernel_mat_vec_q8_0_exact_r4_g4`: 2.3171 ms, 70.00 calls/token.
- `kernel_mat_vec_q8_0_f32_lcpp`: 1.9718 ms, 141.00 calls/token.
- `kernel_expert_native_q5_K_f32_split`: 1.2620 ms, 48.00 calls/token.
- `kernel_expert_native_q4_K_f32`: 0.9375 ms, 48.00 calls/token.
- `kernel_mat_vec_q6_K_f32`: 0.8487 ms, 1.00 calls/token.

### prep

| Sample | d0 | d8192 | d32768 | 1/5/15 load before → after |
|---|---:|---:|---:|---|
| g1-A1 | 69.925 (14.301 ms/tok) | 65.230 (15.330 ms/tok) | 63.096 (15.849 ms/tok) | 3.83/5.49/7.58 → 3.87/5.02/7.16 |
| prep-B1 | 69.687 (14.350 ms/tok) | 65.681 (15.225 ms/tok) | 63.976 (15.631 ms/tok) | 3.87/5.02/7.16 → 3.81/4.65/6.77 |
| prep-B2 | 71.079 (14.069 ms/tok) | 65.658 (15.230 ms/tok) | 63.828 (15.667 ms/tok) | 3.81/4.65/6.77 → 3.82/4.40/6.44 |
| g1-A2 | 70.020 (14.282 ms/tok) | 64.903 (15.408 ms/tok) | 63.048 (15.861 ms/tok) | 3.82/4.40/6.44 → 4.08/4.44/6.22 |

| Depth | mean A | mean B | ratio |
|---:|---:|---:|---:|
| 0 | 69.973 | 70.383 | 1.0059x |
| 8192 | 65.067 | 65.670 | 1.0093x |
| 32768 | 63.072 | 63.902 | 1.0132x |

Census 8K: A 1464.50 launches, 15.1994 ms; B 1434.50 launches, 15.2533 ms; overflow 0/0.

Largest changed kernel times (A→B):

| Kernel | calls/token A→B | ms/token A→B |
|---|---:|---:|
| `kernel_qwen4exp_qsa_norm_rope_f32` | 20.00→0.00 | 0.2903→0.0000 |
| `kernel_qwen4exp_qsa_qgate_norm_rope_f32` | 10.00→0.00 | 0.1879→0.0000 |
| `kernel_qwen4exp_qsa_main_prepare_qwen4` | 0.00→10.00 | 0.0000→0.0842 |
| `kernel_expert_native_q5_K_f32_split` | 48.00→48.00 | 1.2140→1.2913 |
| `kernel_qwen4exp_qsa_index_prepare_qwen4` | 0.00→10.00 | 0.0000→0.0539 |
| `kernel_expert_native_q4_K_f32` | 48.00→48.00 | 0.9042→0.9579 |
| `kernel_expert_native_q6_K_f32` | 24.00→24.00 | 0.5512→0.5826 |
| `kernel_mat_vec_q8_0_f32_lcpp` | 141.00→141.00 | 1.9483→1.9787 |
| `kernel_qwen4exp_qsa_pool_publish_f16` | 2.50→2.50 | 0.2709→0.3008 |
| `kernel_qwen4exp_qsa_publish_kv_f16` | 10.00→0.00 | 0.0290→0.0000 |

B top five:
- `kernel_mat_vec_q8_0_exact_r4_g4`: 2.3150 ms, 70.00 calls/token.
- `kernel_mat_vec_q8_0_f32_lcpp`: 1.9787 ms, 141.00 calls/token.
- `kernel_expert_native_q5_K_f32_split`: 1.2913 ms, 48.00 calls/token.
- `kernel_expert_native_q4_K_f32`: 0.9579 ms, 48.00 calls/token.
- `kernel_mat_vec_q6_K_f32`: 0.8533 ms, 1.00 calls/token.

## g2: pool / reuse

### pool

| Sample | d0 | d8192 | d32768 | 1/5/15 load before → after |
|---|---:|---:|---:|---|
| g2-A0 | 69.377 (14.414 ms/tok) | 65.342 (15.304 ms/tok) | 63.372 (15.780 ms/tok) | 4.86/4.47/5.05 → 62.88/28.17/14.32 |
| pool-B1 | 71.144 (14.056 ms/tok) | 65.661 (15.230 ms/tok) | 63.537 (15.739 ms/tok) | 62.88/28.17/14.32 → 13.64/20.89/13.08 |
| pool-B2 | 70.706 (14.143 ms/tok) | 65.583 (15.248 ms/tok) | 63.933 (15.641 ms/tok) | 13.64/20.89/13.08 → 5.43/15.74/11.96 |
| g2-A1 | 69.084 (14.475 ms/tok) | 64.657 (15.466 ms/tok) | 63.222 (15.817 ms/tok) | 5.43/15.74/11.96 → 4.81/12.50/11.11 |

| Depth | mean A | mean B | ratio |
|---:|---:|---:|---:|
| 0 | 69.231 | 70.925 | 1.0245x |
| 8192 | 64.999 | 65.622 | 1.0096x |
| 32768 | 63.297 | 63.735 | 1.0069x |

Census 8K: A 1464.50 launches, 15.1539 ms; B 1464.50 launches, 15.0422 ms; overflow 0/0.

Largest changed kernel times (A→B):

| Kernel | calls/token A→B | ms/token A→B |
|---|---:|---:|
| `kernel_qwen4exp_qsa_pool_publish_f16` | 2.50→0.00 | 0.2700→0.0000 |
| `kernel_qwen4exp_qsa_pool_publish_parallel_f16` | 0.00→2.50 | 0.0000→0.1136 |
| `kernel_mat_vec_q6_K_f32` | 1.00→1.00 | 0.8459→0.8301 |
| `kernel_mat_vec_q8_0_exact_r4_g4` | 70.00→70.00 | 2.3094→2.2939 |
| `kernel_mat_vec_q8_0_f32_lcpp` | 141.00→141.00 | 1.9472→1.9607 |
| `kernel_expert_native_q4_K_f32` | 48.00→48.00 | 0.8965→0.9084 |
| `kernel_copy_offset_f32` | 87.00→87.00 | 0.2096→0.2213 |
| `kernel_moe_weighted_sum_f32` | 40.00→40.00 | 0.1917→0.2003 |
| `kernel_qwen4exp_qsa_select_scan_f32` | 10.00→10.00 | 0.2389→0.2466 |
| `kernel_qwen4exp_qsa_norm_rope_f32` | 20.00→20.00 | 0.2848→0.2922 |

B top five:
- `kernel_mat_vec_q8_0_exact_r4_g4`: 2.2939 ms, 70.00 calls/token.
- `kernel_mat_vec_q8_0_f32_lcpp`: 1.9607 ms, 141.00 calls/token.
- `kernel_expert_native_q5_K_f32_split`: 1.2170 ms, 48.00 calls/token.
- `kernel_expert_native_q4_K_f32`: 0.9084 ms, 48.00 calls/token.
- `kernel_mat_vec_q6_K_f32`: 0.8301 ms, 1.00 calls/token.

### reuse

| Sample | d0 | d8192 | d32768 | 1/5/15 load before → after |
|---|---:|---:|---:|---|
| g2-A1 | 69.084 (14.475 ms/tok) | 64.657 (15.466 ms/tok) | 63.222 (15.817 ms/tok) | 5.43/15.74/11.96 → 4.81/12.50/11.11 |
| reuse-B1 | 69.853 (14.316 ms/tok) | 67.199 (14.881 ms/tok) | 65.423 (15.285 ms/tok) | 4.81/12.50/11.11 → 4.63/10.23/10.38 |
| reuse-B2 | 70.032 (14.279 ms/tok) | 67.494 (14.816 ms/tok) | 65.084 (15.365 ms/tok) | 4.63/10.23/10.38 → 4.64/8.64/9.74 |
| g2-A2 | 70.034 (14.279 ms/tok) | 65.275 (15.320 ms/tok) | 62.756 (15.935 ms/tok) | 4.64/8.64/9.74 → 4.10/7.37/9.11 |

| Depth | mean A | mean B | ratio |
|---:|---:|---:|---:|
| 0 | 69.559 | 69.943 | 1.0055x |
| 8192 | 64.966 | 67.347 | 1.0366x |
| 32768 | 62.989 | 65.253 | 1.0359x |

Census 8K: A 1464.50 launches, 15.1539 ms; B 1464.50 launches, 14.9791 ms; overflow 0/0.

Largest changed kernel times (A→B):

| Kernel | calls/token A→B | ms/token A→B |
|---|---:|---:|
| `kernel_qwen4exp_qsa_attention_logits_f16` | 10.00→0.00 | 0.6390→0.0000 |
| `kernel_qwen4exp_qsa_decode_logits_reuse_f32` | 0.00→10.00 | 0.0000→0.1741 |
| `kernel_expert_native_q5_K_f32_split` | 48.00→48.00 | 1.2112→1.2632 |
| `kernel_mat_vec_q8_0_f32_lcpp` | 141.00→141.00 | 1.9472→1.9836 |
| `kernel_expert_native_q4_K_f32` | 48.00→48.00 | 0.8965→0.9291 |
| `kernel_expert_native_q6_K_f32` | 24.00→24.00 | 0.5487→0.5704 |
| `kernel_copy_offset_f32` | 87.00→87.00 | 0.2096→0.2246 |
| `kernel_qwen4exp_qsa_pool_publish_f16` | 2.50→2.50 | 0.2700→0.2828 |
| `kernel_moe_weighted_sum_f32` | 40.00→40.00 | 0.1917→0.2035 |
| `kernel_mat_vec_q6_K_f32` | 1.00→1.00 | 0.8459→0.8343 |

B top five:
- `kernel_mat_vec_q8_0_exact_r4_g4`: 2.3107 ms, 70.00 calls/token.
- `kernel_mat_vec_q8_0_f32_lcpp`: 1.9836 ms, 141.00 calls/token.
- `kernel_expert_native_q5_K_f32_split`: 1.2632 ms, 48.00 calls/token.
- `kernel_expert_native_q4_K_f32`: 0.9291 ms, 48.00 calls/token.
- `kernel_mat_vec_q6_K_f32`: 0.8343 ms, 1.00 calls/token.

## g3: packets / direct

### packets

| Sample | d0 | d8192 | d32768 | 1/5/15 load before → after |
|---|---:|---:|---:|---|
| g3-A0 | 70.025 (14.281 ms/tok) | 65.075 (15.367 ms/tok) | 63.240 (15.813 ms/tok) | 5.59/6.75/8.61 → 3.85/5.82/8.03 |
| packets-B1 | 69.938 (14.298 ms/tok) | 65.074 (15.367 ms/tok) | 63.342 (15.787 ms/tok) | 3.85/5.82/8.03 → 3.61/5.24/7.55 |
| packets-B2 | 69.960 (14.294 ms/tok) | 65.132 (15.353 ms/tok) | 63.247 (15.811 ms/tok) | 3.61/5.24/7.55 → 3.58/4.75/7.10 |
| g3-A1 | 70.087 (14.268 ms/tok) | 65.165 (15.346 ms/tok) | 63.267 (15.806 ms/tok) | 3.58/4.75/7.10 → 3.59/4.49/6.74 |

| Depth | mean A | mean B | ratio |
|---:|---:|---:|---:|
| 0 | 70.056 | 69.949 | 0.9985x |
| 8192 | 65.120 | 65.103 | 0.9997x |
| 32768 | 63.253 | 63.295 | 1.0006x |

Census 8K: A 1464.50 launches, 15.2147 ms; B 1404.50 launches, 15.4245 ms; overflow 0/0.

Largest changed kernel times (A→B):

| Kernel | calls/token A→B | ms/token A→B |
|---|---:|---:|
| `kernel_mat_vec_q8_0_exact_r4_g4` | 70.00→0.00 | 2.3069→0.0000 |
| `kernel_qwen4exp_q8_projection_packet` | 0.00→40.00 | 0.0000→2.2064 |
| `kernel_mat_vec_bf16_f32_tg` | 22.00→2.00 | 0.2273→0.1069 |
| `kernel_mat_vec_q8_0_f32_lcpp` | 141.00→121.00 | 1.9620→1.8525 |
| `kernel_expert_native_q5_K_f32_split` | 48.00→48.00 | 1.2153→1.3063 |
| `kernel_qwen4exp_bf16_index_packet` | 0.00→10.00 | 0.0000→0.0852 |
| `kernel_expert_native_q4_K_f32` | 48.00→48.00 | 0.9011→0.9571 |
| `kernel_expert_native_q6_K_f32` | 24.00→24.00 | 0.5527→0.5884 |
| `kernel_qwen4exp_qsa_pool_publish_f16` | 2.50→2.50 | 0.2723→0.3025 |
| `kernel_qwen4exp_qsa_norm_rope_f32` | 20.00→20.00 | 0.2860→0.3133 |

B top five:
- `kernel_qwen4exp_q8_projection_packet`: 2.2064 ms, 40.00 calls/token.
- `kernel_mat_vec_q8_0_f32_lcpp`: 1.8525 ms, 121.00 calls/token.
- `kernel_expert_native_q5_K_f32_split`: 1.3063 ms, 48.00 calls/token.
- `kernel_expert_native_q4_K_f32`: 0.9571 ms, 48.00 calls/token.
- `kernel_mat_vec_q6_K_f32`: 0.8401 ms, 1.00 calls/token.

### direct

| Sample | d0 | d8192 | d32768 | 1/5/15 load before → after |
|---|---:|---:|---:|---|
| g3-A1 | 70.087 (14.268 ms/tok) | 65.165 (15.346 ms/tok) | 63.267 (15.806 ms/tok) | 3.58/4.75/7.10 → 3.59/4.49/6.74 |
| direct-B1 | 70.475 (14.189 ms/tok) | 65.454 (15.278 ms/tok) | 63.685 (15.702 ms/tok) | 3.59/4.49/6.74 → 3.10/4.06/6.32 |
| direct-B2 | 70.623 (14.160 ms/tok) | 65.515 (15.264 ms/tok) | 63.605 (15.722 ms/tok) | 3.10/4.06/6.32 → 3.45/3.87/5.99 |
| g3-A2 | 70.123 (14.261 ms/tok) | 65.235 (15.329 ms/tok) | 63.396 (15.774 ms/tok) | 3.45/3.87/5.99 → 3.35/3.77/5.72 |

| Depth | mean A | mean B | ratio |
|---:|---:|---:|---:|
| 0 | 70.105 | 70.549 | 1.0063x |
| 8192 | 65.200 | 65.484 | 1.0044x |
| 32768 | 63.331 | 63.645 | 1.0049x |

Census 8K: A 1464.50 launches, 15.2147 ms; B 1434.50 launches, 15.7031 ms; overflow 0/0.

Largest changed kernel times (A→B):

| Kernel | calls/token A→B | ms/token A→B |
|---|---:|---:|
| `kernel_expert_native_q5_K_f32_split` | 48.00→48.00 | 1.2153→1.3347 |
| `kernel_copy_offset_f32` | 87.00→57.00 | 0.2107→0.1429 |
| `kernel_expert_native_q4_K_f32` | 48.00→48.00 | 0.9011→0.9669 |
| `kernel_expert_native_q6_K_f32` | 24.00→24.00 | 0.5527→0.5970 |
| `kernel_qwen4exp_qsa_pool_publish_f16` | 2.50→2.50 | 0.2723→0.3054 |
| `kernel_qwen4exp_qsa_norm_rope_f32` | 20.00→20.00 | 0.2860→0.3111 |
| `kernel_qwen4exp_qsa_attention_logits_f16` | 10.00→10.00 | 0.6320→0.6570 |
| `kernel_qwen4exp_qsa_select_scan_f32` | 10.00→10.00 | 0.2418→0.2625 |
| `kernel_qwen4exp_topk_guarded_simd_f32` | 40.00→40.00 | 0.2918→0.3109 |
| `kernel_mat_vec_q8_0_f32_lcpp` | 141.00→141.00 | 1.9620→1.9810 |

B top five:
- `kernel_mat_vec_q8_0_exact_r4_g4`: 2.3168 ms, 70.00 calls/token.
- `kernel_mat_vec_q8_0_f32_lcpp`: 1.9810 ms, 141.00 calls/token.
- `kernel_expert_native_q5_K_f32_split`: 1.3347 ms, 48.00 calls/token.
- `kernel_expert_native_q4_K_f32`: 0.9669 ms, 48.00 calls/token.
- `kernel_mat_vec_q6_K_f32`: 0.8415 ms, 1.00 calls/token.

## final: combined

### combined

| Sample | d0 | d8192 | d32768 | 1/5/15 load before → after |
|---|---:|---:|---:|---|
| final-A0 | 70.126 (14.260 ms/tok) | 65.088 (15.364 ms/tok) | 63.284 (15.802 ms/tok) | 9.18/5.27/5.97 → 4.43/4.74/5.68 |
| combined-B1 | 72.655 (13.764 ms/tok) | 69.459 (14.397 ms/tok) | 67.535 (14.807 ms/tok) | 4.43/4.74/5.68 → 3.71/4.53/5.50 |
| combined-B2 | 71.754 (13.936 ms/tok) | 69.336 (14.423 ms/tok) | 66.926 (14.942 ms/tok) | 3.71/4.53/5.50 → 5.13/4.63/5.41 |
| final-A1 | 70.189 (14.247 ms/tok) | 65.231 (15.330 ms/tok) | 63.065 (15.857 ms/tok) | 5.13/4.63/5.41 → 4.12/4.48/5.27 |

| Depth | mean A | mean B | ratio |
|---:|---:|---:|---:|
| 0 | 70.158 | 72.205 | 1.0292x |
| 8192 | 65.159 | 69.397 | 1.0650x |
| 32768 | 63.174 | 67.230 | 1.0642x |

Census 8K: A 1464.50 launches, 15.1114 ms; B 1402.00 launches, 14.3063 ms; overflow 0/0.

Largest changed kernel times (A→B):

| Kernel | calls/token A→B | ms/token A→B |
|---|---:|---:|
| `kernel_qwen4exp_qsa_attention_logits_f16` | 10.00→0.00 | 0.6346→0.0000 |
| `kernel_qwen4exp_qsa_norm_rope_f32` | 20.00→0.00 | 0.2871→0.0000 |
| `kernel_qwen4exp_qsa_pool_publish_f16` | 2.50→0.00 | 0.2706→0.0000 |
| `kernel_qwen4exp_qsa_qgate_norm_rope_f32` | 10.00→0.00 | 0.1870→0.0000 |
| `kernel_qwen4exp_qsa_decode_logits_reuse_f32` | 0.00→10.00 | 0.0000→0.1754 |
| `kernel_qwen4exp_qsa_main_prepare_qwen4` | 0.00→10.00 | 0.0000→0.0848 |
| `kernel_expert_native_q5_K_f32_split` | 48.00→48.00 | 1.2117→1.2904 |
| `kernel_copy_offset_f32` | 87.00→57.00 | 0.2142→0.1470 |
| `kernel_qwen4exp_qsa_index_prepare_qwen4` | 0.00→10.00 | 0.0000→0.0590 |
| `kernel_expert_native_q4_K_f32` | 48.00→48.00 | 0.8991→0.9459 |

B top five:
- `kernel_mat_vec_q8_0_exact_r4_g4`: 2.3040 ms, 70.00 calls/token.
- `kernel_mat_vec_q8_0_f32_lcpp`: 1.9782 ms, 141.00 calls/token.
- `kernel_expert_native_q5_K_f32_split`: 1.2904 ms, 48.00 calls/token.
- `kernel_expert_native_q4_K_f32`: 0.9459 ms, 48.00 calls/token.
- `kernel_mat_vec_q6_K_f32`: 0.8394 ms, 1.00 calls/token.

## Decision and final combination

| Lever | d0 B/A | 8K B/A | 32K B/A | Decision |
|---|---:|---:|---:|---|
| GDN controls/prep | 1.0064 | 0.9998 | 1.0057 | reject, neutral at 8K |
| QSA prepare | 1.0059 | 1.0093 | 1.0132 | retain |
| Parallel pool | 1.0245 | 1.0096 | 1.0069 | retain |
| Q16 logits reuse | 1.0055 | 1.0366 | 1.0359 | retain, d0 inactive control |
| Projection packets | 0.9985 | 0.9997 | 1.0006 | reject, neutral |
| Direct GDN bridge | 1.0063 | 1.0044 | 1.0049 | retain, both B above both A |
| **Retained combination** | **1.0292** | **1.0650** | **1.0642** | retain |

The GDN controls/prep candidate removed 120 dispatches and improved its
isolated control/prep subtotal (~0.675→0.259 ms), yet native wall time was
neutral. This repeats the earlier Flash-Next M4 outcome: launch count or
isolated leaf time cannot substitute for native paired timing. Projection
packets removed 60 launches and were bitwise but yielded no wall gain.
Both candidates, their switches and tests were removed, not left disabled.

The retained combined path removes 62.5 launches/token: 32.5 from QSA
preparation (3.25 per QSA layer, including pool publication) and 30 GDN
output bridge copies. QSA now has ~15 mixer launches/layer; GDN's ten
mixer kernels remain, without the external bridge copy. Do not claim
the original 4–5/~12 dispatch estimates were reached.

All combined B rows beat both A rows. At 8K the targeted isolated stages
move as follows:

| Role | A ms/token | B ms/token |
|---|---:|---:|
| QSA norm/rope, pending, KV & pool publication | 0.7951 | 0.1438 |
| QSA logits | 0.6346 | 0.1754 |
| Copies (all) | 0.2142 | 0.1470 |
| Full isolated sum | 15.1114 | 14.3063 |

Other kernels drift across isolated census processes; the paired native
wall results are the speed evidence. All recorded power warnings are
false. The M4-only qualification does not change the M5 route or batch
policy; no M5 timing claimed.

Code/evidence:
- `9b459ec1b`: independently gated candidate source (measured binary).
- `60f84d2d2`: remove neutral GDN and projection packet experiments.
- `2472e39b2`: qualify parallel pool publication.
- `e7b0c151b`: qualify singleton Q16 logits reuse.
- `220efe793`: qualify exact QSA preparation packets.
- `b1ea9a5e4`: qualify direct singleton GDN output bridge.

Retained switches are default-on; any one set to 0 rolls back its route.
The prior global pool/logits rollback switches retain priority. No new
runtime buffers. Code used in measured B stays unchanged apart from the
default flips and removal of inactive rejected experiments.


Final retained-only source `b1ea9a5e4`: rebuilt focused tests pass 4/4
(including QSA preparation with the pool rollback), and the retained-only
`qwen4_decode_structure_corpus` again matches all 4308 v3 and 3941 v4
logits bitwise (dNLL/KL/max-abs zero). Build-locked
`cargo test -p qwen-llm --test comparison_tripwire`: 10/10 passed.
`cargo fmt --check` and `git diff --check` passed.
