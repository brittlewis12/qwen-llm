# Qwen4-35B-A3B Bring-Up Plan

Plan, 2026-12-04, against main `5549f6dfd`. Implementation map for running
Qwen4-35B-A3B GGUFs on the existing `qwen4exp` (Qwen3.8-Flash-Next) family.
An adversarial review is folded in; its claims were checked against the code
and the reference fixtures, and the one that failed that check is recorded in
section 2.

- Semantic reference: llama.cpp `src/models/qwen4exp.cpp` after
  ggml-org/llama.cpp#33626 (merged 2026-12-03), which states it matches
  huggingface/transformers#51678.
- Protocol reference: the model repository's official chat encoder
  (`encoding_qwen4.py`) and tokenizer (`tokenization_qwen4.py`, tiktoken).
  Its Jinja template is published for compatibility only and does not
  reproduce token ids.
- Labels: (H) arithmetic from real GGUF headers; (C) code reading at the main
  revision above; (F) reference fixtures; (M) measured; (R) reported by the
  review and not yet re-checked; (I) inference.

## 1. The artifact (H)

Checked from the headers of seven Unsloth quants (UD-IQ2_M through UD-Q8_K_XL)
and the published MTP file.

- `general.architecture = "qwen4exp"`, the Flash-Next string. llama.cpp#33626
  adds converter aliases (`Qwen4Moe*`, `Qwen4*` to `qwen4exp`), a 40-layer
  type label, an optional dense FFN (`n_expert == 0`) and tokenizer pre
  `qwen4`. The MoE graph is unchanged from Flash-Next.
- `block_count = 41`: 40 trunk layers plus one appended MTP block
  (`nextn_predict_layers = 1`; `compress_ratios` has 41 entries ending in the
  trunk ratio 4). The in-file block has 30 `blk.40.*` tensors; the published
  standalone Q8_0 MTP file has the same 30 plus `token_embd` and `output`.
- Two shards per quant. Shard 2 holds only `per_layer_token_embd.weight`
  `[128, 160003584]`: IQ4_NL for quants up to Q4, Q5_1 for Q5, Q8_0 for Q6 and
  Q8. BF16, Q8_0, Q5_1 and IQ4_NL tables are published as swap-ins.
- PLE: `ple.layers = [1]` (the HF config's `ple_layer_ids = [2]` is 1-based),
  n-gram size 3, 8 heads per order, width 128, 16 prime-sized hash heads of
  about 10.0M rows. `ple.layer_multipliers` equal Flash-Next's.
- Tokenizer: `tokenizer.ggml.pre = "qwen4"`, which llama.cpp maps to the
  Qwen3.5 pre-tokenizer with `ignore_merges`. The vocabulary is Qwen3.5's:
  248,044 ordinary tokens and 276 special slots from 248044, including
  `<think>` 248068, `</think>` 248069, `<tool_call>` 248058 and
  `</tool_call>` 248059.
- Stops: GGUF `eos_token_id = 248046` (`<|im_end|>`); the HF generation
  config stops on 248046 and 248044 (`<|endoftext|>`).
- `general.sampling.*`: temperature 1.0, top-k 20, top-p 0.95.
- License: Apache-2.0.

Geometry that differs from Flash-Next:

| Field | Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| Trunk layers (QSA every 4th) | 48 | 40 |
| Hidden | 2560 | 2048 |
| HC count x low rank | 4 x 320 | 4 x 256 |
| QSA query / KV heads (dim 256, rotary 64) | 24 / 2 | 16 / 2 |
| GDN key / value heads (dim 128), inner | 16 / 48, 6144 | 16 / 32, 4096 |
| Experts / used / width / shared width | 512 / 10 / 640 / 640 | 256 / 8 / 512 / 512 |
| PLE width, rows | 160, about 320M | 128, about 160M |
| Declared context | 262,144 | 1,048,576 |

The indexer (4 query heads, 1 key head, width 128, budget 2048, compress
ratio 4), rope sections, rope base and vocabulary are unchanged. The MoE shape
(H2048 / F512 / E256 / top-8) is the Qwen3.6-35B-A3B shape the ordinary Qwen
MoE kernels are tuned for (PERF-LOG, A3B stock shape entries).

Trunk dtypes of the quants considered first:

| Quant (shard 1 GB) | Routed gate/up | Routed down | Shared | `token_embd` | Table |
|---|---|---|---|---|---|
| UD-Q4_K_XL (24.7) | Q4_K x24, Q5_K x16 | Q6_K x24, Q5_K x16 | Q8_0 | IQ4_NL | IQ4_NL |
| UD-Q4_K_M (23.7) | Q4_K, Q5_K, IQ4_XS | Q5_K, Q6_K | Q8_0 | Q5_K | IQ4_NL |
| UD-IQ4_XS (20.5) | IQ4_XS | Q4_K | Q8_0 | Q5_K | IQ4_NL |
| UD-IQ3_XXS (17.2) | IQ3_XXS, IQ3_S, IQ4_XS | IQ3_S, IQ4_XS, Q4_K | Q8_0 | IQ4_NL | IQ4_NL |
| UD-Q8_K_XL (40.5) | Q8_0 | Q8_0 | BF16 | Q8_0 | Q8_0 |

In UD-Q4_K_XL, attention, GDN, HC and shared-expert projections are Q8_0,
indexer projections and PLE key/value are BF16, `ple_conv1d` is F16, and
`output.weight` is Q6_K. The first target is UD-Q4_K_XL.

## 2. Gaps

Already sufficient (C): `validate()` and `validate_artifact()` admit Qwen4
metadata; merged `hc_*_down_inject`, `attn_qkv_gate` and `ssm_beta_alpha`
split byte-exactly; the in-file MTP block is set aside before residency;
Q6_K output, F16 `ple_conv1d` and BF16 indexer and PLE projections bind; the
chunked GDN and QSA index-reuse paths accept the Qwen4 shape.

Most Flash-Next shape specializations (HC 4/2560/320, GDN controls 2560/48,
QSA split and selected-value at 24 heads, guarded top-k 512/10, router and
expert tensor kernels, fixed prefill GEMM pairs) are geometry-gated with
generic fallbacks. One gate is not:

| Id | Gap | Location | Size |
|---|---|---|---|
| G0 | Batched decode (M5 TensorOps, 2-4 members) skips QSA attention when batched norms apply but neither batched attention (24-head geometry, at least 256 selected ids per member) nor batched selection (more than 2051 tokens) does. Qwen4 hits it below 2052 tokens; Flash-Next when any member has fewer than 256 selected ids | `crates/qwen-llm/src/qwen4exp_qsa/decode_batch.rs:74-108` (C) | small fix plus a B=2 parity test |
| G1a | `pre = "qwen4"` is refused, so even `--raw-prompt` cannot run. Needs the Qwen35 splitter plus the whole-piece lookup (`ignore_merges`), and Unicode case folding in the contraction rule (`'ſ` is a contraction in the reference; the splitter lowercases ASCII only) | `crates/qwen-llm/src/tokenizer.rs:1024-1041, 1737` (C) | small |
| G1b | `NativeTokenizer::encode` always matches special-token text, so data such as `<think>` or `<|im_end|>` in a message becomes a control id. The reference tokenizes scaffolding with specials and all message data without; chat paths render one string and encode it | `tokenizer.rs:1207-1222` (C); chat call sites (R) | medium: ordinary-text encode plus segment-level prompt assembly |
| G2 | Routed experts accept only gate/up IQ3_XXS, IQ4_XS, IQ2_S, IQ3_S and down IQ4_NL, Q8_0, Q2_0; no published Qwen4 quant passes. BF16 shared experts (UD-Q8_K_XL) are refused too | `qwen4exp_residency.rs:819-884`; `qwen4exp_moe.rs:65-72, 1804-1944, 2151-2496` (C) | medium |
| G3 | `token_embd` accepts Q8_0, IQ4_XS, Q6_K. IQ4_NL (UD-Q4_K_XL) has a `get_rows` kernel and needs only Rust plumbing; Q5_K (UD-Q4_K_M, UD-IQ4_XS) needs a new kernel | `qwen4exp_residency.rs:876`; `qwen4exp_text_session.rs:2229-2235` (C); `qwen4exp_metal.rs:1728-1735`, `qwen4exp_layer_zero.rs:834-840, 910-914`, `qwen4exp_packed_prefill.rs:576-581` (R) | small for IQ4_NL |
| G4a | Canonical `qwen4exp` files render with the Qwen3.8 protocol without a template check. Qwen4 must fail closed until its protocol exists; the chat gate stays closed for `qwen4` through P1 | `crates/qwen-cli/src/prompt_template.rs:184-195, 481-483` (C); about ten Qwen3.8-specific sites in run, serve and messages (R) | small |
| G4b | Qwen4 protocol: segment encoder, token-id-aware response parser, adjacent parallel calls (`</tool_call><tool_call>`), null and schema-typed parameters, closed reasoning for `off`, system and developer turns after the first, the `reasoning` alias, tool-result reordering, media refused | section 3; parser `open_responses/tool_parse.rs:99-121`, partition `serve/output_partition.rs:352-362` (R) | large |
| G5 | Identity, labels and stops: non-reference configs become `qwen4_unidentified`; `info` says Qwen3.8-Flash-Next; 248044 is not a stop because only `eos` and `eot` ids are read | `crates/qwen-cli/src/qwen/release_identity.rs:106-112, 140`; `crates/qwen-llm/src/gguf.rs:731-762` (C) | small |
| G6 | PLE table is IQ4_NL only; the GPU input path caps the table at 32 x 1 GiB banks, which a BF16 table exceeds; the dtype census cannot record Q5_1 | `qwen4exp_ple.rs:77-79`; `qwen4exp_ple_metal.rs:1191`; `qwen4exp_text_session.rs:2296` (C); `qwen4exp_residency.rs:97-117`, `qwen4exp_text_session/gpu_inputs.rs:85-88` (R) | moderate; off the critical path |
| G7 | MTP tensors must be in-file when `nextn_predict_layers = 1`; sidecar heads are not loaded | `qwen4exp_loader.rs:629-643` (C) | only for MTP execution |
| G8 | Memory accounting: the GPU PLE banks (about 10.7 GiB for IQ4_NL) are imported lazily after serve sizes its snapshot pool, and concurrent serve has no CPU-input fallback if that import is later refused | `qwen4exp_text_session/gpu_inputs.rs:59-98`, `serve/backend_qwen4exp.rs:326-330` (R) | verify in P2 |

Silent slow or less exact paths, not wrong results (C unless marked):
layer-sliced serve prefill assumes 48 layers
(`serve/backend_qwen4exp/layer_prefill.rs:10`); exact F32 output for 2-4
selected QSA rows is gated on Flash-Next's (6144, 2560)
(`qwen4exp_qsa.rs:3543-3556`); full-shard prefetch expects 3 shards (R).

Routed-expert route (G2): `metal/expert_native.rs` (single token and batched
decode, already used by `qwen4exp_moe/decode_batch.rs`) and
`metal/moe_grouped_generic.rs` (packed prefill, already used by
`qwen4exp_moe.rs`) cover every dtype these quants use, bind route status, and
need no new shaders. They are the P1 route; the A3B-tuned `metal/moe.rs`
recipes come in P3.

Tokenizer (F, 909 cases, including the 201 multi-character vocabulary tokens
that no merge produces, alone and inside longer runs): merge-list BPE with the
whole-piece lookup reproduces the tiktoken reference ids on every data case;
without the lookup, 474 cases differ. The review's claim that merge-list BPE
diverges from tiktoken's rank merging did not reproduce.

## 3. Protocol (from the official encoder)

Rendering (F, 17 chat cases):

- Effort levels `xhigh`, `high` (default), `low`, `off`. `enable_thinking =
  false` is `off`; conflicting combinations are errors.
- Every prompt starts with a system turn `Reasoning effort is set to
  {effort}.` A tools block, when present, is appended to that turn after
  `\n\n`: a `# Tools` header, one JSON function per line inside `<tools>`, and
  the XML call format. Caller `system` and `developer` turns render as
  separate system turns where they occur.
- Assistant history renders as `<think>{reasoning}</think>{content}{calls}`
  with no separating newlines and outer whitespace stripped; empty reasoning
  is `<think></think>`. `preserve_thinking` defaults to true; false drops
  reasoning before the last user turn.
- Tool calls: `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n
  </function>\n</tool_call>`, consecutive calls adjacent with no separator.
  String values are verbatim, others JSON. The call body is one data segment.
- Tool results render as `<|im_start|>tool\n{content}\n<|im_end|>\n` without a
  `<tool_response>` wrapper, reordered to call order when every id resolves.
- The generation prompt ends in `<think>`, plus `</think>` for `off`. The model
  may close the think block immediately at any effort.
- Token ids: scaffolding is tokenized with special tokens recognized, all
  message data with them disabled.

Parsing: the reference parser splits on the control ids for `<think>`,
`</think>`, `<tool_call>` and `</tool_call>`, never on their text; data can
contain the same text. Generation stops on 248046 or 248044.

Sampling: every effort uses the generation-config preset (temperature 1.0,
top-p 0.95, top-k 20, min-p 0), as Flash-Next does
(`crates/qwen-llm/src/sampling.rs`). The card's non-thinking preset
(temperature 0.7, top-p 0.8, presence penalty 1.5) is not reproduced. The
sampler has no penalties by design: they reweight tokens by a
history-contingent rule rather than shaping the model's own distribution, and
they trade the best outputs for fewer bad ones. Where a comparison depends on
the published preset, the difference is stated.

## 4. Phases and gates

Gate bounds are committed with the harness that applies them, before the
first Qwen4 run they judge.

**P0: references.**
- Done: UD-Q4_K_XL (hash-verified), the official tokenizer and encoder files,
  llama.cpp after #33626 built as the same-file correctness oracle, and
  `scripts/reference/generate_qwen4_tokenizer_fixtures.py` with its fixture.
- To build: a teacher-forced logit and block-residual capture for qwen4exp
  and the matching llama.cpp capture; a needle harness for qwen4exp.

**P1: first correct tokens.** `--raw-prompt`, greedy. Chat stays refused.
- G0 (independent; lands with its test), G1a, G3 for IQ4_NL, G2 through
  `expert_native` and `moe_grouped_generic`, G5 stops.
- Gate:
  - native ids equal the reference on every tokenizer fixture case;
  - serial teacher-forced logits against llama.cpp on the same file over a
    fixed corpus of at least 256 positions (prose, code, CJK, a 248044
    boundary): top-1 equal except documented exact ties, KL under the
    committed bound, block residuals at layers 1, 3, 19 and 39;
  - against serial: packed prefill across a chunk boundary above 2048, GPU
    token loop versus CPU inputs, snapshot restore versus cold, and B=2
    batched decode at 64, 2050 and 4096 tokens (M5);
  - QSA dense-to-selected frontier (2048 to 2060 tokens);
  - a 32K needle.
  Greedy continuation equality is reported, not gated.

**P2: protocol and serving.** Two tracks.
- CPU track, in parallel with P1: G1b and G4b against the chat fixtures
  (ids and segments exact), parser round-trips including adjacent parallel
  calls and data that looks like control text.
- Integration after P1: G4a opens for Qwen4 only with its own identity (G5);
  `qwen serve` with tool calls from an agent client end to end; G8 checked;
  turn-2 prefix reuse when turn 1 emitted leading or trailing whitespace that
  the encoder strips.

**P3: performance.**
- Per-dispatch decode profile first; then the A3B-tuned expert recipes, the
  gated fast paths at the Qwen4 shape, 40-layer sliced prefill and the exact
  selected-row output.
- Anchors (H): UD-Q4_K_XL reads 2.89 GiB of weights per decoded token (GDN
  projections 35%, routed experts 22%, LM head 13%, HC 12%, QSA 10%), a
  bandwidth ceiling near 129 tok/s at 400 GB/s and 322 tok/s at 1 TB/s.
  Measured reference (M): Qwen3.6-35B-A3B UD-Q4_K_M tg128 112.6 tok/s on
  M4 Max and 169.9 on M5 Ultra (PERF-LOG).
- Gate: A-B-B-A against llama.cpp on the same file, with no regression
  against the P1 bounds.

**P4: extensions, each decided separately.**
- Long context (H): F16 K/V is 20 KiB per token and compressed index keys
  0.625 KiB, 20.6 GiB at 1M tokens, plus 63 MiB of GDN and PLE state. With
  shard 1 (23.0 GiB) and GPU PLE banks (10.7 GiB), a 1M session needs about
  54 GiB before scratch: a 128 GB machine, not a 64 GB one. Qualify 32K,
  then 128K, then larger.
- MTP: the head is now in-file. The economics in
  [the Flash-Next MTP audit](bench/2026-11-09-fn-mtp/README.md) need redoing
  for this smaller, more dispatch-bound model.
- PLE table precision (G6) with a quality comparison against IQ4_NL.

## 5. Non-goals for this bring-up

Vision and video input, MTP execution, Q5_1 tables, Q5_K `token_embd`
(UD-Q4_K_M, UD-IQ4_XS), BF16 shared experts (UD-Q8_K_XL), and dense Qwen4
(the loader refuses `n_expert == 0` by name). Sampling penalties are excluded
by design, not deferred (section 3).
