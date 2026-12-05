# Qwen4-35B-A3B Bring-Up Plan

Plan, 2026-12-04, against main `5549f6dfd`. Implementation map for running
Qwen4-35B-A3B GGUFs on the existing `qwen4exp` (Qwen3.8-Flash-Next) family.
Two independent adversarial reviews are folded in. Their claims were checked
against the code, the GGUF headers and the reference fixtures; the one claim
that failed is recorded in section 2.

- Semantic reference: llama.cpp `src/models/qwen4exp.cpp` after
  ggml-org/llama.cpp#33626 (merged 2026-12-03), which states it matches
  huggingface/transformers#51678.
- Protocol reference: the model repository's official chat encoder
  (`encoding_qwen4.py`) and tokenizer (`tokenization_qwen4.py`, tiktoken).
  Its Jinja template is published for compatibility only and does not
  reproduce token ids.
- Labels: (H) arithmetic from real GGUF headers; (C) code reading at the main
  revision above; (F) reference fixtures; (M) measured; (R) reported by one
  review and not re-checked; (R+) reported by one review and confirmed by the
  other; (I) inference.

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
  The header also carries `attention.recurrent_layers`, 41 entries that agree
  with `compress_ratios` here; llama.cpp gives that bitmap precedence, while
  the native schedule is derived.
- Two shards per quant. Shard 2 holds only `per_layer_token_embd.weight`
  `[128, 160003584]`: IQ4_NL for quants up to Q4, Q5_1 for Q5, Q8_0 for Q6 and
  Q8. BF16, Q8_0, Q5_1 and IQ4_NL tables are published as swap-ins.
- PLE: `ple.layers = [1]` (the HF config's `ple_layer_ids = [2]` is 1-based),
  n-gram size 3, 8 heads per order, width 128, 16 prime-sized hash heads of
  about 10.0M rows. `ple.layer_multipliers` equal Flash-Next's.
- Tokenizer: `tokenizer.ggml.pre = "qwen4"`, which llama.cpp maps to the
  Qwen3.5 pre-tokenizer with `ignore_merges`. The vocabulary is Qwen3.5's:
  248,044 ordinary tokens, then 276 special slots. The GGUF names 33 of them
  as controls (type 3: `<|endoftext|>` 248044, `<think>` 248068, `</think>`
  248069, `<tool_call>` 248058, `</tool_call>` 248059, ...) and spells the
  other 243 `[PAD248077]` to `[PAD248319]` (type 5), which the official
  tokenizer spells `<|reserved_token_N|>`. No BOS is declared.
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

UD-Q4_K_XL pairs gate/up with down per layer as Q4_K/Q5_K (16 layers),
Q5_K/Q6_K (16) and Q4_K/Q6_K (8). Attention, GDN, HC and shared-expert
projections are Q8_0, indexer projections and PLE key/value are BF16,
`ple_conv1d` is F16, and `output.weight` is Q6_K. UD-Q4_K_XL is the first
target.

## 2. Gaps

Already sufficient (C): `validate()` and `validate_artifact()` admit Qwen4
metadata; merged `hc_*_down_inject`, `attn_qkv_gate` and `ssm_beta_alpha`
split byte-exactly; the in-file MTP block is set aside before residency;
Q6_K output, F16 `ple_conv1d` and BF16 indexer and PLE projections bind; the
chunked GDN and QSA index-reuse paths accept the Qwen4 shape. Chat for a
`pre = "qwen4"` file already fails closed: the shared Qwen3.5 tokenizer gate
in `crates/qwen-cli/src/prompt_template.rs:184-195` runs before the template
exemption for canonical `qwen4exp` files.

Most Flash-Next shape specializations (HC 4/2560/320, GDN controls 2560/48,
QSA split and selected-value at 24 heads, guarded top-k 512/10, router and
expert tensor kernels, fixed prefill GEMM pairs) are geometry-gated with
generic fallbacks. One gate is not:

| Id | Gap | Location | Size |
|---|---|---|---|
| G0 | Batched decode (M5 TensorOps, 2-4 members) skips QSA attention when batched norms apply but neither batched attention nor batched selection does; the output projection then reads the buffer's previous contents. The predicates are batch-wide: one Qwen4 member at 2051 tokens or fewer, or one Flash-Next member below 256 selected ids, exposes every member, and selector rollback can expose it above the frontier | `crates/qwen-llm/src/qwen4exp_qsa/decode_batch.rs:74-108`, `qwen4exp_qsa.rs:4594` (C) | small: exactly one path owns attention for every predicate combination |
| G1a | Native tokenizer for `pre = "qwen4"`, admitted in `NativeTokenizer` alone (widening the shared prompt gate would open the Qwen3.8 renderer): Qwen35 splitter with Unicode case folding in contractions (`'ſ`), whole-piece lookup, an ordinary-text encode that matches no special text, the reserved-slot spelling (official `<|reserved_token_N|>` maps to the type-5 slots, literal `[PADnnnnnn]` stays ordinary text, and type-5 ids no longer decode to nothing), and no inherited Qwen3.5 fallback BOS | `crates/qwen-llm/src/tokenizer.rs:933, 1024-1041, 1126, 1207-1222, 1737, 2062` (C, R+) | small to medium |
| G1b | Chat paths render one string and encode it, so message data such as `<think>` or `<|im_end|>` becomes control ids. Prompts must be assembled from segments, scaffolding with specials and data with the ordinary encode | chat call sites (R) | medium (P2) |
| G2 | Routed experts accept only gate/up IQ3_XXS, IQ4_XS, IQ2_S, IQ3_S and down IQ4_NL, Q8_0, Q2_0; the scalar and packed preflights reject the K-quants even where batched decode already selected `expert_native`. BF16 shared experts (UD-Q8_K_XL) are refused too | `qwen4exp_residency.rs:819-884`; `qwen4exp_moe.rs:65-72, 1804-1944, 2151-2496, 3461, 3560`; `qwen4exp_moe/decode_batch.rs:92` (C, R+) | medium |
| G3 | `token_embd`: scalar admits Q8_0, IQ4_XS and Q6_K, packed only Q8_0 and IQ4_XS. One family predicate across residency, scalar and packed, backed by the existing IQ4_NL gather; Q5_K (UD-Q4_K_M, UD-IQ4_XS) has no native gather | `qwen4exp_residency.rs:876`; `qwen4exp_text_session.rs:2229-2235`; `qwen4exp_layer_zero.rs:834`; `qwen4exp_packed_prefill.rs:576`; `metal/elementwise.rs:2409` (C, R+) | small for IQ4_NL |
| G4a | Run binds a Qwen3.8 mode directly and serve binds `QwenTemplate::Qwen38`; Qwen4 must stay refused at every entry point until its protocol exists: `run --raw-prompt`, `--user`, `--messages`, reasoning flags, Lens messages and serve startup, each tested separately | `prompt_template.rs:464`; `messages.rs:168`; `main.rs:877`; `lens_input.rs:821`; `serve/backend_qwen4exp.rs:60`; `serve/request_profile.rs:246` (R+) | small |
| G4b | Qwen4 protocol: segment encoder, id-delimited response parser with a chosen schema coercion, adjacent parallel calls (`</tool_call><tool_call>`), null parameters, closed reasoning for `off`, system and developer turns after the first, the `reasoning` alias, tool-result reordering, media refused | section 3; `open_responses/tool_parse.rs:99-121`; `serve/output_partition.rs:352-362` (R) | large |
| G5 | Identity, labels and stops: non-reference configs become `qwen4_unidentified`; `info` says Qwen3.8-Flash-Next; 248044 is not a stop because only `eos` and `eot` ids are read | `crates/qwen-cli/src/qwen/release_identity.rs:106-112, 140`; `crates/qwen-llm/src/gguf.rs:731-762` (C) | small |
| G6 | PLE table is IQ4_NL only; the GPU input path caps the table at 32 x 1 GiB banks, which a BF16 table exceeds; the dtype census cannot record Q5_1 | `qwen4exp_ple.rs:77-79`; `qwen4exp_ple_metal.rs:1191`; `qwen4exp_text_session.rs:2296` (C); `qwen4exp_residency.rs:97-117`, `qwen4exp_text_session/gpu_inputs.rs:85-88` (R+) | moderate; off the critical path |
| G7 | MTP tensors must be in-file when `nextn_predict_layers = 1`; sidecar heads are not loaded | `qwen4exp_loader.rs:629-643` (C) | only for MTP execution |
| G8 | Serve sets its automatic snapshot byte limit before the GPU PLE banks (shared no-copy mappings, about 10.7 GiB for IQ4_NL) are registered lazily. Concurrent startup disables native batching if warmup fails and singletons can fall back before a token, but a later native batch error fails every member | `qwen4exp_text_session/gpu_inputs.rs:81`; `serve/backend_qwen4exp.rs:326`; `serve/backend_qwen4exp/concurrent.rs:178, 1096, 1258` (R+) | price one registration before the limit; P2 |
| G9 | The native layer schedule is derived from compression ratios; llama.cpp gives the recurrent-layer bitmap precedence. Admission should require the two to agree | `qwen4exp.rs:489`; llama.cpp `src/models/qwen4exp.cpp:152` (R) | small |

Silent slow or less exact paths, not wrong results: layer-sliced serve
prefill assumes 48 layers (`serve/backend_qwen4exp/layer_prefill.rs:10`, C);
exact F32 output for 2-4 selected QSA rows is gated on Flash-Next's (6144,
2560) (`qwen4exp_qsa.rs:3543-3556`, C); full-shard prefetch is off by default
and aborts a two-shard file when enabled (`qwen/qwen4exp.rs:504`, R+).

Routed-expert route (G2): `metal/expert_native.rs` (single token and batched
decode, already used by `qwen4exp_moe/decode_batch.rs`) and
`metal/moe_grouped_generic.rs` (packed prefill, already used by
`qwen4exp_moe.rs`, bucket counts and slot ids) cover every dtype these quants
use and need no new shaders. They are the P1 route; the A3B-tuned
`metal/moe.rs` recipes come in P3.

Tokenizer equivalence (F): the fixture generator checks a finite certificate
on the published tables and fails if it does not hold. All 247,587 merge
products are unique and listed in increasing tiktoken rank; rank-merging each
of the 247,788 multi-byte ordinary tokens from its bytes ends with its listed
parent pair, except 201 that it cannot form. Until a span merges, merges
outside it cannot cross its boundaries, so merge-list BPE with the
whole-piece lookup (which covers the 201) takes the same merges as tiktoken on
any pre-token. Over 915 recorded cases the compat `tokenizer.json`'s ordinary
BPE matches the reference ids exactly, and 474 differ without `ignore_merges`.
A review's claim that the two algorithms diverge did not hold. Pre-token
pieces in the fixture come from tiktoken itself: Python's `regex` module
splits some texts differently (U+16EA0) and is not a reference.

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

Parsing: framing follows control ids (`<think>`, `</think>`, `<tool_call>`,
`</tool_call>`), never their text, since data can contain the same text; ids
travel with streamed output while they are available. The two published
parsers disagree on values: the encoder's id parser applies `json.loads`
without a schema, while the tool-call detector coerces by schema on decoded
text, so a string parameter `75001` comes back as a number from one and a
string from the other. The native parser frames by id and coerces by the
request's tool schema (string-typed values stay strings, as in the compat
response parser and llama.cpp's Qwen parser). Tests include ordinary-token
spellings of the closing tags. Generation stops on 248046 or 248044.

Sampling: every effort uses the generation-config preset (temperature 1.0,
top-p 0.95, top-k 20, min-p 0), as Flash-Next does
(`crates/qwen-llm/src/sampling.rs`). The card's non-thinking preset
(temperature 0.7, top-p 0.8, presence penalty 1.5) is not reproduced. The
sampler has no penalties by design: they reweight tokens by a
history-contingent rule rather than shaping the model's own distribution, and
they trade the best outputs for fewer bad ones. Where a comparison depends on
the published preset, the difference is stated.

## 4. Phases and gates

Status, 2026-12-04: G1a and G5 (native tokenizer, ordinary encode, reserved
slots, Qwen4 stops) landed, exact on every fixture case and special slot.
The llama.cpp oracle, the native scalar path, the chat protocol module and
the G0 fix are in review on their branches.
G4a and G5 (identity, labels) and the P2 integration are built on a branch
that lands after P1: the Qwen4 release identity is read from the file, `qwen
run --user/--messages` and `qwen serve` render through the segment encoder and
read output through the id-framed parser, and serve is single-flight with a
serial prefill because packed prefill, batched decode and the causal executor
are refused for these dtypes. See SERVE.md, "Qwen4-35B-A3B chat and tools".

Gate bounds are fixed in advance, committed with the harness that applies
them, and only then used to judge native output.

What the llama.cpp comparison can and cannot show: agreement with llama.cpp
on the same GGUF shows that native executes llama.cpp's `qwen4exp` graph
faithfully. It cannot reveal an error both share, because both read tensors
written by the same converter and follow its reading of the HF architecture
(PLE hash constants and head order, HC wiring, QSA pooling and selection,
rope sections, norm conventions, tensor transforms). Those semantics are
checked separately against HF transformers' own `qwen4_moe` code (P0, "HF
semantics").

**P0: references.**
- Done: UD-Q4_K_XL (hash-verified), the official tokenizer and encoder files,
  llama.cpp after #33626 built as the same-file correctness oracle, and
  `scripts/reference/generate_qwen4_tokenizer_fixtures.py` with its fixture.
- llama.cpp capture: extend `scripts/reference/glm53/main.cpp` (serial
  teacher-forced ids, full logits, named graph tensors through `cb_eval`) by
  parameterizing its pinned checkout, vocabulary, backend and token cap, and
  failing when a requested (position, layer, name, shape) record is missing.
- Native capture: extend `qwen4exp_composition_trace.rs` around
  `forward_token`, which already records layer 0 before PLE, the PLE output
  and later layer outputs in one pass.
- Alignment: post-FFN state against llama.cpp `l_last-IL` as four separate
  2,048-float HC streams, at layers 0, 1, 3, 19 and 39. PLE: the 16 row ids
  in head order exactly, then the 2,048-wide `ple_embd`; native PLE output is
  `l_last-0 + ple_gated_value-1 + ple_conv_out-1`. PLE positions 0-3 and
  8-10, and 248044 with the two tokens after it (EOS cuts the n-gram
  history). QSA: llama.cpp comparisons at positions 2050-2055 and 4095,
  comparing selected block sets (llama.cpp's top-k is unordered) and
  incomplete-tail membership.
- HF semantics, independent of the converter: HF's PLE hash applied to the
  forced ids, compared exactly with llama.cpp's PLE row ids (including the
  reset at `<|endoftext|>`); a tensor-by-tensor comparison of the BF16
  checkpoint, interpreted through HF's modeling code, with the GGUF
  dequantized by `gguf-py` (layers 0, 1 and 3 in full, the indexer, HC, A and
  dt, every norm, PLE convolution and projections, sampled experts and
  rows); and an HF CPU BF16 forward pass on about 64 tokens with an EOS and
  about 2,100 tokens past the selection frontier, compared with llama.cpp on
  UD-Q8_K_XL. A semantic error shows as a jump at one layer or KL of 0.1 or
  more; agreement is expected near KL 1e-3 to 1e-2.
- Whole-tensor decode: every routed expert and the `token_embd` gather
  checked against `gguf-py` dequantization, since per-token comparisons only
  touch the experts a corpus happens to route to.
- References: llama.cpp on Metal is the primary reference. llama.cpp on CPU
  differs from it by KL up to 0.21 on 29 positions (it quantizes activations
  to Q8_K for K-quant dot products, and already differs by 4% relative RMS
  at layer 0), so it is used only for exact discrete records, not to set
  bounds. Capture-on and logits-only Metal runs are bitwise identical.
- Serial bounds, native scalar serial against llama.cpp Metal, on worst
  values: KL(reference, native) in F64 at most 1e-5 (mean at most 1e-6),
  logit relative RMS at most 1e-3, every captured HC stream at most 1e-3
  relative RMS, and the same top-1 wherever the reference margin exceeds
  max(2 x calibrated maximum logit error, 1e-2). These are about ten times
  the 29-position pilot's worst values (KL 1.6e-8, logit relative RMS
  8.6e-5, stream relative RMS 9e-5); the 512- and 4,200-position corpora
  only judge, and error that grows with position is a finding, not a reason
  to loosen.
- Fast-path bounds, packed prefill, GPU token loop and batched decode
  against native serial: each path declares its class before measurement
  (bitwise, reduction order only, or precision change). A precision change
  takes its bound from a perturbation experiment (serial with F16 rounding
  injected at the path's staging points), gated at three times that
  experiment's maximum.
- Fast-path gate, amended 2026-12-04 after packed prefill's first judgment
  (recorded verdict: packed passed limits derived from a v3-only control on
  v3 and failed them on v2, with KL max 6.47 against 0.178). This model
  amplifies small perturbations: llama.cpp's own batched prefill differs from
  its serial run by KL up to 7.16 on v2 while mean NLL moves by 0.012 nats,
  so no logit-level bound on a sensitive corpus can tell amplification from
  a bug. The perturbation control runs per judged corpus, with injection
  points, seeds, metrics and the 3x multiplier unchanged. It rounds at every
  staging point the path has, in the precision the path uses there (packed
  prefill casts its two wide-chunk PLE projections to BF16 and stages the
  rest in F16; a control that rounded only to F16 left packed's PLE state
  84-192 times above it, while serial with the actual BF16 casts matched
  packed to 7e-6). A precision-change path then passes only if all of these
  hold:
  - layer-local swap equivalence: for every mixer type (GDN, QSA, MoE, PLE),
    at every chunk-boundary position and the EOS position, the same inputs
    and state give at most 5e-4 relative RMS (twice the measured per-layer
    F16 staging level), with histories and inputs swapped separately;
  - early layers: HC streams at layers 0-3 within three times the F16
    control at the same layers and positions, the worst over both corpora;
  - quality: |mean teacher-forced NLL change| at most three times the
    control's on each corpus and at most 0.02 nats;
  - packed planted bugs, each failing one of the two checks above by at
    least ten times: convolution state off by one at a chunk boundary,
    recurrent state not carried across a chunk, stale PLE history across a
    chunk, a KV write offset off by one at a chunk boundary, and an EOS
    reset that falls mid-chunk.
  Logit KL, logit relative RMS and top-1 are reported for fast paths and
  gate only on corpora where every planted bug exceeds them by ten times.
- Fast paths under decision injection, amended 2026-12-04; the last
  amendment for packed prefill in P1, so another failure refuses it.
  Recorded verdict under the rule above, with limits frozen before capture:
  packed fails. Early-layer HC streams exceed the pointwise limits at
  isolated positions (v2: 455 of 14,720 stream-points, worst 77 times at
  layer 1 position 522; v3: 132 of 68,944, worst 39 times at layer 1
  position 3727), and v2 mean NLL changes by 0.0056 against a limit of
  0.0048 derived from one control whose change was 0.0016. The fast-path
  rule predates the finding that routing near-ties dominate natural-mode
  differences in any path that changes precision, so fast paths are judged
  the way serial is:
  - first, a diagnosis that can refuse packed: serial's decisions injected at
    the root step and layer behind positions 522 and 3727 must bring every
    exceedance to the control level or trace it to an identified flip; any
    exceedance that survives injection is staging error and refuses packed;
  - packed then runs with serial's MoE expert ids and QSA blocks injected at
    every step and layer; the perturbation control runs injected too, and the
    early-layer limits and swap equivalence come from matched decisions;
    packed's own pre-override decisions are checked against serial's under
    the local near-tie rule with the same cap;
  - NLL, gating in injected mode: |mean NLL change| at most three times the
    largest over five injected control seeds and at most 0.02 nats, per
    corpus. In natural mode, eight controls with seeded stochastic rounding
    at the same staging points are run; packed's rank among them is
    reported, and |mean NLL change| at most 0.02 nats is the only hard limit;
  - the packed planted bugs are re-run in injected mode and must still fail
    by ten times;
  - judged on v2, v3 and a held-out corpus v4 that is built and frozen
    (ids hash recorded) before any capture, since v2 and v3 were used for
    diagnosis.
  Seeds, quantile, control counts and v4's hash are frozen before capture.
- QSA selection: both engines export indexer scores. With tau the 512th
  reference score, selected block sets may differ only in blocks within
  delta of tau, delta being four times the calibrated score error (nonzero:
  native pools keys into F16 where llama.cpp caches raw keys); exact ties
  break deterministically and count as near-ties. Selection injection (native
  forced to the reference set) keeps the continuous bounds meaningful where
  sets differ.
- Decision injection, amended 2026-12-04 before any serial corpus was judged.
  Recorded natural-mode verdict: native serial fails the continuous bounds on
  v2 and v3 because MoE routing flips at near-ties and the flip cascades. At
  v3 step 9 layer 0 the engines pick different 8th experts with 8th-9th
  router-logit margins of 1.4e-6 (native) and 7.1e-5 (llama.cpp); injecting
  llama.cpp's experts there restores every layer to about 1e-4. On v2, steps
  0-143 agree, and injecting the two root flips (step 160 layer 30, step 200
  layer 21) removes all 18 downstream flips. llama.cpp itself differs between
  n_ctx 256 and 1024 on v2. HF in BF16 activations flips seven of eight layer-0
  experts relative to FP32, so this router is decided by noise at near-ties.
  The judged serial mode therefore:
  - injects the reference's selected MoE expert ids (native computes the
    routing weights itself, over exactly the injected ids, in the reference's
    order) and selected QSA blocks at every step and layer, from a reference
    capture that covers every step and layer at one fixed n_ctx per corpus
    (native's n_ctx recorded alongside);
  - applies the continuous bounds above unchanged, and also gates the scores
    each selection sorts on (MoE router logits, QSA indexer scores) at 1e-3
    relative RMS worst;
  - checks decisions at every (step, layer): native's own selection, ranked
    on its pre-override scores (the same scores the engine ranks on), must
    equal the reference's except for swaps whose members' reference scores
    all lie within delta of the reference selection boundary (the midpoint of
    the 8th and 9th experts, or of the 512th and 513th blocks). delta is four
    times the measured maximum absolute score error at that (step, layer),
    capped at 4e-3 times the RMS of the reference scores there (four times
    the 1e-3 relative-RMS bound, so a bug cannot widen its own tolerance).
    Ties break by lower id. Predicted before freezing, from natural-mode
    captures that are identical to injected mode up to the first flip: both
    v2 root flips are allowed (step 160 layer 30: swap distance 7.0e-4,
    delta 9.3e-3; step 200 layer 21: 9.5e-6 against 1.4e-4);
  - requires selection-only planted bugs (a router row read from the wrong
    expert, top-k off by one, a wrong indexer key-pooling stride) to fail the
    decision check by at least ten times, measured as the worst violating
    swap's distance from the boundary divided by delta;
  - reports flip counts and margins, and reports natural mode without gating.
  The global QSA delta from the v1 pilot (native-vs-llama.cpp indexer score
  error at most 3.59e-3, p99 2.91e-3, over 980 entries) is kept as
  provenance and superseded by the local rule. Expected and recorded now: on
  the 4,200-position corpus, gradual drift without flips may push HC-stream
  relative RMS past 1e-3 even in injected mode; that would be a finding, not
  a reason to loosen the bound.
- Serial verdict under decision injection, 2026-12-05: NOT PASSED. Recorded:
  - passes: v1 on every criterion (KL 2.6e-8); v3 on every continuous metric
    (KL 1.1e-7, HC 0.44 times its bound); every MoE and QSA decision flip on
    v2 and v3 within the local near-tie delta; the gate validated, with all
    ten planted bugs failing by at least 105 times (the rope plant replaced
    by a rotary-pairing swap because the old one was a no-op for text, whose
    mrope sections share one position; top-k off by one counted as a
    selection-cardinality violation); HF semantics, whole-tensor decode and
    the tokenizer as above;
  - v2 step 189: KL max 32 times its bound, logit relative RMS 6.75, HC
    stream at layer 39 11.5, result norm 8.6, indexer score at layer 35 2.36.
    Layer 26 `hc_ffn_down` row 79 cancels catastrophically (sum of |w x| 270.5
    against |w . x| 1.55) and amplifies a ULP-level upstream difference even
    in exact F64; native matches exact F64 on that operation to 4.8e-8;
    llama.cpp's own fused and split-decision runs differ by 2.09e-3 at layer
    39 there; step 190 recovers;
  - v3: indexer score 2.59 times its bound at layer 35 step 3848, downstream
    of about 9e-4 MoE logit drift with a small reference RMS (2.77); F32
    pooled index keys cut mean score error by 23 percent but not this point;
    router logits 1.02 at layer 30 step 2830, a single-expert spike.
- Serial sensitivity floor, amended 2026-12-05 after that verdict; the last
  amendment for serial in P1, so a further failure refuses P1 serial. A bound
  below the computation's own reproducibility cannot separate a bug from
  noise (the reference differs from itself by more than the bound at v2 step
  189), so at each captured point and for each metric (HC streams, logits,
  KL, router logits, indexer scores) the bound becomes the larger of the
  frozen bound and three times the largest deviation in a sensitivity
  ensemble, with decisions injected throughout:
  - ensemble: llama.cpp's fused and split-decision serial runs, and native
    serial under eight seeded perturbations that round every matrix-vector
    output to a neighbouring F32 value at random (last-ULP stochastic
    rounding). Sensitivity is a property of the model and input, so native
    may supply the perturbed members; perturbing llama.cpp would need changes
    to the reference itself. The planted-bug check below guards against a
    floor that hides a bug. Clarified before any judging: llama.cpp's fused
    run cannot have decisions injected (capturing them is what splits its
    fused graph), so its routing near-ties flip and cascade (v2 KL up to 2.3)
    and it does not meet the "decisions injected throughout" condition it was
    listed under. It is excluded; the floor comes only from the eight
    decision-injected native members and, for indexer scores, the F32-pooling
    control. Removing a member can only lower floors, so this is stricter;
  - native's F16 pooled index keys are native's own precision choice, so the
    indexer-score floor does not absorb them: their effect is measured by a
    control that runs native with F32 pooled keys, and enters as its own
    three-times bound;
  - a point whose floor exceeds ten times the frozen bound is reported as
    unmeasurable, not passed, and the count of points using a floor is
    reported;
  - all ten planted bugs must still fail by at least ten times under the
    floored bounds;
  - judged on v4 (3,942 positions, ids hash 728b126d…, built and frozen on
    2026-12-04 before any capture and not yet used); v2 and v3 are reported
    without gating;
  - the seeds, the perturbation points, the multiplier of three and the cap
    of ten are frozen before any capture.
  If v4 passes and the planted bugs still fail by ten times, P1 serial passes
  with v2 and v3 kept as documented findings.
- Serial verdict under the sensitivity floor, 2026-12-05: REFUSED, under the
  rule above that this was the last serial amendment. Recorded:
  - the planted bugs, re-verified under the v3 floor: all ten fail on their
    expected criteria by 105 times to infinitely, with the same ratios as
    without the floor; clean v3 passes;
  - v3 (reported, not gated) passes under its floor: 31 of 216,447 points
    use a floor, none is unmeasurable, the F32-pooling control sets none;
  - v4 (judged) fails: HC stream relative RMS 1.03 times its effective bound
    (layer 39, step 832), result norm 1.05 (step 832), router logits 1.22
    (layer 23, step 3272), indexer scores 1.30 (layer 27, step 1826), and
    three indexer points unmeasurable (floor above ten times the bound); 211
    of 199,447 points use a floor. Everything else passes well inside its
    bound: KL worst 0.29 and mean 0.08 times, logits 0.52, top-1 88 of 88,
    PLE exact, all 122 MoE decision flips within the near-tie delta.
  The margins are small and the failing points are isolated, consistent
  with an eight-member ensemble underestimating tail sensitivity, but the
  rule fixed before the run does not pass them, and no further amendment is
  made in P1. Whether to use the serial path on the strength of the rest of
  the evidence, or to certify it under a new, separately registered method,
  is a decision outside this gate.
- Planted bugs: before any corpus is judged, each of these must fail the gate
  by at least ten times its bound: PLE dropped, two HC streams swapped, PLE
  history off by one, history carried across EOS, a wrong rope section, the
  tail block off by one, and one expert's down projection read from the
  wrong row.
- Frozen before judging: corpus id hashes, reference commit and flags,
  capture points, metric definitions (KL direction, percentiles), bound
  formulas and multipliers, the delta rule, and the planted-bug list with
  expected outcomes.
- Needle: extend `frontier_retrieval_v2` with frozen raw Qwen4 ids, early,
  middle and late placements, and both stops. A case qualifies only if the
  reference recovers the right nonce. One 16K to 32K case also runs against
  llama.cpp, since the 4,200-position corpus selects at most about 1,025
  blocks and does not reach large indices or buffer growth.

**P1: first correct tokens.** Raw ids and `--raw-prompt`, greedy. Chat stays
refused.
1. G2 and G3 on the scalar path, then a short forced-id replay on UD-Q4_K_XL
   with CPU-staged inputs: a first-layer diagnostic and a full logit row,
   independent of tokenizer, stops, packed execution and the M5.
2. G1a and G5 stops; the raw CLI emits and stops on both stop ids.
3. Packed prefill, the GPU token loop, then batched decode with G0.
4. G9 and the Flash-Next inventory manifest extended with both Qwen4 shard
   headers and the MTP exclusions.

Gate:
- native ids equal the reference on every tokenizer fixture case and special
  slot, in both modes;
- serial teacher-forced comparison against llama.cpp under the calibrated
  bounds on a corpus of at least 256 positions (prose, code, CJK, a 248044
  boundary), including positions past the selection frontier;
- against serial, with dispatch evidence that the intended path ran: packed
  prefill across a chunk boundary above 2048, the GPU token loop against CPU
  inputs, and B=2 batched decode with unequal histories on both sides of each
  cutoff, including (255, 4096) and (2051, 4096), each lane after a prior
  nonzero step against its own serial replay (M5);
- snapshot: restore at a position that is not a multiple of four after the
  PLE history fills, force several suffix tokens on a different branch, and
  compare full logits and the causal-state digest (the first restored row
  alone can be copied from the checkpoint);
- boundaries through every path, not only serial: an `<|endoftext|>` reset,
  a compressed block straddling a prefill chunk or a snapshot, and GDN chunk
  state at offsets that are not chunk-aligned;
- the HF semantics checks and the whole-tensor decode check;
- the needle cases.
Greedy continuation equality is reported, not gated.

**P2: protocol and serving.** Two tracks.
- CPU track, in parallel with P1: G1b and G4b against the chat fixtures
  (ids and segments exact); parser round-trips including adjacent parallel
  calls, string-typed numerals and data that looks like control text.
- Integration after P1: G4a opens for Qwen4 only with its own identity (G5);
  `qwen serve` with tool calls from an agent client end to end; G8 priced and
  both refusals (cold warmup, later batch) exercised; turn-2 prefix reuse
  when turn 1 emitted leading or trailing whitespace that the encoder strips.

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
