# Qwen4-35B-A3B Bring-Up

Implementation map for running Qwen4-35B-A3B GGUFs on the existing
`qwen4exp` (Qwen3.8-Flash-Next) family: the artifact, the gaps found at main
`5549f6dfd` (2026-12-04) and their status, the chat protocol, and the current
status and evidence (section 4). Two independent adversarial reviews are
folded in; their claims were checked against the code, the GGUF headers and
the reference fixtures, and the one claim that failed is recorded in
section 2.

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

| Id | Gap | Location at `5549f6dfd` | Status, 2026-12-05 |
|---|---|---|---|
| G0 | Batched decode (M5 TensorOps, 2-4 members) skips QSA attention when batched norms apply but neither batched attention nor batched selection does; the output projection then reads the buffer's previous contents. The predicates are batch-wide: one Qwen4 member at 2051 tokens or fewer, or one Flash-Next member below 256 selected ids, exposes every member, and selector rollback can expose it above the frontier | `crates/qwen-llm/src/qwen4exp_qsa/decode_batch.rs:74-108`, `qwen4exp_qsa.rs:4594` (C) | fixed: exactly one path owns attention for every predicate combination, with M5 parity tests |
| G1a | Native tokenizer for `pre = "qwen4"`, admitted in `NativeTokenizer` alone (widening the shared prompt gate would open the Qwen3.8 renderer): Qwen35 splitter with Unicode case folding in contractions (`'ſ`), whole-piece lookup, an ordinary-text encode that matches no special text, the reserved-slot spelling (official `<|reserved_token_N|>` maps to the type-5 slots, literal `[PADnnnnnn]` stays ordinary text, and type-5 ids no longer decode to nothing), and no inherited Qwen3.5 fallback BOS | `crates/qwen-llm/src/tokenizer.rs:933, 1024-1041, 1126, 1207-1222, 1737, 2062` (C, R+) | done, exact on every fixture case and special slot |
| G1b | Chat paths render one string and encode it, so message data such as `<think>` or `<|im_end|>` becomes control ids. Prompts must be assembled from segments, scaffolding with specials and data with the ordinary encode | chat call sites (R) | done: run and serve assemble prompts from `qwen4_chat` segments |
| G2 | Routed experts accept only gate/up IQ3_XXS, IQ4_XS, IQ2_S, IQ3_S and down IQ4_NL, Q8_0, Q2_0; the scalar and packed preflights reject the K-quants even where batched decode already selected `expert_native`. BF16 shared experts (UD-Q8_K_XL) are refused too | `qwen4exp_residency.rs:819-884`; `qwen4exp_moe.rs:65-72, 1804-1944, 2151-2496, 3461, 3560`; `qwen4exp_moe/decode_batch.rs:92` (C, R+) | done on the existing routes (scalar, packed, causal, batched); BF16 shared experts deferred |
| G3 | `token_embd`: scalar admits Q8_0, IQ4_XS and Q6_K, packed only Q8_0 and IQ4_XS. One family predicate across residency, scalar and packed, backed by the existing IQ4_NL gather; Q5_K (UD-Q4_K_M, UD-IQ4_XS) has no native gather | `qwen4exp_residency.rs:876`; `qwen4exp_text_session.rs:2229-2235`; `qwen4exp_layer_zero.rs:834`; `qwen4exp_packed_prefill.rs:576`; `metal/elementwise.rs:2409` (C, R+) | done: one predicate for scalar and packed; Q5_K deferred |
| G4a | Run binds a Qwen3.8 mode directly and serve binds `QwenTemplate::Qwen38`; Qwen4 must stay refused at every entry point until its protocol exists: `run --raw-prompt`, `--user`, `--messages`, reasoning flags, Lens messages and serve startup, each tested separately | `prompt_template.rs:464`; `messages.rs:168`; `main.rs:877`; `lens_input.rs:821`; `serve/backend_qwen4exp.rs:60`; `serve/request_profile.rs:246` (R+) | done: Qwen4 opens only behind its release identity; other qwen4exp files keep refusing |
| G4b | Qwen4 protocol: segment encoder, id-delimited response parser with a chosen schema coercion, adjacent parallel calls (`</tool_call><tool_call>`), null parameters, closed reasoning for `off`, system and developer turns after the first, the `reasoning` alias, tool-result reordering, media refused | section 3; `open_responses/tool_parse.rs:99-121`; `serve/output_partition.rs:352-362` (R) | done; tool calls follow the Qwen3.x convention (SERVE.md) |
| G5 | Identity, labels and stops: non-reference configs become `qwen4_unidentified`; `info` says Qwen3.8-Flash-Next; 248044 is not a stop because only `eos` and `eot` ids are read | `crates/qwen-cli/src/qwen/release_identity.rs:106-112, 140`; `crates/qwen-llm/src/gguf.rs:731-762` (C) | done |
| G6 | PLE table is IQ4_NL only; the GPU input path caps the table at 32 x 1 GiB banks, which a BF16 table exceeds; the dtype census cannot record Q5_1 | `qwen4exp_ple.rs:77-79`; `qwen4exp_ple_metal.rs:1191`; `qwen4exp_text_session.rs:2296` (C); `qwen4exp_residency.rs:97-117`, `qwen4exp_text_session/gpu_inputs.rs:85-88` (R+) | deferred |
| G7 | MTP tensors must be in-file when `nextn_predict_layers = 1`; sidecar heads are not loaded | `qwen4exp_loader.rs:629-643` (C) | deferred with MTP |
| G8 | Serve sets its automatic snapshot byte limit before the GPU PLE banks (shared no-copy mappings, about 10.7 GiB for IQ4_NL) are registered lazily. Concurrent startup disables native batching if warmup fails and singletons can fall back before a token, but a later native batch error fails every member | `qwen4exp_text_session/gpu_inputs.rs:81`; `serve/backend_qwen4exp.rs:326`; `serve/backend_qwen4exp/concurrent.rs:178, 1096, 1258` (R+) | done: PLE banks priced before the limit; native batching admitted |
| G9 | The native layer schedule is derived from compression ratios; llama.cpp gives the recurrent-layer bitmap precedence. Admission should require the two to agree | `qwen4exp.rs:489`; llama.cpp `src/models/qwen4exp.cpp:152` (R) | done: admission requires them to agree |

Silent slow or less exact paths, not wrong results: layer-sliced serve
prefill assumes 48 layers (`serve/backend_qwen4exp/layer_prefill.rs:10`, C);
exact F32 output for 2-4 selected QSA rows is gated on Flash-Next's (6144,
2560) (`qwen4exp_qsa.rs:3543-3556`, C); full-shard prefetch is off by default
and aborts a two-shard file when enabled (`qwen/qwen4exp.rs:504`, R+).

Routed-expert route (G2): `metal/expert_native.rs` (single token and batched
decode, already used by `qwen4exp_moe/decode_batch.rs`) and
`metal/moe_grouped_generic.rs` (packed prefill, already used by
`qwen4exp_moe.rs`, bucket counts and slot ids) cover every dtype these quants
use and need no new shaders. They are the bring-up route; the A3B-tuned
`metal/moe.rs` recipes, tuned for this exact expert shape, are the
performance route.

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

## 4. Status and evidence

Status, 2026-12-05: bring-up is complete and performance work has started.
`qwen run` (raw, `--user`, `--messages` with tools, reasoning effort) and
`qwen serve` work behind the Qwen4 release identity, read from the file (see
SERVE.md, "Qwen4-35B-A3B chat and tools"), on the family's normal paths:
packed prefill, the causal executor, the GPU token loop, native batched
decode on the M5 and concurrent serve through the owner scheduler. Speed is
recorded in PERF-LOG (2026-12-05 entries). The serial path on UD-Q4_K_XL is
correct:

- Tokenizer and protocol (F): native ids equal the official tokenizer on 915
  cases and all 276 special slots in both modes; chat ids equal the official
  encoder on 17 cases; 207 sampled generations parse the same as the official
  parser.
- Semantics, independent of the converter (M): HF's `qwen4_moe` code applied
  to the forced ids gives exactly llama.cpp's PLE row ids; all 446 tensors map
  to the BF16 checkpoint; an HF FP32 forward pass against llama.cpp on
  UD-Q8_K_XL agrees on mean NLL within 0.004 nats, with no per-layer jump and
  no selected QSA block outside tolerance.
- Weights (M): all 10,240 routed experts decode within 5.1e-7 relative error
  of `gguf-py`, and the `token_embd` gather is bit-exact.
- Execution (M): against llama.cpp Metal on the same file, 29 positions, KL
  1.6e-8 and top-1 29/29. Mean teacher-forced NLL, native serial against
  llama.cpp serial: 5.6151 and 5.6217 over 920 positions, 1.8345 and 1.8330
  over 4,309.

Router near-ties (M). The router picks 8 of 256 experts, and the 8th and 9th
scores are often nearly tied (gaps down to about 1e-6), so a last-ULP
difference picks a different expert and the difference cascades. HF in BF16
activations flips seven of eight layer-0 experts relative to FP32; llama.cpp
differs from itself across `n_ctx` and between its fused and split graphs.
Pointwise agreement with any reference over long contexts is therefore not
expected. Pointwise comparison is meaningful at short context or with expert
choices forced equal (under which native and llama.cpp agree to about 1e-4
per layer); otherwise quality is compared by teacher-forced NLL.

How paths are judged: as elsewhere in this family. Teacher-forced NLL against
the serial path (the `frontier_quality` method), needle retrieval
(`frontier_retrieval_v2`), equivalence tests where a change should be exact,
and A-B-B-A pairs for speed. llama.cpp is a sanity reference during bring-up
([LLAMA-CPP](LLAMA-CPP.md)), not a precision or speed target; the target is
the bandwidth and compute roofline.

Fast paths, judged that way (M): packed prefill with the causal executor is
within ln 1.01 of serial on teacher-forced NLL (v3 -0.0036, v4 -0.0030
nats on the M4; pooled -0.0074 on the M5), after keeping F32 activations in
the two wide BF16 PLE projections (BF16 activation rounding there cost 0.07
nats on v4; llama.cpp's own batched prefill moves v4 by 0.024). Needles at
16K and 32K are recovered, and at 64K and 128K (early, middle and late, two fixtures, 12 of 12 on M4) and once
each at 256K and 512K ([long-context packet](bench/2026-12-06-qwen4-long-context.md)). Native batched decode matches each member's own
singleton decode up to reduction order, and concurrent serve output equals
solo output at temperature 0.

Found and fixed on the way: batched QSA decode on the M5 skipped attention
when any member had a short context (G0, also live for Flash-Next), and the
shared GPU sampler could return no token when more than 512 candidates
survived filtering (families whose presets disable top-k).

Next:

- Performance, ranked by the per-dispatch census (PERF-LOG): Flash-Next's
  shape-specialized fast paths at the Qwen4 geometry, the A3B-tuned expert
  kernels (same expert shape), Q8_0 projection bandwidth, batched decode
  scaling and M5 tensor routes. Anchors (H): UD-Q4_K_XL reads 2.89 GiB of weights per decoded token (GDN
  projections 35%, routed experts 22%, LM head 13%, HC 12%, QSA 10%), a
  bandwidth ceiling near 129 tok/s at 400 GB/s and 322 tok/s at 1 TB/s.
  Measured reference (M): Qwen3.6-35B-A3B UD-Q4_K_M tg128 112.6 tok/s on
  M4 Max and 169.9 on M5 Ultra (PERF-LOG).
- Extensions, each decided separately:
  - Long context (M): F16 K/V is 20 KiB per token and compressed index keys
    0.625 KiB, 20.6 GiB at 1M tokens, plus 63 MiB of GDN and PLE state. With
    shard 1 (23.0 GiB) and GPU PLE banks (10.7 GiB), a 1M session needs about
    54 GiB before scratch: a 128 GB machine, not a 64 GB one (measured: session
    21.2 GiB, admitted at 1M on the M4 Max). 64K and 128K are qualified on the M4:
    needles 12 of 12, prefill 1,096 and 1,034 tok/s, decode 81.6 and 75.2 tok/s
    at 73K and 139K; 256K and 512K needles pass once each (prefill 923 and 735
    tok/s). A 1M prefill extrapolates to about 31 minutes; snapshots need a
    larger ladder budget past about 400K tokens. M5 and quality beyond needles
    (teacher-forced NLL, multi-needle) remain open.
  - MTP: the head is in-file. The economics in
    [the Flash-Next MTP audit](bench/2026-11-09-fn-mtp/README.md) need redoing
    for this smaller, more dispatch-bound model.
  - PLE table precision (G6), compared on quality against IQ4_NL.

## 5. Non-goals for this bring-up

Vision and video input, MTP execution, Q5_1 tables, Q5_K `token_embd`
(UD-Q4_K_M, UD-IQ4_XS), BF16 shared experts (UD-Q8_K_XL), and dense Qwen4
(the loader refuses `n_expert == 0` by name). Sampling penalties are excluded
by design, not deferred (section 3).
