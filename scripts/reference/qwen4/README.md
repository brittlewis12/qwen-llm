# Qwen4 (`qwen4exp`) Same-Artifact Oracle

`qwen4_oracle` runs llama.cpp serially (`n_batch = n_ubatch = 1`, positions from
0) on exact token IDs against the same GGUF the native engine executes. It
writes full-vocabulary logits (`GLMREF01`) for every position and, optionally,
named graph tensors plus PLE row indices (`GLMCAP01`), sharing the core harness
(`scripts/reference/llama_oracle.hpp`) with `scripts/reference/glm53`.

## Build

The harness builds llama.cpp from a clean checkout pinned to `191f9b78f` and
refuses any other revision:

```sh
cmake -S scripts/reference/qwen4 -B target/qwen4-oracle \
  -DLLAMA_CPP_DIR=/path/to/clean/llama.cpp -DCMAKE_BUILD_TYPE=Release
nice -n 10 cmake --build target/qwen4-oracle --target qwen4_oracle -j 4
target/qwen4-oracle/bin/qwen4_oracle --identity
```

Context settings: `n_batch = n_ubatch = 1`, F16 KV cache, flash attention off,
library defaults for fused ops, vocabulary read from the model, token cap
16,384. `--backend metal` is the default; `--backend cpu` runs strictly on CPU
(`n_gpu_layers = 0`, no GPU device, `offload_kqv = false`, `op_offload = false`).

## Run

```sh
target/qwen4-oracle/bin/qwen4_oracle --capture-default \
  --tokens-file forced-ids.txt "$MODEL" out/metal_cap.bin

target/qwen4-oracle/bin/qwen4_oracle \
  --tokens-file forced-ids.txt "$MODEL" out/metal_logits.bin

target/qwen4-oracle/bin/qwen4_oracle --backend cpu --capture-default \
  --tokens-file forced-ids.txt "$MODEL" out/cpu_cap.bin

# Filtered positions for v3 frontier with fixed n_ctx = 8192 and all-step decision captures
# (inclusive ranges supported for both --steps and --logit-steps;
# covers 0-3, 8-10, <|endoftext|> 248044@59 + two successors, 2045-2060, 4090-4100, and last 4308;
# --capture-decisions captures MoE and QSA decision tensors at EVERY step 0..N-1 regardless of --steps):
target/qwen4-oracle/bin/qwen4_oracle --n-ctx 8192 --capture-default --capture-decisions \
  --steps 0-3,8-10,59-61,2045-2060,4090-4100,4308 \
  --logit-steps 0-3,8-10,59-61,2045-2060,4090-4100,4308 \
  --tokens-file forced-ids-v3.txt "$MODEL" out/v3_metal_n8192.bin

# Batched prefill anchor (n_batch = n_ubatch = N, e.g. 512 or 2048; default stays serial n_batch = 1):
target/qwen4-oracle/bin/qwen4_oracle --batch-size 512 --capture-default \
  --steps 0-3,8-10,59-61,2045-2060,4090-4100,4308 \
  --logit-steps 0-3,8-10,59-61,2045-2060,4090-4100,4308 \
  --tokens-file forced-ids-v3.txt "$MODEL" out/v3_metal_b512.bin
```

Every run records exact float64 `teacher_forced_nll` (`count` and `mean` over
all `N - 1` next-token transitions) in `OUTPUT.manifest.json`. In batched mode
(`--batch-size N`), per-step `GLMCAP01` captures are sliced along the token
axis so they keep the exact same per-step record shapes as serial runs.

## Default capture set (`--capture-default`)

For a 40-layer Qwen4-35B-A3B (`qwen4exp`) model (`n_embd = 2048`, `hc = 4`,
`ple_n_heads = 16`, QSA on every 4th layer `3, 7, ..., 39`), `--capture-default`
records and strictly validates every `(step, layer, name, dtype, shape)` entry:

| Capture name | Layer | Type | Shape (`ne`) | Notes |
|---|---|---|---|---|
| `l_last` | `0, 1, 3, 19, 39` | F32 (0) | `[2048, 4, 1, 1]` | Post-FFN residual, 4 HC streams |
| `ple_rows` | `-1` (`0xffffffff`) | I32 (26) | `[16, 1, 1, 1]` | Graph input `llm_graph_input_qwen4exp_ple::rows` (16 head row IDs in head order) |
| `ple_embd` | `-1` (`0xffffffff`) | F32 (0) | `[2048, 1, 1, 1]` | Flattened gathered PLE embeddings (`16 x 128`) |
| `ple_gate` | `1` | F32 (0) | `[1, 4, 1, 1]` | Per-stream PLE sigmoid gate |
| `ple_gated_value` | `1` | F32 (0) | `[2048, 4, 1, 1]` | Gated PLE value broadcast across HC streams |
| `ple_conv_out` | `1` | F32 (0) | `[2048, 4, 1, 1]` | SiLU-activated depthwise dilated conv output |
| `indexer_top_k` | `3, 7, ..., 39` (QSA) | I32 (26) | `[n_top_pool, 1, 1, 1]` | Unordered top-k block indices |
| `indexer_sel` | `3, 7, ..., 39` (QSA) | F32 (0) | `[n_kv, 1, 1, 1]` | QSA attention selection mask (`0.0` selected, `-inf` masked) |
| `result_norm` | `-1` (`0xffffffff`) | F32 (0) | `[2048, 1, 1, 1]` | Final HC head mixer output before `output.weight` |

`ple_rows` is extracted directly from the runtime `GGML_OP_GET_ROWS` index input
of `ple_embd` so the native side can compare against the exact 16 row IDs
llama.cpp hashed and gathered. Any missing `(position, layer, name, shape)`
record fails the run.

## All-step decision capture set (`--capture-decisions`)

For decision-injected serial judging (`p1-bounds.json` schema v3, fixed
`--n-ctx 8192`), `--capture-decisions` records and validates the following
tensors at **every step `0..N-1`** and **every layer** (ignoring `--steps`):

| Capture name | Layer | Type | Shape (`ne`) | Notes |
|---|---|---|---|---|
| `ffn_moe_logits` | `0..39` (40 layers) | F32 (0) | `[256, 1, 1, 1]` | Pre-softmax MoE router logits |
| `ffn_moe_topk` | `0..39` (40 layers) | I32 (26) | `[8, 1, 1, 1]` | Selected expert IDs in llama.cpp selection order |
| `ffn_moe_weights` | `0..39` (40 layers) | F32 (0) | `[1, 8, 1, 1]` | Reference pre-norm softmax weights (informational) |
| `indexer_score` | `3, 7, ..., 39` (QSA) | F32 (0) | `[n_pool, 1, 1, 1]` | Visible pools finite; padded entries `-inf` |
| `indexer_top_k` | `3, 7, ..., 39` (QSA) | I32 (26) | `[n_top_pool, 1, 1, 1]` | Selected QSA pool indices |

Native pre-override decision captures are exported for every step `0..N-1` in
`CAND.bin.decisions.captures` (auto-discovered or passed via `--cand-decisions`)
using `native_moe_logits-<il>`, `native_moe_topk-<il>`,
`native_indexer_score-<il>`, and `native_indexer_top_k-<il>`.

## Canonical QSA record forms for native exports

In serial single-sequence decode at zero-based position `step` with
`compress_ratio = 4` and `k_blocks = 512`, `visible_pools = (step + 1) // 4`,
`visible_cells = step + 1`, and the incomplete tail is
`[visible_pools * 4, ..., step]` (0 to 3 cells, disjoint from all complete
pools). `compare_captures.py` canonicalizes QSA records to the visible range so
native exports may use their natural unpadded shapes:

- `indexer_top_k-<il>`: `I32`, 1-D `[N, 1, 1, 1]`, **no duplicate indices**,
  all entries `>= 0`. Canonicalized to the visible subset
  `{b | 0 <= b < visible_pools}`, which must have exact cardinality
  `min(visible_pools, 512)`. Native may export natural unpadded
  `N = min(visible_pools, 512)`.
- `indexer_sel-<il>`: either `F32`/`F16` 1-D `[M, 1, 1, 1]` with `M >= step + 1`
  (values strictly `0.0` selected or `-inf` masked, with all padded entries
  `[step + 1:]` equal to `-inf`), or `I32` 1-D `[K, 1, 1, 1]` of unique
  selected cell indices in `[0, step]`. Canonicalized to the selected cell set
  in `[0, step]`, which must equal the exact union of the 4 cells per selected
  visible pool plus every incomplete-tail cell `[visible_pools * 4 .. step]`.
- `indexer_score-<il>`: `F32`/`F16`, 1-D `[P, 1, 1, 1]` with
  `P >= visible_pools`. Only finite floats or `-inf` are permitted (`NaN` and
  `+inf` fail). Visible entries `[:visible_pools]` must be finite; any padded
  entries `[visible_pools:]` must be `-inf`. Canonicalized to `arr[:visible_pools]`
  in F64. May be captured inline in `.captures` or in a separate score file
  passed via `--ref-scores` / `--cand-scores`.

## Formats, P1 gate, and planted-bug verification

`GLMREF01` (logits), `GLMCAP01` (captures), and `OUTPUT.manifest.json` follow
the exact little-endian formats documented in `scripts/reference/glm53/README.md`.

```sh
uv run scripts/reference/qwen4/compare_captures.py REF.bin CAND.bin
uv run scripts/reference/qwen4/compare_captures.py REF.bin CAND.bin \
  --gate scripts/reference/qwen4/p1-bounds.json --corpus v4_heldout \
  --cand-decisions CAND.bin.decisions.captures \
  --floor-manifest v4_floor_manifest.json
uv run scripts/reference/qwen4/verify_planted_bugs.py --manifest cases.json \
  --floor-manifest v3_floor_manifest.json
```

In schema v4 floored mode (`--floor-manifest`, `--load-floor`, or explicit
`--native-baseline` / `--native-perturbed` / `--ref-fused` /
`--f32-pool-control`), each continuous point uses
`max(frozen_bound, 3 * max_ensemble_dev)` (with the F32-pooling control applied
to `indexer_score` only), and any point whose floor exceeds `10 * frozen_bound`
is flagged `UNMEASURABLE` (never passing).

Gate exit codes: `0` = `PASS`, `1` = `FAIL`, `2` = structural error,
`3` = `INCOMPLETE` (`--logits-only --gate` or legacy v2 `null` delta),
`4` = `UNMEASURABLE` (one or more points exceeded the 10x floor cap with no
measurable `FAIL`).
