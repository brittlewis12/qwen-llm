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

# Filtered positions for v3 frontier (inclusive ranges supported for both --steps and --logit-steps;
# covers 0-3, 8-10, <|endoftext|> 248044@59 + two successors, 2045-2060, 4090-4100, and last 4308):
target/qwen4-oracle/bin/qwen4_oracle --capture-default \
  --steps 0-3,8-10,59-61,2045-2060,4090-4100,4308 \
  --logit-steps 0-3,8-10,59-61,2045-2060,4090-4100,4308 \
  --tokens-file forced-ids-v3.txt "$MODEL" out/v3_metal.bin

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
  --gate scripts/reference/qwen4/p1-bounds.json --corpus v3_frontier \
  --ref-scores REF_SCORES.captures --cand-scores CAND_SCORES.captures
uv run scripts/reference/qwen4/verify_planted_bugs.py --manifest cases.json
```

Gate exit codes: `0` = `PASS`, `1` = `FAIL`, `2` = structural error,
`3` = `INCOMPLETE` (returned for `--logits-only --gate` or whenever a required
frozen calibration value such as `calibrated_score_error` is `null`).
