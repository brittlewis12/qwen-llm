# Qwen4 (`qwen4exp`) Reference Tools

Reference tooling for checking Qwen4 (`qwen4exp`) runs against llama.cpp and
Hugging Face `transformers`.

Long-context pointwise agreement with llama.cpp is not expected: router
near-ties flip on last-ULP noise and cascade across layers, so compare quality
via teacher-forced NLL.

## llama.cpp Oracle Front End

`main.cpp` and `CMakeLists.txt` build `qwen4_oracle` on top of the shared
harness in `../llama_oracle.hpp`. It executes exact token IDs against the same
GGUF (default serial `n_batch = n_ubatch = 1`, F16 KV cache, flash attention
off, token cap 16,384) and writes full-vocabulary logits (`GLMREF01`), optional
named tensor captures (`GLMCAP01`), and `OUTPUT.manifest.json` (including exact
float64 `teacher_forced_nll` over all `N - 1` next-token transitions). Format
details match `scripts/reference/glm53/README.md`.

### Build

Requires a clean llama.cpp checkout pinned to `191f9b78f`:

```sh
cmake -S scripts/reference/qwen4 -B target/qwen4-oracle \
  -DLLAMA_CPP_DIR=/path/to/clean/llama.cpp -DCMAKE_BUILD_TYPE=Release
nice -n 10 cmake --build target/qwen4-oracle --target qwen4_oracle -j 4
target/qwen4-oracle/bin/qwen4_oracle --identity
```

### Run

`--backend metal` is the default; `--backend cpu` runs strictly on CPU.
`--capture-default` records `l_last` (layers `0, 1, 3, 19, 39`), `ple_rows`,
`ple_embd`, `ple_gate-1`, `ple_gated_value-1`, `ple_conv_out-1`,
`indexer_top_k` and `indexer_sel` on every QSA layer (`3, 7, ..., 39`), and
`result_norm`. `--capture-decisions` records `ffn_moe_logits`, `ffn_moe_topk`,
`ffn_moe_weights` (layers `0..39`), `indexer_score`, and `indexer_top_k` at
every step. `--steps`, `--logit-steps`, and `--batch-size N` filter capture
positions or run batched prefill while keeping per-step record shapes.

```sh
target/qwen4-oracle/bin/qwen4_oracle --capture-default \
  --tokens-file forced-ids.txt "$MODEL" out/metal_cap.bin

target/qwen4-oracle/bin/qwen4_oracle --backend cpu --capture-default \
  --tokens-file forced-ids.txt "$MODEL" out/cpu_cap.bin
```

## Capture & Logit Reporter

- `compare_captures.py` (`test_compare_captures.py`): compares a pair of
  `GLMREF01` / `GLMCAP01` runs and emits a markdown summary plus optional JSON
  (`--json`). Reports KL, top-1 agreement and regret, relative RMS,
  teacher-forced mean NLL (from sibling `.manifest.json` or consecutive logit
  rows), per-HC-stream `l_last` diffs, canonicalized QSA selections/scores
  (`indexer_top_k`, `indexer_sel`, `indexer_score`), and unordered MoE top-k
  (`ffn_moe_topk`) with router near-tie score context when `ffn_moe_logits` or
  `indexer_score` are present. Exits nonzero (`2`) only on unreadable or
  structurally mismatched inputs, never on value or selection differences.

```sh
uv run scripts/reference/qwen4/compare_captures.py REF.bin CAND.bin
uv run scripts/reference/qwen4/compare_captures.py --logits-only REF.bin CAND.bin --json out.json
uv run --no-project --with numpy --with pytest pytest scripts/reference/qwen4/test_compare_captures.py
```

## HF Semantics, Decode-Check & Corpus Tools

- `check_ple_hash.py`: verifies GGUF `qwen4exp.ple.*` metadata and oracle
  `ple_rows` captures against HF `Qwen4MoeTextNGramEmbedding` (without
  allocating the 41 GB embedding table).
- `check_tensor_map.py`: dequantizes GGUF shards with `gguf-py` and verifies
  tensor shapes and transforms against HF BF16 safetensors (local or HTTP range
  requests).
- `run_hf_forward.py`: runs HF `Qwen4MoeForCausalLM` on CPU BF16 using
  meta+mmap loading and writes oracle-compatible `GLMREF01`, `GLMCAP01`, and
  `.manifest.json` outputs.
- `analyze_hf_vs_llama.py`: reuses `compare_captures.py` to compare an HF BF16
  run against a llama.cpp GGUF run, adding a per-layer `l_last` progression
  table, NLL diff, and post-frontier QSA near-tie summary.
- `generate_decode_check_ref.py`: streams GGUF routed expert weights and
  sampled `token_embd` rows via `gguf-py` to produce F64-accumulated probe
  matvec references for decode-check tests.
- `build_forced_ids.py`: builds deterministic forced-token-id corpora and
  provenance sidecars using the hash-pinned official Qwen4 tokenizer and chat
  encoder.
