#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "transformers==5.26.0",
#     "torch",
#     "numpy",
# ]
# ///
"""Verify GGUF qwen4exp PLE hash parameters and llama.cpp ple_rows against HF qwen4_moe.

Uses HF transformers' own Qwen4MoeTextNGramEmbedding (without allocating the
41 GB embedding table) to compute:
  1. Hash parameters derived from config.json vs GGUF qwen4exp.ple.* KV metadata.
  2. Exact per-position, per-head PLE row ids on forced-id corpora vs llama.cpp
     oracle GLMCAP01 `ple_rows` captures (both full-sequence and step-by-step
     cached execution in HF, including <|endoftext|> n-gram history resets).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextNGramEmbedding,
    _build_layer_multipliers,
)


class _RecordingEmbedding(nn.Module):
    """Drop-in replacement for nn.Embedding that captures ngram_ids without a 41 GB allocation."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(1, 1, dtype=torch.float32), requires_grad=False)
        self.captured: list[torch.Tensor] = []

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        self.captured.append(indices.detach().cpu().clone())
        return torch.zeros((*indices.shape, 1), dtype=torch.float32, device=indices.device)


def build_hf_ngram_module(config_path: Path) -> tuple[Qwen4MoeConfig, Qwen4MoeTextNGramEmbedding, _RecordingEmbedding]:
    cfg = Qwen4MoeConfig.from_json_file(str(config_path))
    text_cfg = cfg.text_config
    assert text_cfg.ple_layer_ids, "config has no ple_layer_ids"
    layer_idx = text_cfg.ple_layer_ids[0] - 1
    ple_layer_index = 0

    with torch.device("meta"):
        mod = Qwen4MoeTextNGramEmbedding(text_cfg, text_cfg.ple_embed_dim, layer_idx, ple_layer_index)

    # Materialize the exact CPU buffers HF computes from config, and swap out the 41 GB table.
    mod.layer_multipliers = nn.Buffer(
        _build_layer_multipliers(mod.unigram_vocab_size, mod.ngram_size, mod.ple_layer_index, mod.seed)
    )
    mod.ngram_heads_vocab_sizes = nn.Buffer(torch.tensor(mod.head_vocab_sizes, dtype=torch.long))
    mod.ngram_heads_offsets = nn.Buffer(torch.tensor(mod.head_offsets, dtype=torch.long))
    recorder = _RecordingEmbedding()
    mod.ngram_embedding = recorder
    return cfg, mod, recorder


def read_ple_rows_from_captures(cap_path: Path) -> dict[int, tuple[int, tuple[int, int, int, int], np.ndarray]]:
    """Read all `ple_rows` records from a GLMCAP01 capture file -> {step: (layer, ne, int32_array)}."""
    dt_sizes = {0: 4, 1: 2, 26: 4}
    out: dict[int, tuple[int, tuple[int, int, int, int], np.ndarray]] = {}
    with cap_path.open("rb") as f:
        magic = f.read(8)
        if magic != b"GLMCAP01":
            raise ValueError(f"{cap_path}: bad magic {magic!r}")
        while header := f.read(16):
            if len(header) != 16:
                raise ValueError(f"{cap_path}: truncated header")
            step, raw_layer, occ, name_len = struct.unpack("<IIII", header)
            layer = -1 if raw_layer == 0xFFFFFFFF else int(raw_layer)
            name = f.read(name_len).decode("utf-8")
            (ggml_type,) = struct.unpack("<I", f.read(4))
            ne = struct.unpack("<4q", f.read(32))
            (nbytes,) = struct.unpack("<q", f.read(8))
            if name == "ple_rows":
                if ggml_type != 26:
                    raise ValueError(f"{cap_path}: ple_rows has ggml_type={ggml_type}, expected 26 (I32)")
                raw = f.read(nbytes)
                arr = np.frombuffer(raw, dtype="<i4").copy()
                if step in out:
                    raise ValueError(f"{cap_path}: duplicate ple_rows at step {step} (occ={occ})")
                out[int(step)] = (layer, ne, arr)
            else:
                if ggml_type not in dt_sizes:
                    raise ValueError(f"{cap_path}: unsupported ggml_type {ggml_type} for {name}")
                f.seek(nbytes, 1)
    return out


def read_gguf_ple_metadata(gguf_path: Path, gguf_py_dir: Path | None) -> dict[str, Any]:
    if gguf_py_dir is not None:
        sys.path.insert(0, str(gguf_py_dir))
    import gguf  # type: ignore

    reader = gguf.GGUFReader(str(gguf_path))
    keys = [
        "qwen4exp.ple.layers",
        "qwen4exp.ple.ngram_size",
        "qwen4exp.ple.heads_per_ngram",
        "qwen4exp.ple.conv_kernel",
        "qwen4exp.ple.eos_token_id",
        "qwen4exp.ple.image_token_id",
        "qwen4exp.embedding_length_per_layer_input",
        "qwen4exp.ple.layer_multipliers",
        "qwen4exp.ple.head_offsets",
        "qwen4exp.ple.head_vocab_sizes",
    ]
    result: dict[str, Any] = {}
    for k in keys:
        field = reader.fields.get(k)
        if field is None:
            result[k] = None
            continue
        val = field.contents()
        if isinstance(val, np.ndarray):
            result[k] = [int(x) for x in val.tolist()]
        elif isinstance(val, list):
            result[k] = [int(x) for x in val]
        else:
            result[k] = int(val)
    return result


def load_token_ids(path: Path) -> list[int]:
    return [int(tok) for tok in path.read_text(encoding="utf-8").split()]


def run_hf_ple_ids(
    cfg: Qwen4MoeConfig,
    mod: Qwen4MoeTextNGramEmbedding,
    recorder: _RecordingEmbedding,
    token_ids: list[int],
    check_cached_stepwise: bool = True,
) -> tuple[np.ndarray, bool]:
    ids_tensor = torch.tensor([token_ids], dtype=torch.long)
    recorder.captured.clear()
    with torch.no_grad():
        mod(ids_tensor, cache=None)
    assert len(recorder.captured) == 1
    full_ids = recorder.captured[0][0].numpy()  # (seq_len, ngram_heads)

    stepwise_ok = True
    if check_cached_stepwise:
        cache = DynamicCache(config=cfg.text_config)
        step_rows = []
        with torch.no_grad():
            for t in range(len(token_ids)):
                recorder.captured.clear()
                mod(ids_tensor[:, t : t + 1], cache=cache)
                step_rows.append(recorder.captured[0][0, 0].numpy())
        step_ids = np.stack(step_rows, axis=0)
        stepwise_ok = bool(np.array_equal(full_ids, step_ids))
    return full_ids, stepwise_ok


def compare_metadata(cfg: Qwen4MoeConfig, mod: Qwen4MoeTextNGramEmbedding, gguf_meta: dict[str, Any]) -> dict[str, Any]:
    tc = cfg.text_config
    expected = {
        "qwen4exp.ple.layers": [i - 1 for i in tc.ple_layer_ids],
        "qwen4exp.ple.ngram_size": int(tc.ngram_size),
        "qwen4exp.ple.heads_per_ngram": int(tc.heads_per_ngram),
        "qwen4exp.ple.conv_kernel": int(tc.ple_conv_kernel_size),
        "qwen4exp.ple.eos_token_id": int(mod.eos_token_id),
        "qwen4exp.ple.image_token_id": int(cfg.image_token_id),
        "qwen4exp.embedding_length_per_layer_input": int(tc.ple_embed_dim // mod.ngram_heads),
        "qwen4exp.ple.layer_multipliers": [int(x) for x in mod.layer_multipliers.tolist()],
        "qwen4exp.ple.head_offsets": [int(x) for x in mod.ngram_heads_offsets.tolist()],
        "qwen4exp.ple.head_vocab_sizes": [int(x) for x in mod.ngram_heads_vocab_sizes.tolist()],
    }
    divisor = tc.make_ngram_vocab_size_divisible_by
    padded_vocab = math.ceil(mod.total_vocab_size / divisor) * divisor

    checks = {}
    all_match = True
    for k, exp in expected.items():
        got = gguf_meta.get(k)
        ok = got == exp
        if not ok:
            all_match = False
        checks[k] = {"match": ok, "hf": exp, "gguf": got}

    return {
        "all_match": all_match,
        "hf_total_vocab_size": int(mod.total_vocab_size),
        "hf_padded_vocab_size": int(padded_vocab),
        "checks": checks,
    }


def compare_corpus(
    name: str,
    ids_path: Path,
    cap_path: Path,
    sidecar_path: Path | None,
    cfg: Qwen4MoeConfig,
    mod: Qwen4MoeTextNGramEmbedding,
    recorder: _RecordingEmbedding,
    check_stepwise: bool,
) -> dict[str, Any]:
    token_ids = load_token_ids(ids_path)
    hf_rows, stepwise_ok = run_hf_ple_ids(cfg, mod, recorder, token_ids, check_cached_stepwise=check_stepwise)
    cap_rows = read_ple_rows_from_captures(cap_path)

    expected_layer = cfg.text_config.ple_layer_ids[0] - 1
    mismatches: list[dict[str, Any]] = []
    checked_steps = sorted(cap_rows.keys())
    eos_positions = [i for i, tid in enumerate(token_ids) if tid == mod.eos_token_id]

    for step in checked_steps:
        layer, ne, llama_arr = cap_rows[step]
        hf_arr = hf_rows[step]
        if layer not in (-1, expected_layer):
            mismatches.append({"step": step, "reason": f"layer {layer} not in (-1, {expected_layer})"})
            continue
        if llama_arr.shape != hf_arr.shape:
            mismatches.append(
                {"step": step, "reason": f"shape {llama_arr.shape} (ne={ne}) != hf {hf_arr.shape}"}
            )
            continue
        diff_heads = np.flatnonzero(llama_arr.astype(np.int64) != hf_arr.astype(np.int64))
        if diff_heads.size > 0:
            mismatches.append(
                {
                    "step": step,
                    "token_id": token_ids[step],
                    "diff_heads": [
                        {
                            "head": int(h),
                            "hf": int(hf_arr[h]),
                            "llama": int(llama_arr[h]),
                        }
                        for h in diff_heads.tolist()
                    ],
                }
            )

    eos_window_checked: list[dict[str, Any]] = []
    for pos in eos_positions:
        for p in (pos - 1, pos, pos + 1, pos + 2):
            if 0 <= p < len(token_ids) and p in cap_rows:
                _, _, la = cap_rows[p]
                ha = hf_rows[p]
                eos_window_checked.append(
                    {
                        "step": p,
                        "token_id": token_ids[p],
                        "exact_match": bool(np.array_equal(la.astype(np.int64), ha.astype(np.int64))),
                        "head0_bigram": int(ha[0]),
                        "head8_trigram": int(ha[8]),
                    }
                )

    sidecar_info = None
    if sidecar_path is not None and sidecar_path.is_file():
        sc = json.loads(sidecar_path.read_text(encoding="utf-8"))
        sidecar_info = sc.get("notable_positions")

    return {
        "corpus": name,
        "token_count": len(token_ids),
        "captured_steps": len(checked_steps),
        "step_range": [checked_steps[0], checked_steps[-1]] if checked_steps else [],
        "hf_prefill_vs_cached_stepwise_exact": stepwise_ok if check_stepwise else None,
        "exact_matches": len(checked_steps) - len(mismatches),
        "mismatches_count": len(mismatches),
        "mismatches_sample": mismatches[:10],
        "eos_positions_in_corpus": eos_positions,
        "eos_window_checked": eos_window_checked,
        "sidecar_notable_positions": sidecar_info,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify PLE hash params and row ids against HF qwen4_moe.")
    parser.add_argument("--hf-config", type=Path, required=True, help="Path to HF config.json")
    parser.add_argument("--gguf", type=Path, required=True, help="Path to GGUF shard 1")
    parser.add_argument("--gguf-py", type=Path, default=None, help="Path to gguf-py directory")
    parser.add_argument(
        "--corpus",
        action="append",
        default=[],
        help="Corpus spec: NAME:IDS_TXT:CAPTURES_FILE[:SIDECAR_JSON]",
    )
    parser.add_argument("--skip-stepwise", action="store_true", help="Skip HF cached step-by-step verification")
    parser.add_argument("--json-out", type=Path, default=None, help="Write JSON report to path")
    args = parser.parse_args()

    cfg, mod, recorder = build_hf_ngram_module(args.hf_config)
    gguf_meta = read_gguf_ple_metadata(args.gguf, args.gguf_py)
    meta_report = compare_metadata(cfg, mod, gguf_meta)

    corpora_reports = []
    for spec in args.corpus:
        parts = spec.split(":")
        if len(parts) not in (3, 4):
            raise ValueError(f"Invalid --corpus spec {spec!r}; expected NAME:IDS:CAP[:SIDECAR]")
        cname, ids_p, cap_p = parts[0], Path(parts[1]), Path(parts[2])
        sc_p = Path(parts[3]) if len(parts) == 4 and parts[3] else None
        do_stepwise = not args.skip_stepwise
        corpora_reports.append(
            compare_corpus(cname, ids_p, cap_p, sc_p, cfg, mod, recorder, check_stepwise=do_stepwise)
        )

    report = {
        "metadata": meta_report,
        "corpora": corpora_reports,
    }

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Concise stdout summary
    print(f"Metadata match: {meta_report['all_match']} (padded_vocab={meta_report['hf_padded_vocab_size']})")
    for k, v in meta_report["checks"].items():
        status = "OK" if v["match"] else "MISMATCH"
        print(f"  [{status}] {k}")
        if not v["match"]:
            print(f"      hf  : {v['hf']}")
            print(f"      gguf: {v['gguf']}")

    all_ok = meta_report["all_match"]
    for cr in corpora_reports:
        ok = cr["mismatches_count"] == 0 and (cr["hf_prefill_vs_cached_stepwise_exact"] is not False)
        if not ok:
            all_ok = False
        print(
            f"Corpus {cr['corpus']}: {cr['exact_matches']}/{cr['captured_steps']} steps exact "
            f"(tokens={cr['token_count']}, eos@{cr['eos_positions_in_corpus']}, "
            f"hf_stepwise_exact={cr['hf_prefill_vs_cached_stepwise_exact']})"
        )
        if cr["eos_window_checked"]:
            for ew in cr["eos_window_checked"]:
                print(
                    f"    eos-window step={ew['step']} tok={ew['token_id']} exact={ew['exact_match']} "
                    f"h0={ew['head0_bigram']} h8={ew['head8_trigram']}"
                )
        if cr["mismatches_sample"]:
            print(f"    MISMATCHES: {cr['mismatches_sample'][:3]}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
