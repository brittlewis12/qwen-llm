#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Strict comparison tool for Qwen4 / GLM same-artifact oracle outputs.

Compares a reference run and a candidate run written in GLMREF01 (logits) and
GLMCAP01 (named graph tensor captures) formats:

- Structural checks (always fatal): matching vocab, token count, token IDs,
  strictly matching capture record keys (step, layer, occurrence, name),
  matching shapes and compatible dtypes, finite floats (except 0.0 / -inf
  selection masks).
- Logits: full-vocabulary KL(ref || cand), worst-row and percentile absolute
  logit errors (both per-row max and all-entry), relative RMS error, top-1
  agreement, reference margin at every disagreement, and reference-logit regret
  of the candidate's argmax choice.
- Captures: max abs and relative RMS error per record (with per-HC-stream
  breakdown for l_last), exact ordered comparison for integer records (such as
  ple_rows), exact unordered set comparison for indexer_top_k, and exact
  selected-cell comparison for indexer_sel masks.

Usage:
  uv run scripts/reference/qwen4/compare_captures.py REF.bin CAND.bin
  uv run scripts/reference/qwen4/compare_captures.py --logits-only REF.bin CAND.bin
  uv run scripts/reference/qwen4/compare_captures.py REF.bin CAND.bin --gate scripts/reference/qwen4/p1-bounds.json
  uv run scripts/reference/qwen4/compare_captures.py REF.bin CAND.bin --gate BOUNDS.json \
      --ref-scores REF_SCORES.captures --cand-scores CAND_SCORES.captures --json out.json
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DTYPES: dict[int, np.dtype] = {
    0: np.dtype("<f4"),  # GGML_TYPE_F32
    1: np.dtype("<f2"),  # GGML_TYPE_F16
    26: np.dtype("<i4"),  # GGML_TYPE_I32
}
DTYPE_NAMES: dict[int, str] = {0: "F32", 1: "F16", 26: "I32"}


class ComparisonError(RuntimeError):
    """Raised on missing, extra, truncated, or structurally mismatched records."""


@dataclass(frozen=True)
class CaptureRecord:
    step: int
    layer: int  # -1 for unlayered records (0xffffffff in file)
    occurrence: int
    name: str
    ggml_type: int
    ne: tuple[int, int, int, int]
    data: np.ndarray

    @property
    def key(self) -> tuple[int, int, int, str]:
        return (self.step, self.layer, self.occurrence, self.name)


def _read_exact(f, n: int, what: str, path: Path) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise ComparisonError(f"{path}: truncated {what}: wanted {n} bytes, got {len(data)}")
    return data


def read_logits(path: Path) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Read a GLMREF01 logits file -> (vocab, positions[count], tokens[count], logits[count, vocab] f32).

    Accepts both contiguous (0..count-1) and filtered step sets as long as
    recorded positions are strictly increasing.
    """
    if not path.is_file():
        raise ComparisonError(f"missing logits file: {path}")
    file_size = path.stat().st_size
    with path.open("rb") as f:
        magic = _read_exact(f, 8, "magic", path)
        if magic != b"GLMREF01":
            raise ComparisonError(f"{path}: expected magic GLMREF01, got {magic!r}")
        vocab, count = struct.unpack("<II", _read_exact(f, 8, "header", path))
        if vocab == 0 or count == 0:
            raise ComparisonError(f"{path}: empty logits file (vocab={vocab}, count={count})")
        row_bytes = 8 + 4 * vocab
        expected_size = 16 + count * row_bytes
        if file_size != expected_size:
            raise ComparisonError(
                f"{path}: file size {file_size} does not match expected {expected_size} "
                f"(vocab={vocab}, count={count})"
            )
        positions = np.empty(count, dtype=np.uint32)
        tokens = np.empty(count, dtype=np.uint32)
        logits = np.empty((count, vocab), dtype=np.float32)
        prev_pos = -1
        for i in range(count):
            pos, token = struct.unpack("<II", _read_exact(f, 8, f"row {i} header", path))
            if int(pos) <= prev_pos:
                raise ComparisonError(
                    f"{path}: row {i} has non-increasing position {pos} after {prev_pos}"
                )
            prev_pos = int(pos)
            positions[i] = pos
            tokens[i] = token
            row = np.frombuffer(_read_exact(f, 4 * vocab, f"row {i} logits", path), dtype="<f4")
            if not np.all(np.isfinite(row)):
                raise ComparisonError(f"{path}: non-finite logits at position {pos}")
            logits[i] = row
    return vocab, positions, tokens, logits


def read_captures(path: Path) -> dict[tuple[int, int, int, str], CaptureRecord]:
    """Read a GLMCAP01 capture file strictly into a keyed dictionary."""
    if not path.is_file():
        raise ComparisonError(f"missing capture file: {path}")
    records: dict[tuple[int, int, int, str], CaptureRecord] = {}
    with path.open("rb") as f:
        magic = _read_exact(f, 8, "magic", path)
        if magic != b"GLMCAP01":
            raise ComparisonError(f"{path}: expected magic GLMCAP01, got {magic!r}")
        while header := f.read(16):
            if len(header) != 16:
                raise ComparisonError(f"{path}: truncated record header ({len(header)} bytes)")
            step, raw_layer, occurrence, name_len = struct.unpack("<IIII", header)
            layer = -1 if raw_layer == 0xFFFFFFFF else int(raw_layer)
            name = _read_exact(f, name_len, "name", path).decode("utf-8")
            (ggml_type,) = struct.unpack("<I", _read_exact(f, 4, "ggml_type", path))
            ne = struct.unpack("<4q", _read_exact(f, 32, "shape", path))
            (nbytes,) = struct.unpack("<q", _read_exact(f, 8, "nbytes", path))
            if ggml_type not in DTYPES:
                raise ComparisonError(f"{path}: {name}: unsupported ggml_type {ggml_type}")
            if any(d <= 0 for d in ne):
                raise ComparisonError(f"{path}: {name}: non-positive dimension {ne}")
            dtype = DTYPES[ggml_type]
            expected_bytes = int(np.prod(ne, dtype=np.int64)) * dtype.itemsize
            if nbytes != expected_bytes:
                raise ComparisonError(
                    f"{path}: {name} step={step} layer={layer}: nbytes={nbytes} != expected {expected_bytes} for shape {ne}"
                )
            raw = _read_exact(f, nbytes, f"{name} payload", path)
            arr = np.frombuffer(raw, dtype=dtype).copy()
            rec = CaptureRecord(
                step=int(step),
                layer=layer,
                occurrence=int(occurrence),
                name=name,
                ggml_type=int(ggml_type),
                ne=ne,
                data=arr,
            )
            if rec.key in records:
                raise ComparisonError(f"{path}: duplicate capture record {rec.key}")
            records[rec.key] = rec
    return records


def _log_softmax_f64(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def _rel_rms(ref: np.ndarray, cand: np.ndarray) -> tuple[float, float]:
    ref64 = ref.astype(np.float64, copy=False)
    cand64 = cand.astype(np.float64, copy=False)
    diff = cand64 - ref64
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    diff_norm = float(np.linalg.norm(diff))
    ref_norm = float(np.linalg.norm(ref64))
    if ref_norm == 0.0:
        rel_rms = 0.0 if diff_norm == 0.0 else float("inf")
    else:
        rel_rms = diff_norm / ref_norm
    return max_abs, rel_rms


def compare_logits(ref_path: Path, cand_path: Path) -> dict[str, Any]:
    ref_vocab, ref_positions, ref_tokens, ref_logits = read_logits(ref_path)
    cand_vocab, cand_positions, cand_tokens, cand_logits = read_logits(cand_path)
    if ref_vocab != cand_vocab:
        raise ComparisonError(f"vocab mismatch: ref={ref_vocab} cand={cand_vocab}")
    if len(ref_positions) != len(cand_positions) or not np.array_equal(ref_positions, cand_positions):
        ref_set = set(int(x) for x in ref_positions.tolist())
        cand_set = set(int(x) for x in cand_positions.tolist())
        missing = sorted(ref_set - cand_set)
        extra = sorted(cand_set - ref_set)
        raise ComparisonError(
            f"logit step-set mismatch: ref_count={len(ref_positions)} cand_count={len(cand_positions)} "
            f"missing_from_cand={missing[:10]} extra_in_cand={extra[:10]}"
        )
    if not np.array_equal(ref_tokens, cand_tokens):
        mismatches = np.flatnonzero(ref_tokens != cand_tokens)
        idx = int(mismatches[0])
        raise ComparisonError(
            f"token ID mismatch at position {int(ref_positions[idx])}: "
            f"ref={int(ref_tokens[idx])} cand={int(cand_tokens[idx])}"
        )

    count = len(ref_tokens)
    per_pos: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []
    kl_vals = np.empty(count, dtype=np.float64)
    row_max_abs = np.empty(count, dtype=np.float64)
    row_rel_rms = np.empty(count, dtype=np.float64)
    regret_vals = np.empty(count, dtype=np.float64)
    abs_diffs_all = np.empty((count, ref_vocab), dtype=np.float32)

    for i in range(count):
        step = int(ref_positions[i])
        r = ref_logits[i].astype(np.float64)
        c = cand_logits[i].astype(np.float64)
        diff = np.abs(c - r)
        abs_diffs_all[i] = diff.astype(np.float32)

        max_abs, rel_rms = _rel_rms(r, c)
        p = _log_softmax_f64(r)
        q = _log_softmax_f64(c)
        kl = float(np.sum(np.exp(p) * (p - q)))
        if kl < 0.0 and kl > -1e-12:
            kl = 0.0

        ref_top1 = int(np.argmax(r))
        cand_top1 = int(np.argmax(c))
        # Reference margin: ref[top1] - ref[top2].
        top2 = np.partition(r, -2)[-2:]
        ref_margin = float(top2[1] - top2[0])
        regret = float(r[ref_top1] - r[cand_top1])

        kl_vals[i] = kl
        row_max_abs[i] = max_abs
        row_rel_rms[i] = rel_rms
        regret_vals[i] = regret

        entry = {
            "step": step,
            "token_id": int(ref_tokens[i]),
            "kl": kl,
            "max_abs": max_abs,
            "rel_rms": rel_rms,
            "ref_top1": ref_top1,
            "cand_top1": cand_top1,
            "top1_agree": ref_top1 == cand_top1,
            "ref_margin": ref_margin,
            "regret": regret,
        }
        per_pos.append(entry)
        if ref_top1 != cand_top1:
            cand_top2 = np.partition(c, -2)[-2:]
            cand_margin = float(cand_top2[1] - cand_top2[0])
            disagreements.append(
                {
                    "step": step,
                    "token_id": int(ref_tokens[i]),
                    "ref_top1": ref_top1,
                    "cand_top1": cand_top1,
                    "ref_margin": ref_margin,
                    "cand_margin": cand_margin,
                    "regret": regret,
                    "max_abs": max_abs,
                    "kl": kl,
                }
            )

    flat_abs = abs_diffs_all.ravel()
    agree_count = count - len(disagreements)
    worst_kl_step = int(ref_positions[int(np.argmax(kl_vals))])
    worst_abs_step = int(ref_positions[int(np.argmax(row_max_abs))])
    worst_rms_step = int(ref_positions[int(np.argmax(row_rel_rms))])

    return {
        "vocab": ref_vocab,
        "count": count,
        "positions": [int(x) for x in ref_positions.tolist()],
        "kl": {
            "max": float(np.max(kl_vals)),
            "mean": float(np.mean(kl_vals)),
            "p50": float(np.percentile(kl_vals, 50)),
            "p95": float(np.percentile(kl_vals, 95)),
            "p99": float(np.percentile(kl_vals, 99)),
            "worst_step": worst_kl_step,
        },
        "row_max_abs": {
            "max": float(np.max(row_max_abs)),
            "mean": float(np.mean(row_max_abs)),
            "p50": float(np.percentile(row_max_abs, 50)),
            "p95": float(np.percentile(row_max_abs, 95)),
            "p99": float(np.percentile(row_max_abs, 99)),
            "worst_step": worst_abs_step,
        },
        "entry_abs": {
            "p50": float(np.percentile(flat_abs, 50)),
            "p95": float(np.percentile(flat_abs, 95)),
            "p99": float(np.percentile(flat_abs, 99)),
            "p999": float(np.percentile(flat_abs, 99.9)),
            "max": float(np.max(flat_abs)),
        },
        "rel_rms": {
            "max": float(np.max(row_rel_rms)),
            "mean": float(np.mean(row_rel_rms)),
            "p50": float(np.percentile(row_rel_rms, 50)),
            "p95": float(np.percentile(row_rel_rms, 95)),
            "p99": float(np.percentile(row_rel_rms, 99)),
            "worst_step": worst_rms_step,
        },
        "top1": {
            "agree": agree_count,
            "total": count,
            "rate": agree_count / count,
            "disagreements": disagreements,
        },
        "regret": {
            "max": float(np.max(regret_vals)),
            "mean": float(np.mean(regret_vals)),
            "sum": float(np.sum(regret_vals)),
        },
        "per_position": per_pos,
    }


def _format_key(key: tuple[int, int, int, str]) -> str:
    step, layer, occ, name = key
    lname = f"{name}-{layer}" if layer >= 0 else name
    return f"(step={step}, {lname}, occ={occ})"


def _compare_capture_pair(ref: CaptureRecord, cand: CaptureRecord) -> dict[str, Any]:
    if ref.ne != cand.ne:
        raise ComparisonError(
            f"shape mismatch at {_format_key(ref.key)}: ref={ref.ne} cand={cand.ne}"
        )
    if ref.ggml_type != cand.ggml_type:
        raise ComparisonError(
            f"dtype mismatch at {_format_key(ref.key)}: "
            f"ref={DTYPE_NAMES[ref.ggml_type]} cand={DTYPE_NAMES[cand.ggml_type]}"
        )

    base_entry: dict[str, Any] = {
        "step": ref.step,
        "layer": ref.layer,
        "occurrence": ref.occurrence,
        "name": ref.name,
        "dtype": DTYPE_NAMES[ref.ggml_type],
        "ne": list(ref.ne),
    }

    # Unordered integer set: indexer_top_k
    if ref.name == "indexer_top_k":
        if ref.ggml_type != 26:
            raise ComparisonError(f"{_format_key(ref.key)}: expected I32 for indexer_top_k")
        r_sorted = np.sort(ref.data)
        c_sorted = np.sort(cand.data)
        exact = bool(np.array_equal(r_sorted, c_sorted))
        r_set = set(int(x) for x in ref.data.tolist())
        c_set = set(int(x) for x in cand.data.tolist())
        missing = sorted(r_set - c_set)
        extra = sorted(c_set - r_set)
        base_entry.update(
            {
                "kind": "unordered_int_set",
                "exact_match": exact,
                "count": int(ref.data.size),
                "missing_count": len(missing),
                "extra_count": len(extra),
                "missing_sample": missing[:8],
                "extra_sample": extra[:8],
            }
        )
        return base_entry

    # Selection mask / indices: indexer_sel
    if ref.name == "indexer_sel":
        if ref.ggml_type in (0, 1):
            r64 = ref.data.astype(np.float64)
            c64 = cand.data.astype(np.float64)
            r_valid = np.all((r64 == 0.0) | np.isneginf(r64))
            c_valid = np.all((c64 == 0.0) | np.isneginf(c64))
            if not r_valid or not c_valid:
                raise ComparisonError(
                    f"{_format_key(ref.key)}: indexer_sel mask must contain only 0.0 and -inf"
                )
            r_sel = set(int(i) for i in np.flatnonzero(r64 == 0.0).tolist())
            c_sel = set(int(i) for i in np.flatnonzero(c64 == 0.0).tolist())
            missing = sorted(r_sel - c_sel)
            extra = sorted(c_sel - r_sel)
            exact = (len(missing) == 0 and len(extra) == 0)
            base_entry.update(
                {
                    "kind": "selection_mask",
                    "exact_match": exact,
                    "ref_selected": len(r_sel),
                    "cand_selected": len(c_sel),
                    "missing_count": len(missing),
                    "extra_count": len(extra),
                    "missing_sample": missing[:8],
                    "extra_sample": extra[:8],
                }
            )
            return base_entry
        if ref.ggml_type == 26:
            r_sorted = np.sort(ref.data)
            c_sorted = np.sort(cand.data)
            exact = bool(np.array_equal(r_sorted, c_sorted))
            r_set = set(int(x) for x in ref.data.tolist())
            c_set = set(int(x) for x in cand.data.tolist())
            missing = sorted(r_set - c_set)
            extra = sorted(c_set - r_set)
            base_entry.update(
                {
                    "kind": "unordered_int_set",
                    "exact_match": exact,
                    "count": int(ref.data.size),
                    "missing_count": len(missing),
                    "extra_count": len(extra),
                    "missing_sample": missing[:8],
                    "extra_sample": extra[:8],
                }
            )
            return base_entry

    # Ordered integer records (e.g., ple_rows)
    if ref.ggml_type == 26:
        diff_idx = np.flatnonzero(ref.data != cand.data)
        exact = diff_idx.size == 0
        first_mismatch = None
        if not exact:
            j = int(diff_idx[0])
            first_mismatch = {"index": j, "ref": int(ref.data[j]), "cand": int(cand.data[j])}
        base_entry.update(
            {
                "kind": "ordered_int",
                "exact_match": exact,
                "total": int(ref.data.size),
                "mismatches": int(diff_idx.size),
                "first_mismatch": first_mismatch,
            }
        )
        return base_entry

    # Float records
    if not np.all(np.isfinite(ref.data)):
        raise ComparisonError(f"{_format_key(ref.key)}: non-finite values in reference capture")
    if not np.all(np.isfinite(cand.data)):
        raise ComparisonError(f"{_format_key(ref.key)}: non-finite values in candidate capture")

    max_abs, rel_rms = _rel_rms(ref.data, cand.data)
    base_entry.update(
        {
            "kind": "float",
            "max_abs": max_abs,
            "rel_rms": rel_rms,
        }
    )

    # Per-HC-stream breakdown for l_last: ggml ne=[n_embd, hc, 1, 1] -> row-major (hc, n_embd)
    if ref.name == "l_last" and ref.ne[1] > 1 and ref.ne[2] == 1 and ref.ne[3] == 1:
        hc = int(ref.ne[1])
        width = int(ref.ne[0])
        r_streams = ref.data.reshape(hc, width)
        c_streams = cand.data.reshape(hc, width)
        streams = []
        for s in range(hc):
            s_max_abs, s_rel_rms = _rel_rms(r_streams[s], c_streams[s])
            streams.append({"stream": s, "max_abs": s_max_abs, "rel_rms": s_rel_rms})
        base_entry["hc_streams"] = streams

    return base_entry


def _annotate_topk_scores(
    ref_blocks: np.ndarray,
    cand_blocks: np.ndarray,
    scores_arr: np.ndarray,
) -> dict[str, Any]:
    """Summarize reference indexer_score values around a top-k selection disagreement."""
    scores = scores_arr.astype(np.float64)
    n_pool = scores.size
    r_set = {int(b) for b in ref_blocks.tolist() if 0 <= int(b) < n_pool}
    c_set = {int(b) for b in cand_blocks.tolist() if 0 <= int(b) < n_pool}
    finite_mask = np.isfinite(scores)
    visible_indices = {int(i) for i in np.flatnonzero(finite_mask).tolist()}
    ref_visible = sorted(r_set & visible_indices)
    unselected_visible = sorted(visible_indices - r_set)

    missing = sorted(r_set - c_set)
    extra = sorted(c_set - r_set)

    ref_min_sel = float(min(scores[b] for b in ref_visible)) if ref_visible else float("nan")
    ref_max_unsel = (
        float(max(scores[b] for b in unselected_visible)) if unselected_visible else float("-inf")
    )
    cutoff_margin = (
        float(ref_min_sel - ref_max_unsel)
        if math.isfinite(ref_min_sel) and math.isfinite(ref_max_unsel)
        else float("nan")
    )

    missing_scores = [{"block": b, "ref_score": float(scores[b])} for b in missing]
    extra_scores = [{"block": b, "ref_score": float(scores[b])} for b in extra]
    missing_finite = [float(scores[b]) for b in missing if math.isfinite(scores[b])]
    extra_finite = [float(scores[b]) for b in extra if math.isfinite(scores[b])]
    max_swap_gap = (
        float(max(missing_finite) - min(extra_finite))
        if missing_finite and extra_finite
        else float("nan")
    )
    return {
        "visible_pools": len(visible_indices),
        "ref_min_selected_score": ref_min_sel,
        "ref_max_unselected_score": ref_max_unsel,
        "ref_cutoff_margin": cutoff_margin,
        "max_swap_score_gap": max_swap_gap,
        "missing_block_scores": missing_scores[:12],
        "extra_block_scores": extra_scores[:12],
    }


def compare_capture_files(
    ref_cap_path: Path,
    cand_cap_path: Path,
    ref_scores_path: Path | None = None,
) -> dict[str, Any]:
    ref_records = read_captures(ref_cap_path)
    cand_records = read_captures(cand_cap_path)
    score_records: dict[tuple[int, int, int, str], CaptureRecord] = {}
    if ref_scores_path is not None:
        score_records = read_captures(ref_scores_path)
    else:
        for k, rec in ref_records.items():
            if rec.name == "indexer_score":
                score_records[k] = rec

    ref_keys = set(ref_records.keys())
    cand_keys = set(cand_records.keys())
    missing = sorted(ref_keys - cand_keys)
    extra = sorted(cand_keys - ref_keys)
    if missing or extra:
        parts = []
        if missing:
            sample = ", ".join(_format_key(k) for k in missing[:10])
            parts.append(f"{len(missing)} missing from candidate (e.g. {sample})")
        if extra:
            sample = ", ".join(_format_key(k) for k in extra[:10])
            parts.append(f"{len(extra)} unexpected in candidate (e.g. {sample})")
        raise ComparisonError("capture record mismatch: " + "; ".join(parts))

    per_record: list[dict[str, Any]] = []
    selection_disagreements: list[dict[str, Any]] = []
    # Group summaries by (name, layer, occurrence) across all steps
    groups: dict[tuple[str, int, int], list[dict[str, Any]]] = {}

    for key in sorted(ref_keys):
        res = _compare_capture_pair(ref_records[key], cand_records[key])
        if res["name"] in ("indexer_top_k", "indexer_sel") and not res["exact_match"]:
            skey = (res["step"], res["layer"], res["occurrence"], "indexer_score")
            if res["name"] == "indexer_top_k" and skey in score_records:
                res["ref_score_context"] = _annotate_topk_scores(
                    ref_records[key].data,
                    cand_records[key].data,
                    score_records[skey].data,
                )
            selection_disagreements.append(res)
        per_record.append(res)
        gkey = (res["name"], res["layer"], res["occurrence"])
        groups.setdefault(gkey, []).append(res)

    summary_groups: list[dict[str, Any]] = []
    exact_failures = 0
    for (name, layer, occ), items in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        kind = items[0]["kind"]
        dtype = items[0]["dtype"]
        shapes = sorted({tuple(it["ne"]) for it in items})
        gentry: dict[str, Any] = {
            "name": name,
            "layer": layer,
            "occurrence": occ,
            "kind": kind,
            "dtype": dtype,
            "steps": len(items),
            "shapes": [list(s) for s in shapes],
        }
        if kind == "float":
            max_abs_vals = [it["max_abs"] for it in items]
            rel_rms_vals = [it["rel_rms"] for it in items]
            worst_abs_item = max(items, key=lambda it: it["max_abs"])
            worst_rms_item = max(items, key=lambda it: it["rel_rms"])
            gentry.update(
                {
                    "max_abs_max": float(max(max_abs_vals)),
                    "max_abs_mean": float(np.mean(max_abs_vals)),
                    "max_abs_worst_step": worst_abs_item["step"],
                    "rel_rms_max": float(max(rel_rms_vals)),
                    "rel_rms_mean": float(np.mean(rel_rms_vals)),
                    "rel_rms_worst_step": worst_rms_item["step"],
                }
            )
            if "hc_streams" in items[0]:
                hc = len(items[0]["hc_streams"])
                stream_summary = []
                for s in range(hc):
                    s_abs = [it["hc_streams"][s]["max_abs"] for it in items]
                    s_rms = [it["hc_streams"][s]["rel_rms"] for it in items]
                    stream_summary.append(
                        {
                            "stream": s,
                            "max_abs_max": float(max(s_abs)),
                            "rel_rms_max": float(max(s_rms)),
                            "rel_rms_mean": float(np.mean(s_rms)),
                        }
                    )
                gentry["hc_streams"] = stream_summary
        else:
            matches = sum(1 for it in items if it["exact_match"])
            mismatched_steps = [it["step"] for it in items if not it["exact_match"]]
            exact_failures += len(mismatched_steps)
            gentry.update(
                {
                    "exact_matches": matches,
                    "total_steps": len(items),
                    "mismatched_steps": mismatched_steps,
                }
            )
        summary_groups.append(gentry)

    return {
        "total_records": len(per_record),
        "exact_record_failures": exact_failures,
        "selection_disagreements": selection_disagreements,
        "groups": summary_groups,
        "per_record": per_record,
    }


def _make_criterion(
    name: str,
    passed: bool,
    value: float | int,
    bound: float | int,
    worst_offender: dict[str, Any],
    detail: str = "",
    exact_violation: bool = False,
) -> dict[str, Any]:
    if exact_violation:
        ratio: float | None = None
    elif bound == 0:
        ratio = 0.0 if value == 0 else None
        if value != 0:
            exact_violation = True
    else:
        ratio = float(value) / float(bound)
    return {
        "name": name,
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "value": value,
        "bound": bound,
        "ratio": ratio,
        "exact_violation": exact_violation,
        "worst_offender": worst_offender,
        "detail": detail,
    }


def _evaluate_qsa_gate(
    ref_records: dict[tuple[int, int, int, str], CaptureRecord],
    cand_records: dict[tuple[int, int, int, str], CaptureRecord],
    ref_score_records: dict[tuple[int, int, int, str], CaptureRecord],
    cand_score_records: dict[tuple[int, int, int, str], CaptureRecord],
    qsa_cfg: dict[str, Any],
) -> dict[str, Any]:
    k_blocks = int(qsa_cfg["k_blocks"])
    compress_ratio = int(qsa_cfg.get("compress_ratio", 4))
    delta_mult = float(qsa_cfg["delta_multiplier"])
    exact_ties_allowed = bool(qsa_cfg.get("exact_ties_allowed", True))

    topk_keys = sorted(k for k in ref_records if k[3] == "indexer_top_k")
    sel_keys = sorted(k for k in ref_records if k[3] == "indexer_sel")
    if not topk_keys and not sel_keys:
        return _make_criterion(
            "qsa_selection",
            passed=False,
            value=1,
            bound=0,
            worst_offender={"record": "indexer_top_k/indexer_sel"},
            detail="missing required QSA selection records",
            exact_violation=True,
        )

    agreeing_positions: list[tuple[int, int, int]] = []
    swapped_positions: list[tuple[int, int, int, set[int], set[int]]] = []
    tail_failures: list[dict[str, Any]] = []

    topk_by_pos: dict[tuple[int, int, int], tuple[set[int], set[int]]] = {}
    for key in topk_keys:
        step, layer, occ, _ = key
        r_set = {int(x) for x in ref_records[key].data.tolist()}
        c_set = {int(x) for x in cand_records[key].data.tolist()}
        missing = r_set - c_set
        extra = c_set - r_set
        topk_by_pos[(step, layer, occ)] = (missing, extra)
        if not missing and not extra:
            agreeing_positions.append((step, layer, occ))
        else:
            swapped_positions.append((step, layer, occ, missing, extra))

    # Always verify indexer_sel consistency (catches tail-block off-by-one unconditionally).
    for key in sel_keys:
        step, layer, occ, _ = key
        r_rec = ref_records[key]
        c_rec = cand_records[key]
        if r_rec.ggml_type in (0, 1):
            r_cells = {int(i) for i in np.flatnonzero(r_rec.data == 0.0).tolist()}
            c_cells = {int(i) for i in np.flatnonzero(c_rec.data == 0.0).tolist()}
        else:
            r_cells = {int(x) for x in r_rec.data.tolist()}
            c_cells = {int(x) for x in c_rec.data.tolist()}
        actual_drop = r_cells - c_cells
        actual_add = c_cells - r_cells
        if (step, layer, occ) in topk_by_pos:
            missing, extra = topk_by_pos[(step, layer, occ)]
            exp_drop = {compress_ratio * b + r for b in missing for r in range(compress_ratio)}
            exp_add = {compress_ratio * b + r for b in extra for r in range(compress_ratio)}
            if actual_drop != exp_drop or actual_add != exp_add:
                unexpected = sorted((actual_drop ^ exp_drop) | (actual_add ^ exp_add))
                tail_failures.append(
                    {
                        "step": step,
                        "layer": layer,
                        "record": f"indexer_sel-{layer}",
                        "unexpected_cells": unexpected[:8],
                        "unexpected_count": len(unexpected),
                    }
                )
        elif actual_drop or actual_add:
            unexpected = sorted(actual_drop | actual_add)
            tail_failures.append(
                {
                    "step": step,
                    "layer": layer,
                    "record": f"indexer_sel-{layer}",
                    "unexpected_cells": unexpected[:8],
                    "unexpected_count": len(unexpected),
                }
            )

    if tail_failures:
        worst = max(tail_failures, key=lambda x: x["unexpected_count"])
        return _make_criterion(
            "qsa_selection",
            passed=False,
            value=len(tail_failures),
            bound=0,
            worst_offender=worst,
            detail=(
                f"indexer_sel tail/mask mismatch unexplained by indexer_top_k "
                f"({len(tail_failures)} record(s); worst step={worst['step']} layer={worst['layer']} "
                f"cells={worst['unexpected_cells']})"
            ),
            exact_violation=True,
        )

    if not swapped_positions:
        return _make_criterion(
            "qsa_selection",
            passed=True,
            value=0.0,
            bound=0.0,
            worst_offender={"record": "indexer_top_k/indexer_sel"},
            detail=f"exact match on all {len(topk_keys)} indexer_top_k and {len(sel_keys)} indexer_sel records",
        )

    # Swaps occurred: must have both reference and candidate indexer_score captures.
    if not ref_score_records or not cand_score_records:
        step, layer, _, missing, extra = swapped_positions[0]
        return _make_criterion(
            "qsa_selection",
            passed=False,
            value=len(swapped_positions),
            bound=0,
            worst_offender={
                "step": step,
                "layer": layer,
                "record": f"indexer_top_k-{layer}",
                "missing_count": len(missing),
                "extra_count": len(extra),
            },
            detail=(
                f"{len(swapped_positions)} QSA top-k swap(s) occurred without both --ref-scores "
                f"and --cand-scores; refusing to guess"
            ),
            exact_violation=True,
        )

    # Calibrate score error strictly from positions where indexer_top_k sets agree.
    cal_errors: list[float] = []
    for step, layer, occ in agreeing_positions:
        skey = (step, layer, occ, "indexer_score")
        if skey not in ref_score_records or skey not in cand_score_records:
            continue
        r_sc = ref_score_records[skey].data.astype(np.float64)
        c_sc = cand_score_records[skey].data.astype(np.float64)
        if r_sc.shape != c_sc.shape:
            return _make_criterion(
                "qsa_selection",
                passed=False,
                value=1,
                bound=0,
                worst_offender={"step": step, "layer": layer, "record": f"indexer_score-{layer}"},
                detail=f"indexer_score shape mismatch at step={step} layer={layer}: {r_sc.shape} vs {c_sc.shape}",
                exact_violation=True,
            )
        r_fin = np.isfinite(r_sc)
        c_fin = np.isfinite(c_sc)
        if not np.array_equal(r_fin, c_fin):
            return _make_criterion(
                "qsa_selection",
                passed=False,
                value=1,
                bound=0,
                worst_offender={"step": step, "layer": layer, "record": f"indexer_score-{layer}"},
                detail=f"indexer_score visibility mask mismatch at step={step} layer={layer}",
                exact_violation=True,
            )
        if np.any(r_fin):
            cal_errors.append(float(np.max(np.abs(c_sc[r_fin] - r_sc[r_fin]))))

    if not cal_errors:
        step, layer, _, _, _ = swapped_positions[0]
        return _make_criterion(
            "qsa_selection",
            passed=False,
            value=len(swapped_positions),
            bound=0,
            worst_offender={"step": step, "layer": layer, "record": f"indexer_top_k-{layer}"},
            detail="cannot calibrate QSA score error: no agreeing (step, layer) positions present in both score captures",
            exact_violation=True,
        )

    calibrated_score_err = max(cal_errors)
    delta = delta_mult * calibrated_score_err

    worst_violation: dict[str, Any] | None = None
    worst_dist = -1.0
    worst_any: dict[str, Any] = {}
    hard_violation = False

    for step, layer, occ, missing, extra in swapped_positions:
        skey = (step, layer, occ, "indexer_score")
        if skey not in ref_score_records:
            return _make_criterion(
                "qsa_selection",
                passed=False,
                value=1,
                bound=0,
                worst_offender={"step": step, "layer": layer, "record": f"indexer_score-{layer}"},
                detail=f"missing reference indexer_score for swapped step={step} layer={layer}",
                exact_violation=True,
            )
        scores = ref_score_records[skey].data.astype(np.float64)
        vis_mask = np.isfinite(scores)
        vis_scores = scores[vis_mask]
        if vis_scores.size <= k_blocks:
            return _make_criterion(
                "qsa_selection",
                passed=False,
                value=len(missing),
                bound=0,
                worst_offender={"step": step, "layer": layer, "record": f"indexer_top_k-{layer}"},
                detail=f"swap at step={step} layer={layer} with only {vis_scores.size} <= {k_blocks} visible pools",
                exact_violation=True,
            )
        tau = float(np.sort(vis_scores)[-k_blocks])
        for role, blocks in (("dropped", missing), ("added", extra)):
            for b in sorted(blocks):
                if b < 0 or b >= scores.size or not math.isfinite(float(scores[b])):
                    return _make_criterion(
                        "qsa_selection",
                        passed=False,
                        value=1,
                        bound=0,
                        worst_offender={
                            "step": step,
                            "layer": layer,
                            "record": f"indexer_top_k-{layer}",
                            "block": b,
                        },
                        detail=f"{role} block {b} at step={step} layer={layer} is not a finite visible pool",
                        exact_violation=True,
                    )
                sc_b = float(scores[b])
                dist = abs(sc_b - tau)
                near_tie = (dist == 0.0 and exact_ties_allowed) or (dist <= delta)
                info = {
                    "step": step,
                    "layer": layer,
                    "record": f"indexer_top_k-{layer}",
                    "block": b,
                    "role": role,
                    "ref_score": sc_b,
                    "tau": tau,
                    "dist_to_tau": dist,
                    "delta": delta,
                    "calibrated_score_error": calibrated_score_err,
                }
                if dist > worst_dist:
                    worst_dist = dist
                    worst_any = info
                if not near_tie:
                    if worst_violation is None or dist > worst_violation["dist_to_tau"]:
                        worst_violation = info
                    if delta == 0.0:
                        hard_violation = True

    if worst_violation is not None:
        return _make_criterion(
            "qsa_selection",
            passed=False,
            value=worst_violation["dist_to_tau"],
            bound=delta,
            worst_offender=worst_violation,
            detail=(
                f"swap outside near-tie band (delta={_fmt_float(delta)} = {delta_mult}x "
                f"cal_err={_fmt_float(calibrated_score_err)} from {len(cal_errors)} agreeing pairs): "
                f"step={worst_violation['step']} layer={worst_violation['layer']} "
                f"{worst_violation['role']} block={worst_violation['block']} "
                f"|score-tau|={_fmt_float(worst_violation['dist_to_tau'])}"
            ),
            exact_violation=hard_violation,
        )

    return _make_criterion(
        "qsa_selection",
        passed=True,
        value=max(0.0, worst_dist),
        bound=delta,
        worst_offender=worst_any,
        detail=(
            f"all {len(swapped_positions)} swapped layer-step(s) within near-tie band "
            f"(delta={_fmt_float(delta)}, cal_err={_fmt_float(calibrated_score_err)} "
            f"from {len(cal_errors)} agreeing pairs)"
        ),
    )


def evaluate_gate(
    report: dict[str, Any],
    bounds: dict[str, Any],
    ref_records: dict[tuple[int, int, int, str], CaptureRecord] | None = None,
    cand_records: dict[tuple[int, int, int, str], CaptureRecord] | None = None,
    ref_score_records: dict[tuple[int, int, int, str], CaptureRecord] | None = None,
    cand_score_records: dict[tuple[int, int, int, str], CaptureRecord] | None = None,
) -> dict[str, Any]:
    sb = bounds["serial_bounds"]
    lg = report["logits"]
    criteria: list[dict[str, Any]] = []

    # 1. KL(ref, cand) worst
    kl_max = float(lg["kl"]["max"])
    kl_max_bound = float(sb["kl_max"])
    criteria.append(
        _make_criterion(
            "kl_max",
            passed=kl_max <= kl_max_bound,
            value=kl_max,
            bound=kl_max_bound,
            worst_offender={"step": lg["kl"]["worst_step"], "layer": -1, "record": "logits"},
        )
    )

    # 2. KL(ref, cand) mean
    kl_mean = float(lg["kl"]["mean"])
    kl_mean_bound = float(sb["kl_mean"])
    criteria.append(
        _make_criterion(
            "kl_mean",
            passed=kl_mean <= kl_mean_bound,
            value=kl_mean,
            bound=kl_mean_bound,
            worst_offender={"step": None, "layer": -1, "record": f"logits({lg['count']} pos)"},
        )
    )

    # 3. Logit relative RMS worst
    logit_rms = float(lg["rel_rms"]["max"])
    logit_rms_bound = float(sb["logit_rel_rms_max"])
    criteria.append(
        _make_criterion(
            "logit_rel_rms_max",
            passed=logit_rms <= logit_rms_bound,
            value=logit_rms,
            bound=logit_rms_bound,
            worst_offender={"step": lg["rel_rms"]["worst_step"], "layer": -1, "record": "logits"},
        )
    )

    # 4. Top-1 agreement above margin threshold
    t1_rule = sb["top1_margin_rule"]
    margin_thresh = max(
        float(t1_rule["margin_multiplier"]) * float(t1_rule["calibrated_max_abs_logit_error"]),
        float(t1_rule["margin_floor"]),
    )
    disagreements = lg["top1"]["disagreements"]
    violations = [d for d in disagreements if float(d["ref_margin"]) > margin_thresh]
    if violations:
        worst_d = max(violations, key=lambda d: float(d["ref_margin"]))
        criteria.append(
            _make_criterion(
                "top1_margin_agreement",
                passed=False,
                value=float(worst_d["ref_margin"]),
                bound=margin_thresh,
                worst_offender={
                    "step": worst_d["step"],
                    "layer": -1,
                    "record": "logits",
                    "ref_top1": worst_d["ref_top1"],
                    "cand_top1": worst_d["cand_top1"],
                    "regret": worst_d["regret"],
                },
                detail=f"{len(violations)} disagreement(s) with ref_margin > {_fmt_float(margin_thresh)}",
            )
        )
    else:
        max_dis_margin = max((float(d["ref_margin"]) for d in disagreements), default=0.0)
        worst_step = (
            max(disagreements, key=lambda d: float(d["ref_margin"]))["step"]
            if disagreements
            else None
        )
        criteria.append(
            _make_criterion(
                "top1_margin_agreement",
                passed=True,
                value=max_dis_margin,
                bound=margin_thresh,
                worst_offender={"step": worst_step, "layer": -1, "record": "logits"},
                detail=f"agree {lg['top1']['agree']}/{lg['top1']['total']}; 0 violations above margin {_fmt_float(margin_thresh)}",
            )
        )

    # Capture-level criteria (only skipped when --logits-only was explicitly requested)
    caps = report.get("captures")
    if caps is not None:
        # 5. Every captured HC stream rel RMS worst
        hc_bound = float(sb["hc_stream_rel_rms_max"])
        worst_hc: dict[str, Any] | None = None
        for rec in caps["per_record"]:
            if rec["name"] == "l_last" and "hc_streams" in rec:
                for st in rec["hc_streams"]:
                    if worst_hc is None or st["rel_rms"] > worst_hc["rel_rms"]:
                        worst_hc = {
                            "step": rec["step"],
                            "layer": rec["layer"],
                            "stream": st["stream"],
                            "record": f"l_last-{rec['layer']}.s{st['stream']}",
                            "rel_rms": float(st["rel_rms"]),
                            "max_abs": float(st["max_abs"]),
                        }
        if worst_hc is None:
            criteria.append(
                _make_criterion(
                    "hc_stream_rel_rms_max",
                    passed=False,
                    value=1,
                    bound=0,
                    worst_offender={"record": "l_last"},
                    detail="missing required l_last HC stream records",
                    exact_violation=True,
                )
            )
        else:
            criteria.append(
                _make_criterion(
                    "hc_stream_rel_rms_max",
                    passed=worst_hc["rel_rms"] <= hc_bound,
                    value=worst_hc["rel_rms"],
                    bound=hc_bound,
                    worst_offender=worst_hc,
                )
            )

        # 6. ple_rows exact
        ple_recs = [r for r in caps["per_record"] if r["name"] == "ple_rows"]
        if not ple_recs:
            criteria.append(
                _make_criterion(
                    "ple_rows_exact",
                    passed=False,
                    value=1,
                    bound=0,
                    worst_offender={"record": "ple_rows"},
                    detail="missing required ple_rows records",
                    exact_violation=True,
                )
            )
        else:
            ple_bad = [r for r in ple_recs if not r["exact_match"]]
            if ple_bad:
                worst_p = max(ple_bad, key=lambda r: r["mismatches"])
                criteria.append(
                    _make_criterion(
                        "ple_rows_exact",
                        passed=False,
                        value=len(ple_bad),
                        bound=0,
                        worst_offender={
                            "step": worst_p["step"],
                            "layer": -1,
                            "record": "ple_rows",
                            "mismatches": worst_p["mismatches"],
                            "first_mismatch": worst_p["first_mismatch"],
                        },
                        detail=f"{len(ple_bad)}/{len(ple_recs)} step(s) mismatched",
                        exact_violation=True,
                    )
                )
            else:
                criteria.append(
                    _make_criterion(
                        "ple_rows_exact",
                        passed=True,
                        value=0,
                        bound=0,
                        worst_offender={"step": None, "layer": -1, "record": "ple_rows"},
                        detail=f"exact {len(ple_recs)}/{len(ple_recs)} steps",
                    )
                )

        # 7. QSA selection (exact or near-tie rule)
        criteria.append(
            _evaluate_qsa_gate(
                ref_records or {},
                cand_records or {},
                ref_score_records or {},
                cand_score_records or {},
                bounds["qsa_near_tie"],
            )
        )

    overall_passed = all(c["passed"] for c in criteria)
    return {
        "bounds_name": bounds.get("name", "unknown"),
        "schema_version": bounds.get("schema_version"),
        "logits_only": caps is None,
        "status": "PASS" if overall_passed else "FAIL",
        "passed": overall_passed,
        "criteria": criteria,
    }


def run_comparison(
    ref_logits: Path,
    cand_logits: Path,
    *,
    ref_captures: Path | None = None,
    cand_captures: Path | None = None,
    ref_scores: Path | None = None,
    cand_scores: Path | None = None,
    logits_only: bool = False,
    bounds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full comparison (and optional gate evaluation). Raises ComparisonError on structural failures."""
    report: dict[str, Any] = {
        "ref_logits": str(ref_logits),
        "cand_logits": str(cand_logits),
        "logits": compare_logits(ref_logits, cand_logits),
        "captures": None,
    }
    ref_recs: dict[tuple[int, int, int, str], CaptureRecord] | None = None
    cand_recs: dict[tuple[int, int, int, str], CaptureRecord] | None = None
    ref_score_recs: dict[tuple[int, int, int, str], CaptureRecord] = {}
    cand_score_recs: dict[tuple[int, int, int, str], CaptureRecord] = {}

    if not logits_only:
        ref_cap_path = ref_captures or Path(f"{ref_logits}.captures")
        cand_cap_path = cand_captures or Path(f"{cand_logits}.captures")
        report["ref_captures"] = str(ref_cap_path)
        report["cand_captures"] = str(cand_cap_path)
        ref_recs = read_captures(ref_cap_path)
        cand_recs = read_captures(cand_cap_path)
        if ref_scores is not None:
            ref_score_recs = read_captures(ref_scores)
        else:
            ref_score_recs = {k: v for k, v in ref_recs.items() if v.name == "indexer_score"}
        if cand_scores is not None:
            cand_score_recs = read_captures(cand_scores)
        else:
            cand_score_recs = {k: v for k, v in cand_recs.items() if v.name == "indexer_score"}
        report["captures"] = compare_capture_files(
            ref_cap_path, cand_cap_path, ref_scores_path=ref_scores
        )

    if bounds is not None:
        report["gate"] = evaluate_gate(
            report,
            bounds,
            ref_records=ref_recs,
            cand_records=cand_recs,
            ref_score_records=ref_score_recs,
            cand_score_records=cand_score_recs,
        )
    return report


def _fmt_float(val: float) -> str:
    if math.isnan(val) or math.isinf(val):
        return str(val)
    if val == 0.0:
        return "0"
    if abs(val) < 1e-3 or abs(val) >= 1e4:
        return f"{val:.4e}"
    return f"{val:.6f}"


def format_report(report: dict[str, Any], show_per_position: bool = False) -> str:
    lines: list[str] = []
    lg = report["logits"]
    lines.append(f"## Logits ({lg['count']} positions, vocab={lg['vocab']})")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(
        f"| KL(ref, cand) max / mean / p50 / p95 / p99 | "
        f"{_fmt_float(lg['kl']['max'])} (step {lg['kl']['worst_step']}) / "
        f"{_fmt_float(lg['kl']['mean'])} / {_fmt_float(lg['kl']['p50'])} / "
        f"{_fmt_float(lg['kl']['p95'])} / {_fmt_float(lg['kl']['p99'])} |"
    )
    lines.append(
        f"| Worst-row max abs error max / mean / p50 / p95 / p99 | "
        f"{_fmt_float(lg['row_max_abs']['max'])} (step {lg['row_max_abs']['worst_step']}) / "
        f"{_fmt_float(lg['row_max_abs']['mean'])} / {_fmt_float(lg['row_max_abs']['p50'])} / "
        f"{_fmt_float(lg['row_max_abs']['p95'])} / {_fmt_float(lg['row_max_abs']['p99'])} |"
    )
    lines.append(
        f"| All-entry abs error p50 / p95 / p99 / p99.9 / max | "
        f"{_fmt_float(lg['entry_abs']['p50'])} / {_fmt_float(lg['entry_abs']['p95'])} / "
        f"{_fmt_float(lg['entry_abs']['p99'])} / {_fmt_float(lg['entry_abs']['p999'])} / "
        f"{_fmt_float(lg['entry_abs']['max'])} |"
    )
    lines.append(
        f"| Logit rel RMS max / mean / p50 / p95 / p99 | "
        f"{_fmt_float(lg['rel_rms']['max'])} (step {lg['rel_rms']['worst_step']}) / "
        f"{_fmt_float(lg['rel_rms']['mean'])} / {_fmt_float(lg['rel_rms']['p50'])} / "
        f"{_fmt_float(lg['rel_rms']['p95'])} / {_fmt_float(lg['rel_rms']['p99'])} |"
    )
    lines.append(
        f"| Top-1 agreement | {lg['top1']['agree']}/{lg['top1']['total']} "
        f"({100.0 * lg['top1']['rate']:.2f}%) |"
    )
    lines.append(
        f"| Reference logit regret max / mean / sum | "
        f"{_fmt_float(lg['regret']['max'])} / {_fmt_float(lg['regret']['mean'])} / "
        f"{_fmt_float(lg['regret']['sum'])} |"
    )

    if lg["top1"]["disagreements"]:
        lines.append("")
        lines.append("### Top-1 disagreements")
        lines.append("| Step | Input token | Ref top-1 | Cand top-1 | Ref margin | Ref regret | Row max abs | KL |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for d in lg["top1"]["disagreements"]:
            lines.append(
                f"| {d['step']} | {d['token_id']} | {d['ref_top1']} | {d['cand_top1']} | "
                f"{_fmt_float(d['ref_margin'])} | {_fmt_float(d['regret'])} | "
                f"{_fmt_float(d['max_abs'])} | {_fmt_float(d['kl'])} |"
            )

    if show_per_position:
        lines.append("")
        lines.append("### Per-position logits")
        lines.append("| Step | Token | KL | Max abs | Rel RMS | Ref top-1 | Cand top-1 | Ref margin | Regret |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for p in lg["per_position"]:
            lines.append(
                f"| {p['step']} | {p['token_id']} | {_fmt_float(p['kl'])} | {_fmt_float(p['max_abs'])} | "
                f"{_fmt_float(p['rel_rms'])} | {p['ref_top1']} | {p['cand_top1']} | "
                f"{_fmt_float(p['ref_margin'])} | {_fmt_float(p['regret'])} |"
            )

    caps = report.get("captures")
    if caps is not None:
        lines.append("")
        lines.append(f"## Captures ({caps['total_records']} records)")
        lines.append("")
        lines.append("| Record | Type | Shape | Steps | Result (max abs / rel RMS, or exact) |")
        lines.append("|---|---|---|---:|---|")
        for g in caps["groups"]:
            rec_label = f"{g['name']}-{g['layer']}" if g["layer"] >= 0 else g["name"]
            if g["occurrence"] != 0:
                rec_label += f"#{g['occurrence']}"
            shape_str = ", ".join(str(s) for s in g["shapes"])
            if g["kind"] == "float":
                res_str = (
                    f"max_abs={_fmt_float(g['max_abs_max'])} (step {g['max_abs_worst_step']}), "
                    f"rel_rms={_fmt_float(g['rel_rms_max'])} (mean {_fmt_float(g['rel_rms_mean'])})"
                )
            else:
                res_str = f"exact {g['exact_matches']}/{g['total_steps']} ({g['kind']})"
                if g["mismatched_steps"]:
                    res_str += f" mismatches@{g['mismatched_steps'][:8]}"
            lines.append(f"| `{rec_label}` | {g['dtype']} | `{shape_str}` | {g['steps']} | {res_str} |")

        hc_groups = [g for g in caps["groups"] if "hc_streams" in g]
        if hc_groups:
            lines.append("")
            lines.append("### Per-HC-stream breakdown (`l_last`)")
            lines.append("| Layer | Stream | Max abs (worst step) | Rel RMS max | Rel RMS mean |")
            lines.append("|---:|---:|---:|---:|---:|")
            for g in hc_groups:
                for st in g["hc_streams"]:
                    lines.append(
                        f"| {g['layer']} | {st['stream']} | {_fmt_float(st['max_abs_max'])} | "
                        f"{_fmt_float(st['rel_rms_max'])} | {_fmt_float(st['rel_rms_mean'])} |"
                    )

        if caps.get("selection_disagreements"):
            lines.append("")
            lines.append("### Selection disagreements (`indexer_top_k` / `indexer_sel`)")
            lines.append(
                "| Step | Layer | Record | Missing / Extra | Ref cutoff (min_sel / max_unsel / margin) | Max swap score gap |"
            )
            lines.append("|---:|---:|---|---|---|---:|")
            for sd in caps["selection_disagreements"]:
                sc = sd.get("ref_score_context")
                if sc:
                    cutoff_str = (
                        f"{_fmt_float(sc['ref_min_selected_score'])} / "
                        f"{_fmt_float(sc['ref_max_unselected_score'])} / "
                        f"{_fmt_float(sc['ref_cutoff_margin'])}"
                    )
                    gap_str = _fmt_float(sc["max_swap_score_gap"])
                else:
                    cutoff_str = "n/a"
                    gap_str = "n/a"
                lines.append(
                    f"| {sd['step']} | {sd['layer']} | `{sd['name']}` | "
                    f"-{sd['missing_count']} / +{sd['extra_count']} | {cutoff_str} | {gap_str} |"
                )

    gate = report.get("gate")
    if gate is not None:
        lines.append("")
        mode_note = " (logits-only)" if gate.get("logits_only") else ""
        lines.append(f"## Gate verdict: **{gate['status']}** (`{gate['bounds_name']}`{mode_note})")
        lines.append("")
        lines.append("| Criterion | Status | Value | Bound | Ratio | Worst offender |")
        lines.append("|---|---|---:|---:|---:|---|")
        for c in gate["criteria"]:
            val_str = _fmt_float(float(c["value"])) if isinstance(c["value"], float) else str(c["value"])
            bnd_str = _fmt_float(float(c["bound"])) if isinstance(c["bound"], float) else str(c["bound"])
            if c["exact_violation"]:
                ratio_str = "inf"
            elif c["ratio"] is None:
                ratio_str = "n/a"
            else:
                ratio_str = f"{c['ratio']:.3g}x"
            wo = c.get("worst_offender") or {}
            wo_parts = []
            if wo.get("record"):
                wo_parts.append(str(wo["record"]))
            if wo.get("step") is not None:
                wo_parts.append(f"step={wo['step']}")
            if wo.get("layer") is not None and wo.get("layer") != -1:
                wo_parts.append(f"layer={wo['layer']}")
            if c.get("detail"):
                wo_parts.append(c["detail"])
            lines.append(
                f"| `{c['name']}` | **{c['status']}** | {val_str} | {bnd_str} | {ratio_str} | {'; '.join(wo_parts)} |"
            )

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare two GLMREF01/GLMCAP01 oracle runs.")
    parser.add_argument("ref_logits", type=Path, help="Reference GLMREF01 logits file")
    parser.add_argument("cand_logits", type=Path, help="Candidate GLMREF01 logits file")
    parser.add_argument("--ref-captures", type=Path, default=None, help="Override reference GLMCAP01 path")
    parser.add_argument("--cand-captures", type=Path, default=None, help="Override candidate GLMCAP01 path")
    parser.add_argument(
        "--ref-scores",
        type=Path,
        default=None,
        help="Optional reference GLMCAP01 file containing indexer_score records for selection disagreement context",
    )
    parser.add_argument(
        "--cand-scores",
        type=Path,
        default=None,
        help="Optional candidate GLMCAP01 file containing indexer_score records (required by --gate on QSA swaps)",
    )
    parser.add_argument("--gate", type=Path, default=None, help="Apply frozen bounds JSON and exit nonzero on FAIL")
    parser.add_argument("--logits-only", action="store_true", help="Compare logits only (skip .captures)")
    parser.add_argument("--per-position", action="store_true", help="Include per-position logit table")
    parser.add_argument("--json", type=Path, default=None, help="Write full JSON report to PATH")
    parser.add_argument(
        "--check-exact",
        action="store_true",
        help="Exit non-zero if any exact integer or selection record disagrees",
    )
    args = parser.parse_args(argv)

    bounds_doc: dict[str, Any] | None = None
    if args.gate is not None:
        if not args.gate.is_file():
            print(f"compare_captures: ERROR: missing bounds file: {args.gate}", file=sys.stderr)
            return 2
        bounds_doc = json.loads(args.gate.read_text(encoding="utf-8"))

    try:
        report = run_comparison(
            args.ref_logits,
            args.cand_logits,
            ref_captures=args.ref_captures,
            cand_captures=args.cand_captures,
            ref_scores=args.ref_scores,
            cand_scores=args.cand_scores,
            logits_only=args.logits_only,
            bounds=bounds_doc,
        )
    except ComparisonError as exc:
        if bounds_doc is not None:
            print(f"## Gate verdict: **FAIL** (`{bounds_doc.get('name', 'unknown')}`)")
            print(f"\n- `structural_integrity`: **FAIL** — {exc}")
        print(f"compare_captures: ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")

    print(format_report(report, show_per_position=args.per_position))

    if bounds_doc is not None and not report["gate"]["passed"]:
        return 1
    if args.check_exact and report["captures"] is not None:
        if report["captures"]["exact_record_failures"] > 0:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
