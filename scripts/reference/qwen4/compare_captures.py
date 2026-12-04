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
  uv run scripts/reference/qwen4/compare_captures.py REF.bin CAND.bin --json out.json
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
    parser.add_argument("--logits-only", action="store_true", help="Compare logits only (skip .captures)")
    parser.add_argument("--per-position", action="store_true", help="Include per-position logit table")
    parser.add_argument("--json", type=Path, default=None, help="Write full JSON report to PATH")
    parser.add_argument(
        "--check-exact",
        action="store_true",
        help="Exit non-zero if any exact integer or selection record disagrees",
    )
    args = parser.parse_args(argv)

    try:
        report: dict[str, Any] = {
            "ref_logits": str(args.ref_logits),
            "cand_logits": str(args.cand_logits),
            "logits": compare_logits(args.ref_logits, args.cand_logits),
            "captures": None,
        }
        if not args.logits_only:
            ref_cap = args.ref_captures or Path(f"{args.ref_logits}.captures")
            cand_cap = args.cand_captures or Path(f"{args.cand_logits}.captures")
            report["ref_captures"] = str(ref_cap)
            report["cand_captures"] = str(cand_cap)
            report["captures"] = compare_capture_files(ref_cap, cand_cap, ref_scores_path=args.ref_scores)
    except ComparisonError as exc:
        print(f"compare_captures: ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")

    print(format_report(report, show_per_position=args.per_position))

    if args.check_exact and report["captures"] is not None:
        if report["captures"]["exact_record_failures"] > 0:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
