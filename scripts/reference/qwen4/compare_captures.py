#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Strict comparison and P1 gate tool for Qwen4 / GLM same-artifact oracle outputs.

Compares a reference run and a candidate run written in GLMREF01 (logits) and
GLMCAP01 (named graph tensor captures) formats:

- Structural checks (always fatal, exit 2): matching vocab, step set, token IDs,
  strictly matching capture record keys (step, layer, occurrence, name), valid
  dtypes, exact shapes (with visible-range canonicalization for QSA records
  indexer_top_k, indexer_sel, and indexer_score), duplicate-free top-k indices,
  and finite floats (scores allow finite or -inf only; NaN / +inf fail).
- Streaming logits comparison: reads GLMREF01 row by row (O(vocab) RAM) and
  reports full-vocabulary KL(ref || cand) in F64, worst-row and percentile
  absolute logit errors, relative RMS, top-1 agreement, reference margin at
  every disagreement, and reference-logit regret.
- Gate mode (--gate BOUNDS):
  - Enforces corpus ID hash, frozen n_ctx (from reference manifest; candidate
    n_ctx recorded alongside), exact filtered_steps x capture_points coverage,
    and (in schema v3 injected mode) all-step decision capture coverage.
  - Evaluates all serial bounds (KL max/mean, logit rel RMS, top-1 margin rule,
    per-HC-stream l_last rel RMS, ple_embd, ple_gate, ple_gated_value,
    ple_conv_out, result_norm, exact ple_rows, post-injection QSA exactness).
  - In schema v3 injected mode: gates pre-override MoE router logits and QSA
    indexer scores at 1e-3 rel RMS worst across every (step, layer), and checks
    native's pre-override MoE and QSA selections against reference under the
    local near-tie rule: boundary tau = midpoint(k-th, (k+1)-th ref score),
    delta = min(4 * max_abs_err, 4e-3 * rms(ref_scores)), ties break by lower ID.
  - In legacy schema v2 mode: evaluates frozen global calibrated_score_error.
  - Returns INCOMPLETE (exit 3) when --logits-only is used (or v2 null delta).
    Exits 0 only on full PASS, 1 on FAIL, 2 on structural error.

Usage:
  uv run scripts/reference/qwen4/compare_captures.py REF.bin CAND.bin
  uv run scripts/reference/qwen4/compare_captures.py --logits-only REF.bin CAND.bin
  uv run scripts/reference/qwen4/compare_captures.py REF.bin CAND.bin \\
      --gate scripts/reference/qwen4/p1-bounds.json --corpus v3_frontier \\
      --cand-decisions CAND.bin.decisions.captures --json out.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

DTYPES: dict[int, np.dtype] = {
    0: np.dtype("<f4"),  # GGML_TYPE_F32
    1: np.dtype("<f2"),  # GGML_TYPE_F16
    26: np.dtype("<i4"),  # GGML_TYPE_I32
}
DTYPE_NAMES: dict[int, str] = {0: "F32", 1: "F16", 26: "I32"}
QSA_CANONICAL_NAMES = frozenset({"indexer_top_k", "indexer_sel", "indexer_score", "native_indexer_top_k", "native_indexer_score"})
REF_DECISION_NAMES = frozenset({"ffn_moe_logits", "ffn_moe_topk", "ffn_moe_weights", "indexer_score", "indexer_top_k"})
REF_DECISION_ONLY_NAMES = frozenset({"ffn_moe_logits", "ffn_moe_topk", "ffn_moe_weights", "indexer_score"})
CAND_DECISION_NAMES = frozenset({"native_moe_logits", "native_moe_topk", "native_indexer_score", "native_indexer_top_k"})

# Streaming quantile thresholds for all-entry abs logit errors
EXACT_ENTRY_LIMIT = 25_000_000  # <= 100 MiB exact buffer
HIST_BINS = 65_536
HIST_LOG_MIN = -12.0  # 1e-12
HIST_LOG_MAX = 6.0    # 1e6

EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_STRUCTURAL = 2
EXIT_INCOMPLETE = 3
EXIT_UNMEASURABLE = 4

FLOORED_CONTINUOUS_TENSORS = (
    ("ple_embd", "ple_embd_rel_rms_max"),
    ("ple_gate", "ple_gate_rel_rms_max"),
    ("ple_gated_value", "ple_gated_value_rel_rms_max"),
    ("ple_conv_out", "ple_conv_out_rel_rms_max"),
    ("result_norm", "result_norm_rel_rms_max"),
)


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


def _open_logits_header(path: Path) -> tuple[int, int]:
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
    expected_size = 16 + count * (8 + 4 * vocab)
    if file_size != expected_size:
        raise ComparisonError(
            f"{path}: file size {file_size} does not match expected {expected_size} "
            f"(vocab={vocab}, count={count})"
        )
    return vocab, count


def iter_logits_rows(path: Path) -> tuple[int, int, Iterator[tuple[int, int, np.ndarray]]]:
    """Validate header and return (vocab, count, row_iterator) streaming one row at a time."""
    vocab, count = _open_logits_header(path)

    def _gen() -> Iterator[tuple[int, int, np.ndarray]]:
        prev_pos = -1
        with path.open("rb") as f:
            f.seek(16)
            for i in range(count):
                pos, token = struct.unpack("<II", _read_exact(f, 8, f"row {i} header", path))
                if int(pos) <= prev_pos:
                    raise ComparisonError(
                        f"{path}: row {i} has non-increasing position {pos} after {prev_pos}"
                    )
                prev_pos = int(pos)
                row = np.frombuffer(
                    _read_exact(f, 4 * vocab, f"row {i} logits", path), dtype="<f4"
                ).copy()
                if not np.all(np.isfinite(row)):
                    raise ComparisonError(f"{path}: non-finite logits at position {pos}")
                yield int(pos), int(token), row

    return vocab, count, _gen()


def read_logits(path: Path) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Read a GLMREF01 logits file -> (vocab, positions[count], tokens[count], logits[count, vocab] f32)."""
    vocab, count, gen = iter_logits_rows(path)
    positions = np.empty(count, dtype=np.uint32)
    tokens = np.empty(count, dtype=np.uint32)
    logits = np.empty((count, vocab), dtype=np.float32)
    for i, (pos, token, row) in enumerate(gen):
        positions[i] = pos
        tokens[i] = token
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


class _StreamingEntryQuantiles:
    """Exact percentiles up to EXACT_ENTRY_LIMIT entries, else 65,536-bin log-histogram."""

    def __init__(self, total_entries: int) -> None:
        self.total = total_entries
        self.exact = total_entries <= EXACT_ENTRY_LIMIT
        self.max_val = 0.0
        if self.exact:
            self._buf = np.empty(total_entries, dtype=np.float32)
            self._offset = 0
        else:
            self._zeros = 0
            self._underflow = 0
            self._overflow = 0
            self._hist = np.zeros(HIST_BINS, dtype=np.int64)
            self._scale = HIST_BINS / (HIST_LOG_MAX - HIST_LOG_MIN)

    def update(self, abs_diff: np.ndarray) -> None:
        if abs_diff.size == 0:
            return
        row_max = float(np.max(abs_diff))
        if row_max > self.max_val:
            self.max_val = row_max
        if self.exact:
            n = abs_diff.size
            self._buf[self._offset : self._offset + n] = abs_diff.astype(np.float32, copy=False)
            self._offset += n
            return
        zero_mask = abs_diff == 0.0
        self._zeros += int(np.count_nonzero(zero_mask))
        pos = abs_diff[~zero_mask]
        if pos.size == 0:
            return
        logs = np.log10(pos)
        under = logs < HIST_LOG_MIN
        over = logs >= HIST_LOG_MAX
        self._underflow += int(np.count_nonzero(under))
        self._overflow += int(np.count_nonzero(over))
        mid = logs[~(under | over)]
        if mid.size:
            bins = np.floor((mid - HIST_LOG_MIN) * self._scale).astype(np.int64)
            bins = np.clip(bins, 0, HIST_BINS - 1)
            self._hist += np.bincount(bins, minlength=HIST_BINS)

    def quantiles(self) -> dict[str, float]:
        if self.exact:
            arr = self._buf[: self._offset]
            return {
                "p50": float(np.percentile(arr, 50)),
                "p95": float(np.percentile(arr, 95)),
                "p99": float(np.percentile(arr, 99)),
                "p999": float(np.percentile(arr, 99.9)),
                "max": self.max_val,
            }
        cdf = np.cumsum(self._hist)

        def _q(pct: float) -> float:
            target = (pct / 100.0) * self.total
            if target <= self._zeros:
                return 0.0
            rem = target - self._zeros
            if rem <= self._underflow:
                return 10.0 ** HIST_LOG_MIN
            rem -= self._underflow
            if rem > int(cdf[-1]):
                return self.max_val
            idx = int(np.searchsorted(cdf, rem, side="left"))
            idx = min(idx, HIST_BINS - 1)
            log_center = HIST_LOG_MIN + (idx + 0.5) / self._scale
            return min(10.0 ** log_center, self.max_val)

        return {
            "p50": _q(50.0),
            "p95": _q(95.0),
            "p99": _q(99.0),
            "p999": _q(99.9),
            "max": self.max_val,
        }


def compare_logits(ref_path: Path, cand_path: Path) -> dict[str, Any]:
    ref_vocab, ref_count, ref_iter = iter_logits_rows(ref_path)
    cand_vocab, cand_count, cand_iter = iter_logits_rows(cand_path)
    if ref_vocab != cand_vocab:
        raise ComparisonError(f"vocab mismatch: ref={ref_vocab} cand={cand_vocab}")
    if ref_count != cand_count:
        raise ComparisonError(
            f"logit step-set mismatch: ref_count={ref_count} cand_count={cand_count}"
        )

    count = ref_count
    positions = np.empty(count, dtype=np.uint32)
    tokens = np.empty(count, dtype=np.uint32)
    per_pos: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []
    kl_vals = np.empty(count, dtype=np.float64)
    row_max_abs = np.empty(count, dtype=np.float64)
    row_rel_rms = np.empty(count, dtype=np.float64)
    regret_vals = np.empty(count, dtype=np.float64)
    entry_q = _StreamingEntryQuantiles(count * ref_vocab)

    for i, ((r_pos, r_tok, r_row), (c_pos, c_tok, c_row)) in enumerate(zip(ref_iter, cand_iter)):
        if r_pos != c_pos:
            raise ComparisonError(
                f"logit step-set mismatch at row {i}: ref_pos={r_pos} cand_pos={c_pos}"
            )
        if r_tok != c_tok:
            raise ComparisonError(
                f"token ID mismatch at position {r_pos}: ref={r_tok} cand={c_tok}"
            )
        positions[i] = r_pos
        tokens[i] = r_tok

        r = r_row.astype(np.float64)
        c = c_row.astype(np.float64)
        abs_diff = np.abs(c - r)
        entry_q.update(abs_diff)

        max_abs, rel_rms = _rel_rms(r, c)
        p = _log_softmax_f64(r)
        q = _log_softmax_f64(c)
        kl = float(np.sum(np.exp(p) * (p - q)))
        if kl < 0.0 and kl > -1e-12:
            kl = 0.0

        ref_top1 = int(np.argmax(r))
        cand_top1 = int(np.argmax(c))
        top2 = np.partition(r, -2)[-2:]
        ref_margin = float(top2[1] - top2[0])
        regret = float(r[ref_top1] - r[cand_top1])

        kl_vals[i] = kl
        row_max_abs[i] = max_abs
        row_rel_rms[i] = rel_rms
        regret_vals[i] = regret

        entry = {
            "step": r_pos,
            "token_id": r_tok,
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
                    "step": r_pos,
                    "token_id": r_tok,
                    "ref_top1": ref_top1,
                    "cand_top1": cand_top1,
                    "ref_margin": ref_margin,
                    "cand_margin": cand_margin,
                    "regret": regret,
                    "max_abs": max_abs,
                    "kl": kl,
                }
            )

    agree_count = count - len(disagreements)
    worst_kl_step = int(positions[int(np.argmax(kl_vals))])
    worst_abs_step = int(positions[int(np.argmax(row_max_abs))])
    worst_rms_step = int(positions[int(np.argmax(row_rel_rms))])

    return {
        "vocab": ref_vocab,
        "count": count,
        "positions": [int(x) for x in positions.tolist()],
        "tokens": [int(x) for x in tokens.tolist()],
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
        "entry_abs": entry_q.quantiles(),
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


def _visible_pools(step: int, compress_ratio: int = 4) -> int:
    return (step + 1) // compress_ratio


def _canonical_topk(
    rec: CaptureRecord,
    *,
    role: str,
    compress_ratio: int = 4,
    k_blocks: int = 512,
    strict_raise: bool = True,
) -> tuple[set[int], str | None]:
    """Validate and canonicalize indexer_top_k / native_indexer_top_k to visible pools [0, visible_pools)."""
    if rec.ggml_type != 26:
        raise ComparisonError(f"{role} {_format_key(rec.key)}: expected I32 for {rec.name}")
    if rec.ne[1:] != (1, 1, 1):
        raise ComparisonError(f"{role} {_format_key(rec.key)}: {rec.name} must be 1-D, got {rec.ne}")
    vals = [int(x) for x in rec.data.tolist()]
    if any(v < 0 for v in vals):
        msg = f"{role} {_format_key(rec.key)}: negative index in {rec.name}"
        if strict_raise:
            raise ComparisonError(msg)
        return set(), msg
    if len(set(vals)) != len(vals):
        msg = (
            f"{role} {_format_key(rec.key)}: duplicate indices in {rec.name} "
            f"(unique={len(set(vals))} != size={len(vals)})"
        )
        if strict_raise:
            raise ComparisonError(msg)
        return set(), msg
    n_vis = _visible_pools(rec.step, compress_ratio)
    expected_k = min(n_vis, k_blocks)
    vis = {v for v in vals if 0 <= v < n_vis}
    if len(vis) != expected_k:
        msg = (
            f"{role} {_format_key(rec.key)}: selection cardinality mismatch in {rec.name} "
            f"(got {len(vis)} visible pools, expected {expected_k} in [0, {n_vis}))"
        )
        if strict_raise:
            raise ComparisonError(msg)
        return vis, msg
    return vis, None


def _canonical_sel(
    rec: CaptureRecord,
    *,
    role: str,
    strict_raise: bool = True,
) -> tuple[set[int], str | None]:
    """Validate and canonicalize indexer_sel to selected cells in [0, step]."""
    if rec.ne[1:] != (1, 1, 1):
        raise ComparisonError(f"{role} {_format_key(rec.key)}: indexer_sel must be 1-D, got {rec.ne}")
    n_cells = rec.step + 1
    if rec.ggml_type in (0, 1):
        arr = rec.data.astype(np.float64)
        if arr.size < n_cells:
            raise ComparisonError(
                f"{role} {_format_key(rec.key)}: indexer_sel length {arr.size} < visible cells {n_cells}"
            )
        if not np.all((arr == 0.0) | np.isneginf(arr)):
            raise ComparisonError(
                f"{role} {_format_key(rec.key)}: indexer_sel mask must contain only 0.0 and -inf"
            )
        if arr.size > n_cells and not np.all(np.isneginf(arr[n_cells:])):
            bad = [int(i) + n_cells for i in np.flatnonzero(arr[n_cells:] == 0.0)[:8].tolist()]
            msg = f"{role} {_format_key(rec.key)}: indexer_sel enables future/padded cells {bad}"
            if strict_raise:
                raise ComparisonError(msg)
            return {int(i) for i in np.flatnonzero(arr == 0.0).tolist()}, msg
        return {int(i) for i in np.flatnonzero(arr[:n_cells] == 0.0).tolist()}, None
    if rec.ggml_type == 26:
        vals = [int(x) for x in rec.data.tolist()]
        if len(set(vals)) != len(vals):
            msg = f"{role} {_format_key(rec.key)}: duplicate cell indices in I32 indexer_sel"
            if strict_raise:
                raise ComparisonError(msg)
            return set(vals), msg
        bad = [v for v in vals if v < 0 or v >= n_cells]
        if bad:
            msg = f"{role} {_format_key(rec.key)}: out-of-range cell indices {bad[:8]} for step {rec.step}"
            if strict_raise:
                raise ComparisonError(msg)
            return set(vals), msg
        return set(vals), None
    raise ComparisonError(f"{role} {_format_key(rec.key)}: unsupported dtype for indexer_sel")


def _canonical_score(
    rec: CaptureRecord,
    *,
    role: str,
    compress_ratio: int = 4,
) -> np.ndarray:
    """Validate and canonicalize indexer_score / native_indexer_score to finite F64 vector of length visible_pools.

    Scores may be finite or -inf only; NaN or +inf ALWAYS raise ComparisonError.
    Visible entries [0, visible_pools) must be finite; padded entries [visible_pools:] must be -inf.
    """
    if rec.ggml_type not in (0, 1):
        raise ComparisonError(f"{role} {_format_key(rec.key)}: {rec.name} must be F32 or F16")
    if rec.ne[1:] != (1, 1, 1):
        raise ComparisonError(f"{role} {_format_key(rec.key)}: {rec.name} must be 1-D, got {rec.ne}")
    arr = rec.data.astype(np.float64)
    if np.any(np.isnan(arr)) or np.any(np.isposinf(arr)):
        raise ComparisonError(
            f"{role} {_format_key(rec.key)}: {rec.name} contains NaN or +inf (only finite or -inf allowed)"
        )
    n_vis = _visible_pools(rec.step, compress_ratio)
    if arr.size < n_vis:
        raise ComparisonError(
            f"{role} {_format_key(rec.key)}: {rec.name} length {arr.size} < visible_pools {n_vis}"
        )
    vis = arr[:n_vis]
    if n_vis > 0 and not np.all(np.isfinite(vis)):
        raise ComparisonError(
            f"{role} {_format_key(rec.key)}: visible pool(s) in [0, {n_vis}) have -inf score"
        )
    if arr.size > n_vis and not np.all(np.isneginf(arr[n_vis:])):
        raise ComparisonError(
            f"{role} {_format_key(rec.key)}: padded pool(s) >= {n_vis} have finite score (expected -inf)"
        )
    return vis


def _canonical_moe_topk(
    rec: CaptureRecord,
    *,
    role: str,
    k: int = 8,
    n_experts: int = 256,
    strict_raise: bool = True,
) -> tuple[set[int], str | None]:
    """Validate ffn_moe_topk / native_moe_topk -> unique set of k expert IDs in [0, n_experts).

    Wrong dtype or non-1-D shape (not a selection vector) always raises ComparisonError.
    For candidates (strict_raise=False), wrong selection cardinality (1-D length != k),
    duplicates, or out-of-range IDs are returned as decision violations instead of
    structural errors.
    """
    if rec.ggml_type != 26:
        raise ComparisonError(f"{role} {_format_key(rec.key)}: expected I32 for {rec.name}")
    if rec.ne[1:] != (1, 1, 1):
        raise ComparisonError(
            f"{role} {_format_key(rec.key)}: {rec.name} must be 1-D selection, got {rec.ne}"
        )
    vals = [int(x) for x in rec.data.tolist()]
    if len(set(vals)) != len(vals):
        msg = (
            f"{role} {_format_key(rec.key)}: duplicate expert IDs in {rec.name} "
            f"(unique={len(set(vals))} != size={len(vals)})"
        )
        if strict_raise:
            raise ComparisonError(msg)
        return set(), msg
    bad = [v for v in vals if v < 0 or v >= n_experts]
    if bad:
        msg = f"{role} {_format_key(rec.key)}: out-of-range expert IDs {bad} in {rec.name} (expected 0..{n_experts - 1})"
        if strict_raise:
            raise ComparisonError(msg)
        return set(), msg
    if len(vals) != k:
        msg = (
            f"{role} {_format_key(rec.key)}: selection cardinality mismatch in {rec.name} "
            f"(got {len(vals)}, expected {k})"
        )
        if strict_raise:
            raise ComparisonError(msg)
        return set(vals), msg
    return set(vals), None


def _canonical_moe_scores(
    rec: CaptureRecord,
    *,
    role: str,
    n_experts: int = 256,
) -> np.ndarray:
    """Validate ffn_moe_logits / native_moe_logits -> finite F64 vector of length n_experts."""
    if rec.ggml_type not in (0, 1):
        raise ComparisonError(f"{role} {_format_key(rec.key)}: {rec.name} must be F32 or F16")
    if rec.ne != (n_experts, 1, 1, 1):
        raise ComparisonError(
            f"{role} {_format_key(rec.key)}: {rec.name} expected shape ({n_experts}, 1, 1, 1), got {rec.ne}"
        )
    arr = rec.data.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        raise ComparisonError(f"{role} {_format_key(rec.key)}: non-finite values in {rec.name}")
    return arr


def _annotate_topk_scores(
    ref_vis_blocks: set[int],
    cand_vis_blocks: set[int],
    ref_vis_scores: np.ndarray,
    k_blocks: int = 512,
) -> dict[str, Any]:
    """Summarize canonical visible reference indexer_score values around a top-k disagreement."""
    n_vis = ref_vis_scores.size
    visible_indices = set(range(n_vis))
    ref_visible = sorted(ref_vis_blocks & visible_indices)
    unselected_visible = sorted(visible_indices - ref_vis_blocks)

    missing = sorted(ref_vis_blocks - cand_vis_blocks)
    extra = sorted(cand_vis_blocks - ref_vis_blocks)

    ref_min_sel = float(min(ref_vis_scores[b] for b in ref_visible)) if ref_visible else float("nan")
    ref_max_unsel = (
        float(max(ref_vis_scores[b] for b in unselected_visible)) if unselected_visible else float("-inf")
    )
    tau = float(np.sort(ref_vis_scores)[-k_blocks]) if n_vis >= k_blocks else ref_min_sel
    cutoff_margin = (
        float(ref_min_sel - ref_max_unsel)
        if math.isfinite(ref_min_sel) and math.isfinite(ref_max_unsel)
        else float("nan")
    )
    missing_scores = [{"block": b, "ref_score": float(ref_vis_scores[b])} for b in missing]
    extra_scores = [{"block": b, "ref_score": float(ref_vis_scores[b])} for b in extra]
    missing_vals = [float(ref_vis_scores[b]) for b in missing]
    extra_vals = [float(ref_vis_scores[b]) for b in extra]
    max_swap_gap = (
        float(max(missing_vals) - min(extra_vals))
        if missing_vals and extra_vals
        else float("nan")
    )
    return {
        "visible_pools": n_vis,
        "tau": tau,
        "ref_min_selected_score": ref_min_sel,
        "ref_max_unselected_score": ref_max_unsel,
        "ref_cutoff_margin": cutoff_margin,
        "max_swap_score_gap": max_swap_gap,
        "missing_block_scores": missing_scores[:12],
        "extra_block_scores": extra_scores[:12],
    }


def _compare_capture_pair(
    ref: CaptureRecord,
    cand: CaptureRecord,
    *,
    compress_ratio: int = 4,
    k_blocks: int = 512,
) -> dict[str, Any]:
    if ref.name not in QSA_CANONICAL_NAMES:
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
    if ref.ne != cand.ne:
        base_entry["cand_ne"] = list(cand.ne)
    if ref.ggml_type != cand.ggml_type:
        base_entry["cand_dtype"] = DTYPE_NAMES[cand.ggml_type]

    # 1. indexer_top_k: duplicate-free, canonicalized to visible pools [0, visible_pools)
    if ref.name == "indexer_top_k":
        r_vis, _ = _canonical_topk(
            ref, role="reference", compress_ratio=compress_ratio, k_blocks=k_blocks, strict_raise=True
        )
        c_vis, cand_err = _canonical_topk(
            cand, role="candidate", compress_ratio=compress_ratio, k_blocks=k_blocks, strict_raise=False
        )
        missing = sorted(r_vis - c_vis)
        extra = sorted(c_vis - r_vis)
        exact = (cand_err is None) and (len(missing) == 0) and (len(extra) == 0)
        base_entry.update(
            {
                "kind": "unordered_int_set",
                "exact_match": exact,
                "visible_pools": _visible_pools(ref.step, compress_ratio),
                "count": len(r_vis),
                "missing_count": len(missing),
                "extra_count": len(extra),
                "missing_sample": missing[:8],
                "extra_sample": extra[:8],
                "validation_error": cand_err,
            }
        )
        return base_entry

    # 2. indexer_sel: canonicalized to selected cells in [0, step]
    if ref.name == "indexer_sel":
        r_sel, _ = _canonical_sel(ref, role="reference", strict_raise=True)
        c_sel, cand_err = _canonical_sel(cand, role="candidate", strict_raise=False)
        missing = sorted(r_sel - c_sel)
        extra = sorted(c_sel - r_sel)
        exact = (cand_err is None) and (len(missing) == 0) and (len(extra) == 0)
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
                "validation_error": cand_err,
            }
        )
        return base_entry

    # 3. indexer_score (inline capture): finite or -inf only, canonicalized to [0, visible_pools)
    if ref.name == "indexer_score":
        r_vis = _canonical_score(ref, role="reference", compress_ratio=compress_ratio)
        c_vis = _canonical_score(cand, role="candidate", compress_ratio=compress_ratio)
        max_abs, rel_rms = _rel_rms(r_vis, c_vis)
        base_entry.update(
            {
                "kind": "score",
                "visible_pools": int(r_vis.size),
                "max_abs": max_abs,
                "rel_rms": rel_rms,
            }
        )
        return base_entry

    # 4. Ordered integer records (e.g., ple_rows)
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

    # 5. General float records (must be strictly finite)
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


def compare_capture_files(
    ref_cap_path: Path,
    cand_cap_path: Path,
    ref_scores_path: Path | None = None,
    *,
    ref_records: dict[tuple[int, int, int, str], CaptureRecord] | None = None,
    cand_records: dict[tuple[int, int, int, str], CaptureRecord] | None = None,
    ref_score_records: dict[tuple[int, int, int, str], CaptureRecord] | None = None,
    compress_ratio: int = 4,
    k_blocks: int = 512,
) -> dict[str, Any]:
    if ref_records is None:
        ref_records = read_captures(ref_cap_path)
    if cand_records is None:
        cand_records = read_captures(cand_cap_path)
    if ref_score_records is None:
        if ref_scores_path is not None:
            ref_score_records = read_captures(ref_scores_path)
        else:
            ref_score_records = {k: v for k, v in ref_records.items() if v.name == "indexer_score"}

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
    groups: dict[tuple[str, int, int], list[dict[str, Any]]] = {}

    for key in sorted(ref_keys):
        res = _compare_capture_pair(
            ref_records[key],
            cand_records[key],
            compress_ratio=compress_ratio,
            k_blocks=k_blocks,
        )
        if res["name"] in ("indexer_top_k", "indexer_sel") and not res["exact_match"]:
            skey = (res["step"], res["layer"], res["occurrence"], "indexer_score")
            if (
                res["name"] == "indexer_top_k"
                and res.get("validation_error") is None
                and skey in ref_score_records
            ):
                r_vis_b, _ = _canonical_topk(
                    ref_records[key],
                    role="reference",
                    compress_ratio=compress_ratio,
                    k_blocks=k_blocks,
                )
                c_vis_b, _ = _canonical_topk(
                    cand_records[key],
                    role="candidate",
                    compress_ratio=compress_ratio,
                    k_blocks=k_blocks,
                    strict_raise=False,
                )
                r_vis_sc = _canonical_score(
                    ref_score_records[skey], role="reference", compress_ratio=compress_ratio
                )
                res["ref_score_context"] = _annotate_topk_scores(
                    r_vis_b, c_vis_b, r_vis_sc, k_blocks=k_blocks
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
        if kind in ("float", "score"):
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


def _parse_step_spec(spec: str, token_count: int) -> list[int]:
    steps: set[int] = set()
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            lo_s, hi_s = item.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo < 0 or hi < lo or hi >= token_count:
                raise ComparisonError(f"invalid step range {item!r} for token_count={token_count}")
            steps.update(range(lo, hi + 1))
        else:
            v = int(item)
            if v < 0 or v >= token_count:
                raise ComparisonError(f"invalid step {v} for token_count={token_count}")
            steps.add(v)
    return sorted(steps)


def _split_capture_point(label: str) -> tuple[str, int]:
    if "-" in label:
        base, suffix = label.rsplit("-", 1)
        if suffix.isdigit():
            return base, int(suffix)
    return label, -1


def expected_capture_points(bounds: dict[str, Any]) -> set[tuple[str, int]]:
    cp = bounds.get("capture_points")
    if not cp:
        return set()
    pts: set[tuple[str, int]] = set()
    for il in cp.get("l_last_layers", []):
        pts.add(("l_last", int(il)))
    for label in cp.get("ple_records", []):
        pts.add(_split_capture_point(label))
    for label in cp.get("head_records", []):
        pts.add(_split_capture_point(label))
    qsa_layers = [int(il) for il in cp.get("qsa_layers", [])]
    for name in cp.get("qsa_records", []):
        for il in qsa_layers:
            pts.add((name, il))
    return pts


def expected_decision_points(
    bounds: dict[str, Any],
) -> tuple[set[tuple[str, int]], set[tuple[str, int]], set[tuple[str, int]]]:
    """Return (ref_required, ref_optional, cand_required) decision (name, layer) sets."""
    dcp = bounds.get("decision_capture_points")
    if not dcp:
        return set(), set(), set()
    moe_layers = [int(il) for il in dcp.get("moe_layers", [])]
    qsa_layers = [int(il) for il in dcp.get("qsa_layers", [])]
    ref_req: set[tuple[str, int]] = set()
    ref_opt: set[tuple[str, int]] = set()
    cand_req: set[tuple[str, int]] = set()
    for name in dcp.get("ref_moe_records", []):
        target = ref_opt if name == "ffn_moe_weights" else ref_req
        for il in moe_layers:
            target.add((str(name), il))
    for name in dcp.get("ref_qsa_records", []):
        for il in qsa_layers:
            ref_req.add((str(name), il))
    for name in dcp.get("cand_moe_records", []):
        for il in moe_layers:
            cand_req.add((str(name), il))
    for name in dcp.get("cand_qsa_records", []):
        for il in qsa_layers:
            cand_req.add((str(name), il))
    return ref_req, ref_opt, cand_req


def _load_manifest(logits_path: Path, manifest_override: Path | None) -> tuple[dict[str, Any] | None, Path | None]:
    mpath = manifest_override or Path(f"{logits_path}.manifest.json")
    if not mpath.is_file():
        if manifest_override is not None:
            raise ComparisonError(f"missing manifest file: {manifest_override}")
        return None, None
    return json.loads(mpath.read_text(encoding="utf-8")), mpath


def _make_criterion(
    name: str,
    status: str,  # "PASS", "FAIL", "INCOMPLETE", or "UNMEASURABLE"
    value: float | int | None,
    bound: float | int | None,
    worst_offender: dict[str, Any],
    detail: str = "",
    exact_violation: bool = False,
    floor_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    assert status in ("PASS", "FAIL", "INCOMPLETE", "UNMEASURABLE")
    passed = status == "PASS"
    if status == "INCOMPLETE" or value is None or bound is None:
        ratio: float | None = None
    elif exact_violation:
        ratio = None
    elif bound == 0:
        ratio = 0.0 if value == 0 else None
        if value != 0:
            exact_violation = True
    else:
        ratio = float(value) / float(bound)
    entry: dict[str, Any] = {
        "name": name,
        "status": status,
        "passed": passed,
        "incomplete": status == "INCOMPLETE",
        "unmeasurable": status == "UNMEASURABLE",
        "value": value,
        "bound": bound,
        "ratio": ratio,
        "exact_violation": exact_violation,
        "worst_offender": worst_offender,
        "detail": detail,
    }
    if floor_stats is not None:
        entry["floor_stats"] = floor_stats
    return entry


def _load_full_corpus_ids(
    *,
    ref_logits: Path,
    ids_file: Path | None,
    ref_manifest: Path | None,
    lg: dict[str, Any],
    expected_count: int | None,
) -> tuple[list[int] | None, str]:
    if ids_file is not None:
        if not ids_file.is_file():
            raise ComparisonError(f"missing --ids-file: {ids_file}")
        ids = [int(x) for x in ids_file.read_text(encoding="utf-8").split()]
        return ids, f"ids-file:{ids_file.name}"
    manifest_path = ref_manifest or Path(f"{ref_logits}.manifest.json")
    if manifest_path.is_file():
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(doc.get("tokens"), list):
            return [int(x) for x in doc["tokens"]], f"manifest:{manifest_path.name}"
    if expected_count is not None and lg["count"] == expected_count and lg["positions"] == list(range(expected_count)):
        return list(lg["tokens"]), "logits_rows"
    return None, "unavailable"


def _extract_manifest_n_ctx(doc: dict[str, Any] | None) -> int | None:
    if not isinstance(doc, dict):
        return None
    if doc.get("n_ctx") is not None:
        return int(doc["n_ctx"])
    ctx = doc.get("context")
    if isinstance(ctx, dict) and ctx.get("n_ctx") is not None:
        return int(ctx["n_ctx"])
    return None


def _evaluate_corpus_and_coverage(
    *,
    ref_logits: Path,
    cand_logits: Path,
    lg: dict[str, Any],
    ref_records: dict[tuple[int, int, int, str], CaptureRecord] | None,
    ref_decision_records: dict[tuple[int, int, int, str], CaptureRecord] | None,
    cand_decision_records: dict[tuple[int, int, int, str], CaptureRecord] | None,
    bounds: dict[str, Any],
    corpus_name: str | None,
    ids_file: Path | None,
    ref_manifest: Path | None,
    cand_manifest: Path | None,
    logits_only: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    criteria: list[dict[str, Any]] = []
    corpora = bounds.get("corpora") or {}

    ref_manifest_doc, _ = _load_manifest(ref_logits, ref_manifest)
    cand_manifest_doc, _ = _load_manifest(cand_logits, cand_manifest)
    ref_n_ctx = _extract_manifest_n_ctx(ref_manifest_doc)
    cand_n_ctx = _extract_manifest_n_ctx(cand_manifest_doc)
    context_info: dict[str, Any] = {
        "corpus": corpus_name,
        "ref_n_ctx": ref_n_ctx,
        "cand_n_ctx": cand_n_ctx,
        "expected_n_ctx": None,
    }

    # 1. Corpus ID hash, frozen n_ctx, and step-set verification
    selected_corpus = corpus_name
    corp_entry: dict[str, Any] | None = None
    if selected_corpus is not None:
        if selected_corpus not in corpora:
            criteria.append(
                _make_criterion(
                    "corpus_coverage",
                    "FAIL",
                    1,
                    0,
                    {"record": f"corpus:{selected_corpus}"},
                    detail=f"unknown corpus {selected_corpus!r}; known={sorted(corpora)}",
                    exact_violation=True,
                )
            )
            return criteria, context_info
        corp_entry = corpora[selected_corpus]

    full_ids, id_source = _load_full_corpus_ids(
        ref_logits=ref_logits,
        ids_file=ids_file,
        ref_manifest=ref_manifest,
        lg=lg,
        expected_count=int(corp_entry["token_count"]) if corp_entry else None,
    )

    # Auto-detect corpus if --corpus omitted but full IDs match a registered corpus hash
    if selected_corpus is None and full_ids is not None:
        digest = hashlib.sha256(" ".join(str(x) for x in full_ids).encode("utf-8")).hexdigest()
        for cname, centry in corpora.items():
            if centry.get("ids_sha256") == digest and int(centry.get("token_count", -1)) == len(full_ids):
                selected_corpus = cname
                corp_entry = centry
                break
        if selected_corpus is None and ids_file is not None:
            criteria.append(
                _make_criterion(
                    "corpus_coverage",
                    "FAIL",
                    1,
                    0,
                    {"record": id_source},
                    detail=f"ids_sha256 {digest} does not match any corpus in bounds",
                    exact_violation=True,
                )
            )
            return criteria, context_info

    context_info["corpus"] = selected_corpus
    expected_steps: list[int] | None = None
    expected_token_count: int | None = None
    if corp_entry is not None:
        exp_count = int(corp_entry["token_count"])
        expected_token_count = exp_count
        exp_hash = str(corp_entry["ids_sha256"])
        exp_n_ctx = int(corp_entry["n_ctx"]) if corp_entry.get("n_ctx") is not None else None
        context_info["expected_n_ctx"] = exp_n_ctx
        if full_ids is None:
            criteria.append(
                _make_criterion(
                    "corpus_coverage",
                    "FAIL",
                    1,
                    0,
                    {"record": f"corpus:{selected_corpus}"},
                    detail="cannot verify full corpus IDs hash (provide --ids-file or manifest.json)",
                    exact_violation=True,
                )
            )
            return criteria, context_info
        actual_hash = hashlib.sha256(" ".join(str(x) for x in full_ids).encode("utf-8")).hexdigest()
        if len(full_ids) != exp_count or actual_hash != exp_hash:
            criteria.append(
                _make_criterion(
                    "corpus_coverage",
                    "FAIL",
                    1,
                    0,
                    {"record": f"corpus:{selected_corpus}"},
                    detail=(
                        f"corpus ID hash/count mismatch ({id_source}): got len={len(full_ids)} "
                        f"sha256={actual_hash[:12]} expected len={exp_count} sha256={exp_hash[:12]}"
                    ),
                    exact_violation=True,
                )
            )
            return criteria, context_info
        if ids_file is not None and corp_entry.get("ids_file_sha256"):
            raw_hash = hashlib.sha256(ids_file.read_bytes()).hexdigest()
            exp_raw_hash = str(corp_entry["ids_file_sha256"])
            if raw_hash != exp_raw_hash:
                criteria.append(
                    _make_criterion(
                        "corpus_coverage",
                        "FAIL",
                        1,
                        0,
                        {"record": f"corpus:{selected_corpus}"},
                        detail=(
                            f"raw ids_file sha256 mismatch ({id_source}): "
                            f"got {raw_hash[:12]} expected {exp_raw_hash[:12]}"
                        ),
                        exact_violation=True,
                    )
                )
                return criteria, context_info
        if exp_n_ctx is not None:
            if ref_n_ctx is None:
                criteria.append(
                    _make_criterion(
                        "corpus_coverage",
                        "FAIL",
                        1,
                        0,
                        {"record": f"corpus:{selected_corpus}"},
                        detail=f"cannot verify reference n_ctx (expected {exp_n_ctx}); provide --ref-manifest or .manifest.json",
                        exact_violation=True,
                    )
                )
                return criteria, context_info
            if ref_n_ctx != exp_n_ctx:
                criteria.append(
                    _make_criterion(
                        "corpus_coverage",
                        "FAIL",
                        abs(ref_n_ctx - exp_n_ctx),
                        0,
                        {"record": f"corpus:{selected_corpus}"},
                        detail=f"reference n_ctx={ref_n_ctx} != frozen n_ctx={exp_n_ctx}",
                        exact_violation=True,
                    )
                )
                return criteria, context_info
        # Verify recorded logit tokens match the verified corpus IDs at every recorded position
        for pos, tok in zip(lg["positions"], lg["tokens"]):
            if pos >= len(full_ids) or full_ids[pos] != tok:
                criteria.append(
                    _make_criterion(
                        "corpus_coverage",
                        "FAIL",
                        1,
                        0,
                        {"step": pos, "record": f"corpus:{selected_corpus}"},
                        detail=f"recorded token {tok} at step {pos} != corpus ID {full_ids[pos] if pos < len(full_ids) else 'OOB'}",
                        exact_violation=True,
                    )
                )
                return criteria, context_info
        if corp_entry.get("filtered_steps"):
            expected_steps = _parse_step_spec(str(corp_entry["filtered_steps"]), exp_count)
        else:
            expected_steps = list(range(exp_count))
        if lg["positions"] != expected_steps:
            missing_s = sorted(set(expected_steps) - set(lg["positions"]))
            extra_s = sorted(set(lg["positions"]) - set(expected_steps))
            criteria.append(
                _make_criterion(
                    "corpus_coverage",
                    "FAIL",
                    len(missing_s) + len(extra_s),
                    0,
                    {"record": f"corpus:{selected_corpus}"},
                    detail=(
                        f"logit steps do not match corpus {selected_corpus}: "
                        f"missing={missing_s[:8]} extra={extra_s[:8]}"
                    ),
                    exact_violation=True,
                )
            )
            return criteria, context_info
        ctx_bits = []
        if ref_n_ctx is not None:
            ctx_bits.append(f"ref_n_ctx={ref_n_ctx}")
        if cand_n_ctx is not None:
            ctx_bits.append(f"cand_n_ctx={cand_n_ctx}")
        ctx_str = (", " + ", ".join(ctx_bits)) if ctx_bits else ""
        criteria.append(
            _make_criterion(
                "corpus_coverage",
                "PASS",
                0,
                0,
                {"record": f"corpus:{selected_corpus}"},
                detail=(
                    f"verified {selected_corpus} ({exp_count} ids, sha256={exp_hash[:12]}, "
                    f"{len(expected_steps)} steps via {id_source}{ctx_str})"
                ),
            )
        )

    # 2. Exact capture_points x expected_steps coverage (when captures are present)
    if not logits_only and ref_records is not None:
        req_points = expected_capture_points(bounds)
        if req_points:
            step_list = expected_steps if expected_steps is not None else list(lg["positions"])
            expected_keys = {(s, layer, name) for s in step_list for (name, layer) in req_points}
            # Allow optional inline indexer_score alongside the required capture_points
            actual_keys = {
                (k[0], k[1], k[3]) for k in ref_records.keys() if k[3] != "indexer_score"
            }
            missing_k = sorted(expected_keys - actual_keys)
            extra_k = sorted(actual_keys - expected_keys)
            if missing_k or extra_k:
                sample_m = [f"({s},{n if l < 0 else f'{n}-{l}'})" for s, l, n in missing_k[:6]]
                sample_e = [f"({s},{n if l < 0 else f'{n}-{l}'})" for s, l, n in extra_k[:6]]
                criteria.append(
                    _make_criterion(
                        "capture_coverage",
                        "FAIL",
                        len(missing_k) + len(extra_k),
                        0,
                        {"record": "capture_points"},
                        detail=f"missing={len(missing_k)} {sample_m} extra={len(extra_k)} {sample_e}",
                        exact_violation=True,
                    )
                )
            else:
                criteria.append(
                    _make_criterion(
                        "capture_coverage",
                        "PASS",
                        0,
                        0,
                        {"record": "capture_points"},
                        detail=f"exact {len(step_list)} steps x {len(req_points)} capture points ({len(expected_keys)} records)",
                    )
                )

        # 3. Exact all-step decision_capture_points coverage (schema v3 injected mode)
        ref_dec_req, ref_dec_opt, cand_dec_req = expected_decision_points(bounds)
        if ref_dec_req or cand_dec_req:
            if expected_token_count is not None:
                all_steps = list(range(expected_token_count))
            elif ref_decision_records:
                all_steps = sorted({k[0] for k in ref_decision_records.keys()})
            else:
                all_steps = list(lg["positions"])

            ref_dec_keys = {(k[0], k[1], k[3]) for k in (ref_decision_records or {}).keys()}
            cand_dec_keys = {(k[0], k[1], k[3]) for k in (cand_decision_records or {}).keys()}

            exp_ref_req = {(s, layer, name) for s in all_steps for (name, layer) in ref_dec_req}
            exp_ref_allowed = exp_ref_req | {
                (s, layer, name) for s in all_steps for (name, layer) in ref_dec_opt
            }
            exp_cand_req = {(s, layer, name) for s in all_steps for (name, layer) in cand_dec_req}

            ref_miss = sorted(exp_ref_req - ref_dec_keys)
            ref_extra = sorted(ref_dec_keys - exp_ref_allowed)
            cand_miss = sorted(exp_cand_req - cand_dec_keys)
            cand_extra = sorted(cand_dec_keys - exp_cand_req)
            total_err = len(ref_miss) + len(ref_extra) + len(cand_miss) + len(cand_extra)
            if total_err > 0:
                parts = []
                if ref_miss:
                    parts.append(f"ref_missing={len(ref_miss)} {ref_miss[:4]}")
                if ref_extra:
                    parts.append(f"ref_extra={len(ref_extra)} {ref_extra[:4]}")
                if cand_miss:
                    parts.append(f"cand_missing={len(cand_miss)} {cand_miss[:4]}")
                if cand_extra:
                    parts.append(f"cand_extra={len(cand_extra)} {cand_extra[:4]}")
                criteria.append(
                    _make_criterion(
                        "decision_coverage",
                        "FAIL",
                        total_err,
                        0,
                        {"record": "decision_capture_points"},
                        detail="; ".join(parts),
                        exact_violation=True,
                    )
                )
            else:
                criteria.append(
                    _make_criterion(
                        "decision_coverage",
                        "PASS",
                        0,
                        0,
                        {"record": "decision_capture_points"},
                        detail=(
                            f"exact {len(all_steps)} steps x ({len(ref_dec_req)} ref / "
                            f"{len(cand_dec_req)} cand) decision records"
                        ),
                    )
                )

    return criteria, context_info


def _evaluate_qsa_gate(
    ref_records: dict[tuple[int, int, int, str], CaptureRecord],
    cand_records: dict[tuple[int, int, int, str], CaptureRecord],
    ref_score_records: dict[tuple[int, int, int, str], CaptureRecord],
    cand_score_records: dict[tuple[int, int, int, str], CaptureRecord],
    qsa_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    k_blocks = int(qsa_cfg["k_blocks"])
    compress_ratio = int(qsa_cfg.get("compress_ratio", 4))
    delta_mult = float(qsa_cfg["delta_multiplier"])
    score_err_mult = float(qsa_cfg.get("score_err_bound_multiplier", 3.0))
    exact_ties_allowed = bool(qsa_cfg.get("exact_ties_allowed", True))
    frozen_cal_err_raw = qsa_cfg.get("calibrated_score_error")
    frozen_cal_err: float | None = None if frozen_cal_err_raw is None else float(frozen_cal_err_raw)

    criteria: list[dict[str, Any]] = []

    topk_keys = sorted(k for k in ref_records if k[3] == "indexer_top_k")
    sel_keys = sorted(k for k in ref_records if k[3] == "indexer_sel")
    if not topk_keys or not sel_keys:
        criteria.append(
            _make_criterion(
                "qsa_selection",
                "FAIL",
                1,
                0,
                {"record": "indexer_top_k/indexer_sel"},
                detail="missing required QSA selection records",
                exact_violation=True,
            )
        )
        return criteria

    # Validate top-k (duplicate-free, visible-pool canonical) and sel (mask + tail decomposition).
    swapped_positions: list[tuple[int, int, int, set[int], set[int]]] = []
    topk_by_pos: dict[tuple[int, int, int], tuple[set[int], set[int]]] = {}

    for key in topk_keys:
        step, layer, occ, _ = key
        r_vis, _ = _canonical_topk(
            ref_records[key],
            role="reference",
            compress_ratio=compress_ratio,
            k_blocks=k_blocks,
            strict_raise=True,
        )
        c_vis, cand_err = _canonical_topk(
            cand_records[key],
            role="candidate",
            compress_ratio=compress_ratio,
            k_blocks=k_blocks,
            strict_raise=False,
        )
        if cand_err is not None:
            criteria.append(
                _make_criterion(
                    "qsa_selection",
                    "FAIL",
                    1,
                    0,
                    {"step": step, "layer": layer, "record": f"indexer_top_k-{layer}"},
                    detail=cand_err,
                    exact_violation=True,
                )
            )
            return criteria
        topk_by_pos[(step, layer, occ)] = (r_vis, c_vis)
        missing = r_vis - c_vis
        extra = c_vis - r_vis
        if missing or extra:
            swapped_positions.append((step, layer, occ, missing, extra))

    # Verify exact block + incomplete-tail decomposition for EVERY indexer_sel record.
    tail_failures: list[dict[str, Any]] = []
    for key in sel_keys:
        step, layer, occ, _ = key
        r_sel, _ = _canonical_sel(ref_records[key], role="reference", strict_raise=True)
        c_sel, cand_sel_err = _canonical_sel(cand_records[key], role="candidate", strict_raise=False)
        if cand_sel_err is not None:
            tail_failures.append(
                {
                    "step": step,
                    "layer": layer,
                    "record": f"indexer_sel-{layer}",
                    "unexpected_count": 1,
                    "detail": cand_sel_err,
                }
            )
            continue
        n_vis = _visible_pools(step, compress_ratio)
        tail_cells = set(range(n_vis * compress_ratio, step + 1))
        if (step, layer, occ) not in topk_by_pos:
            if r_sel != c_sel:
                diff = sorted(r_sel ^ c_sel)
                tail_failures.append(
                    {
                        "step": step,
                        "layer": layer,
                        "record": f"indexer_sel-{layer}",
                        "unexpected_cells": diff[:8],
                        "unexpected_count": len(diff),
                    }
                )
            continue
        r_vis_b, c_vis_b = topk_by_pos[(step, layer, occ)]
        exp_r_cells = {compress_ratio * b + r for b in r_vis_b for r in range(compress_ratio)} | tail_cells
        exp_c_cells = {compress_ratio * b + r for b in c_vis_b for r in range(compress_ratio)} | tail_cells
        if r_sel != exp_r_cells:
            raise ComparisonError(
                f"reference indexer_sel-{layer} at step={step} inconsistent with indexer_top_k + tail"
            )
        if c_sel != exp_c_cells:
            diff = sorted(c_sel ^ exp_c_cells)
            tail_failures.append(
                {
                    "step": step,
                    "layer": layer,
                    "record": f"indexer_sel-{layer}",
                    "unexpected_cells": diff[:8],
                    "unexpected_count": len(diff),
                }
            )

    if tail_failures:
        worst = max(tail_failures, key=lambda x: x["unexpected_count"])
        detail = worst.get("detail") or (
            f"indexer_sel tail/mask mismatch ({len(tail_failures)} record(s); "
            f"worst step={worst['step']} layer={worst['layer']} cells={worst.get('unexpected_cells')})"
        )
        criteria.append(
            _make_criterion(
                "qsa_selection",
                "FAIL",
                len(tail_failures),
                0,
                worst,
                detail=detail,
                exact_violation=True,
            )
        )
        return criteria

    # Evaluate qsa_score_err whenever both reference and candidate score captures are supplied.
    have_both_scores = bool(ref_score_records) and bool(cand_score_records)
    if have_both_scores:
        common_score_keys = sorted(
            k for k in (set(ref_score_records.keys()) & set(cand_score_records.keys())) if k[3] == "indexer_score"
        )
        worst_sc_err = 0.0
        worst_sc_key: tuple[int, int, int, str] | None = None
        measured_pairs = 0
        for skey in common_score_keys:
            r_sc = _canonical_score(ref_score_records[skey], role="reference", compress_ratio=compress_ratio)
            c_sc = _canonical_score(cand_score_records[skey], role="candidate", compress_ratio=compress_ratio)
            if r_sc.size == 0:
                continue
            measured_pairs += 1
            err = float(np.max(np.abs(c_sc - r_sc)))
            if err >= worst_sc_err:
                worst_sc_err = err
                worst_sc_key = skey
        wo_sc = (
            {"step": worst_sc_key[0], "layer": worst_sc_key[1], "record": f"indexer_score-{worst_sc_key[1]}"}
            if worst_sc_key
            else {"record": "indexer_score"}
        )
        if measured_pairs == 0:
            criteria.append(
                _make_criterion(
                    "qsa_score_err",
                    "FAIL",
                    1,
                    0,
                    wo_sc,
                    detail="score captures provided but no common visible-pool indexer_score records found",
                    exact_violation=True,
                )
            )
        elif frozen_cal_err is None:
            criteria.append(
                _make_criterion(
                    "qsa_score_err",
                    "INCOMPLETE",
                    worst_sc_err,
                    None,
                    wo_sc,
                    detail=(
                        f"frozen calibrated_score_error is null in bounds; measured max abs score error="
                        f"{_fmt_float(worst_sc_err)} over {measured_pairs} (step,layer) pairs"
                    ),
                )
            )
        else:
            score_bound = score_err_mult * frozen_cal_err
            ok = worst_sc_err <= score_bound
            criteria.append(
                _make_criterion(
                    "qsa_score_err",
                    "PASS" if ok else "FAIL",
                    worst_sc_err,
                    score_bound,
                    wo_sc,
                    detail=(
                        f"{score_err_mult:g}x frozen calibrated_score_error ({_fmt_float(frozen_cal_err)}) "
                        f"across {measured_pairs} (step,layer) pairs"
                    ),
                )
            )

    if not swapped_positions:
        criteria.append(
            _make_criterion(
                "qsa_selection",
                "PASS",
                0.0,
                0.0,
                {"record": "indexer_top_k/indexer_sel"},
                detail=f"exact visible-pool match on all {len(topk_keys)} indexer_top_k and {len(sel_keys)} indexer_sel records",
            )
        )
        return criteria

    # Swaps occurred: must have BOTH reference and candidate score captures.
    if not have_both_scores:
        step, layer, _, missing, extra = swapped_positions[0]
        criteria.append(
            _make_criterion(
                "qsa_selection",
                "FAIL",
                len(swapped_positions),
                0,
                {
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
        )
        return criteria

    delta: float | None = None if frozen_cal_err is None else (delta_mult * frozen_cal_err)
    worst_violation: dict[str, Any] | None = None
    worst_dist = -1.0
    worst_any: dict[str, Any] = {}
    any_nonzero_swap = False
    hard_violation = False

    for step, layer, occ, missing, extra in swapped_positions:
        skey = (step, layer, occ, "indexer_score")
        if skey not in ref_score_records or skey not in cand_score_records:
            criteria.append(
                _make_criterion(
                    "qsa_selection",
                    "FAIL",
                    1,
                    0,
                    {"step": step, "layer": layer, "record": f"indexer_score-{layer}"},
                    detail=f"missing ref or cand indexer_score for swapped step={step} layer={layer}",
                    exact_violation=True,
                )
            )
            return criteria
        vis_scores = _canonical_score(
            ref_score_records[skey], role="reference", compress_ratio=compress_ratio
        )
        _canonical_score(cand_score_records[skey], role="candidate", compress_ratio=compress_ratio)
        if vis_scores.size <= k_blocks:
            criteria.append(
                _make_criterion(
                    "qsa_selection",
                    "FAIL",
                    len(missing),
                    0,
                    {"step": step, "layer": layer, "record": f"indexer_top_k-{layer}"},
                    detail=f"swap at step={step} layer={layer} with only {vis_scores.size} <= {k_blocks} visible pools",
                    exact_violation=True,
                )
            )
            return criteria
        tau = float(np.sort(vis_scores)[-k_blocks])
        for role, blocks in (("dropped", missing), ("added", extra)):
            for b in sorted(blocks):
                sc_b = float(vis_scores[b])
                dist = abs(sc_b - tau)
                if dist > 0.0:
                    any_nonzero_swap = True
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
                    "frozen_calibrated_score_error": frozen_cal_err,
                }
                if dist > worst_dist:
                    worst_dist = dist
                    worst_any = info
                if delta is not None:
                    near_tie = (dist == 0.0 and exact_ties_allowed) or (dist <= delta)
                    if not near_tie:
                        if worst_violation is None or dist > worst_violation["dist_to_tau"]:
                            worst_violation = info
                        if delta == 0.0:
                            hard_violation = True

    if delta is None:
        if not any_nonzero_swap and exact_ties_allowed:
            criteria.append(
                _make_criterion(
                    "qsa_selection",
                    "PASS",
                    0.0,
                    0.0,
                    worst_any,
                    detail=f"all {len(swapped_positions)} swapped layer-step(s) are exact ties at tau",
                )
            )
        else:
            criteria.append(
                _make_criterion(
                    "qsa_selection",
                    "INCOMPLETE",
                    max(0.0, worst_dist),
                    None,
                    worst_any,
                    detail=(
                        f"{len(swapped_positions)} non-tie QSA swap(s) (max |score-tau|={_fmt_float(worst_dist)}) "
                        f"cannot be judged while calibrated_score_error is null in bounds"
                    ),
                )
            )
        return criteria

    if worst_violation is not None:
        criteria.append(
            _make_criterion(
                "qsa_selection",
                "FAIL",
                worst_violation["dist_to_tau"],
                delta,
                worst_violation,
                detail=(
                    f"swap outside frozen near-tie band (delta={_fmt_float(delta)} = {delta_mult:g}x "
                    f"frozen cal_err={_fmt_float(frozen_cal_err)}): step={worst_violation['step']} "
                    f"layer={worst_violation['layer']} {worst_violation['role']} block={worst_violation['block']} "
                    f"|score-tau|={_fmt_float(worst_violation['dist_to_tau'])}"
                ),
                exact_violation=hard_violation,
            )
        )
        return criteria

    criteria.append(
        _make_criterion(
            "qsa_selection",
            "PASS",
            max(0.0, worst_dist),
            delta,
            worst_any,
            detail=(
                f"all {len(swapped_positions)} swapped layer-step(s) within frozen near-tie band "
                f"(delta={_fmt_float(delta)} = {delta_mult:g}x {_fmt_float(frozen_cal_err)})"
            ),
        )
    )
    return criteria


def _evaluate_qsa_injected_gate(
    ref_records: dict[tuple[int, int, int, str], CaptureRecord],
    cand_records: dict[tuple[int, int, int, str], CaptureRecord],
    *,
    k_blocks: int = 512,
    compress_ratio: int = 4,
) -> list[dict[str, Any]]:
    """Verify post-injection indexer_top_k and indexer_sel at filtered steps match reference exactly."""
    topk_keys = sorted(k for k in ref_records if k[3] == "indexer_top_k")
    sel_keys = sorted(k for k in ref_records if k[3] == "indexer_sel")
    if not topk_keys or not sel_keys:
        return [
            _make_criterion(
                "qsa_selection",
                "FAIL",
                1,
                0,
                {"record": "indexer_top_k/indexer_sel"},
                detail="missing required post-injection QSA selection records",
                exact_violation=True,
            )
        ]

    topk_by_pos: dict[tuple[int, int, int], tuple[set[int], set[int]]] = {}
    topk_mismatches: list[dict[str, Any]] = []
    for key in topk_keys:
        step, layer, occ, _ = key
        r_vis, _ = _canonical_topk(
            ref_records[key],
            role="reference",
            compress_ratio=compress_ratio,
            k_blocks=k_blocks,
            strict_raise=True,
        )
        c_vis, cand_err = _canonical_topk(
            cand_records[key],
            role="candidate",
            compress_ratio=compress_ratio,
            k_blocks=k_blocks,
            strict_raise=False,
        )
        if cand_err is not None:
            return [
                _make_criterion(
                    "qsa_selection",
                    "FAIL",
                    1,
                    0,
                    {"step": step, "layer": layer, "record": f"indexer_top_k-{layer}"},
                    detail=cand_err,
                    exact_violation=True,
                )
            ]
        topk_by_pos[(step, layer, occ)] = (r_vis, c_vis)
        if r_vis != c_vis:
            missing = sorted(r_vis - c_vis)
            extra = sorted(c_vis - r_vis)
            topk_mismatches.append(
                {
                    "step": step,
                    "layer": layer,
                    "record": f"indexer_top_k-{layer}",
                    "missing_count": len(missing),
                    "extra_count": len(extra),
                    "missing_sample": missing[:8],
                    "extra_sample": extra[:8],
                }
            )

    if topk_mismatches:
        worst = max(topk_mismatches, key=lambda x: x["missing_count"] + x["extra_count"])
        return [
            _make_criterion(
                "qsa_selection",
                "FAIL",
                len(topk_mismatches),
                0,
                worst,
                detail=(
                    f"post-injection indexer_top_k disagrees with reference on {len(topk_mismatches)} record(s); "
                    f"worst step={worst['step']} layer={worst['layer']}"
                ),
                exact_violation=True,
            )
        ]

    tail_failures: list[dict[str, Any]] = []
    for key in sel_keys:
        step, layer, occ, _ = key
        r_sel, _ = _canonical_sel(ref_records[key], role="reference", strict_raise=True)
        c_sel, cand_sel_err = _canonical_sel(cand_records[key], role="candidate", strict_raise=False)
        if cand_sel_err is not None:
            tail_failures.append(
                {
                    "step": step,
                    "layer": layer,
                    "record": f"indexer_sel-{layer}",
                    "unexpected_count": 1,
                    "detail": cand_sel_err,
                }
            )
            continue
        n_vis = _visible_pools(step, compress_ratio)
        tail_cells = set(range(n_vis * compress_ratio, step + 1))
        if (step, layer, occ) in topk_by_pos:
            r_vis_b, c_vis_b = topk_by_pos[(step, layer, occ)]
            exp_r_cells = {compress_ratio * b + r for b in r_vis_b for r in range(compress_ratio)} | tail_cells
            exp_c_cells = {compress_ratio * b + r for b in c_vis_b for r in range(compress_ratio)} | tail_cells
            if r_sel != exp_r_cells:
                raise ComparisonError(
                    f"reference indexer_sel-{layer} at step={step} inconsistent with indexer_top_k + tail"
                )
            if c_sel != exp_c_cells:
                diff = sorted(c_sel ^ exp_c_cells)
                tail_failures.append(
                    {
                        "step": step,
                        "layer": layer,
                        "record": f"indexer_sel-{layer}",
                        "unexpected_cells": diff[:8],
                        "unexpected_count": len(diff),
                    }
                )
        elif r_sel != c_sel:
            diff = sorted(r_sel ^ c_sel)
            tail_failures.append(
                {
                    "step": step,
                    "layer": layer,
                    "record": f"indexer_sel-{layer}",
                    "unexpected_cells": diff[:8],
                    "unexpected_count": len(diff),
                }
            )

    if tail_failures:
        worst = max(tail_failures, key=lambda x: x["unexpected_count"])
        detail = worst.get("detail") or (
            f"indexer_sel tail/mask mismatch ({len(tail_failures)} record(s); "
            f"worst step={worst['step']} layer={worst['layer']} cells={worst.get('unexpected_cells')})"
        )
        return [
            _make_criterion(
                "qsa_selection",
                "FAIL",
                len(tail_failures),
                0,
                worst,
                detail=detail,
                exact_violation=True,
            )
        ]

    return [
        _make_criterion(
            "qsa_selection",
            "PASS",
            0.0,
            0.0,
            {"record": "indexer_top_k/indexer_sel"},
            detail=f"exact post-injection match on all {len(topk_keys)} indexer_top_k and {len(sel_keys)} indexer_sel records",
        )
    ]


def evaluate_local_decision_pair(
    ref_scores: np.ndarray,
    cand_scores: np.ndarray,
    ref_set: set[int],
    cand_set: set[int],
    *,
    k: int,
    delta_multiplier: float = 4.0,
    delta_cap_rms_multiplier: float = 4e-3,
) -> dict[str, Any]:
    """Evaluate a single (step, layer) decision pair under the schema v3 local near-tie rule.

    Boundary tau = 0.5 * (s_k + s_{k+1}) over reference scores.
    delta = min(delta_multiplier * max_abs(cand - ref), delta_cap_rms_multiplier * rms(ref)).
    Ties break by lower id.
    """
    r_sc = np.asarray(ref_scores, dtype=np.float64)
    c_sc = np.asarray(cand_scores, dtype=np.float64)
    n = int(r_sc.size)
    diff = c_sc - r_sc
    max_abs = float(np.max(np.abs(diff))) if n > 0 else 0.0
    diff_norm = float(np.linalg.norm(diff)) if n > 0 else 0.0
    ref_norm = float(np.linalg.norm(r_sc)) if n > 0 else 0.0
    if ref_norm == 0.0:
        rel_rms = 0.0 if diff_norm == 0.0 else float("inf")
    else:
        rel_rms = diff_norm / ref_norm
    rms_ref = (ref_norm / math.sqrt(n)) if n > 0 else 0.0

    result: dict[str, Any] = {
        "n": n,
        "k": k,
        "max_abs": max_abs,
        "rel_rms": rel_rms,
        "rms_ref": rms_ref,
        "flipped": False,
        "allowed": True,
        "missing": [],
        "extra": [],
        "tau": None,
        "margin": None,
        "delta": None,
        "delta_raw": None,
        "delta_cap": None,
        "delta_capped": False,
        "worst_member": None,
    }

    if ref_set == cand_set:
        return result

    result["flipped"] = True
    missing = sorted(ref_set - cand_set)
    extra = sorted(cand_set - ref_set)
    result["missing"] = missing
    result["extra"] = extra

    if n <= k:
        result["allowed"] = False
        result["worst_member"] = {
            "id": missing[0] if missing else (extra[0] if extra else -1),
            "role": "dropped" if missing else "added",
            "ref_score": float("nan"),
            "tau": float("nan"),
            "dist_to_tau": float("inf"),
            "delta": 0.0,
            "ratio": float("inf"),
            "exact_violation": True,
            "tie_break_violation": False,
        }
        return result

    part = np.partition(r_sc, [n - k - 1, n - k])
    s_k = float(part[n - k])
    s_k1 = float(part[n - k - 1])
    tau = 0.5 * (s_k + s_k1)
    margin = s_k - s_k1
    delta_raw = delta_multiplier * max_abs
    delta_cap = delta_cap_rms_multiplier * rms_ref
    delta = min(delta_raw, delta_cap)

    canon_set: set[int] | None = None
    if delta == 0.0:
        canon_set = set(sorted(range(n), key=lambda i: (-float(r_sc[i]), i))[:k])

    worst_member: dict[str, Any] | None = None
    worst_viol: dict[str, Any] | None = None
    all_ok = True

    for role, ids in (("dropped", missing), ("added", extra)):
        for b in ids:
            sc_b = float(r_sc[b])
            dist = abs(sc_b - tau)
            tie_break_violation = False
            if delta > 0.0:
                member_ok = dist <= delta
                ratio = dist / delta
                exact_v = False
            else:
                if dist == 0.0 and canon_set is not None and cand_set == canon_set:
                    member_ok = True
                    ratio = 0.0
                    exact_v = False
                else:
                    member_ok = False
                    ratio = float("inf")
                    exact_v = True
                    tie_break_violation = dist == 0.0
            m_info = {
                "id": b,
                "role": role,
                "ref_score": sc_b,
                "tau": tau,
                "margin": margin,
                "dist_to_tau": dist,
                "delta": delta,
                "delta_raw": delta_raw,
                "delta_cap": delta_cap,
                "delta_capped": delta_raw > delta_cap,
                "max_abs_score_err": max_abs,
                "rms_ref": rms_ref,
                "ratio": ratio,
                "exact_violation": exact_v,
                "tie_break_violation": tie_break_violation,
            }
            if worst_member is None or (
                (1 if m_info["exact_violation"] else 0, m_info["ratio"], m_info["dist_to_tau"])
                > (1 if worst_member["exact_violation"] else 0, worst_member["ratio"], worst_member["dist_to_tau"])
            ):
                worst_member = m_info
            if not member_ok:
                all_ok = False
                if worst_viol is None or (
                    (1 if m_info["exact_violation"] else 0, m_info["ratio"], m_info["dist_to_tau"])
                    > (1 if worst_viol["exact_violation"] else 0, worst_viol["ratio"], worst_viol["dist_to_tau"])
                ):
                    worst_viol = m_info

    result.update(
        {
            "allowed": all_ok,
            "tau": tau,
            "margin": margin,
            "delta": delta,
            "delta_raw": delta_raw,
            "delta_cap": delta_cap,
            "delta_capped": delta_raw > delta_cap,
            "worst_member": worst_viol if worst_viol is not None else worst_member,
        }
    )
    return result


class _FlooredPointAccumulator:
    """O(1)-memory per-point evaluator for continuous criteria with optional sensitivity floors.

    Enforces:
      - floor(p) = multiplier * dev(p) >= 0
      - if floored_mode and floor(p) > cap_multiplier * frozen_bound: point is UNMEASURABLE (never passes)
      - effective_bound(p) = max(frozen_bound, floor(p))  (a floor can NEVER lower a bound)
      - worst measurable point is ranked by value(p) / effective_bound(p)
    """

    def __init__(
        self,
        criterion_name: str,
        frozen_bound: float,
        *,
        multiplier: float = 3.0,
        cap_multiplier: float = 10.0,
        floored_mode: bool = False,
    ) -> None:
        self.criterion_name = criterion_name
        self.frozen_bound = float(frozen_bound)
        self.multiplier = float(multiplier)
        self.cap_multiplier = float(cap_multiplier)
        self.cap = self.cap_multiplier * self.frozen_bound
        self.floored_mode = bool(floored_mode)

        self.total_points = 0
        self.floored_points = 0
        self.f32_pool_floored_points = 0
        self.unmeasurable_points = 0
        self.worst_measurable: dict[str, Any] | None = None
        self.worst_unmeasurable: dict[str, Any] | None = None
        self.unmeasurable_samples: list[dict[str, Any]] = []

    def add(
        self,
        value: float,
        *,
        dev: float = 0.0,
        dev_source: str | None = None,
        meta: dict[str, Any],
    ) -> None:
        val = float(value)
        if dev < 0.0 or not math.isfinite(dev):
            raise ComparisonError(
                f"{self.criterion_name}: invalid sensitivity deviation {dev!r} at {meta}"
            )
        self.total_points += 1
        floor_val = (self.multiplier * float(dev)) if self.floored_mode else 0.0
        if floor_val < 0.0:
            floor_val = 0.0

        if self.floored_mode and floor_val > self.cap:
            self.unmeasurable_points += 1
            um = dict(meta)
            um.update(
                {
                    "value": val,
                    "frozen_bound": self.frozen_bound,
                    "floor": floor_val,
                    "cap": self.cap,
                    "floor_over_frozen": floor_val / self.frozen_bound if self.frozen_bound > 0 else float("inf"),
                    "floor_source": dev_source,
                }
            )
            if self.worst_unmeasurable is None or floor_val > self.worst_unmeasurable["floor"]:
                self.worst_unmeasurable = um
            if len(self.unmeasurable_samples) < 16:
                self.unmeasurable_samples.append(um)
            return

        eff_bound = max(self.frozen_bound, floor_val)
        used_floor = self.floored_mode and (floor_val > self.frozen_bound)
        if used_floor:
            self.floored_points += 1
            if dev_source == "f32_pool_control":
                self.f32_pool_floored_points += 1
        ratio = val / eff_bound if eff_bound > 0.0 else (0.0 if val == 0.0 else float("inf"))
        cand = {
            "value": val,
            "eff_bound": eff_bound,
            "ratio": ratio,
            "floor": floor_val,
            "used_floor": used_floor,
            "floor_source": dev_source if used_floor else None,
            "meta": meta,
        }
        if self.worst_measurable is None or (ratio, val) > (
            self.worst_measurable["ratio"],
            self.worst_measurable["value"],
        ):
            self.worst_measurable = cand

    def finish(
        self,
        *,
        missing_record: str = "",
        missing_detail: str = "",
        empty_pass_detail: str | None = None,
        extra_detail: str = "",
    ) -> dict[str, Any]:
        stats = (
            {
                "total_points": self.total_points,
                "floored_points": self.floored_points,
                "f32_pool_floored_points": self.f32_pool_floored_points,
                "unmeasurable_points": self.unmeasurable_points,
                "frozen_bound": self.frozen_bound,
                "cap": self.cap,
                "unmeasurable_samples": self.unmeasurable_samples,
            }
            if self.floored_mode
            else None
        )
        if self.total_points == 0:
            if empty_pass_detail is not None:
                return _make_criterion(
                    self.criterion_name,
                    "PASS",
                    0.0,
                    self.frozen_bound,
                    {"record": missing_record},
                    detail=empty_pass_detail,
                    floor_stats=stats,
                )
            return _make_criterion(
                self.criterion_name,
                "FAIL",
                1,
                0,
                {"record": missing_record},
                detail=missing_detail or f"missing required {missing_record} records",
                exact_violation=True,
                floor_stats=stats,
            )

        wm = self.worst_measurable
        floor_note_parts: list[str] = []
        if extra_detail:
            floor_note_parts.append(extra_detail)
        if self.floored_mode:
            if self.f32_pool_floored_points > 0:
                floor_note_parts.append(
                    f"floored={self.floored_points}/{self.total_points} "
                    f"(f32_pool={self.f32_pool_floored_points})"
                )
            else:
                floor_note_parts.append(f"floored={self.floored_points}/{self.total_points}")
            if self.unmeasurable_points > 0:
                floor_note_parts.append(f"unmeasurable={self.unmeasurable_points}")

        if wm is not None and wm["ratio"] > 1.0:
            wo = dict(wm["meta"])
            if self.floored_mode:
                wo.update(
                    {
                        "frozen_bound": self.frozen_bound,
                        "floor": wm["floor"],
                        "effective_bound": wm["eff_bound"],
                        "used_floor": wm["used_floor"],
                        "floor_source": wm["floor_source"],
                    }
                )
            return _make_criterion(
                self.criterion_name,
                "FAIL",
                wm["value"],
                wm["eff_bound"],
                wo,
                detail="; ".join(floor_note_parts),
                floor_stats=stats,
            )

        if self.unmeasurable_points > 0 and self.worst_unmeasurable is not None:
            wu = self.worst_unmeasurable
            floor_note_parts.append(
                f"UNMEASURABLE: floor={_fmt_float(wu['floor'])} > cap={_fmt_float(self.cap)} "
                f"({self.cap_multiplier:g}x frozen {_fmt_float(self.frozen_bound)}; source={wu['floor_source']})"
            )
            return _make_criterion(
                self.criterion_name,
                "UNMEASURABLE",
                wu["floor"],
                self.cap,
                wu,
                detail="; ".join(floor_note_parts),
                floor_stats=stats,
            )

        assert wm is not None
        wo = dict(wm["meta"])
        if self.floored_mode:
            wo.update(
                {
                    "frozen_bound": self.frozen_bound,
                    "floor": wm["floor"],
                    "effective_bound": wm["eff_bound"],
                    "used_floor": wm["used_floor"],
                    "floor_source": wm["floor_source"],
                }
            )
        return _make_criterion(
            self.criterion_name,
            "PASS",
            wm["value"],
            wm["eff_bound"],
            wo,
            detail="; ".join(floor_note_parts),
            floor_stats=stats,
        )


@dataclass
class SensitivityFloor:
    """Per-point max ensemble deviations for schema v4 floored serial bounds."""

    multiplier: float = 3.0
    cap_multiplier: float = 10.0
    provenance: dict[str, Any] = None  # type: ignore[assignment]
    kl: dict[int, tuple[float, str]] = None  # type: ignore[assignment]
    kl_mean: tuple[float, str] = (0.0, "")
    logit_rel_rms: dict[int, tuple[float, str]] = None  # type: ignore[assignment]
    hc_stream: dict[tuple[int, int, int], tuple[float, str]] = None  # type: ignore[assignment]
    tensors: dict[str, dict[tuple[int, int], tuple[float, str]]] = None  # type: ignore[assignment]
    moe_router_logits: dict[tuple[int, int], tuple[float, str]] = None  # type: ignore[assignment]
    indexer_score: dict[tuple[int, int], tuple[float, str, float, float]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.provenance is None:
            self.provenance = {}
        if self.kl is None:
            self.kl = {}
        if self.logit_rel_rms is None:
            self.logit_rel_rms = {}
        if self.hc_stream is None:
            self.hc_stream = {}
        if self.tensors is None:
            self.tensors = {tname: {} for tname, _ in FLOORED_CONTINUOUS_TENSORS}
        if self.moe_router_logits is None:
            self.moe_router_logits = {}
        if self.indexer_score is None:
            self.indexer_score = {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "qwen4-sensitivity-floor-v1",
            "multiplier": self.multiplier,
            "cap_multiplier": self.cap_multiplier,
            "provenance": self.provenance,
            "kl": {str(k): [v[0], v[1]] for k, v in sorted(self.kl.items())},
            "kl_mean": [self.kl_mean[0], self.kl_mean[1]],
            "logit_rel_rms": {str(k): [v[0], v[1]] for k, v in sorted(self.logit_rel_rms.items())},
            "hc_stream": {
                f"{s}:{l}:{st}": [v[0], v[1]] for (s, l, st), v in sorted(self.hc_stream.items())
            },
            "tensors": {
                tname: {f"{s}:{l}": [v[0], v[1]] for (s, l), v in sorted(tmap.items())}
                for tname, tmap in sorted(self.tensors.items())
            },
            "moe_router_logits": {
                f"{s}:{l}": [v[0], v[1]] for (s, l), v in sorted(self.moe_router_logits.items())
            },
            "indexer_score": {
                f"{s}:{l}": [v[0], v[1], v[2], v[3]]
                for (s, l), v in sorted(self.indexer_score.items())
            },
        }

    @classmethod
    def from_dict(cls, doc: dict[str, Any]) -> "SensitivityFloor":
        def _parse_pair(k: str) -> tuple[int, int]:
            a, b = k.split(":")
            return (int(a), int(b))

        def _parse_triple(k: str) -> tuple[int, int, int]:
            a, b, c = k.split(":")
            return (int(a), int(b), int(c))

        sf = cls(
            multiplier=float(doc.get("multiplier", 3.0)),
            cap_multiplier=float(doc.get("cap_multiplier", 10.0)),
            provenance=dict(doc.get("provenance") or {}),
            kl={int(k): (float(v[0]), str(v[1])) for k, v in (doc.get("kl") or {}).items()},
            kl_mean=(float(doc["kl_mean"][0]), str(doc["kl_mean"][1])) if "kl_mean" in doc else (0.0, ""),
            logit_rel_rms={
                int(k): (float(v[0]), str(v[1])) for k, v in (doc.get("logit_rel_rms") or {}).items()
            },
            hc_stream={
                _parse_triple(k): (float(v[0]), str(v[1]))
                for k, v in (doc.get("hc_stream") or {}).items()
            },
            tensors={
                tname: {_parse_pair(k): (float(v[0]), str(v[1])) for k, v in tmap.items()}
                for tname, tmap in (doc.get("tensors") or {}).items()
            },
            moe_router_logits={
                _parse_pair(k): (float(v[0]), str(v[1]))
                for k, v in (doc.get("moe_router_logits") or {}).items()
            },
            indexer_score={
                _parse_pair(k): (float(v[0]), str(v[1]), float(v[2]), float(v[3]))
                for k, v in (doc.get("indexer_score") or {}).items()
            },
        )
        for tname, _ in FLOORED_CONTINUOUS_TENSORS:
            sf.tensors.setdefault(tname, {})
        return sf


def _update_max_dev(mapping: dict[Any, tuple[float, str]], key: Any, dev: float, source: str) -> None:
    if not math.isfinite(dev) or dev < 0.0:
        raise ComparisonError(f"invalid deviation {dev!r} from {source} at {key}")
    cur = mapping.get(key)
    if cur is None or dev > cur[0]:
        mapping[key] = (dev, source)


def _update_max_indexer_dev(
    mapping: dict[tuple[int, int], tuple[float, str, float, float]],
    key: tuple[int, int],
    *,
    dev: float,
    source: str,
    is_f32_pool: bool,
) -> None:
    if not math.isfinite(dev) or dev < 0.0:
        raise ComparisonError(f"invalid indexer_score deviation {dev!r} from {source} at {key}")
    cur = mapping.get(key)
    if cur is None:
        ens_dev = 0.0 if is_f32_pool else dev
        pool_dev = dev if is_f32_pool else 0.0
        mapping[key] = (dev, source, ens_dev, pool_dev)
        return
    best_dev, best_src, ens_dev, pool_dev = cur
    if is_f32_pool:
        if dev > pool_dev:
            pool_dev = dev
    else:
        if dev > ens_dev:
            ens_dev = dev
    if dev > best_dev:
        best_dev = dev
        best_src = source
    mapping[key] = (best_dev, best_src, ens_dev, pool_dev)


def _load_decision_records_for_run(
    run_logits: Path,
    *,
    decisions_override: Path | None = None,
    captures_recs: dict[tuple[int, int, int, str], CaptureRecord] | None = None,
    names: frozenset[str],
) -> dict[tuple[int, int, int, str], CaptureRecord]:
    out: dict[tuple[int, int, int, str], CaptureRecord] = {}
    if decisions_override is not None:
        dec_path: Path | None = decisions_override
    elif run_logits.name.endswith(".captures"):
        dec_path = run_logits
    else:
        cand = Path(f"{run_logits}.decisions.captures")
        dec_path = cand if cand.is_file() else None
    if dec_path is not None:
        for k, v in read_captures(dec_path).items():
            if k[3] in names:
                out[k] = v
    if captures_recs is not None:
        for k, v in captures_recs.items():
            if k[3] in names:
                if k in out:
                    raise ComparisonError(f"duplicate decision record {_format_key(k)} for {run_logits}")
                out[k] = v
    return out


def compute_sensitivity_floor(
    *,
    bounds: dict[str, Any] | None = None,
    native_baseline: Path | None = None,
    native_perturbed: list[tuple[str, Path]] | None = None,
    ref_split: Path | None = None,
    ref_fused: Path | None = None,
    f32_pool_control: Path | None = None,
    multiplier: float | None = None,
    cap_multiplier: float | None = None,
    compress_ratio: int = 4,
    n_experts: int = 256,
) -> SensitivityFloor:
    """Compute per-point sensitivity ensemble deviations (one member in RAM at a time).

    Members:
      - Each native perturbed run compared against native_baseline (all continuous metrics +
        native_moe_logits + native_indexer_score).
      - llama.cpp ref_fused compared against ref_split (logits + continuous captures; also
        decision scores if present in ref_fused).
      - f32_pool_control compared against native_baseline, applied to indexer_score ONLY.
    """
    sf_cfg = (bounds or {}).get("sensitivity_floor") or {}
    mult = float(multiplier if multiplier is not None else sf_cfg.get("multiplier", 3.0))
    cap_mult = float(cap_multiplier if cap_multiplier is not None else sf_cfg.get("cap_multiplier", 10.0))
    if mult <= 0.0 or cap_mult < 1.0:
        raise ComparisonError(f"invalid sensitivity floor parameters: multiplier={mult} cap_multiplier={cap_mult}")

    perturbed_list = list(native_perturbed or [])
    if (perturbed_list or f32_pool_control is not None) and native_baseline is None:
        raise ComparisonError("native_baseline is required when native_perturbed or f32_pool_control is supplied")
    if ref_fused is not None and ref_split is None:
        raise ComparisonError("ref_split is required when ref_fused is supplied")

    sf = SensitivityFloor(
        multiplier=mult,
        cap_multiplier=cap_mult,
        provenance={
            "native_baseline": str(native_baseline) if native_baseline else None,
            "native_perturbed": [{"label": lbl, "path": str(p)} for lbl, p in perturbed_list],
            "native_perturbed_count": len(perturbed_list),
            "ref_split": str(ref_split) if ref_split else None,
            "ref_fused": str(ref_fused) if ref_fused else None,
            "f32_pool_control": str(f32_pool_control) if f32_pool_control else None,
            "frozen_seeds": sf_cfg.get("seeds"),
        },
    )

    def _accumulate_continuous(
        base_logits_path: Path,
        mem_logits_path: Path,
        base_cont_recs: dict[tuple[int, int, int, str], CaptureRecord],
        mem_cont_recs: dict[tuple[int, int, int, str], CaptureRecord],
        source: str,
    ) -> None:
        lg = compare_logits(base_logits_path, mem_logits_path)
        for p in lg["per_position"]:
            step = int(p["step"])
            _update_max_dev(sf.kl, step, float(p["kl"]), source)
            _update_max_dev(sf.logit_rel_rms, step, float(p["rel_rms"]), source)
        mean_kl = float(lg["kl"]["mean"])
        if mean_kl > sf.kl_mean[0]:
            sf.kl_mean = (mean_kl, source)

        base_keys = set(base_cont_recs.keys())
        mem_keys = set(mem_cont_recs.keys())
        if base_keys != mem_keys:
            missing = sorted(base_keys - mem_keys)
            extra = sorted(mem_keys - base_keys)
            raise ComparisonError(
                f"ensemble member {source} continuous capture mismatch: "
                f"missing={len(missing)} extra={len(extra)}"
            )
        tensor_names = {tname for tname, _ in FLOORED_CONTINUOUS_TENSORS}
        for key in sorted(base_keys):
            step, layer, _, name = key
            if name == "l_last":
                r_rec = base_cont_recs[key]
                c_rec = mem_cont_recs[key]
                if r_rec.ne != c_rec.ne or r_rec.ggml_type != c_rec.ggml_type:
                    raise ComparisonError(f"ensemble member {source}: shape/dtype mismatch at {_format_key(key)}")
                if not np.all(np.isfinite(r_rec.data)) or not np.all(np.isfinite(c_rec.data)):
                    raise ComparisonError(f"ensemble member {source}: non-finite values at {_format_key(key)}")
                if r_rec.ne[1] > 1 and r_rec.ne[2] == 1 and r_rec.ne[3] == 1:
                    hc = int(r_rec.ne[1])
                    width = int(r_rec.ne[0])
                    r_st = r_rec.data.reshape(hc, width)
                    c_st = c_rec.data.reshape(hc, width)
                    for st in range(hc):
                        _, rel = _rel_rms(r_st[st], c_st[st])
                        _update_max_dev(sf.hc_stream, (step, layer, st), rel, source)
            elif name in tensor_names:
                r_rec = base_cont_recs[key]
                c_rec = mem_cont_recs[key]
                if r_rec.ne != c_rec.ne or r_rec.ggml_type != c_rec.ggml_type:
                    raise ComparisonError(f"ensemble member {source}: shape/dtype mismatch at {_format_key(key)}")
                if not np.all(np.isfinite(r_rec.data)) or not np.all(np.isfinite(c_rec.data)):
                    raise ComparisonError(f"ensemble member {source}: non-finite values at {_format_key(key)}")
                _, rel = _rel_rms(r_rec.data, c_rec.data)
                _update_max_dev(sf.tensors[name], (step, layer), rel, source)

    # 1. Native baseline vs native perturbed members (+ optional f32_pool_control)
    base_native_cont: dict[tuple[int, int, int, str], CaptureRecord] | None = None
    base_native_scores: dict[tuple[int, int, int, str], CaptureRecord] = {}
    if native_baseline is not None:
        if perturbed_list:
            raw_nb = read_captures(Path(f"{native_baseline}.captures"))
            base_native_cont = {k: v for k, v in raw_nb.items() if k[3] not in CAND_DECISION_NAMES}
            base_native_scores = _load_decision_records_for_run(
                native_baseline,
                captures_recs=raw_nb,
                names=frozenset({"native_moe_logits", "native_indexer_score"}),
            )
            del raw_nb
        elif f32_pool_control is not None:
            base_native_scores = _load_decision_records_for_run(
                native_baseline,
                names=frozenset({"native_indexer_score"}),
            )

        base_moe_keys = sorted(k for k in base_native_scores if k[3] == "native_moe_logits")
        base_qsa_keys = sorted(k for k in base_native_scores if k[3] == "native_indexer_score")

        for label, mem_path in perturbed_list:
            source = f"native_perturbed:{label}"
            raw_mem = read_captures(Path(f"{mem_path}.captures"))
            mem_cont = {k: v for k, v in raw_mem.items() if k[3] not in CAND_DECISION_NAMES}
            assert base_native_cont is not None
            _accumulate_continuous(native_baseline, mem_path, base_native_cont, mem_cont, source)
            mem_scores = _load_decision_records_for_run(
                mem_path,
                captures_recs=raw_mem,
                names=frozenset({"native_moe_logits", "native_indexer_score"}),
            )
            del raw_mem, mem_cont

            mem_moe_keys = sorted(k for k in mem_scores if k[3] == "native_moe_logits")
            mem_qsa_keys = sorted(k for k in mem_scores if k[3] == "native_indexer_score")
            if mem_moe_keys != base_moe_keys:
                raise ComparisonError(
                    f"ensemble member {source}: native_moe_logits key mismatch "
                    f"(base={len(base_moe_keys)}, member={len(mem_moe_keys)})"
                )
            if mem_qsa_keys != base_qsa_keys:
                raise ComparisonError(
                    f"ensemble member {source}: native_indexer_score key mismatch "
                    f"(base={len(base_qsa_keys)}, member={len(mem_qsa_keys)})"
                )
            for k in base_moe_keys:
                r_sc = _canonical_moe_scores(base_native_scores[k], role="native_baseline", n_experts=n_experts)
                c_sc = _canonical_moe_scores(mem_scores[k], role=source, n_experts=n_experts)
                _, rel = _rel_rms(r_sc, c_sc)
                _update_max_dev(sf.moe_router_logits, (k[0], k[1]), rel, source)
            for k in base_qsa_keys:
                r_sc = _canonical_score(base_native_scores[k], role="native_baseline", compress_ratio=compress_ratio)
                c_sc = _canonical_score(mem_scores[k], role=source, compress_ratio=compress_ratio)
                if r_sc.size > 0:
                    _, rel = _rel_rms(r_sc, c_sc)
                    _update_max_indexer_dev(
                        sf.indexer_score, (k[0], k[1]), dev=rel, source=source, is_f32_pool=False
                    )
            del mem_scores

        if f32_pool_control is not None:
            pool_scores = _load_decision_records_for_run(
                f32_pool_control,
                names=frozenset({"native_indexer_score"}),
            )
            pool_qsa_keys = sorted(k for k in pool_scores if k[3] == "native_indexer_score")
            if not base_qsa_keys:
                raise ComparisonError("f32_pool_control supplied but native_baseline has no native_indexer_score records")
            if pool_qsa_keys != base_qsa_keys:
                raise ComparisonError(
                    f"f32_pool_control native_indexer_score key mismatch "
                    f"(base={len(base_qsa_keys)}, f32_pool={len(pool_qsa_keys)})"
                )
            for k in base_qsa_keys:
                r_sc = _canonical_score(base_native_scores[k], role="native_baseline", compress_ratio=compress_ratio)
                c_sc = _canonical_score(pool_scores[k], role="f32_pool_control", compress_ratio=compress_ratio)
                if r_sc.size > 0:
                    _, rel = _rel_rms(r_sc, c_sc)
                    _update_max_indexer_dev(
                        sf.indexer_score,
                        (k[0], k[1]),
                        dev=rel,
                        source="f32_pool_control",
                        is_f32_pool=True,
                    )
            del pool_scores

        del base_native_cont, base_native_scores

    # 2. llama.cpp fused vs llama.cpp split-decision
    if ref_fused is not None:
        assert ref_split is not None
        source = "llama_cpp_fused"
        _, _, split_pos_iter = iter_logits_rows(ref_split)
        split_step_set = {pos for pos, _, _ in split_pos_iter}
        raw_split = read_captures(Path(f"{ref_split}.captures"))
        raw_fused = read_captures(Path(f"{ref_fused}.captures"))
        split_cont = {
            k: v
            for k, v in raw_split.items()
            if (k[3] not in REF_DECISION_NAMES) or (k[3] == "indexer_top_k" and k[0] in split_step_set)
        }
        fused_cont = {
            k: v
            for k, v in raw_fused.items()
            if (k[3] not in REF_DECISION_NAMES) or (k[3] == "indexer_top_k" and k[0] in split_step_set)
        }
        _accumulate_continuous(ref_split, ref_fused, split_cont, fused_cont, source)
        # If ref_fused also captured decision scores, include them too
        for k, f_rec in raw_fused.items():
            if k[3] == "ffn_moe_logits" and k in raw_split:
                r_sc = _canonical_moe_scores(raw_split[k], role="ref_split", n_experts=n_experts)
                c_sc = _canonical_moe_scores(f_rec, role=source, n_experts=n_experts)
                _, rel = _rel_rms(r_sc, c_sc)
                _update_max_dev(sf.moe_router_logits, (k[0], k[1]), rel, source)
            elif k[3] == "indexer_score" and k in raw_split:
                r_sc = _canonical_score(raw_split[k], role="ref_split", compress_ratio=compress_ratio)
                c_sc = _canonical_score(f_rec, role=source, compress_ratio=compress_ratio)
                if r_sc.size > 0:
                    _, rel = _rel_rms(r_sc, c_sc)
                    _update_max_indexer_dev(
                        sf.indexer_score, (k[0], k[1]), dev=rel, source=source, is_f32_pool=False
                    )
        del raw_split, raw_fused, split_cont, fused_cont

    return sf


def load_floor_manifest(
    manifest_path: Path,
    *,
    bounds: dict[str, Any] | None = None,
    default_native_baseline: Path | None = None,
    default_ref_split: Path | None = None,
) -> SensitivityFloor:
    """Load a floor-manifest JSON (or saved floor JSON) and return a SensitivityFloor."""
    if not manifest_path.is_file():
        raise ComparisonError(f"missing floor manifest: {manifest_path}")
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    if doc.get("schema") == "qwen4-sensitivity-floor-v1":
        return SensitivityFloor.from_dict(doc)
    base = manifest_path.parent

    def _res(val: str | None) -> Path | None:
        return (base / val).resolve() if val else None

    native_baseline = _res(doc.get("native_baseline")) or default_native_baseline
    ref_split = _res(doc.get("ref_split")) or default_ref_split
    ref_fused = _res(doc.get("ref_fused"))
    f32_pool = _res(doc.get("f32_pool_control"))
    perturbed: list[tuple[str, Path]] = []
    for item in doc.get("native_perturbed", []):
        if isinstance(item, str):
            p = (base / item).resolve()
            perturbed.append((p.stem, p))
        else:
            p = (base / item["path"]).resolve()
            lbl = str(item.get("seed", item.get("label", p.stem)))
            perturbed.append((lbl, p))
    return compute_sensitivity_floor(
        bounds=bounds,
        native_baseline=native_baseline,
        native_perturbed=perturbed,
        ref_split=ref_split,
        ref_fused=ref_fused,
        f32_pool_control=f32_pool,
        multiplier=doc.get("multiplier"),
        cap_multiplier=doc.get("cap_multiplier"),
    )


def _evaluate_decision_family(
    *,
    family: str,  # "moe" or "qsa"
    ref_dec_records: dict[tuple[int, int, int, str], CaptureRecord],
    cand_dec_records: dict[tuple[int, int, int, str], CaptureRecord],
    score_bound: float,
    dnt_cfg: dict[str, Any],
    sensitivity_floor: SensitivityFloor | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Evaluate all-step score relative RMS and local near-tie decisions for MoE or QSA."""
    fam_cfg = dnt_cfg[family]
    delta_mult = float(dnt_cfg.get("delta_multiplier", 4.0))
    cap_rms_mult = float(dnt_cfg.get("delta_cap_rms_multiplier", 4e-3))

    ref_score_name = str(fam_cfg["ref_scores"])
    ref_topk_name = str(fam_cfg["ref_topk"])
    cand_score_name = str(fam_cfg["cand_scores"])
    cand_topk_name = str(fam_cfg["cand_topk"])
    k = int(fam_cfg["k"])

    score_crit_name = "moe_router_logits_rel_rms_max" if family == "moe" else "indexer_score_rel_rms_max"
    dec_crit_name = "moe_decision_check" if family == "moe" else "qsa_decision_check"

    ref_score_keys = sorted(k_rec for k_rec in ref_dec_records if k_rec[3] == ref_score_name)
    ref_topk_keys = sorted(k_rec for k_rec in ref_dec_records if k_rec[3] == ref_topk_name)

    if not ref_score_keys or not ref_topk_keys:
        miss_sc = _make_criterion(
            score_crit_name,
            "FAIL",
            1,
            0,
            {"record": ref_score_name},
            detail=f"missing reference {ref_score_name}/{ref_topk_name} decision records",
            exact_violation=True,
        )
        miss_dec = _make_criterion(
            dec_crit_name,
            "FAIL",
            1,
            0,
            {"record": cand_topk_name},
            detail=f"missing reference {ref_score_name}/{ref_topk_name} decision records",
            exact_violation=True,
        )
        return miss_sc, miss_dec, {"family": family, "total_pairs": 0}

    n_experts = int(fam_cfg.get("n_experts", 256))
    compress_ratio = int(fam_cfg.get("compress_ratio", 4))

    total_pairs = 0
    scored_pairs = 0
    frontier_pairs = 0
    flip_pairs = 0
    allowed_flip_pairs = 0
    violating_flip_pairs = 0
    total_swapped_slots = 0

    worst_rel_rms = -1.0
    worst_rel_rms_info: dict[str, Any] = {"record": cand_score_name}
    rel_rms_sum = 0.0
    worst_max_abs = 0.0
    floored_mode = sensitivity_floor is not None
    score_acc = _FlooredPointAccumulator(
        score_crit_name,
        score_bound,
        multiplier=sensitivity_floor.multiplier if sensitivity_floor else 3.0,
        cap_multiplier=sensitivity_floor.cap_multiplier if sensitivity_floor else 10.0,
        floored_mode=floored_mode,
    )

    worst_allowed: dict[str, Any] | None = None
    worst_violation: dict[str, Any] | None = None
    cand_topk_invalid: dict[str, Any] | None = None
    flip_samples: list[dict[str, Any]] = []
    min_flip_margin: float | None = None
    max_flip_margin: float | None = None

    for r_sk in ref_score_keys:
        step, layer, occ, _ = r_sk
        r_tk_key = (step, layer, occ, ref_topk_name)
        c_sk_key = (step, layer, occ, cand_score_name)
        c_tk_key = (step, layer, occ, cand_topk_name)
        if r_tk_key not in ref_dec_records or c_sk_key not in cand_dec_records or c_tk_key not in cand_dec_records:
            missing_which = [
                nm
                for nm, present in (
                    (ref_topk_name, r_tk_key in ref_dec_records),
                    (cand_score_name, c_sk_key in cand_dec_records),
                    (cand_topk_name, c_tk_key in cand_dec_records),
                )
                if not present
            ]
            err_wo = {"step": step, "layer": layer, "record": f"{missing_which[0]}-{layer}"}
            err_detail = f"missing decision record(s) {missing_which} at step={step} layer={layer}"
            return (
                _make_criterion(score_crit_name, "FAIL", 1, 0, err_wo, detail=err_detail, exact_violation=True),
                _make_criterion(dec_crit_name, "FAIL", 1, 0, err_wo, detail=err_detail, exact_violation=True),
                {"family": family, "total_pairs": total_pairs, "error": err_detail},
            )

        total_pairs += 1
        r_srec = ref_dec_records[r_sk]
        c_srec = cand_dec_records[c_sk_key]
        r_trec = ref_dec_records[r_tk_key]
        c_trec = cand_dec_records[c_tk_key]

        if family == "moe":
            r_sc = _canonical_moe_scores(r_srec, role="reference", n_experts=n_experts)
            c_sc = _canonical_moe_scores(c_srec, role="candidate", n_experts=n_experts)
            r_set, _ = _canonical_moe_topk(
                r_trec, role="reference", k=k, n_experts=n_experts, strict_raise=True
            )
            c_set, cand_err = _canonical_moe_topk(
                c_trec, role="candidate", k=k, n_experts=n_experts, strict_raise=False
            )
        else:
            r_sc = _canonical_score(r_srec, role="reference", compress_ratio=compress_ratio)
            c_sc = _canonical_score(c_srec, role="candidate", compress_ratio=compress_ratio)
            r_set, _ = _canonical_topk(
                r_trec, role="reference", compress_ratio=compress_ratio, k_blocks=k, strict_raise=True
            )
            c_set, cand_err = _canonical_topk(
                c_trec, role="candidate", compress_ratio=compress_ratio, k_blocks=k, strict_raise=False
            )

        if r_sc.size > 0:
            scored_pairs += 1
            max_abs, rel_rms = _rel_rms(r_sc, c_sc)
            rel_rms_sum += rel_rms
            if max_abs > worst_max_abs:
                worst_max_abs = max_abs
            if rel_rms > worst_rel_rms:
                worst_rel_rms = rel_rms
                worst_rel_rms_info = {
                    "step": step,
                    "layer": layer,
                    "record": f"{cand_score_name}-{layer}",
                    "max_abs": max_abs,
                }
            pt_dev = 0.0
            pt_src: str | None = None
            if sensitivity_floor is not None:
                if family == "moe":
                    f_ent = sensitivity_floor.moe_router_logits.get((step, layer))
                    if f_ent is not None:
                        pt_dev, pt_src = f_ent
                else:
                    f_ent_q = sensitivity_floor.indexer_score.get((step, layer))
                    if f_ent_q is not None:
                        pt_dev, pt_src = f_ent_q[0], f_ent_q[1]
            score_acc.add(
                rel_rms,
                dev=pt_dev,
                dev_source=pt_src,
                meta={
                    "step": step,
                    "layer": layer,
                    "record": f"{cand_score_name}-{layer}",
                    "max_abs": max_abs,
                },
            )

        if r_sc.size > k:
            frontier_pairs += 1

        if cand_err is not None:
            cand_size = int(c_trec.ne[0]) if family == "moe" else len(c_set)
            inv_info = {
                "step": step,
                "layer": layer,
                "record": f"{cand_topk_name}-{layer}",
                "ref_size": len(r_set),
                "cand_size": cand_size,
                "dist_to_tau": None,
                "delta": 0.0,
                "ratio": None,
                "exact_violation": True,
                "cardinality_mismatch": cand_size != len(r_set),
                "allowed": False,
                "detail": cand_err,
            }
            if cand_topk_invalid is None:
                cand_topk_invalid = inv_info
            if len(flip_samples) < 32:
                flip_samples.append(inv_info)
            violating_flip_pairs += 1
            flip_pairs += 1
            continue

        if r_set == c_set:
            continue

        # Flip occurred: run full local near-tie evaluation
        ev = evaluate_local_decision_pair(
            r_sc,
            c_sc,
            r_set,
            c_set,
            k=k,
            delta_multiplier=delta_mult,
            delta_cap_rms_multiplier=cap_rms_mult,
        )
        flip_pairs += 1
        total_swapped_slots += len(ev["missing"])
        if ev["margin"] is not None:
            m_val = float(ev["margin"])
            min_flip_margin = m_val if min_flip_margin is None else min(min_flip_margin, m_val)
            max_flip_margin = m_val if max_flip_margin is None else max(max_flip_margin, m_val)

        wm = dict(ev["worst_member"])
        wm.update(
            {
                "step": step,
                "layer": layer,
                "record": f"{cand_topk_name}-{layer}",
                "dropped": ev["missing"][:8],
                "added": ev["extra"][:8],
                "allowed": ev["allowed"],
            }
        )
        if len(flip_samples) < 32:
            flip_samples.append(wm)

        if ev["allowed"]:
            allowed_flip_pairs += 1
            if worst_allowed is None or (wm["ratio"], wm["dist_to_tau"]) > (
                worst_allowed["ratio"],
                worst_allowed["dist_to_tau"],
            ):
                worst_allowed = wm
        else:
            violating_flip_pairs += 1
            if worst_violation is None or (
                (1 if wm["exact_violation"] else 0, wm["ratio"], wm["dist_to_tau"])
                > (1 if worst_violation["exact_violation"] else 0, worst_violation["ratio"], worst_violation["dist_to_tau"])
            ):
                worst_violation = wm

    # Score relative RMS criterion (floored when sensitivity_floor is supplied)
    score_crit = score_acc.finish(
        missing_record=cand_score_name,
        empty_pass_detail=f"0 non-empty score vectors across {total_pairs} pairs",
        extra_detail=f"worst across {scored_pairs} (step,layer) pairs (max_abs={_fmt_float(worst_max_abs)})",
    )

    # Local decision check criterion: infinite-ratio invalid/cardinality violations take
    # precedence over finite swap violations (inf > finite).
    effective_worst_violation = worst_violation
    if cand_topk_invalid is not None and (
        worst_violation is None or not worst_violation["exact_violation"]
    ):
        effective_worst_violation = cand_topk_invalid
        dec_crit = _make_criterion(
            dec_crit_name,
            "FAIL",
            violating_flip_pairs,
            0,
            cand_topk_invalid,
            detail=(
                f"{violating_flip_pairs} violating / {flip_pairs} total flip(s) across {total_pairs} pairs; "
                f"first invalid selection: {cand_topk_invalid['detail']}"
            ),
            exact_violation=True,
        )
    elif worst_violation is not None:
        v = worst_violation
        ratio_str = "inf" if v["exact_violation"] else f"{v['ratio']:.3g}x"
        cap_note = " [capped]" if v.get("delta_capped") else ""
        tb_note = " (tie-break violation)" if v.get("tie_break_violation") else ""
        dec_crit = _make_criterion(
            dec_crit_name,
            "FAIL",
            v["dist_to_tau"],
            v["delta"],
            v,
            detail=(
                f"{violating_flip_pairs} violating / {flip_pairs} total flip(s) across {total_pairs} pairs; "
                f"worst step={v['step']} L{v['layer']} {v['role']} id={v['id']} "
                f"|score-tau|={_fmt_float(v['dist_to_tau'])} > delta={_fmt_float(v['delta'])}{cap_note} "
                f"({ratio_str}){tb_note}"
            ),
            exact_violation=bool(v["exact_violation"]),
        )
    elif worst_allowed is not None:
        a = worst_allowed
        dec_crit = _make_criterion(
            dec_crit_name,
            "PASS",
            a["dist_to_tau"],
            a["delta"],
            a,
            detail=(
                f"{flip_pairs} flip(s) ({total_swapped_slots} slot(s)) across {total_pairs} pairs, "
                f"all within local delta; worst step={a['step']} L{a['layer']} "
                f"|score-tau|={_fmt_float(a['dist_to_tau'])} <= delta={_fmt_float(a['delta'])} "
                f"(margin={_fmt_float(a['margin'])})"
            ),
        )
    else:
        dec_crit = _make_criterion(
            dec_crit_name,
            "PASS",
            0.0,
            0.0,
            {"record": cand_topk_name},
            detail=f"0 flips across {total_pairs} (step,layer) pairs ({frontier_pairs} frontier)",
        )

    summary = {
        "family": family,
        "total_pairs": total_pairs,
        "scored_pairs": scored_pairs,
        "frontier_pairs": frontier_pairs,
        "score_rel_rms_max": max(0.0, worst_rel_rms),
        "score_rel_rms_mean": (rel_rms_sum / scored_pairs) if scored_pairs else 0.0,
        "score_max_abs_max": worst_max_abs,
        "score_worst": worst_rel_rms_info,
        "flip_pairs": flip_pairs,
        "allowed_flip_pairs": allowed_flip_pairs,
        "violating_flip_pairs": violating_flip_pairs,
        "total_swapped_slots": total_swapped_slots,
        "min_flip_margin": min_flip_margin,
        "max_flip_margin": max_flip_margin,
        "worst_allowed_flip": worst_allowed,
        "worst_violating_flip": effective_worst_violation,
        "flip_samples": flip_samples,
    }
    return score_crit, dec_crit, summary


def _evaluate_decision_gates(
    *,
    ref_dec_records: dict[tuple[int, int, int, str], CaptureRecord],
    cand_dec_records: dict[tuple[int, int, int, str], CaptureRecord],
    sb: dict[str, Any],
    dnt_cfg: dict[str, Any],
    sensitivity_floor: SensitivityFloor | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    criteria: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    for family, bound_key in (
        ("moe", "moe_router_logits_rel_rms_max"),
        ("qsa", "indexer_score_rel_rms_max"),
    ):
        if family not in dnt_cfg:
            continue
        score_bound = float(sb.get(bound_key, 1e-3))
        sc_crit, dec_crit, summ = _evaluate_decision_family(
            family=family,
            ref_dec_records=ref_dec_records,
            cand_dec_records=cand_dec_records,
            score_bound=score_bound,
            dnt_cfg=dnt_cfg,
            sensitivity_floor=sensitivity_floor,
        )
        criteria.append(sc_crit)
        criteria.append(dec_crit)
        summaries[family] = summ
    return criteria, summaries


def _gate_float_tensor(
    caps: dict[str, Any],
    tensor_name: str,
    criterion_name: str,
    bound: float,
    sensitivity_floor: SensitivityFloor | None = None,
) -> dict[str, Any]:
    recs = [r for r in caps["per_record"] if r["name"] == tensor_name]
    acc = _FlooredPointAccumulator(
        criterion_name,
        bound,
        multiplier=sensitivity_floor.multiplier if sensitivity_floor else 3.0,
        cap_multiplier=sensitivity_floor.cap_multiplier if sensitivity_floor else 10.0,
        floored_mode=sensitivity_floor is not None,
    )
    tmap = sensitivity_floor.tensors.get(tensor_name, {}) if sensitivity_floor is not None else {}
    for r in recs:
        step, layer = int(r["step"]), int(r["layer"])
        label = f"{tensor_name}-{layer}" if layer >= 0 else tensor_name
        f_ent = tmap.get((step, layer))
        dev, src = f_ent if f_ent is not None else (0.0, None)
        acc.add(
            float(r["rel_rms"]),
            dev=dev,
            dev_source=src,
            meta={"step": step, "layer": layer, "record": label, "max_abs": r["max_abs"]},
        )
    return acc.finish(missing_record=tensor_name, missing_detail=f"missing required {tensor_name} records")


def evaluate_gate(
    report: dict[str, Any],
    bounds: dict[str, Any],
    *,
    ref_logits: Path,
    cand_logits: Path | None = None,
    ref_records: dict[tuple[int, int, int, str], CaptureRecord] | None = None,
    cand_records: dict[tuple[int, int, int, str], CaptureRecord] | None = None,
    ref_score_records: dict[tuple[int, int, int, str], CaptureRecord] | None = None,
    cand_score_records: dict[tuple[int, int, int, str], CaptureRecord] | None = None,
    ref_decision_records: dict[tuple[int, int, int, str], CaptureRecord] | None = None,
    cand_decision_records: dict[tuple[int, int, int, str], CaptureRecord] | None = None,
    corpus_name: str | None = None,
    ids_file: Path | None = None,
    ref_manifest: Path | None = None,
    cand_manifest: Path | None = None,
    sensitivity_floor: SensitivityFloor | None = None,
) -> dict[str, Any]:
    sb = bounds["serial_bounds"]
    lg = report["logits"]
    caps = report.get("captures")
    logits_only = caps is None
    floored_mode = sensitivity_floor is not None
    sf_mult = sensitivity_floor.multiplier if sensitivity_floor is not None else 3.0
    sf_cap = sensitivity_floor.cap_multiplier if sensitivity_floor is not None else 10.0
    criteria: list[dict[str, Any]] = []

    # 0. Corpus ID hash, frozen n_ctx, capture_points, and decision_capture_points coverage
    cov_criteria, context_info = _evaluate_corpus_and_coverage(
        ref_logits=ref_logits,
        cand_logits=cand_logits or Path(report["cand_logits"]),
        lg=lg,
        ref_records=ref_records,
        ref_decision_records=ref_decision_records,
        cand_decision_records=cand_decision_records,
        bounds=bounds,
        corpus_name=corpus_name,
        ids_file=ids_file,
        ref_manifest=ref_manifest,
        cand_manifest=cand_manifest,
        logits_only=logits_only,
    )
    criteria.extend(cov_criteria)
    report["context"] = context_info

    # 1. KL(ref, cand) worst (per-step floored when sensitivity_floor is active)
    kl_acc = _FlooredPointAccumulator(
        "kl_max",
        float(sb["kl_max"]),
        multiplier=sf_mult,
        cap_multiplier=sf_cap,
        floored_mode=floored_mode,
    )
    for p in lg["per_position"]:
        step = int(p["step"])
        f_ent = sensitivity_floor.kl.get(step) if sensitivity_floor is not None else None
        dev, src = f_ent if f_ent is not None else (0.0, None)
        kl_acc.add(float(p["kl"]), dev=dev, dev_source=src, meta={"step": step, "layer": -1, "record": "logits"})
    criteria.append(kl_acc.finish(missing_record="logits"))

    # 2. KL(ref, cand) mean (floored by max member mean KL when sensitivity_floor is active)
    kl_mean_acc = _FlooredPointAccumulator(
        "kl_mean",
        float(sb["kl_mean"]),
        multiplier=sf_mult,
        cap_multiplier=sf_cap,
        floored_mode=floored_mode,
    )
    km_dev, km_src = (
        (sensitivity_floor.kl_mean[0], sensitivity_floor.kl_mean[1] or None)
        if sensitivity_floor is not None
        else (0.0, None)
    )
    kl_mean_acc.add(
        float(lg["kl"]["mean"]),
        dev=km_dev,
        dev_source=km_src,
        meta={"step": None, "layer": -1, "record": f"logits({lg['count']} pos)"},
    )
    criteria.append(kl_mean_acc.finish(missing_record="logits"))

    # 3. Logit relative RMS worst (per-step floored when sensitivity_floor is active)
    lrms_acc = _FlooredPointAccumulator(
        "logit_rel_rms_max",
        float(sb["logit_rel_rms_max"]),
        multiplier=sf_mult,
        cap_multiplier=sf_cap,
        floored_mode=floored_mode,
    )
    for p in lg["per_position"]:
        step = int(p["step"])
        f_ent = sensitivity_floor.logit_rel_rms.get(step) if sensitivity_floor is not None else None
        dev, src = f_ent if f_ent is not None else (0.0, None)
        lrms_acc.add(
            float(p["rel_rms"]), dev=dev, dev_source=src, meta={"step": step, "layer": -1, "record": "logits"}
        )
    criteria.append(lrms_acc.finish(missing_record="logits"))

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
                "FAIL",
                float(worst_d["ref_margin"]),
                margin_thresh,
                {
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
                "PASS",
                max_dis_margin,
                margin_thresh,
                {"step": worst_step, "layer": -1, "record": "logits"},
                detail=f"agree {lg['top1']['agree']}/{lg['top1']['total']}; 0 violations above margin {_fmt_float(margin_thresh)}",
            )
        )

    if logits_only:
        criteria.append(
            _make_criterion(
                "captures_present",
                "INCOMPLETE",
                None,
                None,
                {"record": "captures"},
                detail="--logits-only omits activation, PLE, and QSA capture checks; gate is INCOMPLETE",
            )
        )
    else:
        # 5. Every captured HC stream rel RMS worst (per-(step,layer,stream) floored when active)
        hc_acc = _FlooredPointAccumulator(
            "hc_stream_rel_rms_max",
            float(sb["hc_stream_rel_rms_max"]),
            multiplier=sf_mult,
            cap_multiplier=sf_cap,
            floored_mode=floored_mode,
        )
        for rec in caps["per_record"]:
            if rec["name"] == "l_last" and "hc_streams" in rec:
                step, layer = int(rec["step"]), int(rec["layer"])
                for st in rec["hc_streams"]:
                    s_idx = int(st["stream"])
                    f_ent = (
                        sensitivity_floor.hc_stream.get((step, layer, s_idx))
                        if sensitivity_floor is not None
                        else None
                    )
                    dev, src = f_ent if f_ent is not None else (0.0, None)
                    hc_acc.add(
                        float(st["rel_rms"]),
                        dev=dev,
                        dev_source=src,
                        meta={
                            "step": step,
                            "layer": layer,
                            "stream": s_idx,
                            "record": f"l_last-{layer}.s{s_idx}",
                            "rel_rms": float(st["rel_rms"]),
                            "max_abs": float(st["max_abs"]),
                        },
                    )
        criteria.append(
            hc_acc.finish(missing_record="l_last", missing_detail="missing required l_last HC stream records")
        )

        # 6. Gated PLE and result_norm continuous tensors (when present in serial_bounds)
        for tensor_name, bound_key in FLOORED_CONTINUOUS_TENSORS:
            if bound_key in sb:
                criteria.append(
                    _gate_float_tensor(
                        caps,
                        tensor_name,
                        bound_key,
                        float(sb[bound_key]),
                        sensitivity_floor=sensitivity_floor,
                    )
                )

        # 7. ple_rows exact
        ple_recs = [r for r in caps["per_record"] if r["name"] == "ple_rows"]
        if not ple_recs:
            criteria.append(
                _make_criterion(
                    "ple_rows_exact",
                    "FAIL",
                    1,
                    0,
                    {"record": "ple_rows"},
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
                        "FAIL",
                        len(ple_bad),
                        0,
                        {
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
                        "PASS",
                        0,
                        0,
                        {"step": None, "layer": -1, "record": "ple_rows"},
                        detail=f"exact {len(ple_recs)}/{len(ple_recs)} steps",
                    )
                )

        # 8. QSA selection & all-step decision checks (schema v3 injected mode vs legacy schema v2)
        if "decision_near_tie" in bounds:
            dnt_cfg = bounds["decision_near_tie"]
            qsa_dnt = dnt_cfg.get("qsa", {})
            criteria.extend(
                _evaluate_qsa_injected_gate(
                    ref_records or {},
                    cand_records or {},
                    k_blocks=int(qsa_dnt.get("k", 512)),
                    compress_ratio=int(qsa_dnt.get("compress_ratio", 4)),
                )
            )
            dec_criteria, dec_summaries = _evaluate_decision_gates(
                ref_dec_records=ref_decision_records or {},
                cand_dec_records=cand_decision_records or {},
                sb=sb,
                dnt_cfg=dnt_cfg,
                sensitivity_floor=sensitivity_floor,
            )
            criteria.extend(dec_criteria)
            report["decisions"] = dec_summaries
        elif "qsa_near_tie" in bounds:
            criteria.extend(
                _evaluate_qsa_gate(
                    ref_records or {},
                    cand_records or {},
                    ref_score_records or {},
                    cand_score_records or {},
                    bounds["qsa_near_tie"],
                )
            )

    any_fail = any(c["status"] == "FAIL" for c in criteria)
    any_unmeasurable = any(c["status"] == "UNMEASURABLE" for c in criteria)
    any_incomplete = any(c["status"] == "INCOMPLETE" for c in criteria)
    if any_fail:
        status = "FAIL"
    elif any_unmeasurable:
        status = "UNMEASURABLE"
    elif any_incomplete:
        status = "INCOMPLETE"
    else:
        status = "PASS"

    floor_summary: dict[str, Any] | None = None
    if sensitivity_floor is not None:
        per_crit: dict[str, Any] = {}
        total_pts = 0
        total_floored = 0
        total_f32_pool = 0
        total_unmeasurable = 0
        for c in criteria:
            fs = c.get("floor_stats")
            if fs is not None:
                per_crit[c["name"]] = fs
                total_pts += int(fs["total_points"])
                total_floored += int(fs["floored_points"])
                total_f32_pool += int(fs.get("f32_pool_floored_points", 0))
                total_unmeasurable += int(fs["unmeasurable_points"])
        floor_summary = {
            "multiplier": sensitivity_floor.multiplier,
            "cap_multiplier": sensitivity_floor.cap_multiplier,
            "total_points": total_pts,
            "floored_points": total_floored,
            "f32_pool_floored_points": total_f32_pool,
            "unmeasurable_points": total_unmeasurable,
            "provenance": sensitivity_floor.provenance,
            "per_criterion": per_crit,
        }

    gate_out: dict[str, Any] = {
        "bounds_name": bounds.get("name", "unknown"),
        "schema_version": bounds.get("schema_version"),
        "logits_only": logits_only,
        "floored_mode": floored_mode,
        "status": status,
        "passed": status == "PASS",
        "incomplete": status == "INCOMPLETE",
        "unmeasurable": status == "UNMEASURABLE",
        "context": context_info,
        "criteria": criteria,
    }
    if floor_summary is not None:
        gate_out["floor_summary"] = floor_summary
    return gate_out


def _default_decision_near_tie_cfg() -> dict[str, Any]:
    return {
        "delta_multiplier": 4.0,
        "delta_cap_rms_multiplier": 4e-3,
        "moe": {
            "k": 8,
            "n_experts": 256,
            "ref_scores": "ffn_moe_logits",
            "ref_topk": "ffn_moe_topk",
            "cand_scores": "native_moe_logits",
            "cand_topk": "native_moe_topk",
        },
        "qsa": {
            "k": 512,
            "compress_ratio": 4,
            "ref_scores": "indexer_score",
            "ref_topk": "indexer_top_k",
            "cand_scores": "native_indexer_score",
            "cand_topk": "native_indexer_top_k",
        },
    }


def run_comparison(
    ref_logits: Path,
    cand_logits: Path,
    *,
    ref_captures: Path | None = None,
    cand_captures: Path | None = None,
    ref_scores: Path | None = None,
    cand_scores: Path | None = None,
    ref_decisions: Path | None = None,
    cand_decisions: Path | None = None,
    logits_only: bool = False,
    bounds: dict[str, Any] | None = None,
    corpus_name: str | None = None,
    ids_file: Path | None = None,
    ref_manifest: Path | None = None,
    cand_manifest: Path | None = None,
    sensitivity_floor: SensitivityFloor | None = None,
) -> dict[str, Any]:
    """Run full comparison (and optional gate evaluation). Raises ComparisonError on structural failures."""
    if bounds and "decision_near_tie" in bounds:
        qsa_dnt = bounds["decision_near_tie"].get("qsa", {})
        compress_ratio = int(qsa_dnt.get("compress_ratio", 4))
        k_blocks = int(qsa_dnt.get("k", 512))
    else:
        qsa_cfg = (bounds or {}).get("qsa_near_tie") or {}
        compress_ratio = int(qsa_cfg.get("compress_ratio", 4))
        k_blocks = int(qsa_cfg.get("k_blocks", 512))

    lg = compare_logits(ref_logits, cand_logits)
    report: dict[str, Any] = {
        "ref_logits": str(ref_logits),
        "cand_logits": str(cand_logits),
        "logits": lg,
        "captures": None,
    }
    cont_ref_recs: dict[tuple[int, int, int, str], CaptureRecord] | None = None
    cont_cand_recs: dict[tuple[int, int, int, str], CaptureRecord] | None = None
    ref_score_recs: dict[tuple[int, int, int, str], CaptureRecord] = {}
    cand_score_recs: dict[tuple[int, int, int, str], CaptureRecord] = {}
    ref_dec_recs: dict[tuple[int, int, int, str], CaptureRecord] = {}
    cand_dec_recs: dict[tuple[int, int, int, str], CaptureRecord] = {}

    if not logits_only:
        ref_cap_path = ref_captures or Path(f"{ref_logits}.captures")
        cand_cap_path = cand_captures or Path(f"{cand_logits}.captures")
        report["ref_captures"] = str(ref_cap_path)
        report["cand_captures"] = str(cand_cap_path)
        raw_ref_recs = read_captures(ref_cap_path)
        raw_cand_recs = read_captures(cand_cap_path)

        # Auto-discover sibling <cand_logits>.decisions.captures if present
        auto_cand_dec = Path(f"{cand_logits}.decisions.captures")
        cand_dec_path = cand_decisions if cand_decisions is not None else (auto_cand_dec if auto_cand_dec.is_file() else None)
        if cand_dec_path is not None:
            report["cand_decisions"] = str(cand_dec_path)
            cand_dec_recs = read_captures(cand_dec_path)
        if ref_decisions is not None:
            report["ref_decisions"] = str(ref_decisions)
            ref_dec_recs = read_captures(ref_decisions)

        cand_has_inline_native_dec = any(k[3] in CAND_DECISION_NAMES for k in raw_cand_recs)
        decision_mode = bool(
            (bounds is not None and "decision_near_tie" in bounds)
            or ref_decisions is not None
            or cand_dec_path is not None
            or cand_has_inline_native_dec
        )

        if decision_mode:
            # Extract ref decision records from ref_captures if --ref-decisions was not provided
            if ref_decisions is None:
                ref_dec_recs = {k: v for k, v in raw_ref_recs.items() if k[3] in REF_DECISION_NAMES}
            # Merge any inline native_* decision records from cand_captures into cand_dec_recs
            for k, v in raw_cand_recs.items():
                if k[3] in CAND_DECISION_NAMES:
                    if k in cand_dec_recs:
                        raise ComparisonError(f"duplicate candidate decision record {_format_key(k)}")
                    cand_dec_recs[k] = v

            # Partition continuous records at the filtered logit step set
            logit_step_set = set(lg["positions"])
            cont_ref_recs = {
                k: v
                for k, v in raw_ref_recs.items()
                if (k[3] not in REF_DECISION_NAMES)
                or (k[3] == "indexer_top_k" and k[0] in logit_step_set)
            }
            cont_cand_recs = {k: v for k, v in raw_cand_recs.items() if k[3] not in CAND_DECISION_NAMES}
            ref_score_recs = (
                read_captures(ref_scores)
                if ref_scores is not None
                else {k: v for k, v in ref_dec_recs.items() if v.name == "indexer_score"}
            )
            cand_score_recs = (
                read_captures(cand_scores)
                if cand_scores is not None
                else {k: v for k, v in cand_dec_recs.items() if v.name == "native_indexer_score"}
            )
        else:
            cont_ref_recs = raw_ref_recs
            cont_cand_recs = raw_cand_recs
            if ref_scores is not None:
                ref_score_recs = read_captures(ref_scores)
            else:
                ref_score_recs = {k: v for k, v in raw_ref_recs.items() if v.name == "indexer_score"}
            if cand_scores is not None:
                cand_score_recs = read_captures(cand_scores)
            else:
                cand_score_recs = {k: v for k, v in raw_cand_recs.items() if v.name == "indexer_score"}

        report["captures"] = compare_capture_files(
            ref_cap_path,
            cand_cap_path,
            ref_scores_path=ref_scores,
            ref_records=cont_ref_recs,
            cand_records=cont_cand_recs,
            ref_score_records=ref_score_recs,
            compress_ratio=compress_ratio,
            k_blocks=k_blocks,
        )

        # In report-only mode with decision captures, still compute decision summary
        if bounds is None and decision_mode and ref_dec_recs and cand_dec_recs:
            _, dec_summaries = _evaluate_decision_gates(
                ref_dec_records=ref_dec_recs,
                cand_dec_records=cand_dec_recs,
                sb={"moe_router_logits_rel_rms_max": 1e-3, "indexer_score_rel_rms_max": 1e-3},
                dnt_cfg=_default_decision_near_tie_cfg(),
            )
            report["decisions"] = dec_summaries

    if bounds is not None:
        report["gate"] = evaluate_gate(
            report,
            bounds,
            ref_logits=ref_logits,
            cand_logits=cand_logits,
            ref_records=cont_ref_recs,
            cand_records=cont_cand_recs,
            ref_score_records=ref_score_recs,
            cand_score_records=cand_score_recs,
            ref_decision_records=ref_dec_recs,
            cand_decision_records=cand_dec_recs,
            corpus_name=corpus_name,
            ids_file=ids_file,
            ref_manifest=ref_manifest,
            cand_manifest=cand_manifest,
            sensitivity_floor=sensitivity_floor,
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
            if g["kind"] in ("float", "score"):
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
                    cutoff_str = sd.get("validation_error") or "n/a"
                    gap_str = "n/a"
                lines.append(
                    f"| {sd['step']} | {sd['layer']} | `{sd['name']}` | "
                    f"-{sd['missing_count']} / +{sd['extra_count']} | {cutoff_str} | {gap_str} |"
                )

    decs = report.get("decisions")
    if decs:
        lines.append("")
        lines.append("## Decisions (all-step pre-override checks)")
        lines.append("")
        lines.append("| Family | Pairs (frontier) | Score rel RMS max (mean) | Flips (allowed / violating) | Flip margins (min / max) | Worst flip (dist / delta) |")
        lines.append("|---|---:|---:|---:|---|---|")
        for fam in ("moe", "qsa"):
            if fam not in decs:
                continue
            d = decs[fam]
            sc_str = f"{_fmt_float(d.get('score_rel_rms_max', 0.0))} ({_fmt_float(d.get('score_rel_rms_mean', 0.0))})"
            fl_str = f"{d.get('flip_pairs', 0)} ({d.get('allowed_flip_pairs', 0)} / {d.get('violating_flip_pairs', 0)})"
            if d.get("min_flip_margin") is not None:
                m_str = f"{_fmt_float(d['min_flip_margin'])} / {_fmt_float(d['max_flip_margin'])}"
            else:
                m_str = "n/a"
            wf = d.get("worst_violating_flip") or d.get("worst_allowed_flip")
            if wf:
                if wf.get("cardinality_mismatch"):
                    wf_str = (
                        f"step={wf['step']} L{wf['layer']} "
                        f"cardinality {wf['cand_size']} != {wf['ref_size']} (inf)"
                    )
                elif wf.get("dist_to_tau") is None:
                    wf_str = f"step={wf['step']} L{wf['layer']} invalid selection (inf)"
                else:
                    r_str = "inf" if wf.get("exact_violation") else f"{wf['ratio']:.3g}x"
                    wf_str = (
                        f"step={wf['step']} L{wf['layer']} "
                        f"{_fmt_float(wf['dist_to_tau'])} / {_fmt_float(wf['delta'])} ({r_str})"
                    )
            else:
                wf_str = "none"
            lines.append(
                f"| `{fam}` | {d.get('total_pairs', 0)} ({d.get('frontier_pairs', 0)}) | "
                f"{sc_str} | {fl_str} | {m_str} | {wf_str} |"
            )

    gate = report.get("gate")
    if gate is not None:
        lines.append("")
        mode_bits = []
        if gate.get("logits_only"):
            mode_bits.append("logits-only")
        if gate.get("floored_mode"):
            mode_bits.append("floored")
        mode_note = f" ({', '.join(mode_bits)})" if mode_bits else ""
        lines.append(f"## Gate verdict: **{gate['status']}** (`{gate['bounds_name']}`{mode_note})")
        fs = gate.get("floor_summary")
        if fs is not None:
            lines.append("")
            lines.append(
                f"Sensitivity floor ({fs['multiplier']:g}x max ensemble dev, cap {fs['cap_multiplier']:g}x frozen): "
                f"**{fs['floored_points']}/{fs['total_points']}** points use a floor "
                f"(F32-pool control: {fs['f32_pool_floored_points']}), "
                f"**{fs['unmeasurable_points']}** unmeasurable."
            )
        lines.append("")
        lines.append("| Criterion | Status | Value | Bound | Ratio | Worst offender |")
        lines.append("|---|---|---:|---:|---:|---|")
        for c in gate["criteria"]:
            val_str = (
                "n/a"
                if c["value"] is None
                else (_fmt_float(float(c["value"])) if isinstance(c["value"], float) else str(c["value"]))
            )
            bnd_str = (
                "n/a"
                if c["bound"] is None
                else (_fmt_float(float(c["bound"])) if isinstance(c["bound"], float) else str(c["bound"]))
            )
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


def _write_json(path: Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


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
        help="Optional reference GLMCAP01 file containing indexer_score records",
    )
    parser.add_argument(
        "--cand-scores",
        type=Path,
        default=None,
        help="Optional candidate GLMCAP01 file containing indexer_score records (legacy schema v2)",
    )
    parser.add_argument(
        "--ref-decisions",
        type=Path,
        default=None,
        help="Optional reference GLMCAP01 file containing all-step decision records (default: read from ref captures)",
    )
    parser.add_argument(
        "--cand-decisions",
        type=Path,
        default=None,
        help="Optional candidate GLMCAP01 file containing native pre-override decision records (default: auto-discover <cand>.decisions.captures)",
    )
    parser.add_argument("--gate", type=Path, default=None, help="Apply frozen bounds JSON and exit nonzero unless PASS")
    parser.add_argument("--corpus", type=str, default=None, help="Named corpus in BOUNDS.corpora to enforce coverage against")
    parser.add_argument("--ids-file", type=Path, default=None, help="Space-separated corpus token IDs file for hash verification")
    parser.add_argument("--ref-manifest", type=Path, default=None, help="Override reference manifest.json path")
    parser.add_argument("--cand-manifest", type=Path, default=None, help="Override candidate manifest.json path")
    parser.add_argument("--native-baseline", type=Path, default=None, help="Native unperturbed logits file for sensitivity floor (default: cand_logits)")
    parser.add_argument(
        "--native-perturbed",
        action="append",
        default=[],
        help="Native perturbed ensemble member ([SEED=]PATH; repeatable) for floored mode",
    )
    parser.add_argument("--ref-fused", type=Path, default=None, help="llama.cpp fused logits file (compared vs ref_logits) for floored mode")
    parser.add_argument(
        "--f32-pool-control",
        type=Path,
        default=None,
        help="Native F32-pooled control run (compared vs native_baseline, applied to indexer_score only)",
    )
    parser.add_argument("--floor-manifest", type=Path, default=None, help="JSON manifest describing sensitivity ensemble or precomputed floor")
    parser.add_argument("--load-floor", type=Path, default=None, help="Load precomputed SensitivityFloor JSON")
    parser.add_argument("--save-floor", type=Path, default=None, help="Save computed SensitivityFloor JSON to PATH")
    parser.add_argument("--logits-only", action="store_true", help="Compare logits only (reports INCOMPLETE under --gate)")
    parser.add_argument("--per-position", action="store_true", help="Include per-position logit table")
    parser.add_argument("--json", type=Path, default=None, help="Write JSON report to PATH (written on FAIL/INCOMPLETE/UNMEASURABLE too)")
    parser.add_argument(
        "--check-exact",
        action="store_true",
        help="Exit non-zero if any exact integer or selection record disagrees",
    )
    args = parser.parse_args(argv)

    bounds_doc: dict[str, Any] | None = None
    if args.gate is not None:
        if not args.gate.is_file():
            err = f"missing bounds file: {args.gate}"
            _write_json(args.json, {"error": err, "status": "FAIL"})
            print(f"compare_captures: ERROR: {err}", file=sys.stderr)
            return EXIT_STRUCTURAL
        bounds_doc = json.loads(args.gate.read_text(encoding="utf-8"))

    def _parse_perturbed_arg(spec: str) -> tuple[str, Path]:
        if "=" in spec:
            lbl, pstr = spec.split("=", 1)
            return lbl, Path(pstr)
        p = Path(spec)
        return p.stem, p

    try:
        sf: SensitivityFloor | None = None
        if args.load_floor is not None:
            sf = load_floor_manifest(args.load_floor, bounds=bounds_doc)
        elif args.floor_manifest is not None:
            sf = load_floor_manifest(
                args.floor_manifest,
                bounds=bounds_doc,
                default_native_baseline=args.native_baseline or args.cand_logits,
                default_ref_split=args.ref_logits,
            )
        elif args.native_perturbed or args.ref_fused is not None or args.f32_pool_control is not None:
            sf = compute_sensitivity_floor(
                bounds=bounds_doc,
                native_baseline=args.native_baseline or args.cand_logits,
                native_perturbed=[_parse_perturbed_arg(s) for s in args.native_perturbed],
                ref_split=args.ref_logits if args.ref_fused is not None else None,
                ref_fused=args.ref_fused,
                f32_pool_control=args.f32_pool_control,
            )
        if sf is not None and args.save_floor is not None:
            _write_json(args.save_floor, sf.to_dict())

        report = run_comparison(
            args.ref_logits,
            args.cand_logits,
            ref_captures=args.ref_captures,
            cand_captures=args.cand_captures,
            ref_scores=args.ref_scores,
            cand_scores=args.cand_scores,
            ref_decisions=args.ref_decisions,
            cand_decisions=args.cand_decisions,
            logits_only=args.logits_only,
            bounds=bounds_doc,
            corpus_name=args.corpus,
            ids_file=args.ids_file,
            ref_manifest=args.ref_manifest,
            cand_manifest=args.cand_manifest,
            sensitivity_floor=sf,
        )
    except ComparisonError as exc:
        err_payload: dict[str, Any] = {
            "ref_logits": str(args.ref_logits),
            "cand_logits": str(args.cand_logits),
            "structural_error": str(exc),
        }
        if bounds_doc is not None:
            err_payload["gate"] = {
                "bounds_name": bounds_doc.get("name", "unknown"),
                "schema_version": bounds_doc.get("schema_version"),
                "status": "FAIL",
                "passed": False,
                "incomplete": False,
                "criteria": [
                    _make_criterion(
                        "structural_integrity",
                        "FAIL",
                        1,
                        0,
                        {"record": "structural"},
                        detail=str(exc),
                        exact_violation=True,
                    )
                ],
            }
            print(f"## Gate verdict: **FAIL** (`{bounds_doc.get('name', 'unknown')}`)")
            print(f"\n- `structural_integrity`: **FAIL** — {exc}")
        _write_json(args.json, err_payload)
        print(f"compare_captures: ERROR: {exc}", file=sys.stderr)
        return EXIT_STRUCTURAL

    _write_json(args.json, report)
    print(format_report(report, show_per_position=args.per_position))

    if bounds_doc is not None:
        gstatus = report["gate"]["status"]
        if gstatus == "PASS":
            return EXIT_PASS
        if gstatus == "UNMEASURABLE":
            return EXIT_UNMEASURABLE
        if gstatus == "INCOMPLETE":
            return EXIT_INCOMPLETE
        return EXIT_FAIL
    if args.check_exact and report["captures"] is not None:
        if report["captures"]["exact_record_failures"] > 0:
            return EXIT_FAIL
    return EXIT_PASS


if __name__ == "__main__":
    raise SystemExit(main())
