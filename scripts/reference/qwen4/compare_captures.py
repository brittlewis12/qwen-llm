#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Comparison reporter for Qwen4 / GLM same-artifact oracle outputs.

Compares a reference run and a candidate run written in GLMREF01 (logits) and
GLMCAP01 (named graph tensor captures) formats:

- Structural checks (fatal, exit 2): readable files, matching vocab, step set,
  token IDs, strictly matching capture record keys (step, layer, occurrence,
  name), valid dtypes, exact shapes (with visible-range canonicalization for
  QSA records indexer_top_k, indexer_sel, and indexer_score), and finite floats
  (QSA scores allow finite or -inf only; NaN / +inf fail).
- Streaming logits comparison: reads GLMREF01 row by row (O(vocab) RAM) and
  reports full-vocabulary KL(ref || cand) in F64, worst-row and percentile
  absolute logit errors, relative RMS, top-1 agreement, reference margin at
  every disagreement, reference-logit regret, and teacher-forced mean NLL when
  available (from sibling .manifest.json or consecutive logit rows).
- Capture-pair comparison: per-tensor max_abs / rel_rms, per-HC-stream l_last
  breakdown, exact ordered-int checks (e.g. ple_rows), canonicalized QSA
  selections/scores (indexer_top_k, indexer_sel, indexer_score), and unordered
  MoE top-k expert sets (ffn_moe_topk) with score-margin near-tie context when
  indexer_score or ffn_moe_logits are present.

Exit code is 0 for any readable, structurally matching pair (even when values
or selections differ) and 2 on unreadable or structurally mismatched inputs.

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
from typing import Any, Iterator

import numpy as np

DTYPES: dict[int, np.dtype] = {
    0: np.dtype("<f4"),  # GGML_TYPE_F32
    1: np.dtype("<f2"),  # GGML_TYPE_F16
    26: np.dtype("<i4"),  # GGML_TYPE_I32
}
DTYPE_NAMES: dict[int, str] = {0: "F32", 1: "F16", 26: "I32"}
QSA_CANONICAL_NAMES = frozenset({"indexer_top_k", "indexer_sel", "indexer_score"})

# Streaming quantile thresholds for all-entry abs logit errors
EXACT_ENTRY_LIMIT = 25_000_000  # <= 100 MiB exact buffer
HIST_BINS = 65_536
HIST_LOG_MIN = -12.0  # 1e-12
HIST_LOG_MAX = 6.0  # 1e6

EXIT_OK = 0
EXIT_ERROR = 2


class ComparisonError(RuntimeError):
    """Raised on missing, unreadable, truncated, or structurally mismatched records."""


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


def _read_manifest_nll(logits_path: Path) -> dict[str, Any] | None:
    mpath = Path(f"{logits_path}.manifest.json")
    if not mpath.is_file():
        return None
    try:
        doc = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ComparisonError(f"{mpath}: unreadable manifest JSON: {exc}") from exc
    nll = doc.get("teacher_forced_nll")
    if isinstance(nll, dict) and nll.get("count") is not None and nll.get("mean") is not None:
        return {"count": int(nll["count"]), "mean": float(nll["mean"])}
    return None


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

    prev_pos: int | None = None
    prev_p: np.ndarray | None = None
    prev_q: np.ndarray | None = None
    ref_nll_sum = 0.0
    cand_nll_sum = 0.0
    nll_transitions = 0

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

        if prev_pos is not None and r_pos == prev_pos + 1 and 0 <= r_tok < ref_vocab:
            assert prev_p is not None and prev_q is not None
            ref_nll_sum += float(-prev_p[r_tok])
            cand_nll_sum += float(-prev_q[r_tok])
            nll_transitions += 1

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

        prev_pos = r_pos
        prev_p = p
        prev_q = q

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

    ref_man_nll = _read_manifest_nll(ref_path)
    cand_man_nll = _read_manifest_nll(cand_path)
    nll_info: dict[str, Any] | None = None
    if ref_man_nll is not None or cand_man_nll is not None:
        nll_info = {
            "source": "manifest",
            "ref_mean": ref_man_nll["mean"] if ref_man_nll is not None else None,
            "ref_count": ref_man_nll["count"] if ref_man_nll is not None else None,
            "cand_mean": cand_man_nll["mean"] if cand_man_nll is not None else None,
            "cand_count": cand_man_nll["count"] if cand_man_nll is not None else None,
            "diff": (
                cand_man_nll["mean"] - ref_man_nll["mean"]
                if (ref_man_nll is not None and cand_man_nll is not None)
                else None
            ),
        }
    elif nll_transitions > 0:
        ref_mean = ref_nll_sum / nll_transitions
        cand_mean = cand_nll_sum / nll_transitions
        nll_info = {
            "source": "logits",
            "ref_mean": ref_mean,
            "ref_count": nll_transitions,
            "cand_mean": cand_mean,
            "cand_count": nll_transitions,
            "diff": cand_mean - ref_mean,
        }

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
        "nll": nll_info,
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
    """Validate and canonicalize indexer_top_k to visible pools [0, visible_pools)."""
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
    """Validate and canonicalize indexer_score to finite F64 vector of length visible_pools.

    Scores may be finite or -inf only; NaN or +inf always raise ComparisonError.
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
    """Validate ffn_moe_topk -> unique set of k expert IDs in [0, n_experts)."""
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
    """Validate ffn_moe_logits -> finite F64 vector of length n_experts."""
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
    *,
    cand_vis_scores: np.ndarray | None = None,
    item_label: str = "block",
) -> dict[str, Any]:
    """Summarize reference score margins (and optional candidate score error) around a top-k swap."""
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
    missing_scores = [{item_label: b, "ref_score": float(ref_vis_scores[b])} for b in missing]
    extra_scores = [{item_label: b, "ref_score": float(ref_vis_scores[b])} for b in extra]
    missing_vals = [float(ref_vis_scores[b]) for b in missing]
    extra_vals = [float(ref_vis_scores[b]) for b in extra]
    max_swap_gap = (
        float(max(missing_vals) - min(extra_vals))
        if missing_vals and extra_vals
        else float("nan")
    )
    count_key = "visible_pools" if item_label == "block" else f"n_{item_label}s"
    ctx: dict[str, Any] = {
        count_key: n_vis,
        "tau": tau,
        "ref_min_selected_score": ref_min_sel,
        "ref_max_unselected_score": ref_max_unsel,
        "ref_cutoff_margin": cutoff_margin,
        "max_swap_score_gap": max_swap_gap,
        f"missing_{item_label}_scores": missing_scores[:12],
        f"extra_{item_label}_scores": extra_scores[:12],
    }
    if cand_vis_scores is not None and cand_vis_scores.shape == ref_vis_scores.shape:
        score_max_abs, score_rel_rms = _rel_rms(ref_vis_scores, cand_vis_scores)
        ctx["score_max_abs"] = score_max_abs
        ctx["score_rel_rms"] = score_rel_rms
        ctx["near_tie"] = bool(math.isfinite(max_swap_gap) and max_swap_gap <= 2.0 * score_max_abs)
    return ctx


def _compare_capture_pair(
    ref: CaptureRecord,
    cand: CaptureRecord,
    *,
    compress_ratio: int = 4,
    k_blocks: int = 512,
    n_experts: int = 256,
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

    # 4. ffn_moe_topk: unordered set of k unique expert IDs
    if ref.name == "ffn_moe_topk":
        k_moe = int(ref.ne[0])
        r_set, _ = _canonical_moe_topk(
            ref, role="reference", k=k_moe, n_experts=n_experts, strict_raise=True
        )
        c_set, cand_err = _canonical_moe_topk(
            cand, role="candidate", k=k_moe, n_experts=n_experts, strict_raise=False
        )
        missing = sorted(r_set - c_set)
        extra = sorted(c_set - r_set)
        exact = (cand_err is None) and (len(missing) == 0) and (len(extra) == 0)
        base_entry.update(
            {
                "kind": "unordered_int_set",
                "exact_match": exact,
                "count": len(r_set),
                "missing_count": len(missing),
                "extra_count": len(extra),
                "missing_sample": missing[:8],
                "extra_sample": extra[:8],
                "validation_error": cand_err,
            }
        )
        return base_entry

    # 5. Ordered integer records (e.g., ple_rows)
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

    # 6. General float records (must be strictly finite)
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
    n_experts: int = 256,
) -> dict[str, Any]:
    if ref_records is None:
        ref_records = read_captures(ref_cap_path)
    if cand_records is None:
        cand_records = read_captures(cand_cap_path)
    if ref_score_records is None:
        ref_score_records = {
            k: v for k, v in ref_records.items() if v.name in ("indexer_score", "ffn_moe_logits")
        }
        if ref_scores_path is not None:
            ref_score_records.update(read_captures(ref_scores_path))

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
            n_experts=n_experts,
        )
        if res["name"] in ("indexer_top_k", "indexer_sel", "ffn_moe_topk") and not res["exact_match"]:
            if res["name"] == "indexer_top_k" and res.get("validation_error") is None:
                skey = (res["step"], res["layer"], res["occurrence"], "indexer_score")
                if skey in ref_score_records:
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
                    c_vis_sc = (
                        _canonical_score(
                            cand_records[skey], role="candidate", compress_ratio=compress_ratio
                        )
                        if skey in cand_records
                        else None
                    )
                    res["ref_score_context"] = _annotate_topk_scores(
                        r_vis_b,
                        c_vis_b,
                        r_vis_sc,
                        k_blocks=k_blocks,
                        cand_vis_scores=c_vis_sc,
                        item_label="block",
                    )
            elif res["name"] == "ffn_moe_topk" and res.get("validation_error") is None:
                skey = (res["step"], res["layer"], res["occurrence"], "ffn_moe_logits")
                if skey in ref_score_records:
                    k_moe = int(ref_records[key].ne[0])
                    n_exp = int(ref_score_records[skey].ne[0])
                    r_set, _ = _canonical_moe_topk(
                        ref_records[key], role="reference", k=k_moe, n_experts=n_exp
                    )
                    c_set, _ = _canonical_moe_topk(
                        cand_records[key],
                        role="candidate",
                        k=k_moe,
                        n_experts=n_exp,
                        strict_raise=False,
                    )
                    r_sc = _canonical_moe_scores(
                        ref_score_records[skey], role="reference", n_experts=n_exp
                    )
                    c_sc = (
                        _canonical_moe_scores(
                            cand_records[skey], role="candidate", n_experts=n_exp
                        )
                        if skey in cand_records
                        else None
                    )
                    res["ref_score_context"] = _annotate_topk_scores(
                        r_set,
                        c_set,
                        r_sc,
                        k_blocks=k_moe,
                        cand_vis_scores=c_sc,
                        item_label="expert",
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


def run_comparison(
    ref_logits: Path,
    cand_logits: Path,
    *,
    ref_captures: Path | None = None,
    cand_captures: Path | None = None,
    ref_scores: Path | None = None,
    logits_only: bool = False,
    compress_ratio: int = 4,
    k_blocks: int = 512,
    n_experts: int = 256,
) -> dict[str, Any]:
    """Run logits and optional capture comparison. Raises ComparisonError on structural failures."""
    lg = compare_logits(ref_logits, cand_logits)
    report: dict[str, Any] = {
        "ref_logits": str(ref_logits),
        "cand_logits": str(cand_logits),
        "logits": lg,
        "captures": None,
    }
    if not logits_only:
        ref_cap_path = ref_captures or Path(f"{ref_logits}.captures")
        cand_cap_path = cand_captures or Path(f"{cand_logits}.captures")
        report["ref_captures"] = str(ref_cap_path)
        report["cand_captures"] = str(cand_cap_path)
        report["captures"] = compare_capture_files(
            ref_cap_path,
            cand_cap_path,
            ref_scores_path=ref_scores,
            compress_ratio=compress_ratio,
            k_blocks=k_blocks,
            n_experts=n_experts,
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
    nll = lg.get("nll")
    if nll is not None:
        ref_s = _fmt_float(nll["ref_mean"]) if nll.get("ref_mean") is not None else "n/a"
        cand_s = _fmt_float(nll["cand_mean"]) if nll.get("cand_mean") is not None else "n/a"
        diff_s = f"{nll['diff']:+.6f}" if nll.get("diff") is not None else "n/a"
        cnt = nll.get("ref_count") if nll.get("ref_count") is not None else nll.get("cand_count")
        lines.append(
            f"| Teacher-forced mean NLL (ref / cand / diff) | "
            f"{ref_s} / {cand_s} / {diff_s} (N={cnt}, {nll['source']}) |"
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
            lines.append("### Selection disagreements (`indexer_top_k` / `indexer_sel` / `ffn_moe_topk`)")
            lines.append(
                "| Step | Layer | Record | Missing / Extra | Ref cutoff (min_sel / max_unsel / margin) | Max swap score gap | Note |"
            )
            lines.append("|---:|---:|---|---|---|---:|---|")
            for sd in caps["selection_disagreements"]:
                sc = sd.get("ref_score_context")
                if sc:
                    cutoff_str = (
                        f"{_fmt_float(sc['ref_min_selected_score'])} / "
                        f"{_fmt_float(sc['ref_max_unselected_score'])} / "
                        f"{_fmt_float(sc['ref_cutoff_margin'])}"
                    )
                    gap_str = _fmt_float(sc["max_swap_score_gap"])
                    if "near_tie" in sc:
                        tag = "near-tie" if sc["near_tie"] else "exceeds 2x score err"
                        note_str = f"{tag} (score_max_abs={_fmt_float(sc['score_max_abs'])})"
                    else:
                        note_str = ""
                else:
                    cutoff_str = sd.get("validation_error") or "n/a"
                    gap_str = "n/a"
                    note_str = ""
                lines.append(
                    f"| {sd['step']} | {sd['layer']} | `{sd['name']}` | "
                    f"-{sd['missing_count']} / +{sd['extra_count']} | {cutoff_str} | {gap_str} | {note_str} |"
                )

    return "\n".join(lines)


def _write_json(path: Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare two GLMREF01/GLMCAP01 oracle runs and emit a markdown/JSON report."
    )
    parser.add_argument("ref_logits", type=Path, help="Reference GLMREF01 logits file")
    parser.add_argument("cand_logits", type=Path, help="Candidate GLMREF01 logits file")
    parser.add_argument("--ref-captures", type=Path, default=None, help="Override reference GLMCAP01 path")
    parser.add_argument("--cand-captures", type=Path, default=None, help="Override candidate GLMCAP01 path")
    parser.add_argument(
        "--ref-scores",
        type=Path,
        default=None,
        help="Optional reference GLMCAP01 file with indexer_score / ffn_moe_logits records",
    )
    parser.add_argument("--logits-only", action="store_true", help="Compare logits only (skip captures)")
    parser.add_argument("--per-position", action="store_true", help="Include per-position logit table")
    parser.add_argument("--json", type=Path, default=None, help="Write JSON report to PATH")
    args = parser.parse_args(argv)

    try:
        report = run_comparison(
            args.ref_logits,
            args.cand_logits,
            ref_captures=args.ref_captures,
            cand_captures=args.cand_captures,
            ref_scores=args.ref_scores,
            logits_only=args.logits_only,
        )
    except (ComparisonError, OSError) as exc:
        err_payload: dict[str, Any] = {
            "ref_logits": str(args.ref_logits),
            "cand_logits": str(args.cand_logits),
            "error": str(exc),
        }
        _write_json(args.json, err_payload)
        print(f"compare_captures: ERROR: {exc}", file=sys.stderr)
        return EXIT_ERROR

    _write_json(args.json, report)
    print(format_report(report, show_per_position=args.per_position))
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
