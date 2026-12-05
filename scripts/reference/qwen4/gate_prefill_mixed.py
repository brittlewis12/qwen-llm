#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Freeze actual-precision serial controls and judge the amended packed-prefill gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from compare_prefill_precision import MULTIPLIER, file_for, metrics

MIXED = "f16-bfloat"
LAYERS = 4
STREAMS = 4
HIDDEN = 2048
LOCAL_LIMIT = 5e-4
NLL_LIMIT = 0.02
# Actual command starts and the final positions with no following command.
CORPORA = {
    "v2": (920, (0, 872, 919)),
    "v3": (4309, (0, 59, 2047, 2048, 2050, 2051, 4098, 4099, 4308)),
}
MIXERS = ("GDN", "QSA", "MoE", "PLE")
SWAPS = ("history", "input")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def serial_hashes(prefix: Path) -> dict[str, str]:
    return {
        suffix: sha256(file_for(prefix, "serial", suffix))
        for suffix in ("bin", "hc.f32", "early.f32", "nll.json")
    }


def nll(prefix: Path, arm: str, tokens: int) -> float:
    with file_for(prefix, arm, "nll.json").open() as stream:
        record = json.load(stream)
    if record["count"] != tokens - 1 or not math.isfinite(record["mean"]):
        raise ValueError(f"{arm} NLL must cover every next-token transition")
    return float(record["mean"])


def early_errors(prefix: Path, arm: str, tokens: int) -> np.ndarray:
    shape = (LAYERS, tokens, STREAMS, HIDDEN)
    tensors = []
    for name in ("serial", arm):
        path = file_for(prefix, name, "early.f32")
        if path.stat().st_size != math.prod(shape) * 4:
            raise ValueError(f"{path} does not contain all early-layer streams")
        tensors.append(np.memmap(path, dtype="<f4", mode="r", shape=shape))
    reference, candidate = tensors
    result = np.empty(shape[:-1], dtype="<f8")
    for layer in range(LAYERS):
        for start in range(0, tokens, 128):
            selection = layer, slice(start, start + 128)
            ref = reference[selection].astype(np.float64)
            cand = candidate[selection].astype(np.float64)
            if not np.all(np.isfinite(ref)) or not np.all(np.isfinite(cand)):
                raise ValueError(f"nonfinite early-layer stream in {arm}")
            denominator = np.linalg.norm(ref, axis=-1)
            difference = np.linalg.norm(cand - ref, axis=-1)
            ratio = np.where(difference == 0, 0.0, np.inf)
            np.divide(difference, denominator, out=ratio, where=denominator != 0)
            result[selection] = ratio
    return result


def early_limits_path(bounds: Path) -> Path:
    return bounds.with_suffix(".early-limits.f64")


def calibrate(prefix: Path, bounds: Path, corpus: str) -> dict:
    tokens, _ = CORPORA[corpus]
    if bounds.exists():
        raise FileExistsError(bounds)
    early = early_errors(prefix, MIXED, tokens)
    if not np.isfinite(early).all():
        raise ValueError("mixed control has an undefined early-layer error")
    streams = early_limits_path(bounds)
    limits = (early * MULTIPLIER).tobytes()
    baseline_nll = nll(prefix, "serial", tokens)
    mixed_nll = nll(prefix, MIXED, tokens)
    diagnostic = metrics(prefix, MIXED)
    bound = {
        "class": "precision change",
        "control": MIXED,
        "corpus": corpus,
        "tokens": tokens,
        "multiplier": MULTIPLIER,
        "early_limits_sha256": hashlib.sha256(limits).hexdigest(),
        "early_error_max_by_layer": early.max(axis=(1, 2)).tolist(),
        "baseline_nll": baseline_nll,
        "mixed_nll": mixed_nll,
        "nll_limit": min(NLL_LIMIT, MULTIPLIER * abs(mixed_nll - baseline_nll)),
        "report_only_metrics": diagnostic,
        "report_only_limits": {name: MULTIPLIER * value for name, value in diagnostic["values"].items()},
        "serial_sha256": serial_hashes(prefix),
    }
    document = json.dumps(bound, indent=2, allow_nan=False)
    with streams.open("xb") as stream:
        try:
            stream.write(limits)
            stream.flush()
            with bounds.open("x") as report:
                report.write(document + "\n")
        except OSError:
            streams.unlink()
            raise
    return bound


def judge_early(errors: np.ndarray, limits: np.ndarray) -> dict:
    if limits.shape != errors.shape or not np.isfinite(limits).all() or np.any(limits < 0):
        raise ValueError("invalid pointwise early-layer limits")
    ratios = np.where(errors == 0, 0.0, np.inf)
    np.divide(errors, limits, out=ratios, where=limits != 0)
    layer, position, stream = (int(i) for i in np.unravel_index(ratios.argmax(), ratios.shape))
    key = layer, position, stream
    worst = float(ratios[key])
    return {
        "status": "PASS" if np.all(errors <= limits) else "FAIL",
        "failing_streams": int(np.count_nonzero(errors > limits)),
        "streams": int(errors.size),
        "worst": {
            "layer": layer, "position": position, "stream": stream,
            "relative_rms": float(errors[key]) if np.isfinite(errors[key]) else None,
            "limit": float(limits[key]),
            "times_limit": worst if math.isfinite(worst) else None,
        },
    }


def judge_swaps(path: Path | None, positions: tuple[int, ...]) -> dict:
    if path is None:
        return {"status": "PENDING", "limit": LOCAL_LIMIT}
    with path.open() as stream:
        records = json.load(stream)
    required = {(pos, mixer, swap) for pos in positions for mixer in MIXERS for swap in SWAPS}
    results = {}
    for row in records:
        key = row["position"], row["mixer"], row["swap"]
        value = float(row["relative_rms"])
        if key not in required or key in results or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid or duplicate local swap result {row}")
        results[key] = value
    if required != results.keys():
        raise ValueError(f"missing local swaps {sorted(required - results.keys())}")
    (position, mixer, swap), worst = max(results.items(), key=lambda item: item[1])
    return {
        "status": "PASS" if worst <= LOCAL_LIMIT else "FAIL",
        "limit": LOCAL_LIMIT,
        "samples": len(results),
        "worst": {"position": position, "mixer": mixer, "swap": swap, "relative_rms": worst},
    }


def judge(prefix: Path, bounds: Path, corpus: str, swaps: Path | None) -> dict:
    tokens, positions = CORPORA[corpus]
    with bounds.open() as stream:
        bound = json.load(stream)
    if (bound["corpus"], bound["tokens"], bound["control"], bound["multiplier"]) != (
        corpus, tokens, MIXED, MULTIPLIER,
    ):
        raise ValueError("frozen limits use a different corpus or control")
    if serial_hashes(prefix) != bound["serial_sha256"]:
        raise ValueError("serial artifacts differ from the calibration")
    streams = early_limits_path(bounds)
    if sha256(streams) != bound["early_limits_sha256"]:
        raise ValueError("pointwise early-layer bounds have changed")
    limits = np.fromfile(streams, dtype="<f8").reshape(LAYERS, tokens, STREAMS)
    early = judge_early(early_errors(prefix, "packed", tokens), limits)
    packed_nll = nll(prefix, "packed", tokens)
    change = abs(packed_nll - bound["baseline_nll"])
    quality = {
        "status": "PASS" if change <= bound["nll_limit"] else "FAIL",
        "serial_nll": bound["baseline_nll"],
        "packed_nll": packed_nll,
        "mixed_nll": bound["mixed_nll"],
        "change": change,
        "limit": bound["nll_limit"],
    }
    diagnostic = metrics(prefix, "packed")
    if diagnostic["steps"] != bound["report_only_metrics"]["steps"]:
        raise ValueError("packed logit steps differ from the calibration")
    return {
        "corpus": corpus,
        "local_swaps": judge_swaps(swaps, positions),
        "early_streams": early,
        "quality": quality,
        "report_only_metrics": diagnostic,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("calibrate", "judge"))
    parser.add_argument("corpus", choices=CORPORA)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("bounds", type=Path)
    parser.add_argument("--swaps", type=Path, help="amended local swap records for this corpus")
    args = parser.parse_args()
    if args.mode == "calibrate":
        report = calibrate(args.prefix, args.bounds, args.corpus)
        code = 0
    else:
        report = judge(args.prefix, args.bounds, args.corpus, args.swaps)
        statuses = {report[key]["status"] for key in ("local_swaps", "early_streams", "quality")}
        code = 1 if "FAIL" in statuses else 3 if "PENDING" in statuses else 0
    print(json.dumps(report, indent=2, allow_nan=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
