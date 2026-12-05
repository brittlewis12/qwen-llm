#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Freeze a serial F16 perturbation bound, then judge a separate packed replay."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from compare_captures import _rel_rms, compare_logits

LAYERS = (0, 1, 3, 19, 39)
STREAMS = 4
HIDDEN = 2048
MULTIPLIER = 3


def file_for(prefix: Path, arm: str, suffix: str) -> Path:
    return prefix.with_name(f"{prefix.name}.{arm}.{suffix}")


def serial_hashes(prefix: Path) -> dict[str, str]:
    result = {}
    for suffix in ("bin", "hc.f32"):
        with file_for(prefix, "serial", suffix).open("rb") as file:
            result[suffix] = hashlib.file_digest(file, "sha256").hexdigest()
    return result


def metrics(prefix: Path, arm: str) -> dict:
    logits = compare_logits(file_for(prefix, "serial", "bin"), file_for(prefix, arm, "bin"))
    steps = logits["positions"]
    shape = (len(steps), len(LAYERS), STREAMS, HIDDEN)
    ref = np.fromfile(file_for(prefix, "serial", "hc.f32"), dtype="<f4").reshape(shape)
    cand = np.fromfile(file_for(prefix, arm, "hc.f32"), dtype="<f4").reshape(shape)
    if not np.all(np.isfinite(ref)) or not np.all(np.isfinite(cand)):
        raise ValueError("HC replay contains nonfinite data")
    rms, worst = max(
        (
            _rel_rms(ref[step, layer, stream].astype(np.float64), cand[step, layer, stream].astype(np.float64))[1],
            (steps[step], LAYERS[layer], stream),
        )
        for step, layer, stream in np.ndindex(shape[:-1])
    )
    return {
        "steps": steps,
        "values": {
            "logit_kl_max": logits["kl"]["max"],
            "logit_kl_mean": logits["kl"]["mean"],
            "logit_rel_rms_max": logits["rel_rms"]["max"],
            "hc_stream_rel_rms_max": rms,
        },
        "worst_hc_step_layer_stream": worst,
        "worst_logit_kl_step": logits["kl"]["worst_step"],
        "worst_logit_rel_rms_step": logits["rel_rms"]["worst_step"],
        "top1_agree": sum(row["top1_agree"] for row in logits["per_position"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("calibrate", "judge"))
    parser.add_argument("prefix", type=Path, help="QWEN_QWEN4_REPLAY_OUTPUT file prefix")
    parser.add_argument("bound", type=Path, help="frozen JSON from the serial F16 experiment")
    args = parser.parse_args()

    if args.mode == "calibrate":
        primary = metrics(args.prefix, "f16")
        report = {
            "class": "precision change",
            "f16_experiment": primary,
            "multiplier": MULTIPLIER,
            "bounds": {key: value * MULTIPLIER for key, value in primary["values"].items()},
            "serial_sha256": serial_hashes(args.prefix),
        }
        if file_for(args.prefix, "f16-bfloat", "bin").exists():
            report["supplemental_f16_and_ple_bf16_experiment"] = metrics(args.prefix, "f16-bfloat")
        with args.bound.open("x") as output:
            json.dump(report, output, allow_nan=False, indent=2)
            output.write("\n")
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0

    with args.bound.open() as frozen:
        bound = json.load(frozen)
    if bound["serial_sha256"] != serial_hashes(args.prefix):
        raise ValueError("serial artifacts differ from the bound's calibration reference")
    packed = metrics(args.prefix, "packed")
    if packed["steps"] != bound["f16_experiment"]["steps"]:
        raise ValueError("packed steps differ from the bound's calibration steps")
    passes = {
        key: np.isfinite(value).item() and value <= bound["bounds"][key]
        for key, value in packed["values"].items()
    }
    print(json.dumps({"packed": packed, "passes": passes, "bounds": bound["bounds"]}, indent=2, allow_nan=False))
    return 0 if all(passes.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
