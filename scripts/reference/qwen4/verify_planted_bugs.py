#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Planted-bug verifier for the Qwen4 P1 correctness gate.

Evaluates a list of (name, candidate run, expected outcome) cases against a
reference capture and frozen bounds JSON using compare_captures.py's gate logic:

- Every case expected to PASS must pass all gate criteria.
- Every planted-bug case expected to FAIL must fail the gate AND trigger at
  least one criterion by at least `min_fail_ratio` (default 10x from
  p1-bounds.json; exact-record / structural violations count as inf >= 10x).

Usage:
  uv run scripts/reference/qwen4/verify_planted_bugs.py \\
    --ref REF.bin --bounds scripts/reference/qwen4/p1-bounds.json \\
    --case clean=PASS:CLEAN.bin \\
    --case ple_dropped=FAIL:PLE_DROPPED.bin

  uv run scripts/reference/qwen4/verify_planted_bugs.py --manifest cases.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_captures as cc  # noqa: E402


@dataclass(frozen=True)
class VerifierCase:
    name: str
    expected: str  # "PASS" or "FAIL"
    cand_logits: Path
    cand_captures: Path | None = None
    cand_scores: Path | None = None
    logits_only: bool = False


def _criterion_sort_key(c: dict[str, Any]) -> tuple[int, float]:
    if c.get("exact_violation"):
        return (1, float("inf"))
    r = c.get("ratio")
    return (0, float(r) if r is not None else -1.0)


def _meets_fail_bar(c: dict[str, Any], min_fail_ratio: float) -> bool:
    if c.get("exact_violation"):
        return True
    r = c.get("ratio")
    return r is not None and float(r) >= min_fail_ratio


def verify_cases(
    *,
    ref_logits: Path,
    bounds: dict[str, Any],
    cases: list[VerifierCase],
    ref_captures: Path | None = None,
    ref_scores: Path | None = None,
    min_fail_ratio: float | None = None,
) -> dict[str, Any]:
    bar = (
        float(min_fail_ratio)
        if min_fail_ratio is not None
        else float(bounds.get("planted_bugs", {}).get("min_failure_ratio", 10.0))
    )
    results: list[dict[str, Any]] = []

    for case in cases:
        exp = case.expected.upper()
        if exp not in ("PASS", "FAIL"):
            raise ValueError(f"case {case.name}: expected must be PASS or FAIL, got {case.expected!r}")

        structural_error: str | None = None
        try:
            comp = cc.run_comparison(
                ref_logits,
                case.cand_logits,
                ref_captures=ref_captures,
                cand_captures=case.cand_captures,
                ref_scores=ref_scores,
                cand_scores=case.cand_scores,
                logits_only=case.logits_only,
                bounds=bounds,
            )
            gate = comp["gate"]
            gate_passed = bool(gate["passed"])
            failed_criteria = [c for c in gate["criteria"] if not c["passed"]]
            all_criteria = gate["criteria"]
        except cc.ComparisonError as exc:
            structural_error = str(exc)
            gate_passed = False
            struct_crit = cc._make_criterion(
                "structural_integrity",
                passed=False,
                value=1,
                bound=0,
                worst_offender={"record": "structural"},
                detail=structural_error,
                exact_violation=True,
            )
            failed_criteria = [struct_crit]
            all_criteria = [struct_crit]

        if exp == "PASS":
            verified = gate_passed
            reason = "gate passed" if verified else (
                f"expected PASS but gate FAILED on {[c['name'] for c in failed_criteria]}"
            )
            top_crit = max(all_criteria, key=_criterion_sort_key) if all_criteria else None
            max_ratio = None if (top_crit is None or top_crit["exact_violation"]) else top_crit["ratio"]
            max_is_inf = bool(top_crit and top_crit["exact_violation"])
        else:
            if gate_passed:
                verified = False
                reason = "expected FAIL (>=10x) but gate PASSED"
                top_crit = max(all_criteria, key=_criterion_sort_key) if all_criteria else None
                max_ratio = None if (top_crit is None or top_crit["exact_violation"]) else top_crit["ratio"]
                max_is_inf = False
            else:
                top_crit = max(failed_criteria, key=_criterion_sort_key)
                meets = any(_meets_fail_bar(c, bar) for c in failed_criteria)
                verified = meets
                max_is_inf = bool(top_crit["exact_violation"])
                max_ratio = None if max_is_inf else top_crit["ratio"]
                if meets:
                    ratio_s = "inf" if max_is_inf else f"{max_ratio:.2f}x"
                    reason = f"failed {top_crit['name']} at {ratio_s} (>= {bar:g}x)"
                else:
                    ratio_s = f"{max_ratio:.2f}x" if max_ratio is not None else "n/a"
                    reason = f"failed {top_crit['name']} at only {ratio_s} (< {bar:g}x bar)"

        results.append(
            {
                "name": case.name,
                "expected": exp,
                "gate_status": "PASS" if gate_passed else "FAIL",
                "verified": verified,
                "reason": reason,
                "structural_error": structural_error,
                "strongest_criterion": top_crit["name"] if top_crit else None,
                "strongest_value": top_crit["value"] if top_crit else None,
                "strongest_bound": top_crit["bound"] if top_crit else None,
                "strongest_ratio": max_ratio,
                "strongest_ratio_is_inf": max_is_inf,
                "failed_criteria": [
                    {
                        "name": c["name"],
                        "value": c["value"],
                        "bound": c["bound"],
                        "ratio": c["ratio"],
                        "exact_violation": c["exact_violation"],
                        "worst_offender": c["worst_offender"],
                        "detail": c["detail"],
                    }
                    for c in failed_criteria
                ],
            }
        )

    all_ok = all(r["verified"] for r in results)
    return {
        "bounds_name": bounds.get("name", "unknown"),
        "min_fail_ratio": bar,
        "all_verified": all_ok,
        "passed_cases": sum(1 for r in results if r["verified"]),
        "total_cases": len(results),
        "cases": results,
    }


def format_verifier_report(summary: dict[str, Any]) -> str:
    lines = [
        f"## Planted-bug verifier: **{'PASS' if summary['all_verified'] else 'FAIL'}** "
        f"({summary['passed_cases']}/{summary['total_cases']} cases verified, "
        f"min fail ratio >= {summary['min_fail_ratio']:g}x, bounds=`{summary['bounds_name']}`)",
        "",
        "| Case | Expected | Gate | Strongest criterion | Value | Bound | Ratio | Verifier |",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    for r in summary["cases"]:
        val = r["strongest_value"]
        bnd = r["strongest_bound"]
        val_s = cc._fmt_float(float(val)) if isinstance(val, float) else str(val)
        bnd_s = cc._fmt_float(float(bnd)) if isinstance(bnd, float) else str(bnd)
        if r["strongest_ratio_is_inf"]:
            ratio_s = "inf"
        elif r["strongest_ratio"] is None:
            ratio_s = "n/a"
        else:
            ratio_s = f"{r['strongest_ratio']:.3g}x"
        verdict = "**OK**" if r["verified"] else f"**MISMATCH** ({r['reason']})"
        lines.append(
            f"| `{r['name']}` | {r['expected']} | **{r['gate_status']}** | "
            f"`{r['strongest_criterion']}` | {val_s} | {bnd_s} | {ratio_s} | {verdict} |"
        )
    return "\n".join(lines)


def _parse_case_arg(spec: str, default_logits_only: bool) -> VerifierCase:
    if "=" not in spec:
        raise argparse.ArgumentTypeError(
            f"expected NAME=EXPECTED:CAND_LOGITS[:CAND_SCORES], got {spec!r}"
        )
    name, rest = spec.split("=", 1)
    parts = rest.split(":")
    if len(parts) < 2 or len(parts) > 3:
        raise argparse.ArgumentTypeError(
            f"expected NAME=EXPECTED:CAND_LOGITS[:CAND_SCORES], got {spec!r}"
        )
    expected, cand_logits = parts[0], Path(parts[1])
    cand_scores = Path(parts[2]) if len(parts) == 3 and parts[2] else None
    return VerifierCase(
        name=name,
        expected=expected,
        cand_logits=cand_logits,
        cand_scores=cand_scores,
        logits_only=default_logits_only,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify planted bugs fail the Qwen4 P1 gate by >= 10x.")
    parser.add_argument("--manifest", type=Path, default=None, help="JSON manifest describing ref, bounds, and cases")
    parser.add_argument("--ref", type=Path, default=None, help="Reference GLMREF01 logits file")
    parser.add_argument("--ref-captures", type=Path, default=None, help="Override reference GLMCAP01 path")
    parser.add_argument("--ref-scores", type=Path, default=None, help="Reference indexer_score GLMCAP01 path")
    parser.add_argument("--bounds", type=Path, default=None, help="Bounds JSON path")
    parser.add_argument("--logits-only", action="store_true", help="Run cases in logits-only mode")
    parser.add_argument("--min-fail-ratio", type=float, default=None, help="Minimum failure ratio (default from bounds)")
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        help="Case spec NAME=EXPECTED:CAND_LOGITS[:CAND_SCORES] (repeatable)",
    )
    parser.add_argument("--json", type=Path, default=None, help="Write JSON report to PATH")
    args = parser.parse_args(argv)

    cases: list[VerifierCase] = []
    ref_logits = args.ref
    ref_captures = args.ref_captures
    ref_scores = args.ref_scores
    bounds_path = args.bounds

    if args.manifest is not None:
        doc = json.loads(args.manifest.read_text(encoding="utf-8"))
        base = args.manifest.parent
        if ref_logits is None and "ref_logits" in doc:
            ref_logits = (base / doc["ref_logits"]).resolve()
        if ref_captures is None and doc.get("ref_captures"):
            ref_captures = (base / doc["ref_captures"]).resolve()
        if ref_scores is None and doc.get("ref_scores"):
            ref_scores = (base / doc["ref_scores"]).resolve()
        if bounds_path is None and "bounds" in doc:
            bounds_path = (base / doc["bounds"]).resolve()
        for item in doc.get("cases", []):
            cases.append(
                VerifierCase(
                    name=item["name"],
                    expected=item["expected"],
                    cand_logits=(base / item["cand_logits"]).resolve(),
                    cand_captures=(base / item["cand_captures"]).resolve()
                    if item.get("cand_captures")
                    else None,
                    cand_scores=(base / item["cand_scores"]).resolve()
                    if item.get("cand_scores")
                    else None,
                    logits_only=bool(item.get("logits_only", args.logits_only)),
                )
            )

    for spec in args.case:
        cases.append(_parse_case_arg(spec, args.logits_only))

    if ref_logits is None or bounds_path is None or not cases:
        parser.error("require --ref, --bounds, and at least one --case (or --manifest)")

    bounds = json.loads(bounds_path.read_text(encoding="utf-8"))
    summary = verify_cases(
        ref_logits=ref_logits,
        ref_captures=ref_captures,
        ref_scores=ref_scores,
        bounds=bounds,
        cases=cases,
        min_fail_ratio=args.min_fail_ratio,
    )

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=2) + "\n")

    print(format_verifier_report(summary))
    return 0 if summary["all_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
