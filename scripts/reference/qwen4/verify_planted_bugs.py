#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Planted-bug verifier for the Qwen4 P1 correctness gate.

Evaluates a list of (name, candidate run, expected outcome) cases against a
reference capture and frozen bounds JSON using compare_captures.py's gate logic:

- Every case expected to PASS must pass all gate criteria (not INCOMPLETE, not FAIL).
- Every planted-bug case expected to FAIL must:
  1. Have ZERO structural errors (missing records, token/shape mismatches, or
     corrupted files are reported as NOT_VERIFIED, never counted as detections).
  2. Fail the gate (status FAIL, not INCOMPLETE).
  3. Trigger at least one criterion in its `expected_criteria` (from the case or
     from bounds.planted_bugs.cases) by >= `min_fail_ratio` (default 10x; exact
     discrete violations count as inf >= 10x).
  4. Report the best continuous ratio as well, and when `require_continuous` is
     true (bugs without a discrete witness), trigger at least one continuous
     criterion in `expected_criteria` by >= `min_fail_ratio`.

Usage:
  uv run scripts/reference/qwen4/verify_planted_bugs.py \\
    --ref REF.bin --bounds scripts/reference/qwen4/p1-bounds.json \\
    --case clean=PASS:/path/to/clean.bin \\
    --case ple_dropped=FAIL:/path/to/ple_dropped.bin \\
    --case-scores ple_dropped=/path/to/scores.captures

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
    cand_decisions: Path | None = None
    cand_manifest: Path | None = None
    logits_only: bool = False
    expected_criteria: tuple[str, ...] | None = None
    require_continuous: bool | None = None


def _is_continuous(c: dict[str, Any]) -> bool:
    return (not c.get("exact_violation")) and (c.get("ratio") is not None)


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


def _bounds_case_lookup(bounds: dict[str, Any]) -> dict[str, dict[str, Any]]:
    pb = bounds.get("planted_bugs") or {}
    return {item["name"]: item for item in pb.get("cases", []) if "name" in item}


def verify_cases(
    *,
    ref_logits: Path,
    bounds: dict[str, Any],
    cases: list[VerifierCase],
    ref_captures: Path | None = None,
    ref_scores: Path | None = None,
    ref_decisions: Path | None = None,
    corpus_name: str | None = None,
    ids_file: Path | None = None,
    ref_manifest: Path | None = None,
    min_fail_ratio: float | None = None,
    sensitivity_floor: cc.SensitivityFloor | None = None,
) -> dict[str, Any]:
    bar = (
        float(min_fail_ratio)
        if min_fail_ratio is not None
        else float(bounds.get("planted_bugs", {}).get("min_failure_ratio", 10.0))
    )
    known_cases = _bounds_case_lookup(bounds)
    results: list[dict[str, Any]] = []

    for case in cases:
        exp = case.expected.upper()
        if exp not in ("PASS", "FAIL"):
            raise ValueError(f"case {case.name}: expected must be PASS or FAIL, got {case.expected!r}")

        spec = known_cases.get(case.name, {})
        exp_criteria: list[str] | None = (
            list(case.expected_criteria)
            if case.expected_criteria is not None
            else (list(spec["expected_criteria"]) if "expected_criteria" in spec else None)
        )
        req_continuous = (
            bool(case.require_continuous)
            if case.require_continuous is not None
            else bool(spec.get("require_continuous", False))
        )

        structural_error: str | None = None
        gate_status = "STRUCTURAL_ERROR"
        failed_criteria: list[dict[str, Any]] = []
        all_criteria: list[dict[str, Any]] = []

        try:
            comp = cc.run_comparison(
                ref_logits,
                case.cand_logits,
                ref_captures=ref_captures,
                cand_captures=case.cand_captures,
                ref_scores=ref_scores,
                cand_scores=case.cand_scores,
                ref_decisions=ref_decisions,
                cand_decisions=case.cand_decisions,
                logits_only=case.logits_only,
                bounds=bounds,
                corpus_name=corpus_name,
                ids_file=ids_file,
                ref_manifest=ref_manifest,
                cand_manifest=case.cand_manifest,
                sensitivity_floor=sensitivity_floor,
            )
            gate = comp["gate"]
            gate_status = str(gate["status"])
            all_criteria = gate["criteria"]
            failed_criteria = [c for c in all_criteria if c["status"] == "FAIL"]
        except cc.ComparisonError as exc:
            structural_error = str(exc)

        # Best continuous criterion across failed continuous criteria (or all continuous criteria on PASS)
        cont_pool = [c for c in failed_criteria if _is_continuous(c)]
        if not cont_pool and gate_status == "PASS":
            cont_pool = [c for c in all_criteria if _is_continuous(c)]
        best_cont = max(cont_pool, key=lambda c: float(c["ratio"])) if cont_pool else None

        if structural_error is not None:
            verified = False
            status_label = "NOT_VERIFIED"
            reason = f"structural error (not counted as detection): {structural_error}"
            top_crit = None
            max_ratio = None
            max_is_inf = False
        elif exp == "PASS":
            verified = gate_status == "PASS"
            status_label = "OK" if verified else "MISMATCH"
            if verified:
                reason = "gate passed"
            else:
                bad = [f"{c['name']}={c['status']}" for c in all_criteria if c["status"] != "PASS"]
                reason = f"expected PASS but gate was {gate_status} ({', '.join(bad)})"
            top_crit = max(all_criteria, key=_criterion_sort_key) if all_criteria else None
            max_is_inf = bool(top_crit and top_crit["exact_violation"])
            max_ratio = None if (top_crit is None or max_is_inf) else top_crit["ratio"]
        else:
            if gate_status != "FAIL":
                verified = False
                status_label = "MISMATCH"
                reason = f"expected FAIL (>= {bar:g}x) but gate was {gate_status}"
                top_crit = max(all_criteria, key=_criterion_sort_key) if all_criteria else None
                max_is_inf = False
                max_ratio = None if top_crit is None else top_crit["ratio"]
            else:
                if exp_criteria is not None:
                    matching_failed = [c for c in failed_criteria if c["name"] in exp_criteria]
                else:
                    matching_failed = list(failed_criteria)

                matching_cont = [c for c in matching_failed if _is_continuous(c)]
                best_matching_cont = (
                    max(matching_cont, key=lambda c: float(c["ratio"])) if matching_cont else None
                )
                top_crit = (
                    max(matching_failed, key=_criterion_sort_key)
                    if matching_failed
                    else max(failed_criteria, key=_criterion_sort_key)
                )
                max_is_inf = bool(top_crit["exact_violation"])
                max_ratio = None if max_is_inf else top_crit["ratio"]

                if not matching_failed:
                    verified = False
                    status_label = "MISMATCH"
                    got_names = [c["name"] for c in failed_criteria]
                    reason = (
                        f"failed unexpected criteria {got_names}; expected one of {exp_criteria}"
                    )
                elif req_continuous:
                    if best_matching_cont is None or float(best_matching_cont["ratio"]) < bar:
                        verified = False
                        status_label = "MISMATCH"
                        got_r = (
                            f"{best_matching_cont['ratio']:.2f}x"
                            if best_matching_cont is not None
                            else "none"
                        )
                        reason = (
                            f"requires >= {bar:g}x on a continuous expected criterion; "
                            f"best continuous={got_r}"
                        )
                    else:
                        verified = True
                        status_label = "OK"
                        reason = (
                            f"failed {best_matching_cont['name']} (continuous) at "
                            f"{best_matching_cont['ratio']:.2f}x (>= {bar:g}x)"
                        )
                else:
                    meets = any(_meets_fail_bar(c, bar) for c in matching_failed)
                    verified = meets
                    status_label = "OK" if meets else "MISMATCH"
                    ratio_s = "inf" if max_is_inf else (f"{max_ratio:.2f}x" if max_ratio is not None else "n/a")
                    if meets:
                        reason = f"failed {top_crit['name']} at {ratio_s} (>= {bar:g}x)"
                    else:
                        reason = f"failed {top_crit['name']} at only {ratio_s} (< {bar:g}x bar)"

        results.append(
            {
                "name": case.name,
                "expected": exp,
                "expected_criteria": exp_criteria,
                "require_continuous": req_continuous,
                "gate_status": gate_status,
                "status": status_label,
                "verified": verified,
                "reason": reason,
                "structural_error": structural_error,
                "strongest_criterion": top_crit["name"] if top_crit else None,
                "strongest_value": top_crit["value"] if top_crit else None,
                "strongest_bound": top_crit["bound"] if top_crit else None,
                "strongest_ratio": max_ratio,
                "strongest_ratio_is_inf": max_is_inf,
                "best_continuous_criterion": best_cont["name"] if best_cont else None,
                "best_continuous_ratio": float(best_cont["ratio"]) if best_cont else None,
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
    out_summary: dict[str, Any] = {
        "bounds_name": bounds.get("name", "unknown"),
        "floored_mode": sensitivity_floor is not None,
        "min_fail_ratio": bar,
        "all_verified": all_ok,
        "passed_cases": sum(1 for r in results if r["verified"]),
        "total_cases": len(results),
        "cases": results,
    }
    if sensitivity_floor is not None:
        out_summary["floor_provenance"] = sensitivity_floor.provenance
    return out_summary


def format_verifier_report(summary: dict[str, Any]) -> str:
    lines = [
        f"## Planted-bug verifier: **{'PASS' if summary['all_verified'] else 'FAIL'}** "
        f"({summary['passed_cases']}/{summary['total_cases']} cases verified, "
        f"min fail ratio >= {summary['min_fail_ratio']:g}x, bounds=`{summary['bounds_name']}`)",
        "",
        "| Case | Expected | Gate | Strongest criterion | Ratio | Best continuous | Verifier |",
        "|---|---|---|---|---:|---|---|",
    ]
    for r in summary["cases"]:
        if r["strongest_ratio_is_inf"]:
            ratio_s = "inf"
        elif r["strongest_ratio"] is None:
            ratio_s = "n/a"
        else:
            ratio_s = f"{r['strongest_ratio']:.3g}x"
        if r["best_continuous_criterion"] is not None and r["best_continuous_ratio"] is not None:
            cont_s = f"`{r['best_continuous_criterion']}` ({r['best_continuous_ratio']:.3g}x)"
        else:
            cont_s = "n/a"
        crit_s = f"`{r['strongest_criterion']}`" if r["strongest_criterion"] else "n/a"
        verdict = "**OK**" if r["verified"] else f"**{r['status']}** ({r['reason']})"
        lines.append(
            f"| `{r['name']}` | {r['expected']} | **{r['gate_status']}** | "
            f"{crit_s} | {ratio_s} | {cont_s} | {verdict} |"
        )
    return "\n".join(lines)


def _parse_case_arg(
    spec: str,
    default_logits_only: bool,
    scores_map: dict[str, Path],
    decisions_map: dict[str, Path] | None = None,
) -> VerifierCase:
    """Parse NAME=EXPECTED:CAND_LOGITS safely even when CAND_LOGITS contains colons."""
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"expected NAME=EXPECTED:CAND_LOGITS, got {spec!r}")
    name, rest = spec.split("=", 1)
    if ":" not in rest:
        raise argparse.ArgumentTypeError(f"expected NAME=EXPECTED:CAND_LOGITS, got {spec!r}")
    expected, cand_logits_str = rest.split(":", 1)
    if not name or expected.upper() not in ("PASS", "FAIL") or not cand_logits_str:
        raise argparse.ArgumentTypeError(f"invalid --case spec {spec!r}")
    return VerifierCase(
        name=name,
        expected=expected.upper(),
        cand_logits=Path(cand_logits_str),
        cand_scores=scores_map.get(name),
        cand_decisions=(decisions_map or {}).get(name),
        logits_only=default_logits_only,
    )


def _parse_case_scores(specs: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for spec in specs:
        if "=" not in spec:
            raise argparse.ArgumentTypeError(f"expected NAME=PATH for --case-scores, got {spec!r}")
        name, path_str = spec.split("=", 1)
        if not name or not path_str:
            raise argparse.ArgumentTypeError(f"invalid --case-scores spec {spec!r}")
        out[name] = Path(path_str)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify planted bugs fail the Qwen4 P1 gate by >= 10x.")
    parser.add_argument("--manifest", type=Path, default=None, help="JSON manifest describing ref, bounds, and cases")
    parser.add_argument("--ref", type=Path, default=None, help="Reference GLMREF01 logits file")
    parser.add_argument("--ref-captures", type=Path, default=None, help="Override reference GLMCAP01 path")
    parser.add_argument("--ref-scores", type=Path, default=None, help="Reference indexer_score GLMCAP01 path (legacy schema v2)")
    parser.add_argument("--ref-decisions", type=Path, default=None, help="Override reference all-step decisions GLMCAP01 path")
    parser.add_argument("--bounds", type=Path, default=None, help="Bounds JSON path")
    parser.add_argument("--corpus", type=str, default=None, help="Named corpus in bounds to enforce coverage against")
    parser.add_argument("--ids-file", type=Path, default=None, help="Corpus token IDs file for hash verification")
    parser.add_argument("--ref-manifest", type=Path, default=None, help="Override reference manifest.json path")
    parser.add_argument("--native-baseline", type=Path, default=None, help="Native unperturbed logits file for sensitivity floor")
    parser.add_argument(
        "--native-perturbed",
        action="append",
        default=[],
        help="Native perturbed ensemble member ([SEED=]PATH; repeatable) for floored mode",
    )
    parser.add_argument("--ref-fused", type=Path, default=None, help="llama.cpp fused logits file (compared vs --ref) for floored mode")
    parser.add_argument(
        "--f32-pool-control",
        type=Path,
        default=None,
        help="Native F32-pooled control run (compared vs --native-baseline, applied to indexer_score only)",
    )
    parser.add_argument("--floor-manifest", type=Path, default=None, help="JSON manifest describing sensitivity ensemble or precomputed floor")
    parser.add_argument("--load-floor", type=Path, default=None, help="Load precomputed SensitivityFloor JSON")
    parser.add_argument("--save-floor", type=Path, default=None, help="Save computed SensitivityFloor JSON to PATH")
    parser.add_argument("--logits-only", action="store_true", help="Run cases in logits-only mode")
    parser.add_argument("--min-fail-ratio", type=float, default=None, help="Minimum failure ratio (default from bounds)")
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        help="Case spec NAME=EXPECTED:CAND_LOGITS (colon-safe for paths; repeatable)",
    )
    parser.add_argument(
        "--case-scores",
        action="append",
        default=[],
        help="Optional candidate scores file for a --case: NAME=PATH (repeatable, legacy schema v2)",
    )
    parser.add_argument(
        "--case-decisions",
        action="append",
        default=[],
        help="Optional candidate pre-override decisions file for a --case: NAME=PATH (repeatable; auto-discovers <cand>.decisions.captures)",
    )
    parser.add_argument("--json", type=Path, default=None, help="Write JSON report to PATH (written on FAIL too)")
    args = parser.parse_args(argv)

    scores_map = _parse_case_scores(args.case_scores)
    decisions_map = _parse_case_scores(args.case_decisions)
    cases: list[VerifierCase] = []
    ref_logits = args.ref
    ref_captures = args.ref_captures
    ref_scores = args.ref_scores
    ref_decisions = args.ref_decisions
    bounds_path = args.bounds
    corpus_name = args.corpus
    ids_file = args.ids_file
    ref_manifest = args.ref_manifest
    native_baseline = args.native_baseline
    ref_fused = args.ref_fused
    f32_pool_control = args.f32_pool_control
    floor_manifest = args.floor_manifest
    load_floor = args.load_floor
    perturbed_specs: list[tuple[str, Path]] = []
    for spec in args.native_perturbed:
        if "=" in spec:
            lbl, pstr = spec.split("=", 1)
            perturbed_specs.append((lbl, Path(pstr)))
        else:
            p = Path(spec)
            perturbed_specs.append((p.stem, p))

    if args.manifest is not None:
        doc = json.loads(args.manifest.read_text(encoding="utf-8"))
        base = args.manifest.parent
        if ref_logits is None and "ref_logits" in doc:
            ref_logits = (base / doc["ref_logits"]).resolve()
        if ref_captures is None and doc.get("ref_captures"):
            ref_captures = (base / doc["ref_captures"]).resolve()
        if ref_scores is None and doc.get("ref_scores"):
            ref_scores = (base / doc["ref_scores"]).resolve()
        if ref_decisions is None and doc.get("ref_decisions"):
            ref_decisions = (base / doc["ref_decisions"]).resolve()
        if bounds_path is None and "bounds" in doc:
            bounds_path = (base / doc["bounds"]).resolve()
        if corpus_name is None and doc.get("corpus"):
            corpus_name = str(doc["corpus"])
        if ids_file is None and doc.get("ids_file"):
            ids_file = (base / doc["ids_file"]).resolve()
        if ref_manifest is None and doc.get("ref_manifest"):
            ref_manifest = (base / doc["ref_manifest"]).resolve()
        if floor_manifest is None and doc.get("floor_manifest"):
            floor_manifest = (base / doc["floor_manifest"]).resolve()
        if load_floor is None and doc.get("load_floor"):
            load_floor = (base / doc["load_floor"]).resolve()
        if native_baseline is None and doc.get("native_baseline"):
            native_baseline = (base / doc["native_baseline"]).resolve()
        if ref_fused is None and doc.get("ref_fused"):
            ref_fused = (base / doc["ref_fused"]).resolve()
        if f32_pool_control is None and doc.get("f32_pool_control"):
            f32_pool_control = (base / doc["f32_pool_control"]).resolve()
        if not perturbed_specs and doc.get("native_perturbed"):
            for item in doc["native_perturbed"]:
                if isinstance(item, str):
                    p = (base / item).resolve()
                    perturbed_specs.append((p.stem, p))
                else:
                    p = (base / item["path"]).resolve()
                    perturbed_specs.append((str(item.get("seed", item.get("label", p.stem))), p))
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
                    cand_decisions=(base / item["cand_decisions"]).resolve()
                    if item.get("cand_decisions")
                    else None,
                    cand_manifest=(base / item["cand_manifest"]).resolve()
                    if item.get("cand_manifest")
                    else None,
                    logits_only=bool(item.get("logits_only", args.logits_only)),
                    expected_criteria=tuple(item["expected_criteria"])
                    if "expected_criteria" in item
                    else None,
                    require_continuous=item.get("require_continuous"),
                )
            )

    for spec in args.case:
        cases.append(_parse_case_arg(spec, args.logits_only, scores_map, decisions_map))

    if ref_logits is None or bounds_path is None or not cases:
        parser.error("require --ref, --bounds, and at least one --case (or --manifest)")

    bounds = json.loads(bounds_path.read_text(encoding="utf-8"))
    sf: cc.SensitivityFloor | None = None
    if load_floor is not None:
        sf = cc.load_floor_manifest(load_floor, bounds=bounds)
    elif floor_manifest is not None:
        sf = cc.load_floor_manifest(
            floor_manifest,
            bounds=bounds,
            default_native_baseline=native_baseline,
            default_ref_split=ref_logits,
        )
    elif perturbed_specs or ref_fused is not None or f32_pool_control is not None:
        sf = cc.compute_sensitivity_floor(
            bounds=bounds,
            native_baseline=native_baseline,
            native_perturbed=perturbed_specs,
            ref_split=ref_logits if ref_fused is not None else None,
            ref_fused=ref_fused,
            f32_pool_control=f32_pool_control,
        )
    if sf is not None and args.save_floor is not None:
        cc._write_json(args.save_floor, sf.to_dict())

    summary = verify_cases(
        ref_logits=ref_logits,
        ref_captures=ref_captures,
        ref_scores=ref_scores,
        ref_decisions=ref_decisions,
        bounds=bounds,
        cases=cases,
        corpus_name=corpus_name,
        ids_file=ids_file,
        ref_manifest=ref_manifest,
        min_fail_ratio=args.min_fail_ratio,
        sensitivity_floor=sf,
    )

    cc._write_json(args.json, summary)
    print(format_verifier_report(summary))
    return 0 if summary["all_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
