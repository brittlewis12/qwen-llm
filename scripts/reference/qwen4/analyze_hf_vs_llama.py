#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy",
# ]
# ///
"""Analyze HF BF16 vs llama.cpp GGUF captures: per-layer HC table, logits, NLL, and QSA near-ties.

Reuses compare_captures.py's strict readers and logit/capture metrics, then adds:
  - Per-layer l_last table across all captured layers (detecting any layer-to-layer jump)
  - Exact float64 teacher-forced mean NLL comparison from manifest.json
  - Post-frontier QSA score error statistics and near-tie selection audit with derived delta
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_captures as cc  # noqa: E402


def analyze_qsa_post_frontier(
    ref_caps: dict[tuple[int, int, int, str], cc.CaptureRecord],
    cand_caps: dict[tuple[int, int, int, str], cc.CaptureRecord],
    frontier_step: int = 2051,
    compress_ratio: int = 4,
    k_blocks: int = 512,
) -> dict[str, Any]:
    """Compare QSA indexer_score, indexer_top_k, and indexer_sel for steps >= frontier_step."""
    score_keys = sorted(
        k for k in ref_caps if k[3] == "indexer_score" and k[0] >= frontier_step and k in cand_caps
    )
    if not score_keys:
        return {"post_frontier_records": 0}

    all_abs_errs: list[np.ndarray] = []
    per_record_score_max: list[float] = []
    per_record_score_rel_rms: list[float] = []
    per_layer_stats: dict[int, dict[str, Any]] = {}
    disagreements: list[dict[str, Any]] = []
    total_pairs = 0
    exact_topk_pairs = 0
    exact_sel_pairs = 0
    total_swaps = 0
    max_dist_to_512 = 0.0
    max_swap_gap = 0.0

    for key in score_keys:
        step, layer, occ, _ = key
        n_vis = (step + 1) // compress_ratio
        if n_vis <= k_blocks:
            continue
        total_pairs += 1
        r_sc = cc._canonical_score(ref_caps[key], role="ref", compress_ratio=compress_ratio)
        c_sc = cc._canonical_score(cand_caps[key], role="cand", compress_ratio=compress_ratio)
        diff = np.abs(c_sc - r_sc)
        all_abs_errs.append(diff)
        sc_max = float(np.max(diff))
        _, sc_rel = cc._rel_rms(r_sc, c_sc)
        per_record_score_max.append(sc_max)
        per_record_score_rel_rms.append(sc_rel)

        tk_key = (step, layer, occ, "indexer_top_k")
        sel_key = (step, layer, occ, "indexer_sel")
        r_tk, r_err = cc._canonical_topk(ref_caps[tk_key], role="ref", compress_ratio=compress_ratio, k_blocks=k_blocks)
        c_tk, c_err = cc._canonical_topk(cand_caps[tk_key], role="cand", compress_ratio=compress_ratio, k_blocks=k_blocks)
        if r_err or c_err:
            raise RuntimeError(f"QSA topk error at {key}: ref={r_err} cand={c_err}")

        r_sel, r_serr = cc._canonical_sel(ref_caps[sel_key], role="ref")
        c_sel, c_serr = cc._canonical_sel(cand_caps[sel_key], role="cand")
        if r_serr or c_serr:
            raise RuntimeError(f"QSA sel error at {key}: ref={r_serr} cand={c_serr}")

        missing = sorted(r_tk - c_tk)
        extra = sorted(c_tk - r_tk)
        tk_exact = len(missing) == 0 and len(extra) == 0
        sel_exact = r_sel == c_sel
        exact_topk_pairs += int(tk_exact)
        exact_sel_pairs += int(sel_exact)

        # 512th highest reference score (cutoff threshold)
        sorted_desc = np.sort(r_sc)[::-1]
        score_512 = float(sorted_desc[k_blocks - 1])
        score_513 = float(sorted_desc[k_blocks])

        lst = per_layer_stats.setdefault(
            layer,
            {
                "layer": layer,
                "steps": 0,
                "exact_topk": 0,
                "total_swaps": 0,
                "score_max_abs": 0.0,
                "score_rel_rms_max": 0.0,
                "max_dist_to_512": 0.0,
                "max_swap_gap": 0.0,
            },
        )
        lst["steps"] += 1
        lst["exact_topk"] += int(tk_exact)
        lst["score_max_abs"] = max(lst["score_max_abs"], sc_max)
        lst["score_rel_rms_max"] = max(lst["score_rel_rms_max"], sc_rel)

        if not tk_exact:
            assert len(missing) == len(extra), f"Asymmetric top-k diff at {key}"
            total_swaps += len(missing)
            lst["total_swaps"] += len(missing)
            dists = [abs(float(r_sc[b]) - score_512) for b in (missing + extra)]
            dmax = max(dists)
            sgap = float(max(r_sc[b] for b in missing) - min(r_sc[b] for b in extra))
            max_dist_to_512 = max(max_dist_to_512, dmax)
            max_swap_gap = max(max_swap_gap, sgap)
            lst["max_dist_to_512"] = max(lst["max_dist_to_512"], dmax)
            lst["max_swap_gap"] = max(lst["max_swap_gap"], sgap)
            disagreements.append(
                {
                    "step": step,
                    "layer": layer,
                    "visible_pools": n_vis,
                    "swaps": len(missing),
                    "score_512": score_512,
                    "score_513": score_513,
                    "score_max_abs_err_this_step": sc_max,
                    "max_dist_to_512": dmax,
                    "max_swap_gap": sgap,
                    "missing": [{"block": b, "ref_score": float(r_sc[b]), "cand_score": float(c_sc[b])} for b in missing[:6]],
                    "extra": [{"block": b, "ref_score": float(r_sc[b]), "cand_score": float(c_sc[b])} for b in extra[:6]],
                }
            )

    flat_err = np.concatenate(all_abs_errs) if all_abs_errs else np.array([], dtype=np.float64)
    obs_max_err = float(np.max(flat_err)) if flat_err.size else 0.0
    obs_p99_err = float(np.percentile(flat_err, 99)) if flat_err.size else 0.0
    obs_p95_err = float(np.percentile(flat_err, 95)) if flat_err.size else 0.0
    obs_rms_err = float(np.sqrt(np.mean(flat_err * flat_err))) if flat_err.size else 0.0
    # A swap between two blocks requires their score difference <= 2 * max_score_error (worst-case opposite-sign
    # perturbations); therefore every swapped block's reference score must lie within delta = 2 * obs_max_err of s_512.
    derived_delta = 2.0 * obs_max_err
    outside_delta = [d for d in disagreements if d["max_dist_to_512"] > derived_delta]

    return {
        "frontier_step": frontier_step,
        "post_frontier_records": total_pairs,
        "exact_topk_records": exact_topk_pairs,
        "exact_sel_records": exact_sel_pairs,
        "total_block_swaps": total_swaps,
        "score_error": {
            "max_abs": obs_max_err,
            "p99_abs": obs_p99_err,
            "p95_abs": obs_p95_err,
            "rms_abs": obs_rms_err,
            "rel_rms_max": max(per_record_score_rel_rms) if per_record_score_rel_rms else 0.0,
            "rel_rms_mean": float(np.mean(per_record_score_rel_rms)) if per_record_score_rel_rms else 0.0,
        },
        "derived_delta_2x_max_err": derived_delta,
        "max_dist_to_512_observed": max_dist_to_512,
        "max_swap_gap_observed": max_swap_gap,
        "swaps_outside_derived_delta": len(outside_delta),
        "per_layer": [per_layer_stats[il] for il in sorted(per_layer_stats)],
        "worst_disagreements": sorted(disagreements, key=lambda d: d["max_dist_to_512"], reverse=True)[:10],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare HF BF16 vs llama.cpp GGUF runs.")
    parser.add_argument("ref_logits", type=Path, help="Reference (HF BF16) GLMREF01 file")
    parser.add_argument("cand_logits", type=Path, help="Candidate (llama.cpp) GLMREF01 file")
    parser.add_argument("--title", type=str, default="HF BF16 vs llama.cpp UD-Q8_K_XL")
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--md-out", type=Path, required=True)
    args = parser.parse_args()

    ref_cap = Path(str(args.ref_logits) + ".captures")
    cand_cap = Path(str(args.cand_logits) + ".captures")
    ref_man_p = Path(str(args.ref_logits) + ".manifest.json")
    cand_man_p = Path(str(args.cand_logits) + ".manifest.json")

    logits_rep = cc.compare_logits(args.ref_logits, args.cand_logits)
    cap_rep = cc.compare_capture_files(ref_cap, cand_cap)

    ref_caps = cc.read_captures(ref_cap)
    cand_caps = cc.read_captures(cand_cap)
    qsa_rep = analyze_qsa_post_frontier(ref_caps, cand_caps)

    ref_man = json.loads(ref_man_p.read_text(encoding="utf-8")) if ref_man_p.is_file() else {}
    cand_man = json.loads(cand_man_p.read_text(encoding="utf-8")) if cand_man_p.is_file() else {}
    ref_nll = ref_man.get("teacher_forced_nll")
    cand_nll = cand_man.get("teacher_forced_nll")

    # Build per-layer progression table for l_last
    l_last_groups = sorted(
        (g for g in cap_rep["groups"] if g["name"] == "l_last"),
        key=lambda g: g["layer"],
    )
    layer_rows = []
    prev_rel = None
    max_jump = 0.0
    max_jump_layer = -1
    for g in l_last_groups:
        il = int(g["layer"])
        kind = "QSA" if (il + 1) % 4 == 0 else ("GDN+PLE" if il == 1 else "GDN")
        streams = g.get("hc_streams", [])
        s_max = max((st["rel_rms_max"] for st in streams), default=g["rel_rms_max"])
        s_mean = max((st["rel_rms_mean"] for st in streams), default=g["rel_rms_mean"])
        delta_rel = (g["rel_rms_mean"] - prev_rel) if prev_rel is not None else 0.0
        if prev_rel is not None and delta_rel > max_jump:
            max_jump = delta_rel
            max_jump_layer = il
        prev_rel = g["rel_rms_mean"]
        layer_rows.append(
            {
                "layer": il,
                "kind": kind,
                "rel_rms_max": g["rel_rms_max"],
                "rel_rms_mean": g["rel_rms_mean"],
                "worst_stream_rel_rms_max": s_max,
                "worst_stream_rel_rms_mean": s_mean,
                "max_abs_max": g["max_abs_max"],
                "delta_mean_rel_rms": delta_rel,
            }
        )

    other_groups = [g for g in cap_rep["groups"] if g["name"] not in ("l_last", "indexer_score", "indexer_top_k", "indexer_sel")]

    full_report = {
        "title": args.title,
        "teacher_forced_nll": {
            "ref_hf_bf16": ref_nll,
            "cand_llama_q8": cand_nll,
            "diff_cand_minus_ref": (
                (cand_nll["mean"] - ref_nll["mean"]) if (ref_nll and cand_nll) else None
            ),
        },
        "logits": logits_rep,
        "other_captures": other_groups,
        "per_layer_l_last": layer_rows,
        "max_layer_mean_rel_rms_jump": {"layer": max_jump_layer, "delta": max_jump},
        "qsa_post_frontier": qsa_rep,
    }

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")

    # Markdown report
    lg = logits_rep
    lines = [
        f"# {args.title}",
        "",
        "## Logits & Teacher-Forced NLL",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Positions compared / vocab | {lg['count']} / {lg['vocab']} |",
        f"| KL(HF BF16 \\|\\| llama Q8) max / mean / p50 / p95 | {lg['kl']['max']:.4e} (step {lg['kl']['worst_step']}) / {lg['kl']['mean']:.4e} / {lg['kl']['p50']:.4e} / {lg['kl']['p95']:.4e} |",
        f"| Logit rel RMS max / mean / p50 / p95 | {lg['rel_rms']['max']:.4e} (step {lg['rel_rms']['worst_step']}) / {lg['rel_rms']['mean']:.4e} / {lg['rel_rms']['p50']:.4e} / {lg['rel_rms']['p95']:.4e} |",
        f"| Worst-row max abs max / mean | {lg['row_max_abs']['max']:.4e} (step {lg['row_max_abs']['worst_step']}) / {lg['row_max_abs']['mean']:.4e} |",
        f"| Top-1 agreement | {lg['top1']['agree']}/{lg['top1']['total']} ({100.0 * lg['top1']['rate']:.2f}%) |",
        f"| Ref logit regret max / mean | {lg['regret']['max']:.4e} / {lg['regret']['mean']:.4e} |",
    ]
    if ref_nll and cand_nll:
        lines.append(
            f"| Teacher-forced mean NLL (HF BF16 / llama Q8 / diff) | "
            f"{ref_nll['mean']:.6f} / {cand_nll['mean']:.6f} / {cand_nll['mean'] - ref_nll['mean']:+.6f} (N={ref_nll['count']}) |"
        )

    lines.extend(
        [
            "",
            "## PLE & Output Captures",
            "",
            "| Record | Type | Result |",
            "|---|---|---|",
        ]
    )
    for g in other_groups:
        lbl = f"{g['name']}-{g['layer']}" if g["layer"] >= 0 else g["name"]
        if g["kind"] == "float":
            res = f"rel_rms max={g['rel_rms_max']:.4e} (step {g['rel_rms_worst_step']}), mean={g['rel_rms_mean']:.4e}, max_abs={g['max_abs_max']:.4e}"
        else:
            res = f"exact {g['exact_matches']}/{g['total_steps']}"
        lines.append(f"| `{lbl}` | {g['dtype']} | {res} |")

    lines.extend(
        [
            "",
            "## Per-Layer `l_last` Progression (4 HC Streams)",
            "",
            "| Layer | Type | Rel RMS mean | Rel RMS max | Worst HC stream max | Max abs | Δ mean rel RMS |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in layer_rows:
        lines.append(
            f"| {r['layer']} | {r['kind']} | {r['rel_rms_mean']:.4e} | {r['rel_rms_max']:.4e} | "
            f"{r['worst_stream_rel_rms_max']:.4e} | {r['max_abs_max']:.4e} | {r['delta_mean_rel_rms']:+.4e} |"
        )

    if qsa_rep.get("post_frontier_records", 0) > 0:
        se = qsa_rep["score_error"]
        lines.extend(
            [
                "",
                f"## QSA Post-Frontier Selection Audit (`step >= {qsa_rep['frontier_step']}`)",
                "",
                f"- Records checked: **{qsa_rep['post_frontier_records']}** (steps × 10 QSA layers)",
                f"- Exact `indexer_top_k` set matches: **{qsa_rep['exact_topk_records']}/{qsa_rep['post_frontier_records']}** (total block swaps: {qsa_rep['total_block_swaps']})",
                f"- Exact `indexer_sel` mask matches: **{qsa_rep['exact_sel_records']}/{qsa_rep['post_frontier_records']}**",
                f"- Score error (HF BF16 vs llama Q8): max_abs={se['max_abs']:.4e}, p99={se['p99_abs']:.4e}, rms={se['rms_abs']:.4e}, rel_rms max={se['rel_rms_max']:.4e}",
                f"- Derived near-tie delta (`2 × max_abs_score_err`): **{qsa_rep['derived_delta_2x_max_err']:.4e}**",
                f"- Max observed `|ref_score - s_512|` among swapped blocks: **{qsa_rep['max_dist_to_512_observed']:.4e}** (max swap gap: {qsa_rep['max_swap_gap_observed']:.4e})",
                f"- Swaps outside derived delta: **{qsa_rep['swaps_outside_derived_delta']}**",
                "",
                "| QSA Layer | Steps | Exact top-k | Swaps | Score max abs | Score rel RMS max | Max dist to s_512 | Max swap gap |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for pl in qsa_rep["per_layer"]:
            lines.append(
                f"| {pl['layer']} | {pl['steps']} | {pl['exact_topk']}/{pl['steps']} | {pl['total_swaps']} | "
                f"{pl['score_max_abs']:.4e} | {pl['score_rel_rms_max']:.4e} | "
                f"{pl['max_dist_to_512']:.4e} | {pl['max_swap_gap']:.4e} |"
            )

    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"=== {args.title} ===")
    print(f"KL max={lg['kl']['max']:.4e} (step {lg['kl']['worst_step']}), mean={lg['kl']['mean']:.4e}, p95={lg['kl']['p95']:.4e}")
    print(f"Logit rel_rms max={lg['rel_rms']['max']:.4e}, mean={lg['rel_rms']['mean']:.4e}; top1={lg['top1']['agree']}/{lg['top1']['total']}")
    if ref_nll and cand_nll:
        print(f"Teacher-forced mean NLL: HF={ref_nll['mean']:.6f} llamaQ8={cand_nll['mean']:.6f} diff={cand_nll['mean'] - ref_nll['mean']:+.6f} (N={ref_nll['count']})")
    print(f"l_last layers={len(layer_rows)}: L0 mean={layer_rows[0]['rel_rms_mean']:.4e}, L39 mean={layer_rows[-1]['rel_rms_mean']:.4e}, max_jump={max_jump:+.4e} @ L{max_jump_layer}")
    if qsa_rep.get("post_frontier_records", 0) > 0:
        print(
            f"QSA post-frontier: exact={qsa_rep['exact_topk_records']}/{qsa_rep['post_frontier_records']}, "
            f"swaps={qsa_rep['total_block_swaps']}, derived_delta={qsa_rep['derived_delta_2x_max_err']:.4e}, "
            f"max_dist_to_512={qsa_rep['max_dist_to_512_observed']:.4e}, outside_delta={qsa_rep['swaps_outside_derived_delta']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
