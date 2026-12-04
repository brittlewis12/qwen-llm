# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pytest"]
# ///
"""Unit tests for the P1 gate (--gate) and planted-bug verifier.

Exercises:
- p1-bounds.json schema and exact numerical bounds;
- QSA near-tie rule: passing within delta = 4*score_err, exact ties allowed,
  failing outside delta, failing when --cand-scores is absent, failing on
  tail-block off-by-one even when indexer_top_k agrees;
- Clean copies PASS;
- All 7 planted bugs (PLE dropped, HC streams swapped, PLE history off by one,
  history carried across EOS, wrong rope section, tail block off by one,
  expert down projection wrong row) FAIL by >= 10x;
- Weak (sub-10x) perturbations are rejected by the planted-bug verifier.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_captures as cc  # noqa: E402
import test_compare_captures as tcc  # noqa: E402
import verify_planted_bugs as vpb  # noqa: E402

BOUNDS_PATH = HERE / "p1-bounds.json"


def load_bounds() -> dict:
    return json.loads(BOUNDS_PATH.read_text(encoding="utf-8"))


def _build_synthetic_reference(base_dir: Path) -> tuple[Path, Path, Path, dict]:
    """Build a realistic multi-step synthetic Qwen4 reference with EOS and QSA frontier."""
    rng = np.random.default_rng(20261204)
    positions = [0, 1, 59, 60, 61, 2050, 2052]  # 59 = <|endoftext|>, 2052 = QSA frontier + 1 tail cell
    tokens = [100, 101, 248044, 102, 103, 104, 105]
    vocab = 256
    width = 64
    hc = 4
    n_kv = 2056

    logits = rng.normal(0.0, 3.0, size=(len(positions), vocab)).astype(np.float32)
    # Give each step a clear top-1 margin (> 1.0)
    for i in range(len(positions)):
        logits[i, i % vocab] = float(np.max(logits[i])) + 2.5

    ref_logits = base_dir / "ref.bin"
    tcc.write_logits_file(ref_logits, tokens, logits, positions=positions)

    cap_records = []
    score_records = []
    for idx, step in enumerate(positions):
        # ple_rows (16 I32)
        ple_rows = np.arange(16, dtype=np.int32) + step * 100
        cap_records.append((step, -1, 0, "ple_rows", 26, (16, 1, 1, 1), ple_rows))
        # ple_embd
        ple_embd = rng.normal(0.0, 1.0, size=width).astype(np.float32)
        cap_records.append((step, -1, 0, "ple_embd", 0, (width, 1, 1, 1), ple_embd))
        # ple_gate-1, ple_gated_value-1, ple_conv_out-1
        ple_gate = np.array([0.2, 0.3, 0.4, 0.5], dtype=np.float32)
        ple_gv = rng.normal(0.0, 0.5, size=width * hc).astype(np.float32)
        ple_co = rng.normal(0.0, 0.5, size=width * hc).astype(np.float32)
        cap_records.append((step, 1, 0, "ple_gate", 0, (1, hc, 1, 1), ple_gate))
        cap_records.append((step, 1, 0, "ple_gated_value", 0, (width, hc, 1, 1), ple_gv))
        cap_records.append((step, 1, 0, "ple_conv_out", 0, (width, hc, 1, 1), ple_co))

        # l_last at layers 0, 1, 3, 19, 39 (distinct scales per stream so stream swaps fail cleanly)
        for il in (0, 1, 3, 19, 39):
            arr = np.empty((hc, width), dtype=np.float32)
            for s in range(hc):
                arr[s] = rng.normal((s + 1) * 0.5, 1.0, size=width).astype(np.float32)
            cap_records.append((step, il, 0, "l_last", 0, (width, hc, 1, 1), arr.ravel()))

        # QSA layer 3: pre-frontier (step <= 2050) selects all pools; step 2051 selects top 512 of 513
        if step < 2051:
            n_vis = max(1, (step + 1) // 4)
            n_pad = 512
            scores = np.full(n_pad, -np.inf, dtype=np.float32)
            scores[:n_vis] = np.linspace(10.0, 1.0, n_vis, dtype=np.float32)
            top_k = np.arange(n_pad, dtype=np.int32)
            sel = np.full(n_kv, -np.inf, dtype=np.float32)
            sel[: step + 1] = 0.0
        else:
            scores = np.full(516, -np.inf, dtype=np.float32)
            # Visible pools 0..512 (513 total): pools 0..510 high, pool 511 = tau (2.000), pool 512 = 1.999
            scores[:511] = np.linspace(10.0, 3.0, 511, dtype=np.float32)
            scores[511] = 2.000
            scores[512] = 1.999
            top_k = np.arange(512, dtype=np.int32)  # selects 0..511, drops 512
            sel = np.full(n_kv, -np.inf, dtype=np.float32)
            sel[: 512 * 4] = 0.0  # 512 blocks = cells 0..2047
            # Incomplete tail for step 2052: 513 complete blocks (0..2051) + 1 tail cell (2052)
            sel[2052] = 0.0
        cap_records.append((step, 3, 0, "indexer_top_k", 26, (len(top_k), 1, 1, 1), top_k))
        cap_records.append((step, 3, 0, "indexer_sel", 0, (n_kv, 1, 1, 1), sel))
        score_records.append((step, 3, 0, "indexer_score", 0, (len(scores), 1, 1, 1), scores))

        # result_norm
        rn = rng.normal(0.0, 2.0, size=width).astype(np.float32)
        cap_records.append((step, -1, 0, "result_norm", 0, (width, 1, 1, 1), rn))

    ref_caps = base_dir / "ref.bin.captures"
    ref_scores = base_dir / "ref.scores.captures"
    tcc.write_captures_file(ref_caps, cap_records)
    tcc.write_captures_file(ref_scores, score_records)
    return ref_logits, ref_caps, ref_scores, {
        "positions": positions,
        "tokens": tokens,
        "logits": logits,
        "cap_records": cap_records,
        "score_records": score_records,
    }


def _write_candidate(
    base_dir: Path,
    name: str,
    meta: dict,
    *,
    logits_fn=None,
    cap_fn=None,
    score_fn=None,
) -> tuple[Path, Path | None]:
    logits = meta["logits"].copy()
    if logits_fn is not None:
        logits = logits_fn(logits)
    cap_recs = [
        (s, l, o, n, t, ne, arr.copy())
        for (s, l, o, n, t, ne, arr) in meta["cap_records"]
    ]
    if cap_fn is not None:
        cap_recs = cap_fn(cap_recs)
    cand_logits = base_dir / f"{name}.bin"
    tcc.write_logits_file(cand_logits, meta["tokens"], logits, positions=meta["positions"])
    tcc.write_captures_file(base_dir / f"{name}.bin.captures", cap_recs)
    cand_scores_path = None
    if score_fn is not None:
        sc_recs = [
            (s, l, o, n, t, ne, arr.copy())
            for (s, l, o, n, t, ne, arr) in meta["score_records"]
        ]
        sc_recs = score_fn(sc_recs)
        cand_scores_path = base_dir / f"{name}.scores.captures"
        tcc.write_captures_file(cand_scores_path, sc_recs)
    return cand_logits, cand_scores_path


def test_p1_bounds_file_matches_spec() -> None:
    b = load_bounds()
    sb = b["serial_bounds"]
    assert sb["kl_max"] == 1e-5
    assert sb["kl_mean"] == 1e-6
    assert sb["logit_rel_rms_max"] == 1e-3
    assert sb["hc_stream_rel_rms_max"] == 1e-3
    assert sb["top1_margin_rule"]["calibrated_max_abs_logit_error"] == 8.07e-4
    assert sb["top1_margin_rule"]["margin_multiplier"] == 2.0
    assert sb["top1_margin_rule"]["margin_floor"] == 1e-2
    assert b["qsa_near_tie"]["delta_multiplier"] == 4.0
    assert b["planted_bugs"]["min_failure_ratio"] == 10.0
    assert len(b["planted_bugs"]["cases"]) == 7


def test_qsa_near_tie_rule_cases(tmp_path: Path) -> None:
    bounds = load_bounds()
    ref_logits, _, ref_scores, meta = _build_synthetic_reference(tmp_path)

    def swap_511_for_512(recs):
        out = []
        for s, l, o, n, t, ne, arr in recs:
            if s == 2052 and l == 3 and n == "indexer_top_k":
                arr = arr.copy()
                arr[arr == 511] = 512
            elif s == 2052 and l == 3 and n == "indexer_sel":
                arr = arr.copy()
                arr[511 * 4 : 512 * 4] = -np.inf
                arr[512 * 4 : 513 * 4] = 0.0
            out.append((s, l, o, n, t, ne, arr))
        return out

    # 1. Swap WITHOUT --cand-scores MUST FAIL (refuse to guess)
    cand_no_scores, _ = _write_candidate(tmp_path, "swap_no_scores", meta, cap_fn=swap_511_for_512)
    rep = cc.run_comparison(ref_logits, cand_no_scores, ref_scores=ref_scores, bounds=bounds)
    qsa_c = next(c for c in rep["gate"]["criteria"] if c["name"] == "qsa_selection")
    assert not qsa_c["passed"]
    assert "refusing to guess" in qsa_c["detail"]

    # 2. Swap WITH --cand-scores where cal_err = 5e-4 -> delta = 2e-3 >= |1.999 - 2.000| = 1e-3 -> PASS
    def add_small_score_err(sc_recs):
        out = []
        for s, l, o, n, t, ne, arr in sc_recs:
            arr = arr.copy()
            fin = np.isfinite(arr)
            if s < 2051:
                arr[fin] += 5e-4
            out.append((s, l, o, n, t, ne, arr))
        return out

    cand_near, cand_near_sc = _write_candidate(
        tmp_path, "swap_near_tie", meta, cap_fn=swap_511_for_512, score_fn=add_small_score_err
    )
    rep = cc.run_comparison(
        ref_logits, cand_near, ref_scores=ref_scores, cand_scores=cand_near_sc, bounds=bounds
    )
    assert rep["gate"]["passed"]

    # 3. Swap WITH --cand-scores where cal_err = 1e-5 -> delta = 4e-5 < 1e-3 (25x outside!) -> FAIL
    def add_tiny_score_err(sc_recs):
        out = []
        for s, l, o, n, t, ne, arr in sc_recs:
            arr = arr.copy()
            fin = np.isfinite(arr)
            if s < 2051:
                arr[fin] += 1e-5
            out.append((s, l, o, n, t, ne, arr))
        return out

    cand_far, cand_far_sc = _write_candidate(
        tmp_path, "swap_far", meta, cap_fn=swap_511_for_512, score_fn=add_tiny_score_err
    )
    rep = cc.run_comparison(
        ref_logits, cand_far, ref_scores=ref_scores, cand_scores=cand_far_sc, bounds=bounds
    )
    qsa_c = next(c for c in rep["gate"]["criteria"] if c["name"] == "qsa_selection")
    assert not qsa_c["passed"]
    assert qsa_c["ratio"] > 20.0

    # 4. Exact tie (scores[512] == scores[511] == 2.000) MUST PASS even when cal_err == 0 (delta == 0)
    tie_scores = tmp_path / "tie.scores.captures"
    tie_recs = []
    for s, l, o, n, t, ne, arr in meta["score_records"]:
        arr = arr.copy()
        if s == 2052 and l == 3:
            arr[512] = arr[511]
        tie_recs.append((s, l, o, n, t, ne, arr))
    tcc.write_captures_file(tie_scores, tie_recs)
    rep = cc.run_comparison(
        ref_logits, cand_near, ref_scores=tie_scores, cand_scores=tie_scores, bounds=bounds
    )
    assert rep["gate"]["passed"]


def test_planted_bug_verifier_all_seven_bugs_and_clean(tmp_path: Path) -> None:
    bounds = load_bounds()
    ref_logits, _, ref_scores, meta = _build_synthetic_reference(tmp_path)

    # Clean exact copy (PASS)
    clean_p, _ = _write_candidate(tmp_path, "clean_exact", meta)
    # Clean sub-bound noise copy (PASS: ~1e-5 rel RMS << 1e-3, KL ~1e-9 << 1e-5)
    clean_noisy_p, _ = _write_candidate(
        tmp_path,
        "clean_sub_bound",
        meta,
        logits_fn=lambda x: x + 2e-5,
        cap_fn=lambda recs: [
            (s, l, o, n, t, ne, arr + 2e-5 if n == "l_last" else arr)
            for (s, l, o, n, t, ne, arr) in recs
        ],
    )

    # Bug 1: PLE dropped (omit ple_gated_value + ple_conv_out from layer 1 residual + logits)
    def bug_ple_dropped(recs):
        by_step = {(s, n): arr for (s, l, o, n, t, ne, arr) in recs if n in ("ple_gated_value", "ple_conv_out")}
        out = []
        for s, l, o, n, t, ne, arr in recs:
            if n in ("ple_gated_value", "ple_conv_out"):
                arr = np.zeros_like(arr)
            elif n == "l_last" and l >= 1:
                arr = arr - by_step[(s, "ple_gated_value")] - by_step[(s, "ple_conv_out")]
            out.append((s, l, o, n, t, ne, arr))
        return out

    b1, _ = _write_candidate(
        tmp_path, "ple_dropped", meta, logits_fn=lambda x: x + 0.15 * np.sign(x), cap_fn=bug_ple_dropped
    )

    # Bug 2: Two HC streams swapped (swap streams 0 and 1 in l_last-19)
    def bug_hc_swap(recs):
        out = []
        for s, l, o, n, t, ne, arr in recs:
            if n == "l_last" and l == 19:
                mat = arr.reshape(4, -1).copy()
                mat[[0, 1]] = mat[[1, 0]]
                arr = mat.ravel()
            out.append((s, l, o, n, t, ne, arr))
        return out

    b2, _ = _write_candidate(tmp_path, "hc_streams_swapped", meta, cap_fn=bug_hc_swap)

    # Bug 3: PLE history off by one (shift ple_rows at step >= 1 to previous step)
    def bug_ple_shift(recs):
        prev_rows = None
        out = []
        for s, l, o, n, t, ne, arr in recs:
            if n == "ple_rows":
                cur = arr.copy()
                if prev_rows is not None:
                    arr = prev_rows.copy()
                prev_rows = cur
            out.append((s, l, o, n, t, ne, arr))
        return out

    b3, _ = _write_candidate(tmp_path, "ple_history_off_by_one", meta, cap_fn=bug_ple_shift)

    # Bug 4: History carried across EOS (step 60 and 61 after 248044@59 have wrong ple_rows)
    def bug_eos_carry(recs):
        out = []
        for s, l, o, n, t, ne, arr in recs:
            if n == "ple_rows" and s in (60, 61):
                arr = arr + 777
            out.append((s, l, o, n, t, ne, arr))
        return out

    b4, _ = _write_candidate(tmp_path, "history_carried_across_eos", meta, cap_fn=bug_eos_carry)

    # Bug 5: Wrong rope section (perturb QSA layer l_last-3..39 + logits at realistic ~5% scale)
    rng = np.random.default_rng(42)
    rope_noise_l = rng.normal(0.0, 0.15, size=meta["logits"].shape).astype(np.float32)
    b5, _ = _write_candidate(
        tmp_path,
        "wrong_rope_section",
        meta,
        logits_fn=lambda x: x + rope_noise_l,
        cap_fn=lambda recs: [
            (s, l, o, n, t, ne, arr + 0.08 if (n == "l_last" and l >= 3) else arr)
            for (s, l, o, n, t, ne, arr) in recs
        ],
    )

    # Bug 6: Tail block off by one (flip one incomplete-tail cell in indexer_sel at step 2052)
    def bug_tail_off_by_one(recs):
        out = []
        for s, l, o, n, t, ne, arr in recs:
            if n == "indexer_sel" and s == 2052 and l == 3:
                arr = arr.copy()
                arr[2052] = -np.inf  # drop tail cell
                arr[2053] = 0.0      # off-by-one cell
            out.append((s, l, o, n, t, ne, arr))
        return out

    b6, _ = _write_candidate(tmp_path, "tail_block_off_by_one", meta, cap_fn=bug_tail_off_by_one)

    # Bug 7: One expert's down projection read from the wrong row (~8% residual perturbation at layer 19 + logits)
    b7, _ = _write_candidate(
        tmp_path,
        "expert_down_wrong_row",
        meta,
        logits_fn=lambda x: x + 0.12 * np.cos(x),
        cap_fn=lambda recs: [
            (s, l, o, n, t, ne, arr + 0.12 if (n == "l_last" and l == 19 and s == 60) else arr)
            for (s, l, o, n, t, ne, arr) in recs
        ],
    )

    cases = [
        vpb.VerifierCase("clean_exact", "PASS", clean_p),
        vpb.VerifierCase("clean_sub_bound", "PASS", clean_noisy_p),
        vpb.VerifierCase("ple_dropped", "FAIL", b1),
        vpb.VerifierCase("hc_streams_swapped", "FAIL", b2),
        vpb.VerifierCase("ple_history_off_by_one", "FAIL", b3),
        vpb.VerifierCase("history_carried_across_eos", "FAIL", b4),
        vpb.VerifierCase("wrong_rope_section", "FAIL", b5),
        vpb.VerifierCase("tail_block_off_by_one", "FAIL", b6),
        vpb.VerifierCase("expert_down_wrong_row", "FAIL", b7),
    ]
    summary = vpb.verify_cases(ref_logits=ref_logits, ref_scores=ref_scores, bounds=bounds, cases=cases)
    assert summary["all_verified"], vpb.format_verifier_report(summary)
    assert summary["passed_cases"] == len(cases)

    # Meta-test: a weak 2x perturbation MUST be rejected by the verifier (< 10x bar)
    weak_p, _ = _write_candidate(
        tmp_path,
        "weak_2x_bug",
        meta,
        cap_fn=lambda recs: [
            (
                s,
                l,
                o,
                n,
                t,
                ne,
                arr + (0.002 * np.linalg.norm(arr.reshape(4, -1)[0]) / np.sqrt(arr.size // 4))
                if (n == "l_last" and l == 0 and s == 0)
                else arr,
            )
            for (s, l, o, n, t, ne, arr) in recs
        ],
    )
    weak_summary = vpb.verify_cases(
        ref_logits=ref_logits,
        ref_scores=ref_scores,
        bounds=bounds,
        cases=[vpb.VerifierCase("weak_2x_bug", "FAIL", weak_p)],
    )
    assert not weak_summary["all_verified"]
    assert weak_summary["cases"][0]["gate_status"] == "FAIL"
    assert 1.5 <= weak_summary["cases"][0]["strongest_ratio"] <= 4.0
