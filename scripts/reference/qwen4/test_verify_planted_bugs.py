# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pytest"]
# ///
"""Unit tests for the P1 gate (--gate), corpus/capture coverage, frozen QSA
score error, INCOMPLETE verdicts, and planted-bug verifier."""

from __future__ import annotations

import copy
import hashlib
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


def _synthetic_bounds(
    base_bounds: dict,
    *,
    positions: list[int],
    tokens: list[int],
    calibrated_score_error: float | None = 5e-4,
) -> dict:
    b = copy.deepcopy(base_bounds)
    b["capture_points"]["l_last_layers"] = [0, 1, 3, 19, 39]
    b["capture_points"]["qsa_layers"] = [3]
    b["qsa_near_tie"]["calibrated_score_error"] = calibrated_score_error
    full_ids = [100 + (i % 50) for i in range(max(positions) + 1)]
    for pos, tok in zip(positions, tokens):
        full_ids[pos] = tok
    digest = hashlib.sha256(" ".join(str(x) for x in full_ids).encode("utf-8")).hexdigest()
    b["corpora"]["synth"] = {
        "token_count": len(full_ids),
        "ids_sha256": digest,
        "filtered_steps": ",".join(str(p) for p in positions),
    }
    b["_synth_full_ids"] = full_ids
    return b


def _build_synthetic_reference(base_dir: Path) -> tuple[Path, Path, Path, Path, dict]:
    """Build a multi-step synthetic Qwen4 reference with EOS and QSA frontier + 1 tail cell."""
    rng = np.random.default_rng(20261204)
    positions = [0, 1, 59, 60, 61, 2050, 2052]  # 59 = <|endoftext|>, 2052 = 513 complete pools + 1 tail cell
    tokens = [100, 101, 248044, 102, 103, 104, 105]
    vocab = 256
    width = 64
    hc = 4
    n_kv = 2056

    logits = rng.normal(0.0, 3.0, size=(len(positions), vocab)).astype(np.float32)
    for i in range(len(positions)):
        logits[i, i % vocab] = float(np.max(logits[i])) + 2.5

    ref_logits = base_dir / "ref.bin"
    tcc.write_logits_file(ref_logits, tokens, logits, positions=positions)

    cap_records = []
    score_records = []
    for step in positions:
        ple_rows = np.arange(16, dtype=np.int32) + step * 100
        cap_records.append((step, -1, 0, "ple_rows", 26, (16, 1, 1, 1), ple_rows))
        ple_embd = rng.normal(0.0, 1.0, size=width).astype(np.float32)
        cap_records.append((step, -1, 0, "ple_embd", 0, (width, 1, 1, 1), ple_embd))
        ple_gate = np.array([0.2, 0.3, 0.4, 0.5], dtype=np.float32)
        ple_gv = rng.normal(0.0, 0.5, size=width * hc).astype(np.float32)
        ple_co = rng.normal(0.0, 0.5, size=width * hc).astype(np.float32)
        cap_records.append((step, 1, 0, "ple_gate", 0, (1, hc, 1, 1), ple_gate))
        cap_records.append((step, 1, 0, "ple_gated_value", 0, (width, hc, 1, 1), ple_gv))
        cap_records.append((step, 1, 0, "ple_conv_out", 0, (width, hc, 1, 1), ple_co))

        for il in (0, 1, 3, 19, 39):
            arr = np.empty((hc, width), dtype=np.float32)
            for s in range(hc):
                arr[s] = rng.normal((s + 1) * 0.5, 1.0, size=width).astype(np.float32)
            cap_records.append((step, il, 0, "l_last", 0, (width, hc, 1, 1), arr.ravel()))

        n_vis = (step + 1) // 4
        if step < 2052:
            n_pad = 512
            scores = np.full(n_pad, -np.inf, dtype=np.float32)
            if n_vis > 0:
                scores[:n_vis] = np.linspace(10.0, 1.0, n_vis, dtype=np.float32)
            top_k = np.arange(n_pad, dtype=np.int32)
            sel = np.full(n_kv, -np.inf, dtype=np.float32)
            sel[: step + 1] = 0.0
        else:
            # step 2052: n_vis = 513 complete pools (0..512), tail = {2052}
            scores = np.full(516, -np.inf, dtype=np.float32)
            scores[:511] = np.linspace(10.0, 3.0, 511, dtype=np.float32)
            scores[511] = 2.000
            scores[512] = 1.999
            top_k = np.arange(512, dtype=np.int32)  # selects 0..511, drops 512
            sel = np.full(n_kv, -np.inf, dtype=np.float32)
            sel[: 512 * 4] = 0.0
            sel[2052] = 0.0
        cap_records.append((step, 3, 0, "indexer_top_k", 26, (len(top_k), 1, 1, 1), top_k))
        cap_records.append((step, 3, 0, "indexer_sel", 0, (n_kv, 1, 1, 1), sel))
        score_records.append((step, 3, 0, "indexer_score", 0, (len(scores), 1, 1, 1), scores))

        rn = rng.normal(0.0, 2.0, size=width).astype(np.float32)
        cap_records.append((step, -1, 0, "result_norm", 0, (width, 1, 1, 1), rn))

    ref_caps = base_dir / "ref.bin.captures"
    ref_scores = base_dir / "ref.scores.captures"
    tcc.write_captures_file(ref_caps, cap_records)
    tcc.write_captures_file(ref_scores, score_records)

    bounds = _synthetic_bounds(load_bounds(), positions=positions, tokens=tokens)
    ids_file = base_dir / "synth_ids.txt"
    ids_file.write_text(" ".join(str(x) for x in bounds["_synth_full_ids"]) + "\n", encoding="utf-8")
    return ref_logits, ref_caps, ref_scores, ids_file, {
        "positions": positions,
        "tokens": tokens,
        "logits": logits,
        "cap_records": cap_records,
        "score_records": score_records,
        "bounds": bounds,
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
    cap_recs = [(s, l, o, n, t, ne, arr.copy()) for (s, l, o, n, t, ne, arr) in meta["cap_records"]]
    if cap_fn is not None:
        cap_recs = cap_fn(cap_recs)
    cand_logits = base_dir / f"{name}.bin"
    tcc.write_logits_file(cand_logits, meta["tokens"], logits, positions=meta["positions"])
    tcc.write_captures_file(base_dir / f"{name}.bin.captures", cap_recs)
    cand_scores_path = None
    if score_fn is not None:
        sc_recs = [(s, l, o, n, t, ne, arr.copy()) for (s, l, o, n, t, ne, arr) in meta["score_records"]]
        sc_recs = score_fn(sc_recs)
        cand_scores_path = base_dir / f"{name}.scores.captures"
        tcc.write_captures_file(cand_scores_path, sc_recs)
    return cand_logits, cand_scores_path


def test_p1_bounds_file_matches_spec() -> None:
    b = load_bounds()
    assert b["schema_version"] == 2
    sb = b["serial_bounds"]
    assert sb["kl_max"] == 1e-5
    assert sb["kl_mean"] == 1e-6
    assert sb["logit_rel_rms_max"] == 1e-3
    assert sb["hc_stream_rel_rms_max"] == 1e-3
    for k in (
        "ple_embd_rel_rms_max",
        "ple_gate_rel_rms_max",
        "ple_gated_value_rel_rms_max",
        "ple_conv_out_rel_rms_max",
        "result_norm_rel_rms_max",
    ):
        assert sb[k] == 1e-3
    assert sb["top1_margin_rule"]["calibrated_max_abs_logit_error"] == 8.07e-4
    assert sb["top1_margin_rule"]["margin_multiplier"] == 2.0
    assert sb["top1_margin_rule"]["margin_floor"] == 1e-2
    qsa = b["qsa_near_tie"]
    assert qsa["calibrated_score_error"] is None
    assert qsa["score_err_bound_multiplier"] == 3.0
    assert qsa["delta_multiplier"] == 4.0
    assert b["planted_bugs"]["min_failure_ratio"] == 10.0
    assert len(b["planted_bugs"]["cases"]) == 7
    for c in b["planted_bugs"]["cases"]:
        assert c["expected_criteria"]
        assert isinstance(c["require_continuous"], bool)


def test_frozen_score_error_and_qsa_near_tie(tmp_path: Path) -> None:
    ref_logits, _, ref_scores, ids_file, meta = _build_synthetic_reference(tmp_path)
    bounds_frozen = copy.deepcopy(meta["bounds"])  # calibrated_score_error = 5e-4 -> delta=2e-3, score_err_bound=1.5e-3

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
    cand_no_sc, _ = _write_candidate(tmp_path, "swap_no_sc", meta, cap_fn=swap_511_for_512)
    rep = cc.run_comparison(
        ref_logits, cand_no_sc, ref_scores=ref_scores, bounds=bounds_frozen, corpus_name="synth", ids_file=ids_file
    )
    assert rep["gate"]["status"] == "FAIL"
    qsa_c = next(c for c in rep["gate"]["criteria"] if c["name"] == "qsa_selection")
    assert "refusing to guess" in qsa_c["detail"]

    # 2. Swap WITH --cand-scores within frozen delta (1e-3 <= 2e-3) and score err <= 1.5e-3 -> PASS
    def small_sc_err(sc_recs):
        return [
            (s, l, o, n, t, ne, np.where(np.isfinite(arr), arr + 4e-4, arr).astype(np.float32))
            for (s, l, o, n, t, ne, arr) in sc_recs
        ]

    cand_ok, cand_ok_sc = _write_candidate(
        tmp_path, "swap_ok", meta, cap_fn=swap_511_for_512, score_fn=small_sc_err
    )
    rep = cc.run_comparison(
        ref_logits,
        cand_ok,
        ref_scores=ref_scores,
        cand_scores=cand_ok_sc,
        bounds=bounds_frozen,
        corpus_name="synth",
        ids_file=ids_file,
    )
    assert rep["gate"]["status"] == "PASS"

    # 3. Candidate CANNOT inflate its own delta: huge score error (5e-3 > 3 * 5e-4) FAILS qsa_score_err!
    def huge_sc_err(sc_recs):
        return [
            (s, l, o, n, t, ne, np.where(np.isfinite(arr), arr + 5e-3, arr).astype(np.float32))
            for (s, l, o, n, t, ne, arr) in sc_recs
        ]

    cand_cheat, cand_cheat_sc = _write_candidate(
        tmp_path, "swap_cheat", meta, cap_fn=swap_511_for_512, score_fn=huge_sc_err
    )
    rep = cc.run_comparison(
        ref_logits,
        cand_cheat,
        ref_scores=ref_scores,
        cand_scores=cand_cheat_sc,
        bounds=bounds_frozen,
        corpus_name="synth",
        ids_file=ids_file,
    )
    assert rep["gate"]["status"] == "FAIL"
    sc_err_c = next(c for c in rep["gate"]["criteria"] if c["name"] == "qsa_score_err")
    assert sc_err_c["status"] == "FAIL"
    assert sc_err_c["ratio"] > 3.0

    # 4. Frozen calibrated_score_error = null + non-tie swap -> INCOMPLETE (NOT PASS!)
    bounds_null = copy.deepcopy(bounds_frozen)
    bounds_null["qsa_near_tie"]["calibrated_score_error"] = None
    rep_inc = cc.run_comparison(
        ref_logits,
        cand_ok,
        ref_scores=ref_scores,
        cand_scores=cand_ok_sc,
        bounds=bounds_null,
        corpus_name="synth",
        ids_file=ids_file,
    )
    assert rep_inc["gate"]["status"] == "INCOMPLETE"
    assert not rep_inc["gate"]["passed"]

    # 5. Swap outside frozen delta (calibrated_score_error = 1e-5 -> delta = 4e-5 < 1e-3) -> FAIL (>20x)
    bounds_tight = copy.deepcopy(bounds_frozen)
    bounds_tight["qsa_near_tie"]["calibrated_score_error"] = 1e-5
    cand_tight, cand_tight_sc = _write_candidate(
        tmp_path,
        "swap_tight",
        meta,
        cap_fn=swap_511_for_512,
        score_fn=lambda rs: [
            (s, l, o, n, t, ne, np.where(np.isfinite(arr), arr + 1e-5, arr).astype(np.float32))
            for (s, l, o, n, t, ne, arr) in rs
        ],
    )
    rep_fail = cc.run_comparison(
        ref_logits,
        cand_tight,
        ref_scores=ref_scores,
        cand_scores=cand_tight_sc,
        bounds=bounds_tight,
        corpus_name="synth",
        ids_file=ids_file,
    )
    assert rep_fail["gate"]["status"] == "FAIL"
    qsa_c = next(c for c in rep_fail["gate"]["criteria"] if c["name"] == "qsa_selection")
    assert qsa_c["ratio"] > 20.0

    # 6. Exact tie passes even when frozen delta == 0.0
    bounds_zero = copy.deepcopy(bounds_frozen)
    bounds_zero["qsa_near_tie"]["calibrated_score_error"] = 0.0
    tie_scores = tmp_path / "tie.scores.captures"
    tie_recs = []
    for s, l, o, n, t, ne, arr in meta["score_records"]:
        arr = arr.copy()
        if s == 2052 and l == 3:
            arr[512] = arr[511]
        tie_recs.append((s, l, o, n, t, ne, arr))
    tcc.write_captures_file(tie_scores, tie_recs)
    rep_tie = cc.run_comparison(
        ref_logits,
        cand_ok,
        ref_scores=tie_scores,
        cand_scores=tie_scores,
        bounds=bounds_zero,
        corpus_name="synth",
        ids_file=ids_file,
    )
    assert rep_tie["gate"]["status"] == "PASS"


def test_logits_only_gate_reports_incomplete(tmp_path: Path) -> None:
    ref_logits, _, _, ids_file, meta = _build_synthetic_reference(tmp_path)
    bounds_p = tmp_path / "bounds.json"
    bounds_p.write_text(json.dumps(meta["bounds"]))
    out_json = tmp_path / "out.json"
    code = cc.main(
        [
            "--logits-only",
            "--gate",
            str(bounds_p),
            "--corpus",
            "synth",
            "--ids-file",
            str(ids_file),
            "--json",
            str(out_json),
            str(ref_logits),
            str(ref_logits),
        ]
    )
    assert code == cc.EXIT_INCOMPLETE
    doc = json.loads(out_json.read_text())
    assert doc["gate"]["status"] == "INCOMPLETE"
    assert not doc["gate"]["passed"]


def test_corpus_hash_and_capture_coverage_enforced(tmp_path: Path) -> None:
    ref_logits, _, _, ids_file, meta = _build_synthetic_reference(tmp_path)
    bounds = meta["bounds"]

    # Wrong corpus ID hash MUST FAIL corpus_coverage
    bad_ids = tmp_path / "bad_ids.txt"
    bad_ids.write_text(" ".join("1" for _ in bounds["_synth_full_ids"]) + "\n")
    rep = cc.run_comparison(ref_logits, ref_logits, bounds=bounds, corpus_name="synth", ids_file=bad_ids)
    assert rep["gate"]["status"] == "FAIL"
    cc_crit = next(c for c in rep["gate"]["criteria"] if c["name"] == "corpus_coverage")
    assert cc_crit["status"] == "FAIL"

    # Missing capture point (e.g. drop result_norm from BOTH ref and cand) MUST FAIL capture_coverage
    reduced_caps = tmp_path / "no_rn.captures"
    tcc.write_captures_file(
        reduced_caps, [r for r in meta["cap_records"] if r[3] != "result_norm"]
    )
    rep2 = cc.run_comparison(
        ref_logits,
        ref_logits,
        ref_captures=reduced_caps,
        cand_captures=reduced_caps,
        bounds=bounds,
        corpus_name="synth",
        ids_file=ids_file,
    )
    assert rep2["gate"]["status"] == "FAIL"
    cov_c = next(c for c in rep2["gate"]["criteria"] if c["name"] == "capture_coverage")
    assert cov_c["status"] == "FAIL"


def test_ple_and_result_norm_gated(tmp_path: Path) -> None:
    ref_logits, _, _, ids_file, meta = _build_synthetic_reference(tmp_path)
    bounds = meta["bounds"]
    for tname, cname in (
        ("ple_embd", "ple_embd_rel_rms_max"),
        ("ple_gate", "ple_gate_rel_rms_max"),
        ("ple_gated_value", "ple_gated_value_rel_rms_max"),
        ("ple_conv_out", "ple_conv_out_rel_rms_max"),
        ("result_norm", "result_norm_rel_rms_max"),
    ):
        cand_p, _ = _write_candidate(
            tmp_path,
            f"bad_{tname}",
            meta,
            cap_fn=lambda rs, tn=tname: [
                (s, l, o, n, t, ne, arr * 1.05 if n == tn else arr)
                for (s, l, o, n, t, ne, arr) in rs
            ],
        )
        rep = cc.run_comparison(ref_logits, cand_p, bounds=bounds, corpus_name="synth", ids_file=ids_file)
        assert rep["gate"]["status"] == "FAIL"
        crit = next(c for c in rep["gate"]["criteria"] if c["name"] == cname)
        assert crit["status"] == "FAIL"
        assert crit["ratio"] >= 40.0


def test_planted_bug_verifier_expected_criteria_structural_and_continuous(tmp_path: Path) -> None:
    ref_logits, _, ref_scores, ids_file, meta = _build_synthetic_reference(tmp_path)
    bounds = meta["bounds"]

    clean_p, _ = _write_candidate(tmp_path, "clean_exact", meta)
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

    b4, _ = _write_candidate(
        tmp_path,
        "history_carried_across_eos",
        meta,
        cap_fn=lambda recs: [
            (s, l, o, n, t, ne, arr + 777 if (n == "ple_rows" and s in (60, 61)) else arr)
            for (s, l, o, n, t, ne, arr) in recs
        ],
    )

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

    def bug_tail_off_by_one(recs):
        out = []
        for s, l, o, n, t, ne, arr in recs:
            if n == "indexer_sel" and s == 2052 and l == 3:
                arr = arr.copy()
                arr[2052] = -np.inf
                arr[2053] = 0.0
            out.append((s, l, o, n, t, ne, arr))
        return out

    b6, _ = _write_candidate(tmp_path, "tail_block_off_by_one", meta, cap_fn=bug_tail_off_by_one)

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
    summary = vpb.verify_cases(
        ref_logits=ref_logits,
        ref_scores=ref_scores,
        bounds=bounds,
        cases=cases,
        corpus_name="synth",
        ids_file=ids_file,
    )
    assert summary["all_verified"], vpb.format_verifier_report(summary)
    assert summary["passed_cases"] == len(cases)
    # Check continuous ratios reported for all 4 non-discrete bugs
    for cname in ("ple_dropped", "hc_streams_swapped", "wrong_rope_section", "expert_down_wrong_row"):
        entry = next(r for r in summary["cases"] if r["name"] == cname)
        assert entry["best_continuous_ratio"] is not None and entry["best_continuous_ratio"] >= 10.0

    # Structural error (missing capture record) MUST be NOT_VERIFIED, never a planted-bug detection!
    missing_p, _ = _write_candidate(
        tmp_path,
        "missing_rec",
        meta,
        cap_fn=lambda recs: [r for r in recs if r[3] != "result_norm"],
    )
    struct_sum = vpb.verify_cases(
        ref_logits=ref_logits,
        bounds=bounds,
        cases=[vpb.VerifierCase("ple_dropped", "FAIL", missing_p)],
        corpus_name="synth",
        ids_file=ids_file,
    )
    assert not struct_sum["all_verified"]
    assert struct_sum["cases"][0]["status"] == "NOT_VERIFIED"

    # Failing an UNEXPECTED criterion (tail bug submitted as ple_dropped) MUST be rejected!
    wrong_crit_sum = vpb.verify_cases(
        ref_logits=ref_logits,
        bounds=bounds,
        cases=[vpb.VerifierCase("ple_dropped", "FAIL", b6)],
        corpus_name="synth",
        ids_file=ids_file,
    )
    assert not wrong_crit_sum["all_verified"]
    assert "expected one of" in wrong_crit_sum["cases"][0]["reason"]

    # Weak 2x continuous bug MUST be rejected (< 10x bar)
    weak_p, _ = _write_candidate(
        tmp_path,
        "weak_2x",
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
    weak_sum = vpb.verify_cases(
        ref_logits=ref_logits,
        bounds=bounds,
        cases=[vpb.VerifierCase("hc_streams_swapped", "FAIL", weak_p)],
        corpus_name="synth",
        ids_file=ids_file,
    )
    assert not weak_sum["all_verified"]


def test_cli_json_overwritten_on_fail_and_colon_case_paths(tmp_path: Path) -> None:
    ref_logits, _, _, ids_file, meta = _build_synthetic_reference(tmp_path)
    bounds_p = tmp_path / "bounds.json"
    bounds_p.write_text(json.dumps(meta["bounds"]))

    # Stale PASS json must be overwritten on structural error
    stale_json = tmp_path / "stale.json"
    stale_json.write_text('{"gate": {"status": "PASS"}}\n')
    code = cc.main(
        ["--gate", str(bounds_p), "--json", str(stale_json), str(ref_logits), str(tmp_path / "nonexistent.bin")]
    )
    assert code == cc.EXIT_STRUCTURAL
    doc = json.loads(stale_json.read_text())
    assert doc["gate"]["status"] == "FAIL"
    assert "structural_error" in doc

    # Colon-safe --case parsing
    colon_dir = tmp_path / "run:2026:12:04"
    colon_dir.mkdir()
    cand_p = colon_dir / "clean.bin"
    tcc.write_logits_file(cand_p, meta["tokens"], meta["logits"], positions=meta["positions"])
    tcc.write_captures_file(colon_dir / "clean.bin.captures", meta["cap_records"])
    parsed = vpb._parse_case_arg(f"clean=PASS:{cand_p}", False, {})
    assert parsed.name == "clean"
    assert parsed.expected == "PASS"
    assert parsed.cand_logits == cand_p
