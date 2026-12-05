# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pytest"]
# ///
"""Unit tests for the P1 gate (--gate), schema v3 decision-injected mode,
local near-tie rule (including v2 root-flip predictions), corpus/n_ctx/decision
coverage, legacy schema v2 compatibility, and planted-bug verifier."""

from __future__ import annotations

import copy
import hashlib
import json
import math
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


def _synthetic_v3_bounds(
    base_bounds: dict,
    *,
    all_steps_count: int,
    filtered_positions: list[int],
    full_ids: list[int],
    n_ctx: int = 8192,
) -> dict:
    b = copy.deepcopy(base_bounds)
    b["capture_points"]["l_last_layers"] = [0, 1, 3, 19, 39]
    b["capture_points"]["qsa_layers"] = [3]
    b["decision_capture_points"]["moe_layers"] = [0, 1]
    b["decision_capture_points"]["qsa_layers"] = [3]
    digest = hashlib.sha256(" ".join(str(x) for x in full_ids).encode("utf-8")).hexdigest()
    b["corpora"]["synth_v3"] = {
        "token_count": all_steps_count,
        "n_ctx": n_ctx,
        "ids_sha256": digest,
        "filtered_steps": ",".join(str(p) for p in filtered_positions),
    }
    return b


def _make_legacy_v2_bounds(base_v3: dict, *, positions: list[int], full_ids: list[int], cal_err: float | None = 5e-4) -> dict:
    b = copy.deepcopy(base_v3)
    b["schema_version"] = 2
    b["name"] = "qwen4-p1-serial-bounds-v2-legacy-test"
    b.pop("decision_capture_points", None)
    b.pop("decision_near_tie", None)
    b["serial_bounds"].pop("moe_router_logits_rel_rms_max", None)
    b["serial_bounds"].pop("indexer_score_rel_rms_max", None)
    b["capture_points"]["l_last_layers"] = [0, 1, 3, 19, 39]
    b["capture_points"]["qsa_layers"] = [3]
    b["qsa_near_tie"] = {
        "k_blocks": 512,
        "compress_ratio": 4,
        "calibrated_score_error": cal_err,
        "score_err_bound_multiplier": 3.0,
        "delta_multiplier": 4.0,
        "exact_ties_allowed": True,
        "require_cand_scores_on_swap": True,
    }
    digest = hashlib.sha256(" ".join(str(x) for x in full_ids).encode("utf-8")).hexdigest()
    b["corpora"]["synth_v2"] = {
        "token_count": len(full_ids),
        "ids_sha256": digest,
        "filtered_steps": ",".join(str(p) for p in positions),
    }
    return b


def _build_synthetic_v3_reference(base_dir: Path) -> tuple[Path, Path, Path, dict]:
    """Build a synthetic schema-v3 reference with split step coverage:
    - Full corpus length = 10 steps (0..9), with step 2 = <|endoftext|> (248044).
    - Filtered continuous/logit steps = [0, 2, 3, 4, 8, 9].
    - Decision records at ALL 10 steps (0..9) for moe_layers=[0, 1] and qsa_layers=[3].
    - Uses k_qsa = 2 (compress_ratio=4, so step 9 has visible_pools=2, and step 8..9 test pre-frontier;
      for frontier QSA testing we set compress_ratio=1, k_qsa=4 so steps >= 4 have visible_pools > 4!).
    """
    rng = np.random.default_rng(20261204)
    all_steps = list(range(10))
    filtered_positions = [0, 2, 3, 4, 8, 9]
    full_ids = [100, 101, 248044, 103, 104, 105, 106, 107, 108, 109]
    tokens = [full_ids[p] for p in filtered_positions]
    vocab = 256
    width = 64
    hc = 4
    n_experts = 256
    k_moe = 8
    compress_ratio = 1  # step s -> visible_pools = s + 1 (so step 9 has 10 visible pools > k_qsa=4!)
    k_qsa = 4
    n_kv = 16

    logits = rng.normal(0.0, 3.0, size=(len(filtered_positions), vocab)).astype(np.float32)
    for i in range(len(filtered_positions)):
        logits[i, i % vocab] = float(np.max(logits[i])) + 2.5

    ref_logits = base_dir / "ref.bin"
    tcc.write_logits_file(ref_logits, tokens, logits, positions=filtered_positions)

    # Write ref manifest with frozen n_ctx = 8192
    ref_manifest_path = base_dir / "ref.bin.manifest.json"
    ref_manifest_path.write_text(
        json.dumps({"context": {"n_ctx": 8192}, "tokens": full_ids}),
        encoding="utf-8",
    )

    ref_cap_records = []
    cand_cont_records = []
    cand_dec_records = []

    filtered_set = set(filtered_positions)
    for step in all_steps:
        # 1. Decision records at EVERY step 0..9
        for il in (0, 1):
            r_logits = rng.normal(-5.0, 0.5, size=n_experts).astype(np.float32)
            # Ensure clear 8th-9th margin (~0.25) so clean matches and bugs fail cleanly
            order = np.argsort(-r_logits)
            r_logits[order[:k_moe]] = np.linspace(-3.0, -3.7, k_moe, dtype=np.float32)
            r_logits[order[k_moe]] = -3.95
            r_logits[order[k_moe + 1 :]] = np.linspace(-4.2, -6.5, n_experts - k_moe - 1, dtype=np.float32)
            topk = np.array(sorted(range(n_experts), key=lambda i: (-float(r_logits[i]), i))[:k_moe], dtype=np.int32)
            weights = np.full(k_moe, 1.0 / k_moe, dtype=np.float32)
            ref_cap_records.append((step, il, 0, "ffn_moe_logits", 0, (n_experts, 1, 1, 1), r_logits))
            ref_cap_records.append((step, il, 0, "ffn_moe_topk", 26, (k_moe, 1, 1, 1), topk))
            ref_cap_records.append((step, il, 0, "ffn_moe_weights", 0, (1, k_moe, 1, 1), weights))
            cand_dec_records.append((step, il, 0, "native_moe_logits", 0, (n_experts, 1, 1, 1), r_logits.copy()))
            cand_dec_records.append((step, il, 0, "native_moe_topk", 26, (k_moe, 1, 1, 1), topk.copy()))

        # QSA layer 3 at EVERY step 0..9 (compress_ratio=1 -> visible_pools = step + 1)
        n_vis = (step + 1) // compress_ratio
        n_pad = 16
        q_scores = np.full(n_pad, -np.inf, dtype=np.float32)
        if n_vis <= k_qsa:
            q_scores[:n_vis] = np.linspace(10.0, 2.0, n_vis, dtype=np.float32)
            q_topk = np.arange(n_pad, dtype=np.int32)
            cand_q_scores = q_scores[:n_vis].copy()  # unpadded native shape!
            cand_q_topk = np.arange(n_vis, dtype=np.int32)
        else:
            q_scores[: k_qsa - 1] = np.linspace(10.0, 5.0, k_qsa - 1, dtype=np.float32)
            q_scores[k_qsa - 1] = 2.000
            q_scores[k_qsa] = 1.998
            if n_vis > k_qsa + 1:
                q_scores[k_qsa + 1 : n_vis] = np.linspace(1.0, 0.1, n_vis - k_qsa - 1, dtype=np.float32)
            q_topk = np.arange(k_qsa, dtype=np.int32)
            cand_q_scores = q_scores[:n_vis].copy()
            cand_q_topk = q_topk.copy()

        ref_cap_records.append((step, 3, 0, "indexer_score", 0, (n_pad, 1, 1, 1), q_scores))
        ref_cap_records.append((step, 3, 0, "indexer_top_k", 26, (len(q_topk), 1, 1, 1), q_topk))
        cand_dec_records.append((step, 3, 0, "native_indexer_score", 0, (len(cand_q_scores), 1, 1, 1), cand_q_scores))
        cand_dec_records.append((step, 3, 0, "native_indexer_top_k", 26, (len(cand_q_topk), 1, 1, 1), cand_q_topk))

        # 2. Continuous & post-injection records ONLY at filtered steps
        if step not in filtered_set:
            continue
        ple_rows = np.arange(16, dtype=np.int32) + step * 100
        ple_embd = rng.normal(0.0, 1.0, size=width).astype(np.float32)
        ple_gate = np.array([0.2, 0.3, 0.4, 0.5], dtype=np.float32)
        ple_gv = rng.normal(0.0, 0.5, size=width * hc).astype(np.float32)
        ple_co = rng.normal(0.0, 0.5, size=width * hc).astype(np.float32)
        rn = rng.normal(0.0, 2.0, size=width).astype(np.float32)

        for target in (ref_cap_records, cand_cont_records):
            target.append((step, -1, 0, "ple_rows", 26, (16, 1, 1, 1), ple_rows.copy()))
            target.append((step, -1, 0, "ple_embd", 0, (width, 1, 1, 1), ple_embd.copy()))
            target.append((step, 1, 0, "ple_gate", 0, (1, hc, 1, 1), ple_gate.copy()))
            target.append((step, 1, 0, "ple_gated_value", 0, (width, hc, 1, 1), ple_gv.copy()))
            target.append((step, 1, 0, "ple_conv_out", 0, (width, hc, 1, 1), ple_co.copy()))
            target.append((step, -1, 0, "result_norm", 0, (width, 1, 1, 1), rn.copy()))

        for il in (0, 1, 3, 19, 39):
            arr = np.empty((hc, width), dtype=np.float32)
            for s in range(hc):
                arr[s] = rng.normal((s + 1) * 0.5, 1.0, size=width).astype(np.float32)
            ref_cap_records.append((step, il, 0, "l_last", 0, (width, hc, 1, 1), arr.ravel().copy()))
            cand_cont_records.append((step, il, 0, "l_last", 0, (width, hc, 1, 1), arr.ravel().copy()))

        sel = np.full(n_kv, -np.inf, dtype=np.float32)
        vis_sel = {int(b) for b in q_topk.tolist() if 0 <= int(b) < n_vis}
        for b in vis_sel:
            sel[b * compress_ratio : (b + 1) * compress_ratio] = 0.0
        ref_cap_records.append((step, 3, 0, "indexer_sel", 0, (n_kv, 1, 1, 1), sel.copy()))
        cand_cont_records.append((step, 3, 0, "indexer_top_k", 26, (len(cand_q_topk), 1, 1, 1), cand_q_topk.copy()))
        cand_cont_records.append((step, 3, 0, "indexer_sel", 0, (step + 1, 1, 1, 1), sel[: step + 1].copy()))

    ref_caps = base_dir / "ref.bin.captures"
    tcc.write_captures_file(ref_caps, ref_cap_records)

    bounds = _synthetic_v3_bounds(
        load_bounds(),
        all_steps_count=len(all_steps),
        filtered_positions=filtered_positions,
        full_ids=full_ids,
        n_ctx=8192,
    )
    bounds["decision_near_tie"]["qsa"]["k"] = k_qsa
    bounds["decision_near_tie"]["qsa"]["compress_ratio"] = compress_ratio

    ids_file = base_dir / "synth_ids.txt"
    ids_file.write_text(" ".join(str(x) for x in full_ids) + "\n", encoding="utf-8")

    return ref_logits, ref_caps, ids_file, {
        "positions": filtered_positions,
        "tokens": tokens,
        "full_ids": full_ids,
        "logits": logits,
        "ref_cap_records": ref_cap_records,
        "cand_cont_records": cand_cont_records,
        "cand_dec_records": cand_dec_records,
        "bounds": bounds,
    }


def _write_v3_candidate(
    base_dir: Path,
    name: str,
    meta: dict,
    *,
    logits_fn=None,
    cap_fn=None,
    dec_fn=None,
    cand_n_ctx: int | None = 8192,
    write_decisions: bool = True,
) -> tuple[Path, Path | None]:
    logits = meta["logits"].copy()
    if logits_fn is not None:
        logits = logits_fn(logits)
    cap_recs = [(s, l, o, n, t, ne, arr.copy()) for (s, l, o, n, t, ne, arr) in meta["cand_cont_records"]]
    if cap_fn is not None:
        cap_recs = cap_fn(cap_recs)
    cand_logits = base_dir / f"{name}.bin"
    tcc.write_logits_file(cand_logits, meta["tokens"], logits, positions=meta["positions"])
    tcc.write_captures_file(base_dir / f"{name}.bin.captures", cap_recs)
    if cand_n_ctx is not None:
        (base_dir / f"{name}.bin.manifest.json").write_text(
            json.dumps({"n_ctx": cand_n_ctx}), encoding="utf-8"
        )
    dec_path: Path | None = None
    if write_decisions:
        dec_recs = [(s, l, o, n, t, ne, arr.copy()) for (s, l, o, n, t, ne, arr) in meta["cand_dec_records"]]
        if dec_fn is not None:
            dec_recs = dec_fn(dec_recs)
        dec_path = base_dir / f"{name}.bin.decisions.captures"
        tcc.write_captures_file(dec_path, dec_recs)
    return cand_logits, dec_path


def test_p1_bounds_file_matches_spec() -> None:
    b = load_bounds()
    assert b["schema_version"] == 4
    assert b["reference"]["context"]["n_ctx"] == 8192
    for cname in ("v1_pilot", "v2_calibration", "v3_frontier", "v4_heldout"):
        assert b["corpora"][cname]["n_ctx"] == 8192
    v4 = b["corpora"]["v4_heldout"]
    assert v4["token_count"] == 3942
    assert v4["endoftext_248044_pos"] == 2475
    assert v4["ids_file_sha256"] == "728b126d02d58b9feef27be3871f9b7cc16babb1a6e70d907f099dad2c60f4ef"
    assert len(cc._parse_step_spec(v4["filtered_steps"], 3942)) == 88

    sf = b["sensitivity_floor"]
    assert sf["multiplier"] == 3.0
    assert sf["cap_multiplier"] == 10.0
    assert sf["above_cap_status"] == "UNMEASURABLE"
    assert sf["seeds"] == [101, 202, 303, 404, 505, 606, 707, 808]
    assert sf["decisions_injected"] is True
    assert sf["f32_pooling_control"]["applies_to"] == ["indexer_score_rel_rms_max"]
    assert sf["judged_corpus"] == "v4_heldout"
    assert sf["planted_bug_corpus"] == "v3_frontier"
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
        "moe_router_logits_rel_rms_max",
        "indexer_score_rel_rms_max",
    ):
        assert sb[k] == 1e-3
    assert sb["top1_margin_rule"]["calibrated_max_abs_logit_error"] == 8.07e-4
    assert sb["top1_margin_rule"]["margin_multiplier"] == 2.0
    assert sb["top1_margin_rule"]["margin_floor"] == 1e-2

    dnt = b["decision_near_tie"]
    assert dnt["mode"] == "local_per_step_layer"
    assert dnt["delta_multiplier"] == 4.0
    assert dnt["delta_cap_rms_multiplier"] == 4e-3
    assert dnt["boundary"] == "midpoint_k_and_k_plus_1"
    assert dnt["tie_break"] == "lower_id"
    assert dnt["moe"]["k"] == 8
    assert dnt["qsa"]["k"] == 512
    sup = dnt["superseded_v1_qsa_global_delta"]
    assert math.isclose(sup["calibrated_score_error"], 3.587723e-3, rel_tol=1e-6)
    assert math.isclose(sup["p99"], 2.911258e-3, rel_tol=1e-6)
    assert sup["entries"] == 980

    dcp = b["decision_capture_points"]
    assert dcp["step_coverage"] == "all_steps"
    assert len(dcp["moe_layers"]) == 40
    assert len(dcp["qsa_layers"]) == 10
    assert dcp["cand_moe_records"] == ["native_moe_logits", "native_moe_topk"]
    assert dcp["cand_qsa_records"] == ["native_indexer_score", "native_indexer_top_k"]

    assert b["planted_bugs"]["min_failure_ratio"] == 10.0
    names = {c["name"] for c in b["planted_bugs"]["cases"]}
    assert len(names) == 10
    assert {"router_wrong_expert_row", "topk_off_by_one", "wrong_indexer_pool_stride"}.issubset(names)
    for c in b["planted_bugs"]["cases"]:
        assert c["expected_criteria"]
        assert isinstance(c["require_continuous"], bool)


def test_v2_predicted_root_flips_pass_local_rule() -> None:
    """Assert the exact pre-freeze predicted outcomes on the two v2 natural-mode root flips:
    - (step=160, L30): dropped=198, added=122, swap dist 7.02e-4 vs local delta 9.30e-3 -> PASS
    - (step=200, L21): dropped=208, added=131, swap dist 9.54e-6 vs local delta 1.41e-4 -> PASS
    """
    # Exact top-12 (expert_id, ref_logit, cand_logit) and 256-expert RMS from v2 natural-mode captures
    cases = [
        {
            "label": "v2_step160_L30",
            "rms_ref": 5.44501377,
            "ref_topk": {201, 202, 15, 19, 85, 98, 25, 198},
            "cand_topk": {201, 202, 15, 85, 19, 98, 25, 122},
            "top12": [
                (201, -4.010523796081543, -4.0118732),
                (202, -4.832970142364502, -4.830839),
                (15, -4.868058204650879, -4.8678894),
                (85, -4.902265548706055, -4.901354),
                (19, -4.902015686035156, -4.9030333),
                (98, -4.9343180656433105, -4.9350834),
                (25, -4.944974899291992, -4.9473),
                (122, -4.950719356536865, -4.9495883),
                (198, -4.949316024780273, -4.950239),
                (105, -4.950904846191406, -4.9512186),
                (88, -4.958003044128418, -4.9582806),
                (184, -4.965855598449707, -4.9673986),
            ],
            "expected_dist": 7.016659e-4,
            "expected_delta": 9.300403e-3,
        },
        {
            "label": "v2_step200_L21",
            "rms_ref": 5.48462940,
            "ref_topk": {226, 122, 173, 198, 99, 14, 60, 208},
            "cand_topk": {226, 122, 173, 198, 99, 14, 60, 131},
            "top12": [
                (226, -4.390111923217773, -4.3901024),
                (122, -4.5677571296691895, -4.5677342),
                (173, -4.657580375671387, -4.6575737),
                (198, -4.661768436431885, -4.6618037),
                (99, -4.663000106811523, -4.6629667),
                (14, -4.67952823638916, -4.679509),
                (60, -4.706724643707275, -4.706709),
                (131, -4.721199989318848, -4.721199),
                (208, -4.7211809158325195, -4.721207),
                (105, -4.721679210662842, -4.721677),
                (207, -4.722779273986816, -4.7227917),
                (9, -4.728888511657715, -4.728887),
            ],
            "expected_dist": 9.536743e-6,
            "expected_delta": 1.410543e-4,
        },
    ]

    for c in cases:
        top12_ids = {eid for eid, _, _ in c["top12"]}
        top12_sq = sum(r * r for _, r, _ in c["top12"])
        rem_n = 256 - len(c["top12"])
        rem_val = -math.sqrt((256.0 * (c["rms_ref"] ** 2) - top12_sq) / rem_n)
        ref_vec = np.full(256, rem_val, dtype=np.float64)
        cand_vec = ref_vec.copy()
        for eid, rv, cv in c["top12"]:
            ref_vec[eid] = rv
            cand_vec[eid] = cv
        assert len(top12_ids) == 12

        ev = cc.evaluate_local_decision_pair(
            ref_vec, cand_vec, c["ref_topk"], c["cand_topk"], k=8
        )
        assert ev["flipped"] is True
        assert ev["allowed"] is True, f"{c['label']} should PASS local near-tie rule: {ev}"
        assert ev["delta_capped"] is False
        assert math.isclose(ev["worst_member"]["dist_to_tau"], c["expected_dist"], rel_tol=1e-3)
        assert math.isclose(ev["delta"], c["expected_delta"], rel_tol=1e-3)
        assert ev["worst_member"]["ratio"] < 0.1


def test_local_decision_rule_midpoint_cap_and_tie_break() -> None:
    # 1. Midpoint tau = 0.5 * (s_k + s_{k+1}), NOT s_k:
    # s_8 = 2.0, s_9 = 1.8 -> tau = 1.9, dist for both = 0.1.
    # max_abs = 0.03 -> delta = 0.12 >= 0.1 -> PASS (under old tau=s_8, added dist would be 0.2 > 0.12 -> FAIL!)
    r = np.linspace(-5.0, -4.0, 256, dtype=np.float64)
    r[:7] = np.linspace(5.0, 3.0, 7)
    r[7] = 2.0
    r[8] = 1.8
    c = r.copy()
    c[7] = 1.97  # max_abs = 0.03 -> 4*max_abs = 0.12 (rms ~ 4.4, cap ~ 0.0176 -> raise cap here to test midpoint alone)
    ev_mid = cc.evaluate_local_decision_pair(
        r, c, set(range(8)), set(range(7)) | {8}, k=8, delta_cap_rms_multiplier=0.1
    )
    assert math.isclose(ev_mid["tau"], 1.9)
    assert math.isclose(ev_mid["worst_member"]["dist_to_tau"], 0.1)
    assert ev_mid["allowed"] is True

    # 2. Delta cap = 4e-3 * rms(ref): a huge score error CANNOT widen delta to excuse a bad swap!
    c_huge = r.copy()
    c_huge[8] = 10.0  # huge max_abs = 8.2 -> 4*max_abs = 32.8, but cap = 4e-3 * rms (~0.0176)
    ev_cap = cc.evaluate_local_decision_pair(r, c_huge, set(range(8)), set(range(7)) | {8}, k=8)
    assert ev_cap["delta_capped"] is True
    assert math.isclose(ev_cap["delta"], 4e-3 * math.sqrt(float(np.mean(r**2))))
    assert ev_cap["allowed"] is False
    assert ev_cap["worst_member"]["ratio"] > 5.0

    # 3. Ties break by lower ID when delta == 0:
    r_tie = np.linspace(-5.0, -4.0, 256, dtype=np.float64)
    r_tie[:7] = np.linspace(5.0, 3.0, 7)
    r_tie[10] = 2.0
    r_tie[20] = 2.0  # exact tie at 8th/9th: lower id is 10!
    # Ref picked 10 (lower), cand wrongly picked 20 (higher) with exact same scores -> FAIL tie-break!
    ev_tb_bad = cc.evaluate_local_decision_pair(
        r_tie, r_tie.copy(), set(range(7)) | {10}, set(range(7)) | {20}, k=8
    )
    assert ev_tb_bad["allowed"] is False
    assert ev_tb_bad["worst_member"]["tie_break_violation"] is True
    assert ev_tb_bad["worst_member"]["exact_violation"] is True

    # Ref picked 20, cand picked canonical lower-id 10 -> PASS!
    ev_tb_ok = cc.evaluate_local_decision_pair(
        r_tie, r_tie.copy(), set(range(7)) | {20}, set(range(7)) | {10}, k=8
    )
    assert ev_tb_ok["allowed"] is True


def test_qsa_zero_visible_pools_padded_vs_unpadded() -> None:
    """At steps 0..2 (compress_ratio=4), visible_pools == 0: ref is [64] all -inf, native is [1] [-inf]."""
    ref_sc = cc.CaptureRecord(0, 3, 0, "indexer_score", 0, (64, 1, 1, 1), np.full(64, -np.inf, dtype=np.float32))
    cand_sc = cc.CaptureRecord(0, 3, 0, "native_indexer_score", 0, (1, 1, 1, 1), np.array([-np.inf], dtype=np.float32))
    ref_tk = cc.CaptureRecord(0, 3, 0, "indexer_top_k", 26, (64, 1, 1, 1), np.arange(64, dtype=np.int32))
    cand_tk = cc.CaptureRecord(0, 3, 0, "native_indexer_top_k", 26, (64, 1, 1, 1), np.arange(64, dtype=np.int32))
    sc_crit, dec_crit, summ = cc._evaluate_decision_family(
        family="qsa",
        ref_dec_records={ref_sc.key: ref_sc, ref_tk.key: ref_tk},
        cand_dec_records={cand_sc.key: cand_sc, cand_tk.key: cand_tk},
        score_bound=1e-3,
        dnt_cfg=cc._default_decision_near_tie_cfg(),
    )
    assert sc_crit["status"] == "PASS"
    assert dec_crit["status"] == "PASS"
    assert summ["total_pairs"] == 1
    assert summ["scored_pairs"] == 0
    assert summ["flip_pairs"] == 0


def test_schema_v3_split_coverage_n_ctx_and_score_bounds(tmp_path: Path) -> None:
    ref_logits, _, ids_file, meta = _build_synthetic_v3_reference(tmp_path)
    bounds = meta["bounds"]

    # Clean candidate auto-discovers .decisions.captures and records cand_n_ctx -> PASS
    clean_p, _ = _write_v3_candidate(tmp_path, "clean_v3", meta, cand_n_ctx=8192)
    rep = cc.run_comparison(ref_logits, clean_p, bounds=bounds, corpus_name="synth_v3", ids_file=ids_file)
    assert rep["gate"]["status"] == "PASS", cc.format_report(rep)
    assert rep["context"]["ref_n_ctx"] == 8192
    assert rep["context"]["cand_n_ctx"] == 8192

    # Wrong ref n_ctx (e.g., 1024 != frozen 8192) MUST FAIL corpus_coverage
    bad_ref_manifest = tmp_path / "bad_ref.manifest.json"
    bad_ref_manifest.write_text(json.dumps({"context": {"n_ctx": 1024}, "tokens": meta["full_ids"]}))
    rep_ctx = cc.run_comparison(
        ref_logits, clean_p, bounds=bounds, corpus_name="synth_v3", ids_file=ids_file, ref_manifest=bad_ref_manifest
    )
    assert rep_ctx["gate"]["status"] == "FAIL"
    cc_crit = next(c for c in rep_ctx["gate"]["criteria"] if c["name"] == "corpus_coverage")
    assert "n_ctx=1024 != frozen n_ctx=8192" in cc_crit["detail"]

    # Missing decision records (no .decisions.captures) MUST FAIL decision_coverage
    no_dec_p, _ = _write_v3_candidate(tmp_path, "no_dec", meta, write_decisions=False)
    rep_nd = cc.run_comparison(ref_logits, no_dec_p, bounds=bounds, corpus_name="synth_v3", ids_file=ids_file)
    assert rep_nd["gate"]["status"] == "FAIL"
    dc_crit = next(c for c in rep_nd["gate"]["criteria"] if c["name"] == "decision_coverage")
    assert dc_crit["status"] == "FAIL"

    # MoE router logits rel RMS > 1e-3 MUST FAIL moe_router_logits_rel_rms_max even with 0 flips
    bad_moe_sc_p, _ = _write_v3_candidate(
        tmp_path,
        "bad_moe_sc",
        meta,
        dec_fn=lambda rs: [
            (s, l, o, n, t, ne, (arr * 1.02).astype(np.float32) if (n == "native_moe_logits" and s == 5 and l == 1) else arr)
            for (s, l, o, n, t, ne, arr) in rs
        ],
    )
    rep_ms = cc.run_comparison(ref_logits, bad_moe_sc_p, bounds=bounds, corpus_name="synth_v3", ids_file=ids_file)
    assert rep_ms["gate"]["status"] == "FAIL"
    ms_c = next(c for c in rep_ms["gate"]["criteria"] if c["name"] == "moe_router_logits_rel_rms_max")
    assert ms_c["status"] == "FAIL"
    assert ms_c["ratio"] >= 19.0

    # QSA indexer_score rel RMS > 1e-3 MUST FAIL indexer_score_rel_rms_max even with 0 flips
    bad_qsa_sc_p, _ = _write_v3_candidate(
        tmp_path,
        "bad_qsa_sc",
        meta,
        dec_fn=lambda rs: [
            (s, l, o, n, t, ne, (arr * 1.02).astype(np.float32) if (n == "native_indexer_score" and s == 5 and l == 3) else arr)
            for (s, l, o, n, t, ne, arr) in rs
        ],
    )
    rep_qs = cc.run_comparison(ref_logits, bad_qsa_sc_p, bounds=bounds, corpus_name="synth_v3", ids_file=ids_file)
    assert rep_qs["gate"]["status"] == "FAIL"
    qs_c = next(c for c in rep_qs["gate"]["criteria"] if c["name"] == "indexer_score_rel_rms_max")
    assert qs_c["status"] == "FAIL"
    assert qs_c["ratio"] >= 19.0


def test_schema_v3_all_10_planted_bugs_including_selection_only(tmp_path: Path) -> None:
    ref_logits, _, ids_file, meta = _build_synthetic_v3_reference(tmp_path)
    bounds = meta["bounds"]

    clean_p, _ = _write_v3_candidate(tmp_path, "clean_exact", meta)

    # 1. ple_dropped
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

    b1, _ = _write_v3_candidate(
        tmp_path, "ple_dropped", meta, logits_fn=lambda x: x + 0.15 * np.sign(x), cap_fn=bug_ple_dropped
    )

    # 2. hc_streams_swapped
    def bug_hc_swap(recs):
        out = []
        for s, l, o, n, t, ne, arr in recs:
            if n == "l_last" and l == 19:
                mat = arr.reshape(4, -1).copy()
                mat[[0, 1]] = mat[[1, 0]]
                arr = mat.ravel()
            out.append((s, l, o, n, t, ne, arr))
        return out

    b2, _ = _write_v3_candidate(tmp_path, "hc_streams_swapped", meta, cap_fn=bug_hc_swap)

    # 3. ple_history_off_by_one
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

    b3, _ = _write_v3_candidate(tmp_path, "ple_history_off_by_one", meta, cap_fn=bug_ple_shift)

    # 4. history_carried_across_eos (step 2 is 248044, steps 3 and 4 follow)
    b4, _ = _write_v3_candidate(
        tmp_path,
        "history_carried_across_eos",
        meta,
        cap_fn=lambda recs: [
            (s, l, o, n, t, ne, arr + 777 if (n == "ple_rows" and s in (3, 4)) else arr)
            for (s, l, o, n, t, ne, arr) in recs
        ],
    )

    # 5. wrong_rope_section
    rng = np.random.default_rng(42)
    rope_noise = rng.normal(0.0, 0.15, size=meta["logits"].shape).astype(np.float32)
    b5, _ = _write_v3_candidate(
        tmp_path,
        "wrong_rope_section",
        meta,
        logits_fn=lambda x: x + rope_noise,
        cap_fn=lambda recs: [
            (s, l, o, n, t, ne, arr + 0.08 if (n == "l_last" and l >= 3) else arr)
            for (s, l, o, n, t, ne, arr) in recs
        ],
    )

    # 6. tail_block_off_by_one (breaks post-injection indexer_sel)
    def bug_tail(recs):
        out = []
        for s, l, o, n, t, ne, arr in recs:
            if n == "indexer_sel" and s == 9 and l == 3:
                arr = arr.copy()
                arr[0] = -np.inf
                arr[5] = 0.0
            out.append((s, l, o, n, t, ne, arr))
        return out

    b6, _ = _write_v3_candidate(tmp_path, "tail_block_off_by_one", meta, cap_fn=bug_tail)

    # 7. expert_down_wrong_row
    b7, _ = _write_v3_candidate(
        tmp_path,
        "expert_down_wrong_row",
        meta,
        logits_fn=lambda x: x + 0.12 * np.cos(x),
        cap_fn=lambda recs: [
            (s, l, o, n, t, ne, arr + 0.12 if (n == "l_last" and l == 19 and s == 4) else arr)
            for (s, l, o, n, t, ne, arr) in recs
        ],
    )

    # 8. router_wrong_expert_row (selection-only planted bug: wrong router row on step 6 L1;
    #    even with huge max_abs, delta is capped at 4e-3 * rms_ref ~ 0.02, while bad expert is ~2.0 away -> ~100x!)
    def bug_router_wrong_row(decs):
        by_key = {(s, l, n): arr for (s, l, o, n, t, ne, arr) in decs}
        out = []
        # Find lowest-scored expert at (step=6, layer=1) and boost its router logit into top-8
        sc6 = by_key[(6, 1, "native_moe_logits")].copy()
        worst_eid = int(np.argmin(sc6))
        sc6[worst_eid] = -1.0  # huge jump -> enters top-8, ref score was ~ -6.5 (dist ~ 2.68 vs cap ~ 0.02 -> >100x!)
        tk6 = np.array(sorted(range(256), key=lambda i: (-float(sc6[i]), i))[:8], dtype=np.int32)
        for s, l, o, n, t, ne, arr in decs:
            if s == 6 and l == 1 and n == "native_moe_logits":
                arr = sc6
            elif s == 6 and l == 1 and n == "native_moe_topk":
                arr = tk6
            out.append((s, l, o, n, t, ne, arr))
        return out

    b8, _ = _write_v3_candidate(tmp_path, "router_wrong_expert_row", meta, dec_fn=bug_router_wrong_row)

    # 9. topk_off_by_one (selection-only planted bug: realistic small score noise ~1e-4 so delta ~4e-4,
    #    while topk selects rank 1..8 instead of 0..7 -> finite dist / delta >> 10x!)
    def bug_topk_off_by_one(decs):
        by_key = {(s, l, n): arr for (s, l, o, n, t, ne, arr) in decs}
        sc5 = by_key[(5, 0, "native_moe_logits")].copy()
        ranked = sorted(range(256), key=lambda i: (-float(sc5[i]), i))
        bad_tk5 = np.array(ranked[1:9], dtype=np.int32)  # drops rank 0 (dist ~ 0.82), adds rank 8
        sc5_noisy = (sc5 + 1e-4).astype(np.float32)  # delta = 4e-4 -> ratio ~ 0.82 / 4e-4 ~ 2050x (finite!)
        out = []
        for s, l, o, n, t, ne, arr in decs:
            if s == 5 and l == 0 and n == "native_moe_logits":
                arr = sc5_noisy
            elif s == 5 and l == 0 and n == "native_moe_topk":
                arr = bad_tk5
            out.append((s, l, o, n, t, ne, arr))
        return out

    b9, _ = _write_v3_candidate(tmp_path, "topk_off_by_one", meta, dec_fn=bug_topk_off_by_one)

    # 10. wrong_indexer_pool_stride (selection-only planted bug at frontier step 9 L3:
    #     wrong pooled scores boost far-away block 9 into top-4; delta capped at 4e-3 * rms -> ratio >> 10x!)
    def bug_wrong_pool_stride(decs):
        out = []
        for s, l, o, n, t, ne, arr in decs:
            if s == 9 and l == 3 and n == "native_indexer_score":
                arr = arr.copy()
                arr[9] = 12.0  # ref score was 0.1 vs tau=1.999 -> dist=1.899, cap ~0.017 -> >100x!
            elif s == 9 and l == 3 and n == "native_indexer_top_k":
                arr = np.array([9, 0, 1, 2], dtype=np.int32)
            out.append((s, l, o, n, t, ne, arr))
        return out

    b10, _ = _write_v3_candidate(tmp_path, "wrong_indexer_pool_stride", meta, dec_fn=bug_wrong_pool_stride)

    cases = [
        vpb.VerifierCase("clean_exact", "PASS", clean_p),
        vpb.VerifierCase("ple_dropped", "FAIL", b1),
        vpb.VerifierCase("hc_streams_swapped", "FAIL", b2),
        vpb.VerifierCase("ple_history_off_by_one", "FAIL", b3),
        vpb.VerifierCase("history_carried_across_eos", "FAIL", b4),
        vpb.VerifierCase("wrong_rope_section", "FAIL", b5),
        vpb.VerifierCase("tail_block_off_by_one", "FAIL", b6),
        vpb.VerifierCase("expert_down_wrong_row", "FAIL", b7),
        vpb.VerifierCase("router_wrong_expert_row", "FAIL", b8),
        vpb.VerifierCase("topk_off_by_one", "FAIL", b9),
        vpb.VerifierCase("wrong_indexer_pool_stride", "FAIL", b10),
    ]
    summary = vpb.verify_cases(
        ref_logits=ref_logits,
        bounds=bounds,
        cases=cases,
        corpus_name="synth_v3",
        ids_file=ids_file,
    )
    assert summary["all_verified"], vpb.format_verifier_report(summary)
    assert summary["passed_cases"] == len(cases)

    # Selection-only bugs must have finite dist/delta ratio >= 10x on their respective decision check
    for cname, exp_crit in (
        ("router_wrong_expert_row", "moe_decision_check"),
        ("topk_off_by_one", "moe_decision_check"),
        ("wrong_indexer_pool_stride", "qsa_decision_check"),
    ):
        entry = next(r for r in summary["cases"] if r["name"] == cname)
        assert entry["strongest_criterion"] == exp_crit
        assert entry["strongest_ratio"] is not None and entry["strongest_ratio"] >= 10.0

    # Structural error (missing capture record) MUST be NOT_VERIFIED, never counted as detection
    missing_p, _ = _write_v3_candidate(
        tmp_path,
        "missing_rec",
        meta,
        cap_fn=lambda recs: [r for r in recs if r[3] != "result_norm"],
    )
    struct_sum = vpb.verify_cases(
        ref_logits=ref_logits,
        bounds=bounds,
        cases=[vpb.VerifierCase("ple_dropped", "FAIL", missing_p)],
        corpus_name="synth_v3",
        ids_file=ids_file,
    )
    assert not struct_sum["all_verified"]
    assert struct_sum["cases"][0]["status"] == "NOT_VERIFIED"

    # Wrong criterion (tail bug submitted as topk_off_by_one) MUST be rejected
    wrong_crit_sum = vpb.verify_cases(
        ref_logits=ref_logits,
        bounds=bounds,
        cases=[vpb.VerifierCase("topk_off_by_one", "FAIL", b6)],
        corpus_name="synth_v3",
        ids_file=ids_file,
    )
    assert not wrong_crit_sum["all_verified"]
    assert "expected one of" in wrong_crit_sum["cases"][0]["reason"]


def test_decision_cardinality_mismatch_vs_structural_errors(tmp_path: Path) -> None:
    """Wrong selection cardinality (MoE or QSA) is an infinite-ratio decision violation;
    wrong dtype, non-1-D shapes, and malformed references stay structural errors."""
    ref_logits, _, ids_file, meta = _build_synthetic_v3_reference(tmp_path)
    bounds = meta["bounds"]

    # 1. MoE cardinality mismatch (7 ids instead of 8 at step=4 layer=1) + finite swap at step=3 layer=0:
    #    cardinality mismatch (inf) must take precedence over the finite swap and pass verifier as topk_off_by_one!
    def moe_7_ids(decs):
        by_key = {(s, l, n): arr for (s, l, o, n, t, ne, arr) in decs}
        sc3 = by_key[(3, 0, "native_moe_logits")].copy()
        ranked3 = sorted(range(256), key=lambda i: (-float(sc3[i]), i))
        swap_tk3 = np.array(ranked3[:7] + [ranked3[8]], dtype=np.int32)
        out = []
        for s, l, o, n, t, ne, arr in decs:
            if s == 3 and l == 0 and n == "native_moe_logits":
                arr = (sc3 + 5e-4).astype(np.float32)  # small delta -> finite swap violation (~62x)
            elif s == 3 and l == 0 and n == "native_moe_topk":
                arr = swap_tk3
            elif s == 4 and l == 1 and n == "native_moe_topk":
                arr = arr[:7].copy()
                ne = (7, 1, 1, 1)
            out.append((s, l, o, n, t, ne, arr))
        return out

    moe_7_p, _ = _write_v3_candidate(tmp_path, "moe_7_ids", meta, dec_fn=moe_7_ids)
    rep_7 = cc.run_comparison(ref_logits, moe_7_p, bounds=bounds, corpus_name="synth_v3", ids_file=ids_file)
    assert rep_7["gate"]["status"] == "FAIL"
    moe_c = next(c for c in rep_7["gate"]["criteria"] if c["name"] == "moe_decision_check")
    assert moe_c["status"] == "FAIL"
    assert moe_c["exact_violation"] is True
    assert moe_c["ratio"] is None
    assert moe_c["worst_offender"]["step"] == 4
    assert moe_c["worst_offender"]["layer"] == 1
    assert moe_c["worst_offender"]["record"] == "native_moe_topk-1"
    assert moe_c["worst_offender"]["ref_size"] == 8
    assert moe_c["worst_offender"]["cand_size"] == 7
    assert rep_7["decisions"]["moe"]["worst_violating_flip"]["cardinality_mismatch"] is True
    # Ensure report JSON is strictly RFC-8259 valid (no bare Infinity/NaN)
    json.dumps(rep_7, allow_nan=False)
    # Verifier counts cardinality mismatch as verified detection on topk_off_by_one
    v_sum = vpb.verify_cases(
        ref_logits=ref_logits,
        bounds=bounds,
        cases=[vpb.VerifierCase("topk_off_by_one", "FAIL", moe_7_p)],
        corpus_name="synth_v3",
        ids_file=ids_file,
    )
    assert v_sum["all_verified"], vpb.format_verifier_report(v_sum)
    assert v_sum["cases"][0]["strongest_criterion"] == "moe_decision_check"
    assert v_sum["cases"][0]["strongest_ratio_is_inf"] is True

    # 2. MoE cardinality > k (9 ids instead of 8 at step=6 layer=0) -> decision violation (inf)
    def moe_9_ids(decs):
        by_key = {(s, l, n): arr for (s, l, o, n, t, ne, arr) in decs}
        sc6 = by_key[(6, 0, "native_moe_logits")]
        ranked6 = sorted(range(256), key=lambda i: (-float(sc6[i]), i))
        out = []
        for s, l, o, n, t, ne, arr in decs:
            if s == 6 and l == 0 and n == "native_moe_topk":
                arr = np.array(ranked6[:9], dtype=np.int32)
                ne = (9, 1, 1, 1)
            out.append((s, l, o, n, t, ne, arr))
        return out

    moe_9_p, _ = _write_v3_candidate(tmp_path, "moe_9_ids", meta, dec_fn=moe_9_ids)
    rep_9 = cc.run_comparison(ref_logits, moe_9_p, bounds=bounds, corpus_name="synth_v3", ids_file=ids_file)
    moe_c9 = next(c for c in rep_9["gate"]["criteria"] if c["name"] == "moe_decision_check")
    assert moe_c9["status"] == "FAIL"
    assert moe_c9["exact_violation"] is True
    assert moe_c9["worst_offender"]["step"] == 6
    assert moe_c9["worst_offender"]["layer"] == 0
    assert moe_c9["worst_offender"]["cand_size"] == 9

    # 3. QSA cardinality mismatch (3 visible pools instead of 4 at frontier step=9 layer=3, and 5 instead of 4)
    for bad_len, tag in ((3, "qsa_3_ids"), (5, "qsa_5_ids")):
        qsa_bad_p, _ = _write_v3_candidate(
            tmp_path,
            tag,
            meta,
            dec_fn=lambda decs, bl=bad_len: [
                (s, l, o, n, t, (bl, 1, 1, 1), np.arange(bl, dtype=np.int32))
                if (s == 9 and l == 3 and n == "native_indexer_top_k")
                else (s, l, o, n, t, ne, arr)
                for (s, l, o, n, t, ne, arr) in decs
            ],
        )
        rep_q = cc.run_comparison(ref_logits, qsa_bad_p, bounds=bounds, corpus_name="synth_v3", ids_file=ids_file)
        assert rep_q["gate"]["status"] == "FAIL"
        qsa_c = next(c for c in rep_q["gate"]["criteria"] if c["name"] == "qsa_decision_check")
        assert qsa_c["status"] == "FAIL"
        assert qsa_c["exact_violation"] is True
        assert qsa_c["ratio"] is None
        assert qsa_c["worst_offender"]["step"] == 9
        assert qsa_c["worst_offender"]["layer"] == 3
        assert qsa_c["worst_offender"]["record"] == "native_indexer_top_k-3"
        assert qsa_c["worst_offender"]["ref_size"] == 4
        assert qsa_c["worst_offender"]["cand_size"] == bad_len
        json.dumps(rep_q, allow_nan=False)

    # 4. Genuinely malformed records MUST STAY structural errors (ComparisonError / NOT_VERIFIED):
    #    (a) Wrong dtype (F32 instead of I32) on native_moe_topk and native_indexer_top_k
    for rec_name, tag in (("native_moe_topk", "moe_bad_dtype"), ("native_indexer_top_k", "qsa_bad_dtype")):
        bad_dt_p, _ = _write_v3_candidate(
            tmp_path,
            tag,
            meta,
            dec_fn=lambda decs, rn=rec_name: [
                (s, l, o, n, 0, ne, arr.astype(np.float32)) if (s == 5 and n == rn) else (s, l, o, n, t, ne, arr)
                for (s, l, o, n, t, ne, arr) in decs
            ],
        )
        with pytest.raises(cc.ComparisonError, match="expected I32"):
            cc.run_comparison(ref_logits, bad_dt_p, bounds=bounds, corpus_name="synth_v3", ids_file=ids_file)
        bad_sum = vpb.verify_cases(
            ref_logits=ref_logits,
            bounds=bounds,
            cases=[vpb.VerifierCase("topk_off_by_one", "FAIL", bad_dt_p)],
            corpus_name="synth_v3",
            ids_file=ids_file,
        )
        assert not bad_sum["all_verified"]
        assert bad_sum["cases"][0]["status"] == "NOT_VERIFIED"

    #    (b) Non-1-D shape (not a selection vector) on native_moe_topk (4,2,1,1) and native_indexer_top_k (2,2,1,1)
    for rec_name, bad_ne, tag in (
        ("native_moe_topk", (4, 2, 1, 1), "moe_2d_shape"),
        ("native_indexer_top_k", (2, 2, 1, 1), "qsa_2d_shape"),
    ):
        bad_sh_p, _ = _write_v3_candidate(
            tmp_path,
            tag,
            meta,
            dec_fn=lambda decs, rn=rec_name, bne=bad_ne: [
                (s, l, o, n, t, bne, arr) if (s == 9 and n == rn) else (s, l, o, n, t, ne, arr)
                for (s, l, o, n, t, ne, arr) in decs
            ],
        )
        with pytest.raises(cc.ComparisonError, match="must be 1-D"):
            cc.run_comparison(ref_logits, bad_sh_p, bounds=bounds, corpus_name="synth_v3", ids_file=ids_file)
        bad_sum = vpb.verify_cases(
            ref_logits=ref_logits,
            bounds=bounds,
            cases=[vpb.VerifierCase("topk_off_by_one", "FAIL", bad_sh_p)],
            corpus_name="synth_v3",
            ids_file=ids_file,
        )
        assert not bad_sum["all_verified"]
        assert bad_sum["cases"][0]["status"] == "NOT_VERIFIED"

    #    (c) Reference itself having wrong cardinality MUST STILL raise ComparisonError
    bad_ref_caps = tmp_path / "bad_ref_7.captures"
    tcc.write_captures_file(
        bad_ref_caps,
        [
            (s, l, o, n, t, (7, 1, 1, 1), arr[:7]) if (s == 0 and l == 0 and n == "ffn_moe_topk") else (s, l, o, n, t, ne, arr)
            for (s, l, o, n, t, ne, arr) in meta["ref_cap_records"]
        ],
    )
    clean_p, _ = _write_v3_candidate(tmp_path, "clean_for_bad_ref", meta)
    with pytest.raises(cc.ComparisonError, match="selection cardinality mismatch"):
        cc.run_comparison(
            ref_logits,
            clean_p,
            ref_captures=bad_ref_caps,
            bounds=bounds,
            corpus_name="synth_v3",
            ids_file=ids_file,
        )


def test_logits_only_gate_reports_incomplete(tmp_path: Path) -> None:
    ref_logits, _, ids_file, meta = _build_synthetic_v3_reference(tmp_path)
    bounds_p = tmp_path / "bounds.json"
    bounds_p.write_text(json.dumps(meta["bounds"]))
    out_json = tmp_path / "out.json"
    code = cc.main(
        [
            "--logits-only",
            "--gate",
            str(bounds_p),
            "--corpus",
            "synth_v3",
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


def test_legacy_v2_frozen_score_error_still_supported(tmp_path: Path) -> None:
    """Ensure legacy schema v2 bounds (frozen global QSA delta + INCOMPLETE when null) still work."""
    rng = np.random.default_rng(7)
    positions = [0, 2052]
    full_ids = [100 + (i % 50) for i in range(2053)]
    tokens = [full_ids[p] for p in positions]
    logits = rng.normal(0.0, 2.0, size=(2, 64)).astype(np.float32)
    ref_logits = tmp_path / "v2_ref.bin"
    tcc.write_logits_file(ref_logits, tokens, logits, positions=positions)

    caps = []
    scores = []
    for step in positions:
        caps.append((step, -1, 0, "ple_rows", 26, (16, 1, 1, 1), np.arange(16, dtype=np.int32)))
        caps.append((step, -1, 0, "ple_embd", 0, (16, 1, 1, 1), np.ones(16, dtype=np.float32)))
        caps.append((step, 1, 0, "ple_gate", 0, (1, 4, 1, 1), np.ones(4, dtype=np.float32)))
        caps.append((step, 1, 0, "ple_gated_value", 0, (16, 4, 1, 1), np.ones(64, dtype=np.float32)))
        caps.append((step, 1, 0, "ple_conv_out", 0, (16, 4, 1, 1), np.ones(64, dtype=np.float32)))
        caps.append((step, -1, 0, "result_norm", 0, (16, 1, 1, 1), np.ones(16, dtype=np.float32)))
        for il in (0, 1, 3, 19, 39):
            caps.append((step, il, 0, "l_last", 0, (16, 4, 1, 1), np.ones(64, dtype=np.float32)))
        if step == 0:
            tk = np.arange(64, dtype=np.int32)
            sel = np.full(256, -np.inf, dtype=np.float32)
            sel[0] = 0.0
            sc = np.full(64, -np.inf, dtype=np.float32)
        else:
            tk = np.arange(512, dtype=np.int32)
            sel = np.full(2056, -np.inf, dtype=np.float32)
            sel[: 512 * 4] = 0.0
            sel[2052] = 0.0
            sc = np.full(516, -np.inf, dtype=np.float32)
            sc[:511] = np.linspace(10.0, 3.0, 511, dtype=np.float32)
            sc[511] = 2.000
            sc[512] = 1.999
        caps.append((step, 3, 0, "indexer_top_k", 26, (len(tk), 1, 1, 1), tk))
        caps.append((step, 3, 0, "indexer_sel", 0, (len(sel), 1, 1, 1), sel))
        scores.append((step, 3, 0, "indexer_score", 0, (len(sc), 1, 1, 1), sc))

    tcc.write_captures_file(tmp_path / "v2_ref.bin.captures", caps)
    ref_scores = tmp_path / "v2_ref.scores.captures"
    tcc.write_captures_file(ref_scores, scores)
    ids_file = tmp_path / "v2_ids.txt"
    ids_file.write_text(" ".join(str(x) for x in full_ids) + "\n")

    bounds_v2 = _make_legacy_v2_bounds(load_bounds(), positions=positions, full_ids=full_ids, cal_err=5e-4)
    rep = cc.run_comparison(
        ref_logits,
        ref_logits,
        ref_scores=ref_scores,
        cand_scores=ref_scores,
        bounds=bounds_v2,
        corpus_name="synth_v2",
        ids_file=ids_file,
    )
    assert rep["gate"]["status"] == "PASS"

    bounds_v2_null = _make_legacy_v2_bounds(load_bounds(), positions=positions, full_ids=full_ids, cal_err=None)
    rep_inc = cc.run_comparison(
        ref_logits,
        ref_logits,
        ref_scores=ref_scores,
        cand_scores=ref_scores,
        bounds=bounds_v2_null,
        corpus_name="synth_v2",
        ids_file=ids_file,
    )
    assert rep_inc["gate"]["status"] == "INCOMPLETE"


def test_cli_json_overwritten_on_fail_and_colon_case_paths(tmp_path: Path) -> None:
    ref_logits, _, ids_file, meta = _build_synthetic_v3_reference(tmp_path)
    bounds_p = tmp_path / "bounds.json"
    bounds_p.write_text(json.dumps(meta["bounds"]))

    stale_json = tmp_path / "stale.json"
    stale_json.write_text('{"gate": {"status": "PASS"}}\n')
    code = cc.main(
        ["--gate", str(bounds_p), "--json", str(stale_json), str(ref_logits), str(tmp_path / "nonexistent.bin")]
    )
    assert code == cc.EXIT_STRUCTURAL
    doc = json.loads(stale_json.read_text())
    assert doc["gate"]["status"] == "FAIL"
    assert "structural_error" in doc

    colon_dir = tmp_path / "run:2026:12:04"
    colon_dir.mkdir()
    cand_p = colon_dir / "clean.bin"
    tcc.write_logits_file(cand_p, meta["tokens"], meta["logits"], positions=meta["positions"])
    parsed = vpb._parse_case_arg(f"clean=PASS:{cand_p}", False, {}, {"clean": colon_dir / "clean.decisions"})
    assert parsed.name == "clean"
    assert parsed.expected == "PASS"
    assert parsed.cand_logits == cand_p
    assert parsed.cand_decisions == colon_dir / "clean.decisions"


def test_sensitivity_floor_never_lowers_bound_and_cap_unmeasurable(tmp_path: Path) -> None:
    """Verify: (1) a floor can never lower a frozen bound; (2) per-point effective bound
    max(frozen, 3*dev) lets elevated-floor points pass while catching unfloored points;
    (3) floor > 10x frozen bound flags UNMEASURABLE (exit 4, never PASS)."""
    ref_logits, _, ids_file, meta = _build_synthetic_v3_reference(tmp_path)
    bounds = meta["bounds"]

    # 1. Tiny floor (dev = 1e-6 -> floor = 3e-6 < 1e-3): bound MUST remain 1e-3 (never lowered!)
    sf_tiny = cc.SensitivityFloor(
        multiplier=3.0,
        cap_multiplier=10.0,
        hc_stream={(4, 19, 0): (1e-6, "native_perturbed:101")},
    )
    # Candidate with 0.8e-3 error at (4, 19, s0): passes against frozen 1e-3 (would fail if bound were lowered to 3e-6!)
    def _perturb_l_last_stream(recs, step_t, layer_t, stream_t, target_rel):
        out = []
        for s, l, o, n, t, ne, arr in recs:
            if s == step_t and l == layer_t and n == "l_last":
                mat = arr.reshape(4, -1).copy()
                norm = float(np.linalg.norm(mat[stream_t].astype(np.float64)))
                mat[stream_t] = (mat[stream_t] + (target_rel * norm / math.sqrt(mat.shape[1]))).astype(np.float32)
                arr = mat.ravel()
            out.append((s, l, o, n, t, ne, arr))
        return out

    cand_sub, _ = _write_v3_candidate(
        tmp_path, "sub_frozen", meta, cap_fn=lambda rs: _perturb_l_last_stream(rs, 4, 19, 0, 8e-4)
    )
    rep_sub = cc.run_comparison(
        ref_logits, cand_sub, bounds=bounds, corpus_name="synth_v3", ids_file=ids_file, sensitivity_floor=sf_tiny
    )
    assert rep_sub["gate"]["status"] == "PASS"
    hc_sub = next(c for c in rep_sub["gate"]["criteria"] if c["name"] == "hc_stream_rel_rms_max")
    assert math.isclose(hc_sub["bound"], 1e-3, rel_tol=1e-6)
    assert hc_sub["floor_stats"]["floored_points"] == 0

    # 2. Elevated floor within cap (dev = 1.5e-3 -> floor = 4.5e-3 <= 1e-2 cap) at (4, 19, s0):
    #    - Candidate with 3.5e-3 at (4, 19, s0) alone -> PASS (3.5e-3 / 4.5e-3 = 0.778x), floored_points = 1
    #    - Candidate with 3.5e-3 at (4, 19, s0) AND 1.5e-3 at unfloored (0, 19, s0) -> FAIL on (0, 19, s0) (1.5x > 0.778x!)
    sf_mid = cc.SensitivityFloor(
        multiplier=3.0,
        cap_multiplier=10.0,
        hc_stream={(4, 19, 0): (1.5e-3, "native_perturbed:101")},
    )
    cand_floored_ok, _ = _write_v3_candidate(
        tmp_path, "floored_ok", meta, cap_fn=lambda rs: _perturb_l_last_stream(rs, 4, 19, 0, 3.5e-3)
    )
    rep_fok = cc.run_comparison(
        ref_logits, cand_floored_ok, bounds=bounds, corpus_name="synth_v3", ids_file=ids_file, sensitivity_floor=sf_mid
    )
    assert rep_fok["gate"]["status"] == "PASS"
    assert rep_fok["gate"]["floor_summary"]["floored_points"] == 1
    assert rep_fok["gate"]["floor_summary"]["unmeasurable_points"] == 0
    hc_fok = next(c for c in rep_fok["gate"]["criteria"] if c["name"] == "hc_stream_rel_rms_max")
    assert math.isclose(hc_fok["bound"], 4.5e-3, rel_tol=1e-6)
    assert math.isclose(hc_fok["ratio"], 3.5e-3 / 4.5e-3, rel_tol=2e-2)

    cand_unfloored_fail, _ = _write_v3_candidate(
        tmp_path,
        "unfloored_fail",
        meta,
        cap_fn=lambda rs: _perturb_l_last_stream(
            _perturb_l_last_stream(rs, 4, 19, 0, 3.5e-3), 0, 19, 0, 1.5e-3
        ),
    )
    rep_uf = cc.run_comparison(
        ref_logits,
        cand_unfloored_fail,
        bounds=bounds,
        corpus_name="synth_v3",
        ids_file=ids_file,
        sensitivity_floor=sf_mid,
    )
    assert rep_uf["gate"]["status"] == "FAIL"
    hc_uf = next(c for c in rep_uf["gate"]["criteria"] if c["name"] == "hc_stream_rel_rms_max")
    assert hc_uf["status"] == "FAIL"
    assert hc_uf["worst_offender"]["step"] == 0  # per-point ratio caught step 0 despite smaller raw value!
    assert math.isclose(hc_uf["bound"], 1e-3, rel_tol=1e-6)
    assert hc_uf["ratio"] > 1.4

    # 3. Floor above 10x cap (dev = 4e-3 -> floor = 1.2e-2 > cap 1.0e-2) -> UNMEASURABLE (never PASS, CLI exit 4!)
    sf_cap = cc.SensitivityFloor(
        multiplier=3.0,
        cap_multiplier=10.0,
        hc_stream={(4, 19, 0): (4.0e-3, "native_perturbed:202")},
    )
    clean_p, _ = _write_v3_candidate(tmp_path, "clean_exact_for_cap", meta)
    rep_um = cc.run_comparison(
        ref_logits, clean_p, bounds=bounds, corpus_name="synth_v3", ids_file=ids_file, sensitivity_floor=sf_cap
    )
    assert rep_um["gate"]["status"] == "UNMEASURABLE"
    assert rep_um["gate"]["passed"] is False
    assert rep_um["gate"]["unmeasurable"] is True
    assert rep_um["gate"]["floor_summary"]["unmeasurable_points"] == 1
    hc_um = next(c for c in rep_um["gate"]["criteria"] if c["name"] == "hc_stream_rel_rms_max")
    assert hc_um["status"] == "UNMEASURABLE"
    assert hc_um["worst_offender"]["step"] == 4
    assert hc_um["worst_offender"]["layer"] == 19

    # Verify CLI returns EXIT_UNMEASURABLE (4) and verifier rejects PASS expectation on UNMEASURABLE
    floor_json = tmp_path / "cap_floor.json"
    floor_json.write_text(json.dumps(sf_cap.to_dict()), encoding="utf-8")
    bounds_p = tmp_path / "v4_bounds.json"
    bounds_p.write_text(json.dumps(bounds), encoding="utf-8")
    code = cc.main(
        [
            "--gate",
            str(bounds_p),
            "--corpus",
            "synth_v3",
            "--ids-file",
            str(ids_file),
            "--load-floor",
            str(floor_json),
            str(ref_logits),
            str(clean_p),
        ]
    )
    assert code == cc.EXIT_UNMEASURABLE
    v_um = vpb.verify_cases(
        ref_logits=ref_logits,
        bounds=bounds,
        cases=[vpb.VerifierCase("clean_exact", "PASS", clean_p)],
        corpus_name="synth_v3",
        ids_file=ids_file,
        sensitivity_floor=sf_cap,
    )
    assert not v_um["all_verified"]
    assert v_um["cases"][0]["gate_status"] == "UNMEASURABLE"


def test_f32_pooling_control_and_ensemble_end_to_end_with_verifier(tmp_path: Path) -> None:
    """Verify compute_sensitivity_floor with native perturbed seeds, llama.cpp fused-vs-split,
    and F32-pooling control (applied to indexer_score ONLY), round-trip serialization,
    and planted-bug verification under the same floors."""
    ref_logits, _, ids_file, meta = _build_synthetic_v3_reference(tmp_path)
    bounds = meta["bounds"]

    # Native unperturbed baseline (matches ref cleanly except a 3.5e-3 indexer_score offset at (5, L3))
    def _scale_indexer(decs, step_t, factor):
        return [
            (s, l, o, n, t, ne, (arr * factor).astype(np.float32) if (s == step_t and n == "native_indexer_score") else arr)
            for (s, l, o, n, t, ne, arr) in decs
        ]

    base_p, _ = _write_v3_candidate(
        tmp_path, "native_base", meta, dec_fn=lambda ds: _scale_indexer(ds, 5, 1.0035)
    )

    # Perturbed seed 101: 1.5e-3 rel RMS on native_moe_logits at (6, L0) -> floor = 4.5e-3
    seed101_p, _ = _write_v3_candidate(
        tmp_path,
        "native_s101",
        meta,
        dec_fn=lambda ds: [
            (s, l, o, n, t, ne, (arr * 1.0015).astype(np.float32) if (s == 6 and l == 0 and n == "native_moe_logits") else arr)
            for (s, l, o, n, t, ne, arr) in _scale_indexer(ds, 5, 1.0035)
        ],
    )

    # F32-pooling control: differs from native_base by ~2e-3 on indexer_score at (5, L3) (floor = 6e-3 <= 1e-2),
    # AND intentionally has huge 5% diff on l_last and native_moe_logits to prove it NEVER affects them!
    f32_pool_p, _ = _write_v3_candidate(
        tmp_path,
        "native_f32_pool",
        meta,
        cap_fn=lambda rs: [
            (s, l, o, n, t, ne, (arr * 1.05).astype(np.float32) if n == "l_last" else arr)
            for (s, l, o, n, t, ne, arr) in rs
        ],
        dec_fn=lambda ds: [
            (
                s,
                l,
                o,
                n,
                t,
                ne,
                (arr * 1.05).astype(np.float32)
                if n == "native_moe_logits"
                else ((arr * 1.0015).astype(np.float32) if (s == 5 and n == "native_indexer_score") else arr),
            )
            for (s, l, o, n, t, ne, arr) in ds
        ],
    )

    # llama.cpp fused control (continuous captures only, no decision captures): 1.2e-3 rel RMS on result_norm at step 8
    ref_fused_p = tmp_path / "ref_fused.bin"
    tcc.write_logits_file(ref_fused_p, meta["tokens"], meta["logits"], positions=meta["positions"])
    fused_caps = [
        (s, l, o, n, t, ne, (arr * 1.0012).astype(np.float32) if (s == 8 and n == "result_norm") else arr)
        for (s, l, o, n, t, ne, arr) in meta["cand_cont_records"]
    ]
    tcc.write_captures_file(tmp_path / "ref_fused.bin.captures", fused_caps)

    sf = cc.compute_sensitivity_floor(
        bounds=bounds,
        native_baseline=base_p,
        native_perturbed=[("101", seed101_p)],
        ref_split=ref_logits,
        ref_fused=ref_fused_p,
        f32_pool_control=f32_pool_p,
        compress_ratio=bounds["decision_near_tie"]["qsa"]["compress_ratio"],
    )
    # Round-trip JSON serialization
    sf_rt = cc.SensitivityFloor.from_dict(json.loads(json.dumps(sf.to_dict(), allow_nan=False)))

    # 1. Verify f32_pool_control did NOT affect l_last or moe_router_logits!
    assert sf_rt.hc_stream == {} or all(v[0] < 1e-6 for v in sf_rt.hc_stream.values())
    assert all(v[1] != "f32_pool_control" for v in sf_rt.moe_router_logits.values())
    assert sf_rt.indexer_score[(5, 3)][1] == "f32_pool_control"
    assert sf_rt.tensors["result_norm"][(8, -1)][1] == "llama_cpp_fused"

    # 2. Candidate using all three floored channels passes under sf_rt:
    #    - result_norm at step 8: 2.5e-3 <= 3.6e-3 (llama.cpp fused floor)
    #    - moe_router_logits at (6, L0): 3.0e-3 <= 4.5e-3 (native seed 101 floor)
    #    - indexer_score at (5, L3): 3.5e-3 <= 6.0e-3 (f32_pool_control floor)
    cand_pass_p, _ = _write_v3_candidate(
        tmp_path,
        "cand_floored_all",
        meta,
        cap_fn=lambda rs: [
            (s, l, o, n, t, ne, (arr * 1.0025).astype(np.float32) if (s == 8 and n == "result_norm") else arr)
            for (s, l, o, n, t, ne, arr) in rs
        ],
        dec_fn=lambda ds: [
            (
                s,
                l,
                o,
                n,
                t,
                ne,
                (arr * 1.003).astype(np.float32)
                if (s == 6 and l == 0 and n == "native_moe_logits")
                else arr,
            )
            for (s, l, o, n, t, ne, arr) in _scale_indexer(ds, 5, 1.0035)
        ],
    )
    rep_ok = cc.run_comparison(
        ref_logits, cand_pass_p, bounds=bounds, corpus_name="synth_v3", ids_file=ids_file, sensitivity_floor=sf_rt
    )
    assert rep_ok["gate"]["status"] == "PASS", cc.format_report(rep_ok)
    assert rep_ok["gate"]["floor_summary"]["floored_points"] == 3
    assert rep_ok["gate"]["floor_summary"]["f32_pool_floored_points"] == 1
    assert rep_ok["gate"]["floor_summary"]["unmeasurable_points"] == 0

    # 3. Planted bug (hc_streams_swapped) STILL fails by >= 10x under the same sensitivity floor!
    def _bug_hc_swap(recs):
        out = []
        for s, l, o, n, t, ne, arr in recs:
            if n == "l_last" and l == 19:
                mat = arr.reshape(4, -1).copy()
                mat[[0, 1]] = mat[[1, 0]]
                arr = mat.ravel()
            out.append((s, l, o, n, t, ne, arr))
        return out

    bug_p, _ = _write_v3_candidate(tmp_path, "planted_hc_floored", meta, cap_fn=_bug_hc_swap)
    v_res = vpb.verify_cases(
        ref_logits=ref_logits,
        bounds=bounds,
        cases=[
            vpb.VerifierCase("clean_floored", "PASS", cand_pass_p),
            vpb.VerifierCase("hc_streams_swapped", "FAIL", bug_p),
        ],
        corpus_name="synth_v3",
        ids_file=ids_file,
        sensitivity_floor=sf_rt,
    )
    assert v_res["all_verified"], vpb.format_verifier_report(v_res)
    assert v_res["floored_mode"] is True
