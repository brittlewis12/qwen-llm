# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pytest"]
# ///
"""Unit tests for compare_captures.py covering exact, float, HC-stream,
canonical QSA selection/score handling, MoE top-k canonicalization and
near-tie context, duplicate rejection, inline scores, NLL reporting,
streaming quantiles, filtered logit step sets, CLI exit codes, and strict
structural failure modes."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_captures as cc


def write_logits_file(
    path: Path, tokens: list[int], rows: np.ndarray, positions: list[int] | None = None
) -> None:
    count, vocab = rows.shape
    pos_list = list(range(count)) if positions is None else positions
    assert len(pos_list) == count
    with path.open("wb") as f:
        f.write(b"GLMREF01")
        f.write(struct.pack("<II", vocab, count))
        for i in range(count):
            f.write(struct.pack("<II", pos_list[i], tokens[i]))
            f.write(rows[i].astype("<f4").tobytes())


def write_captures_file(
    path: Path, records: list[tuple[int, int, int, str, int, tuple[int, int, int, int], np.ndarray]]
) -> None:
    with path.open("wb") as f:
        f.write(b"GLMCAP01")
        for step, layer, occ, name, gtype, ne, arr in records:
            raw_layer = 0xFFFFFFFF if layer < 0 else layer
            name_b = name.encode("utf-8")
            payload = arr.astype(cc.DTYPES[gtype]).tobytes()
            f.write(struct.pack("<IIII", step, raw_layer, occ, len(name_b)))
            f.write(name_b)
            f.write(struct.pack("<I", gtype))
            f.write(struct.pack("<4q", *ne))
            f.write(struct.pack("<q", len(payload)))
            f.write(payload)


def test_logits_metrics_and_disagreement(tmp_path: Path) -> None:
    ref_rows = np.array(
        [
            [5.0, 2.0, 1.0, 0.0],  # top1=0, margin=3.0
            [1.0, 4.0, 3.5, 0.0],  # top1=1, margin=0.5
        ],
        dtype=np.float32,
    )
    cand_rows = np.array(
        [
            [5.1, 2.0, 1.0, 0.0],  # agrees on 0
            [1.0, 3.4, 3.8, 0.0],  # disagrees: picks 2, regret=4.0-3.5=0.5
        ],
        dtype=np.float32,
    )
    ref_p = tmp_path / "ref.bin"
    cand_p = tmp_path / "cand.bin"
    write_logits_file(ref_p, [10, 20], ref_rows)
    write_logits_file(cand_p, [10, 20], cand_rows)

    res = cc.compare_logits(ref_p, cand_p)
    assert res["count"] == 2
    assert res["vocab"] == 4
    assert res["top1"]["agree"] == 1
    assert len(res["top1"]["disagreements"]) == 1
    d = res["top1"]["disagreements"][0]
    assert d["step"] == 1
    assert d["ref_top1"] == 1
    assert d["cand_top1"] == 2
    assert np.isclose(d["ref_margin"], 0.5)
    assert np.isclose(d["regret"], 0.5)
    assert np.isclose(res["row_max_abs"]["max"], 0.6)
    assert res["kl"]["max"] > 0.0


def test_captures_hc_streams_and_exact_records(tmp_path: Path) -> None:
    # Step 11 -> visible_pools = (11+1)//4 = 3 pools {0, 1, 2}; visible_cells = 12 (0..11)
    ref_hc = np.arange(16, dtype=np.float32) + 1.0
    cand_hc = ref_hc.copy()
    cand_hc[4:8] += 0.5  # perturb only stream 1

    ref_sel = np.full(16, -np.inf, dtype=np.float32)
    ref_sel[:12] = 0.0
    cand_sel = ref_sel.copy()

    ref_records = [
        (11, 0, 0, "l_last", 0, (4, 4, 1, 1), ref_hc),
        (11, -1, 0, "ple_rows", 26, (4, 1, 1, 1), np.array([11, 22, 33, 44], dtype=np.int32)),
        (11, 3, 0, "indexer_top_k", 26, (3, 1, 1, 1), np.array([2, 0, 1], dtype=np.int32)),
        (11, 3, 0, "indexer_sel", 0, (16, 1, 1, 1), ref_sel),
    ]
    cand_records = [
        (11, 0, 0, "l_last", 0, (4, 4, 1, 1), cand_hc),
        (11, -1, 0, "ple_rows", 26, (4, 1, 1, 1), np.array([11, 22, 33, 44], dtype=np.int32)),
        (11, 3, 0, "indexer_top_k", 26, (3, 1, 1, 1), np.array([1, 2, 0], dtype=np.int32)),
        (11, 3, 0, "indexer_sel", 0, (16, 1, 1, 1), cand_sel),
    ]
    ref_c = tmp_path / "ref.captures"
    cand_c = tmp_path / "cand.captures"
    write_captures_file(ref_c, ref_records)
    write_captures_file(cand_c, cand_records)

    res = cc.compare_capture_files(ref_c, cand_c)
    assert res["total_records"] == 4
    assert res["exact_record_failures"] == 0
    l_last_group = next(g for g in res["groups"] if g["name"] == "l_last")
    streams = l_last_group["hc_streams"]
    assert streams[0]["max_abs_max"] == 0.0
    assert np.isclose(streams[1]["max_abs_max"], 0.5)
    assert streams[2]["max_abs_max"] == 0.0
    assert streams[3]["max_abs_max"] == 0.0


def test_strict_failures_on_missing_or_mismatched_records(tmp_path: Path) -> None:
    ref_c = tmp_path / "ref.captures"
    cand_c = tmp_path / "cand.captures"
    write_captures_file(
        ref_c,
        [
            (0, -1, 0, "ple_rows", 26, (2, 1, 1, 1), np.array([1, 2], dtype=np.int32)),
            (0, -1, 0, "result_norm", 0, (4, 1, 1, 1), np.ones(4, dtype=np.float32)),
        ],
    )
    write_captures_file(
        cand_c,
        [(0, -1, 0, "ple_rows", 26, (2, 1, 1, 1), np.array([1, 2], dtype=np.int32))],
    )
    with pytest.raises(cc.ComparisonError, match="missing from candidate"):
        cc.compare_capture_files(ref_c, cand_c)

    write_captures_file(
        cand_c,
        [
            (0, -1, 0, "ple_rows", 26, (2, 1, 1, 1), np.array([1, 2], dtype=np.int32)),
            (0, -1, 0, "result_norm", 0, (8, 1, 1, 1), np.ones(8, dtype=np.float32)),
        ],
    )
    with pytest.raises(cc.ComparisonError, match="shape mismatch"):
        cc.compare_capture_files(ref_c, cand_c)

    write_captures_file(
        cand_c,
        [
            (0, -1, 0, "ple_rows", 26, (2, 1, 1, 1), np.array([2, 1], dtype=np.int32)),
            (0, -1, 0, "result_norm", 0, (4, 1, 1, 1), np.ones(4, dtype=np.float32)),
        ],
    )
    res = cc.compare_capture_files(ref_c, cand_c)
    assert res["exact_record_failures"] == 1


def test_filtered_logit_step_sets(tmp_path: Path) -> None:
    ref_rows = np.array([[4.0, 1.0, 0.0], [1.0, 5.0, 4.8]], dtype=np.float32)
    cand_rows = np.array([[4.0, 1.0, 0.0], [1.0, 4.7, 5.1]], dtype=np.float32)
    ref_p = tmp_path / "ref_sparse.bin"
    cand_p = tmp_path / "cand_sparse.bin"
    write_logits_file(ref_p, [10, 20], ref_rows, positions=[2051, 4096])
    write_logits_file(cand_p, [10, 20], cand_rows, positions=[2051, 4096])

    res = cc.compare_logits(ref_p, cand_p)
    assert res["positions"] == [2051, 4096]
    assert res["top1"]["disagreements"][0]["step"] == 4096
    assert res["kl"]["worst_step"] == 4096

    bad_p = tmp_path / "bad_sparse.bin"
    write_logits_file(bad_p, [10, 20], cand_rows, positions=[2051, 4097])
    with pytest.raises(cc.ComparisonError, match="step-set mismatch"):
        cc.compare_logits(ref_p, bad_p)


def test_selection_disagreement_with_ref_scores(tmp_path: Path) -> None:
    ref_c = tmp_path / "ref.captures"
    cand_c = tmp_path / "cand.captures"
    scores_c = tmp_path / "ref_scores.captures"

    # Step 15 -> 4 visible pools [0..3], k_blocks=2: ref picks {0,1}, cand picks {0,2}
    write_captures_file(
        ref_c, [(15, 3, 0, "indexer_top_k", 26, (2, 1, 1, 1), np.array([0, 1], dtype=np.int32))]
    )
    write_captures_file(
        cand_c, [(15, 3, 0, "indexer_top_k", 26, (2, 1, 1, 1), np.array([2, 0], dtype=np.int32))]
    )
    write_captures_file(
        scores_c,
        [
            (
                15,
                3,
                0,
                "indexer_score",
                0,
                (5, 1, 1, 1),
                np.array([10.0, 5.0, 4.9, 1.0, -np.inf], dtype=np.float32),
            )
        ],
    )
    res = cc.compare_capture_files(ref_c, cand_c, ref_scores_path=scores_c, k_blocks=2)
    assert res["exact_record_failures"] == 1
    assert len(res["selection_disagreements"]) == 1
    sc = res["selection_disagreements"][0]["ref_score_context"]
    assert sc["visible_pools"] == 4
    assert np.isclose(sc["ref_min_selected_score"], 5.0)
    assert np.isclose(sc["ref_max_unselected_score"], 4.9)
    assert np.isclose(sc["ref_cutoff_margin"], 0.1)
    assert np.isclose(sc["max_swap_score_gap"], 0.1)


def test_duplicate_topk_indices_rejected(tmp_path: Path) -> None:
    # Step 11 -> 3 visible pools {0, 1, 2}
    ref_c = tmp_path / "ref.captures"
    cand_c = tmp_path / "cand.captures"
    write_captures_file(
        ref_c, [(11, 3, 0, "indexer_top_k", 26, (4, 1, 1, 1), np.array([0, 1, 2, 3], dtype=np.int32))]
    )
    # Candidate has duplicate index 0 (size 4, unique 3 -> must FAIL, not silently pass!)
    write_captures_file(
        cand_c, [(11, 3, 0, "indexer_top_k", 26, (4, 1, 1, 1), np.array([0, 1, 2, 0], dtype=np.int32))]
    )
    res = cc.compare_capture_files(ref_c, cand_c)
    assert res["exact_record_failures"] == 1
    assert "duplicate" in res["per_record"][0]["validation_error"]

    # Reference duplicate must raise ComparisonError
    bad_ref = tmp_path / "bad_ref.captures"
    write_captures_file(
        bad_ref, [(11, 3, 0, "indexer_top_k", 26, (4, 1, 1, 1), np.array([0, 1, 2, 2], dtype=np.int32))]
    )
    with pytest.raises(cc.ComparisonError, match="duplicate"):
        cc.compare_capture_files(bad_ref, cand_c)


def test_visible_pool_canonicalization_padded_vs_unpadded(tmp_path: Path) -> None:
    # Step 13 -> visible_pools = 3 ({0,1,2}), visible_cells = 14 (0..13: 3 blocks + 2 tail cells)
    ref_c = tmp_path / "ref_padded.captures"
    cand_c = tmp_path / "cand_unpadded.captures"

    ref_topk = np.arange(64, dtype=np.int32)  # padded to 64 like llama.cpp
    cand_topk = np.array([2, 0, 1], dtype=np.int32)  # natural unpadded native length = 3

    ref_sel = np.full(256, -np.inf, dtype=np.float32)
    ref_sel[:14] = 0.0
    cand_sel_f32 = np.zeros(14, dtype=np.float32)  # natural unpadded native length = step + 1

    ref_score = np.full(64, -np.inf, dtype=np.float32)
    ref_score[:3] = np.array([5.0, 4.0, 3.0], dtype=np.float32)
    cand_score = np.array([5.0001, 3.9999, 3.0001], dtype=np.float32)  # natural unpadded length = 3

    write_captures_file(
        ref_c,
        [
            (13, 3, 0, "indexer_top_k", 26, (64, 1, 1, 1), ref_topk),
            (13, 3, 0, "indexer_sel", 0, (256, 1, 1, 1), ref_sel),
            (13, 3, 0, "indexer_score", 0, (64, 1, 1, 1), ref_score),
        ],
    )
    write_captures_file(
        cand_c,
        [
            (13, 3, 0, "indexer_top_k", 26, (3, 1, 1, 1), cand_topk),
            (13, 3, 0, "indexer_sel", 0, (14, 1, 1, 1), cand_sel_f32),
            (13, 3, 0, "indexer_score", 0, (3, 1, 1, 1), cand_score),
        ],
    )
    res = cc.compare_capture_files(ref_c, cand_c)
    assert res["exact_record_failures"] == 0
    score_rec = next(r for r in res["per_record"] if r["name"] == "indexer_score")
    assert score_rec["kind"] == "score"
    assert score_rec["visible_pools"] == 3
    assert np.isclose(score_rec["max_abs"], 1e-4, atol=1e-6)


def test_inline_scores_reject_nan_and_posinf(tmp_path: Path) -> None:
    ref_c = tmp_path / "ref.captures"
    bad_nan = tmp_path / "bad_nan.captures"
    bad_posinf = tmp_path / "bad_posinf.captures"
    s_ref = np.array([3.0, 2.0, -np.inf, -np.inf], dtype=np.float32)  # step 7 -> 2 visible pools
    write_captures_file(ref_c, [(7, 3, 0, "indexer_score", 0, (4, 1, 1, 1), s_ref)])
    write_captures_file(
        bad_nan,
        [(7, 3, 0, "indexer_score", 0, (4, 1, 1, 1), np.array([3.0, np.nan, -np.inf, -np.inf], dtype=np.float32))],
    )
    write_captures_file(
        bad_posinf,
        [(7, 3, 0, "indexer_score", 0, (4, 1, 1, 1), np.array([3.0, np.inf, -np.inf, -np.inf], dtype=np.float32))],
    )
    with pytest.raises(cc.ComparisonError, match="NaN or \\+inf"):
        cc.compare_capture_files(ref_c, bad_nan)
    with pytest.raises(cc.ComparisonError, match="NaN or \\+inf"):
        cc.compare_capture_files(ref_c, bad_posinf)


def test_streaming_quantiles_histogram_accuracy() -> None:
    rng = np.random.default_rng(123)
    samples = np.abs(rng.normal(0.0, 0.5, size=200_000)).astype(np.float64)
    samples[:5000] = 0.0
    # Force histogram path by declaring total > EXACT_ENTRY_LIMIT
    sq = cc._StreamingEntryQuantiles(cc.EXACT_ENTRY_LIMIT + 1)
    sq.total = samples.size
    for start in range(0, samples.size, 10_000):
        sq.update(samples[start : start + 10_000])
    q = sq.quantiles()
    for pct, key in ((50, "p50"), (95, "p95"), (99, "p99"), (99.9, "p999")):
        exact = float(np.percentile(samples, pct))
        assert abs(q[key] - exact) / max(exact, 1e-12) < 0.01
    assert np.isclose(q["max"], float(np.max(samples)))


def test_logits_nll_from_rows_and_manifest(tmp_path: Path) -> None:
    ref_rows = np.array(
        [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0],
        ],
        dtype=np.float32,
    )
    cand_rows = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0],
        ],
        dtype=np.float32,
    )
    ref_p = tmp_path / "ref.bin"
    cand_p = tmp_path / "cand.bin"
    write_logits_file(ref_p, [0, 0, 1], ref_rows)
    write_logits_file(cand_p, [0, 0, 1], cand_rows)

    res = cc.compare_logits(ref_p, cand_p)
    assert res["nll"] is not None
    assert res["nll"]["source"] == "logits"
    assert res["nll"]["ref_count"] == 2
    assert res["nll"]["cand_mean"] > res["nll"]["ref_mean"]
    assert np.isclose(res["nll"]["diff"], res["nll"]["cand_mean"] - res["nll"]["ref_mean"])

    # Sibling manifest teacher_forced_nll takes precedence (covers full corpus for filtered runs)
    Path(f"{ref_p}.manifest.json").write_text(
        json.dumps({"teacher_forced_nll": {"count": 100, "mean": 1.8345}}), encoding="utf-8"
    )
    Path(f"{cand_p}.manifest.json").write_text(
        json.dumps({"teacher_forced_nll": {"count": 100, "mean": 1.8338}}), encoding="utf-8"
    )
    res_m = cc.compare_logits(ref_p, cand_p)
    assert res_m["nll"]["source"] == "manifest"
    assert res_m["nll"]["ref_count"] == 100
    assert np.isclose(res_m["nll"]["ref_mean"], 1.8345)
    assert np.isclose(res_m["nll"]["cand_mean"], 1.8338)
    assert np.isclose(res_m["nll"]["diff"], -0.0007)


def test_moe_topk_canonicalization_and_router_near_tie(tmp_path: Path) -> None:
    ref_c = tmp_path / "ref.captures"
    cand_c = tmp_path / "cand.captures"

    # Layer 0: identical expert set in different order -> exact match
    # Layer 1: swapped expert (1 vs 2) with tiny router gap vs score diff -> near-tie
    ref_logits_l1 = np.array([10.0, 5.0, 4.9999, 1.0], dtype=np.float32)
    cand_logits_l1 = np.array([10.0, 4.99994, 4.99996, 1.0], dtype=np.float32)

    write_captures_file(
        ref_c,
        [
            (5, 0, 0, "ffn_moe_topk", 26, (2, 1, 1, 1), np.array([0, 3], dtype=np.int32)),
            (5, 1, 0, "ffn_moe_topk", 26, (2, 1, 1, 1), np.array([0, 1], dtype=np.int32)),
            (5, 1, 0, "ffn_moe_logits", 0, (4, 1, 1, 1), ref_logits_l1),
        ],
    )
    write_captures_file(
        cand_c,
        [
            (5, 0, 0, "ffn_moe_topk", 26, (2, 1, 1, 1), np.array([3, 0], dtype=np.int32)),
            (5, 1, 0, "ffn_moe_topk", 26, (2, 1, 1, 1), np.array([2, 0], dtype=np.int32)),
            (5, 1, 0, "ffn_moe_logits", 0, (4, 1, 1, 1), cand_logits_l1),
        ],
    )

    res = cc.compare_capture_files(ref_c, cand_c, n_experts=4)
    assert res["exact_record_failures"] == 1
    assert len(res["selection_disagreements"]) == 1
    sd = res["selection_disagreements"][0]
    assert sd["name"] == "ffn_moe_topk"
    assert sd["layer"] == 1
    sc = sd["ref_score_context"]
    assert sc["n_experts"] == 4
    assert np.isclose(sc["max_swap_score_gap"], 1e-4, atol=1e-6)
    assert sc["near_tie"] is True

    # Duplicate expert ID in candidate is recorded as validation_error
    dup_c = tmp_path / "dup.captures"
    write_captures_file(
        dup_c,
        [
            (5, 0, 0, "ffn_moe_topk", 26, (2, 1, 1, 1), np.array([0, 0], dtype=np.int32)),
            (5, 1, 0, "ffn_moe_topk", 26, (2, 1, 1, 1), np.array([0, 1], dtype=np.int32)),
            (5, 1, 0, "ffn_moe_logits", 0, (4, 1, 1, 1), ref_logits_l1),
        ],
    )
    res_dup = cc.compare_capture_files(ref_c, dup_c, n_experts=4)
    assert res_dup["exact_record_failures"] == 1
    assert "duplicate" in res_dup["selection_disagreements"][0]["validation_error"]


def test_cli_exit_codes_and_json_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ref_p = tmp_path / "ref.bin"
    cand_p = tmp_path / "cand.bin"
    ref_c = Path(f"{ref_p}.captures")
    cand_c = Path(f"{cand_p}.captures")
    out_json = tmp_path / "report.json"

    # Intentionally disagree on top-1 and ple_rows: reporter must still exit 0
    write_logits_file(ref_p, [0, 1], np.array([[5.0, 1.0, 0.0], [1.0, 5.0, 0.0]], dtype=np.float32))
    write_logits_file(cand_p, [0, 1], np.array([[1.0, 5.0, 0.0], [1.0, 5.0, 0.0]], dtype=np.float32))
    write_captures_file(ref_c, [(0, -1, 0, "ple_rows", 26, (2, 1, 1, 1), np.array([1, 2], dtype=np.int32))])
    write_captures_file(cand_c, [(0, -1, 0, "ple_rows", 26, (2, 1, 1, 1), np.array([2, 1], dtype=np.int32))])

    rc = cc.main([str(ref_p), str(cand_p), "--json", str(out_json)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Teacher-forced mean NLL" in out
    assert "ple_rows" in out
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["logits"]["top1"]["agree"] == 1
    assert doc["captures"]["exact_record_failures"] == 1
    assert "gate" not in doc

    # Unreadable/missing input exits nonzero (2)
    rc_missing = cc.main([str(tmp_path / "nope.bin"), str(cand_p), "--logits-only"])
    assert rc_missing == cc.EXIT_ERROR

    # Structural mismatch (vocab mismatch) exits nonzero (2)
    bad_vocab = tmp_path / "bad_vocab.bin"
    write_logits_file(bad_vocab, [0, 1], np.ones((2, 5), dtype=np.float32))
    rc_mismatch = cc.main([str(ref_p), str(bad_vocab), "--logits-only"])
    assert rc_mismatch == cc.EXIT_ERROR
