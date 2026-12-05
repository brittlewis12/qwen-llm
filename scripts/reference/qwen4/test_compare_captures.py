# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pytest"]
# ///
"""Unit tests for compare_captures.py covering exact, float, HC-stream,
canonical QSA selection/score handling, duplicate rejection, inline scores,
streaming quantiles, filtered logit step sets, and strict failure modes."""

from __future__ import annotations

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
