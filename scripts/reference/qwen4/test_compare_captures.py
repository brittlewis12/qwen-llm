# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pytest"]
# ///
"""Unit tests for compare_captures.py covering exact, float, HC-stream,
selection-mask, unordered-set, logit metrics, and strict failure modes."""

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
    # l_last: ggml [width=4, hc=4, 1, 1] -> stream s is [s*4 : (s+1)*4]
    ref_hc = np.arange(16, dtype=np.float32) + 1.0
    cand_hc = ref_hc.copy()
    cand_hc[4:8] += 0.5  # perturb only stream 1

    ref_sel = np.array([0.0, 0.0, -np.inf, 0.0], dtype=np.float32)
    cand_sel = np.array([0.0, 0.0, -np.inf, 0.0], dtype=np.float32)

    ref_records = [
        (0, 0, 0, "l_last", 0, (4, 4, 1, 1), ref_hc),
        (0, -1, 0, "ple_rows", 26, (4, 1, 1, 1), np.array([11, 22, 33, 44], dtype=np.int32)),
        (0, 3, 0, "indexer_top_k", 26, (3, 1, 1, 1), np.array([2, 0, 1], dtype=np.int32)),
        (0, 3, 0, "indexer_sel", 0, (4, 1, 1, 1), ref_sel),
    ]
    cand_records = [
        (0, 0, 0, "l_last", 0, (4, 4, 1, 1), cand_hc),
        (0, -1, 0, "ple_rows", 26, (4, 1, 1, 1), np.array([11, 22, 33, 44], dtype=np.int32)),
        # Unordered permutation of indexer_top_k must still match exactly
        (0, 3, 0, "indexer_top_k", 26, (3, 1, 1, 1), np.array([1, 2, 0], dtype=np.int32)),
        (0, 3, 0, "indexer_sel", 0, (4, 1, 1, 1), cand_sel),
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
    # Missing result_norm
    write_captures_file(
        cand_c,
        [(0, -1, 0, "ple_rows", 26, (2, 1, 1, 1), np.array([1, 2], dtype=np.int32))],
    )
    with pytest.raises(cc.ComparisonError, match="missing from candidate"):
        cc.compare_capture_files(ref_c, cand_c)

    # Shape mismatch
    write_captures_file(
        cand_c,
        [
            (0, -1, 0, "ple_rows", 26, (2, 1, 1, 1), np.array([1, 2], dtype=np.int32)),
            (0, -1, 0, "result_norm", 0, (8, 1, 1, 1), np.ones(8, dtype=np.float32)),
        ],
    )
    with pytest.raises(cc.ComparisonError, match="shape mismatch"):
        cc.compare_capture_files(ref_c, cand_c)

    # Ordered int mismatch is detected (ple_rows order matters!)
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

    # Mismatched step set must fail strictly
    bad_p = tmp_path / "bad_sparse.bin"
    write_logits_file(bad_p, [10, 20], cand_rows, positions=[2051, 4097])
    with pytest.raises(cc.ComparisonError, match="step-set mismatch"):
        cc.compare_logits(ref_p, bad_p)


def test_selection_disagreement_with_ref_scores(tmp_path: Path) -> None:
    ref_c = tmp_path / "ref.captures"
    cand_c = tmp_path / "cand.captures"
    scores_c = tmp_path / "ref_scores.captures"

    # 4 visible pools with scores [10.0, 5.0, 4.9, 1.0], selecting top 2: ref picks {0, 1}, cand picks {0, 2}
    write_captures_file(
        ref_c, [(2051, 3, 0, "indexer_top_k", 26, (2, 1, 1, 1), np.array([0, 1], dtype=np.int32))]
    )
    write_captures_file(
        cand_c, [(2051, 3, 0, "indexer_top_k", 26, (2, 1, 1, 1), np.array([2, 0], dtype=np.int32))]
    )
    write_captures_file(
        scores_c,
        [
            (
                2051,
                3,
                0,
                "indexer_score",
                0,
                (5, 1, 1, 1),
                np.array([10.0, 5.0, 4.9, 1.0, -np.inf], dtype=np.float32),
            )
        ],
    )
    res = cc.compare_capture_files(ref_c, cand_c, ref_scores_path=scores_c)
    assert res["exact_record_failures"] == 1
    assert len(res["selection_disagreements"]) == 1
    sc = res["selection_disagreements"][0]["ref_score_context"]
    assert sc["visible_pools"] == 4
    assert np.isclose(sc["ref_min_selected_score"], 5.0)
    assert np.isclose(sc["ref_max_unselected_score"], 4.9)
    assert np.isclose(sc["ref_cutoff_margin"], 0.1)
    assert np.isclose(sc["max_swap_score_gap"], 0.1)

