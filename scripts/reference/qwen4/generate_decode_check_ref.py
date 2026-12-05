# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.2.6", "pyyaml>=5.1", "tqdm>=4.27", "requests>=2.25"]
# ///
"""Generate independent gguf-py decode-check reference outputs for Qwen4-35B-A3B.

Streams trunk layers 0..39 (excluding layer 40 MTP) from a split/single GGUF
shard containing routed expert tensors (`ffn_gate_exps`, `ffn_up_exps`,
`ffn_down_exps`) and `token_embd`, dequantizes them with `gguf-py`, computes
F64-accumulated matrix-vector products against two seeded F32 probes (dense
Gaussian and sparse large-entry) for every routed expert 0..255, and extracts
sampled dequantized `token_embd` rows.

Usage:
    uv run --no-project scripts/reference/qwen4/generate_decode_check_ref.py \\
        --gguf /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \\
        --gguf-py /path/to/llama.cpp/gguf-py \\
        --out-dir /path/to/output_dir
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

TRUNK_LAYERS = 40
EXPERTS_PER_LAYER = 256
HIDDEN_SIZE = 2048
ROUTED_INTERMEDIATE = 512
VOCAB_SIZE = 248320
LAST_ORDINARY_ID = 248043
SPECIAL_ID_START = 248044
SPECIAL_ID_END = 248319
STRIDE_STEP = 4096
RANDOM_ID_SAMPLE_COUNT = 4096

SEED_2048_DENSE = 2026120401
SEED_2048_SPARSE = 2026120402
SEED_512_DENSE = 2026120403
SEED_512_SPARSE = 2026120404
SEED_TOKEN_EMBD_IDS = 2026120405

EXPERT_CHUNK = 32


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_le_array(path: Path, arr: np.ndarray, le_dtype: str) -> str:
    raw = np.ascontiguousarray(arr, dtype=le_dtype).tobytes()
    path.write_bytes(raw)
    return sha256_bytes(raw)


def make_dense_probe(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal(dim, dtype=np.float64).astype(np.float32)


def make_sparse_probe(dim: int, seed: int) -> tuple[np.ndarray, list[int], list[float]]:
    """Build a sparse F32 probe hitting every 256-element super-block and diverse lanes."""
    rng = np.random.default_rng(seed)
    probe = np.zeros(dim, dtype=np.float32)
    n_super = dim // 256
    base_offsets = [5, 37, 73, 107, 139, 173, 209, 243]
    indices: list[int] = []
    if n_super >= 8:
        # 4 nonzeros per super-block -> 32 nonzeros across 2048 dims, shifting across lanes.
        for sb in range(n_super):
            pick = [base_offsets[(sb + j * 2) % len(base_offsets)] for j in range(4)]
            for off in sorted(pick):
                idx = sb * 256 + ((off + sb * 3) % 256)
                indices.append(idx)
    else:
        # 8 nonzeros per super-block -> 16 nonzeros across 512 dims (every 32-elem sub-block).
        for sb in range(n_super):
            for off in base_offsets:
                idx = sb * 256 + ((off + sb * 5) % 256)
                indices.append(idx)

    indices = sorted(set(indices))
    mags = rng.integers(256, 2049, size=len(indices))
    signs = rng.choice(np.array([-1, 1], dtype=np.int64), size=len(indices))
    vals = (mags * signs).astype(np.float32)
    probe[indices] = vals
    return probe, indices, [float(v) for v in vals]


def build_sampled_token_ids(vocab_size: int, seed: int) -> np.ndarray:
    ids: set[int] = {0, 1, LAST_ORDINARY_ID}
    ids.update(range(SPECIAL_ID_START, SPECIAL_ID_END + 1))
    ids.update(range(0, vocab_size, STRIDE_STEP))
    rng = np.random.default_rng(seed)
    rand_ids = rng.choice(vocab_size, size=RANDOM_ID_SAMPLE_COUNT, replace=False).tolist()
    ids.update(int(x) for x in rand_ids)
    ordered = sorted(ids)
    assert ordered[0] == 0 and ordered[-1] < vocab_size
    return np.array(ordered, dtype=np.int32)


def matvec_f64(tensor: Any, gguf_mod: Any, probes_f64: list[np.ndarray], expected_shape: tuple[int, int, int]) -> np.ndarray:
    w_f32 = gguf_mod.quants.dequantize(tensor.data, tensor.tensor_type)
    if tuple(w_f32.shape) != expected_shape:
        raise RuntimeError(
            f"Unexpected dequantized shape for {tensor.name}: got {tuple(w_f32.shape)}, expected {expected_shape}"
        )
    experts, n_out, _n_in = expected_shape
    out = np.empty((len(probes_f64), experts, n_out), dtype=np.float32)
    for start in range(0, experts, EXPERT_CHUNK):
        end = min(start + EXPERT_CHUNK, experts)
        chunk_f64 = w_f32[start:end].astype(np.float64)
        for p_idx, probe in enumerate(probes_f64):
            out[p_idx, start:end, :] = (chunk_f64 @ probe).astype(np.float32)
    del w_f32
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gguf",
        type=Path,
        default=os.environ.get("QWEN4_UD_Q4_K_XL_GGUF"),
        required=os.environ.get("QWEN4_UD_Q4_K_XL_GGUF") is None,
        help="Path to shard 1 GGUF file.",
    )
    parser.add_argument(
        "--gguf-py",
        type=Path,
        default=os.environ.get("GGUF_PY_DIR"),
        help="Optional path to gguf-py root directory to prepend to sys.path.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for reference binaries and manifest.json.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.gguf_py is not None:
        sys.path.insert(0, str(args.gguf_py))
    import gguf  # noqa: E402

    gguf_path = Path(args.gguf)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    reader = gguf.GGUFReader(str(gguf_path), "r")
    by_name = {t.name: t for t in reader.tensors}

    arch_field = reader.get_field("general.architecture")
    arch = str(arch_field.contents()) if arch_field is not None else "unknown"
    if arch != "qwen4exp":
        raise RuntimeError(f"Expected general.architecture == 'qwen4exp', got {arch!r}")

    p2048_dense = make_dense_probe(HIDDEN_SIZE, SEED_2048_DENSE)
    p2048_sparse, p2048_idx, p2048_vals = make_sparse_probe(HIDDEN_SIZE, SEED_2048_SPARSE)
    p512_dense = make_dense_probe(ROUTED_INTERMEDIATE, SEED_512_DENSE)
    p512_sparse, p512_idx, p512_vals = make_sparse_probe(ROUTED_INTERMEDIATE, SEED_512_SPARSE)

    probes_meta = {
        "gate_up_dense": {
            "seed": SEED_2048_DENSE,
            "dim": HIDDEN_SIZE,
            "file": "probe_2048_dense.f32",
            "sha256": write_le_array(out_dir / "probe_2048_dense.f32", p2048_dense, "<f4"),
        },
        "gate_up_sparse": {
            "seed": SEED_2048_SPARSE,
            "dim": HIDDEN_SIZE,
            "file": "probe_2048_sparse.f32",
            "sha256": write_le_array(out_dir / "probe_2048_sparse.f32", p2048_sparse, "<f4"),
            "nonzero_indices": p2048_idx,
            "nonzero_values": p2048_vals,
        },
        "down_dense": {
            "seed": SEED_512_DENSE,
            "dim": ROUTED_INTERMEDIATE,
            "file": "probe_512_dense.f32",
            "sha256": write_le_array(out_dir / "probe_512_dense.f32", p512_dense, "<f4"),
        },
        "down_sparse": {
            "seed": SEED_512_SPARSE,
            "dim": ROUTED_INTERMEDIATE,
            "file": "probe_512_sparse.f32",
            "sha256": write_le_array(out_dir / "probe_512_sparse.f32", p512_sparse, "<f4"),
            "nonzero_indices": p512_idx,
            "nonzero_values": p512_vals,
        },
    }

    p2048_f64 = [p2048_dense.astype(np.float64), p2048_sparse.astype(np.float64)]
    p512_f64 = [p512_dense.astype(np.float64), p512_sparse.astype(np.float64)]

    layer_specs: list[dict[str, Any]] = []
    for layer in range(TRUNK_LAYERS):
        t_layer = time.time()
        gate_t = by_name[f"blk.{layer}.ffn_gate_exps.weight"]
        up_t = by_name[f"blk.{layer}.ffn_up_exps.weight"]
        down_t = by_name[f"blk.{layer}.ffn_down_exps.weight"]

        gate_out = matvec_f64(
            gate_t, gguf, p2048_f64, (EXPERTS_PER_LAYER, ROUTED_INTERMEDIATE, HIDDEN_SIZE)
        )
        up_out = matvec_f64(
            up_t, gguf, p2048_f64, (EXPERTS_PER_LAYER, ROUTED_INTERMEDIATE, HIDDEN_SIZE)
        )
        down_out = matvec_f64(
            down_t, gguf, p512_f64, (EXPERTS_PER_LAYER, HIDDEN_SIZE, ROUTED_INTERMEDIATE)
        )

        gate_file = f"layer_{layer:02d}_gate.f32"
        up_file = f"layer_{layer:02d}_up.f32"
        down_file = f"layer_{layer:02d}_down.f32"

        layer_specs.append(
            {
                "layer": layer,
                "gate_dtype": gate_t.tensor_type.name,
                "up_dtype": up_t.tensor_type.name,
                "down_dtype": down_t.tensor_type.name,
                "gate_file": gate_file,
                "gate_sha256": write_le_array(out_dir / gate_file, gate_out, "<f4"),
                "up_file": up_file,
                "up_sha256": write_le_array(out_dir / up_file, up_out, "<f4"),
                "down_file": down_file,
                "down_sha256": write_le_array(out_dir / down_file, down_out, "<f4"),
            }
        )
        print(
            f"layer {layer:02d}: gate={gate_t.tensor_type.name} "
            f"up={up_t.tensor_type.name} down={down_t.tensor_type.name} "
            f"({time.time() - t_layer:.2f}s)",
            flush=True,
        )

    emb_t = by_name["token_embd.weight"]
    if tuple(emb_t.data.shape[:1]) != (VOCAB_SIZE,):
        raise RuntimeError(f"Unexpected token_embd.weight row count: {emb_t.data.shape}")
    sampled_ids = build_sampled_token_ids(VOCAB_SIZE, SEED_TOKEN_EMBD_IDS)
    sampled_rows = gguf.quants.dequantize(emb_t.data[sampled_ids], emb_t.tensor_type)
    if tuple(sampled_rows.shape) != (len(sampled_ids), HIDDEN_SIZE):
        raise RuntimeError(f"Unexpected token_embd dequantized shape: {sampled_rows.shape}")

    emb_meta = {
        "dtype": emb_t.tensor_type.name,
        "vocab_size": VOCAB_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "random_seed": SEED_TOKEN_EMBD_IDS,
        "random_sample_count": RANDOM_ID_SAMPLE_COUNT,
        "stride_step": STRIDE_STEP,
        "special_range": [SPECIAL_ID_START, SPECIAL_ID_END],
        "count": int(len(sampled_ids)),
        "ids_file": "token_embd_ids.i32",
        "ids_sha256": write_le_array(out_dir / "token_embd_ids.i32", sampled_ids, "<i4"),
        "rows_file": "token_embd_rows.f32",
        "rows_sha256": write_le_array(out_dir / "token_embd_rows.f32", sampled_rows, "<f4"),
    }

    manifest = {
        "schema_version": 1,
        "gguf_filename": gguf_path.name,
        "gguf_size_bytes": gguf_path.stat().st_size,
        "architecture": arch,
        "trunk_layers": TRUNK_LAYERS,
        "experts_per_layer": EXPERTS_PER_LAYER,
        "hidden_size": HIDDEN_SIZE,
        "routed_intermediate_size": ROUTED_INTERMEDIATE,
        "excluded_layers": [40],
        "probes": probes_meta,
        "layers": layer_specs,
        "token_embd": emb_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Done in {time.time() - t_start:.2f}s -> {out_dir / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
