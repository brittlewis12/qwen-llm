#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy",
#     "pyyaml",
#     "httpx",
# ]
# ///
"""Verify GGUF qwen4exp tensor bytes against HF BF16 safetensors using HF modeling semantics.

Derives every expected shape mapping and transform from HF transformers'
qwen4_moe modeling code (RMSNorm +1 offsets vs RMSNormGated no-+1, linear-attn
V-head grouped->tiled reordering, -exp(A_log), shared-input concatenations,
indexer Q/K split, expert gate_up split, PLE conv squeeze and numeric shard
concatenation), dequantizes the GGUF tensors with gguf-py, and compares against
HF BF16 tensors read either from a local directory or via HTTP byte-range
requests against the safetensors resolve URLs.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import struct
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np


# Safetensors dtype string -> (numpy dtype, itemsize, is_bf16)
ST_DTYPES: dict[str, tuple[np.dtype, int, bool]] = {
    "F32": (np.dtype("<f4"), 4, False),
    "F16": (np.dtype("<f2"), 2, False),
    "BF16": (np.dtype("<u2"), 2, True),
    "I64": (np.dtype("<i8"), 8, False),
    "I32": (np.dtype("<i4"), 4, False),
    "U8": (np.dtype("u1"), 1, False),
}


def bf16_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def decode_safetensors_buffer(raw: bytes, dtype_str: str, shape: tuple[int, ...]) -> np.ndarray:
    np_dt, _, is_bf16 = ST_DTYPES[dtype_str]
    if is_bf16:
        return bf16_bytes_to_f32(raw, shape)
    return np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()


class SafetensorsSource:
    """Reads tensors or row slices from local safetensors files or HF HTTP Range requests."""

    def __init__(
        self,
        index_path: Path,
        hf_dir: Path | None,
        hf_base_url: str,
        timeout: float = 60.0,
    ) -> None:
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        self.weight_map: dict[str, str] = idx["weight_map"]
        self.hf_dir = hf_dir
        self.hf_base_url = hf_base_url.rstrip("/")
        self.timeout = timeout
        self._headers: dict[str, tuple[int, dict[str, Any]]] = {}
        self._resolved_urls: dict[str, str] = {}
        self._lock = threading.Lock()
        self._local = threading.local()
        self.bytes_fetched_http = 0
        self.bytes_read_local = 0

    def _client(self) -> httpx.Client:
        cli = getattr(self._local, "client", None)
        if cli is None:
            cli = httpx.Client(follow_redirects=True, timeout=self.timeout, http2=False)
            self._local.client = cli
        return cli

    def _local_shard_path(self, shard: str) -> Path | None:
        if self.hf_dir is None:
            return None
        p = self.hf_dir / shard
        return p if p.is_file() else None

    def _resolve_url(self, shard: str) -> str:
        with self._lock:
            url = self._resolved_urls.get(shard)
        if url is not None:
            return url
        orig = f"{self.hf_base_url}/{shard}"
        resp = self._client().head(orig)
        resp.raise_for_status()
        resolved = str(resp.url)
        with self._lock:
            self._resolved_urls[shard] = resolved
        return resolved

    def _read_range(self, shard: str, start: int, end_exclusive: int) -> bytes:
        local_path = self._local_shard_path(shard)
        n = end_exclusive - start
        if local_path is not None:
            with local_path.open("rb") as f:
                f.seek(start)
                data = f.read(n)
            if len(data) != n:
                raise RuntimeError(f"{local_path}: short read {len(data)} != {n}")
            with self._lock:
                self.bytes_read_local += n
            return data

        url = self._resolve_url(shard)
        headers = {"Range": f"bytes={start}-{end_exclusive - 1}"}
        for attempt in range(4):
            try:
                resp = self._client().get(url, headers=headers)
                if resp.status_code in (401, 403):
                    # Signed CDN URL may have expired; re-resolve once
                    with self._lock:
                        self._resolved_urls.pop(shard, None)
                    url = self._resolve_url(shard)
                    continue
                if resp.status_code != 206:
                    resp.raise_for_status()
                data = resp.content
                if len(data) != n:
                    raise RuntimeError(f"{shard} range {start}:{end_exclusive}: got {len(data)} != {n} bytes")
                with self._lock:
                    self.bytes_fetched_http += n
                return data
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"Unreachable retry failure for {shard}")

    def get_shard_header(self, shard: str) -> tuple[int, dict[str, Any]]:
        with self._lock:
            cached = self._headers.get(shard)
        if cached is not None:
            return cached
        len_bytes = self._read_range(shard, 0, 8)
        (header_len,) = struct.unpack("<Q", len_bytes)
        header_raw = self._read_range(shard, 8, 8 + header_len)
        header = json.loads(header_raw.decode("utf-8"))
        data_base = 8 + header_len
        with self._lock:
            self._headers[shard] = (data_base, header)
        return data_base, header

    def tensor_meta(self, hf_name: str) -> tuple[str, int, str, tuple[int, ...], int, int]:
        shard = self.weight_map[hf_name]
        data_base, header = self.get_shard_header(shard)
        entry = header[hf_name]
        dtype_str = entry["dtype"]
        shape = tuple(int(d) for d in entry["shape"])
        rel_start, rel_end = entry["data_offsets"]
        return shard, data_base, dtype_str, shape, int(rel_start), int(rel_end)

    def read_tensor(self, hf_name: str) -> tuple[np.ndarray, str, tuple[int, ...]]:
        shard, data_base, dtype_str, shape, rel_start, rel_end = self.tensor_meta(hf_name)
        raw = self._read_range(shard, data_base + rel_start, data_base + rel_end)
        arr = decode_safetensors_buffer(raw, dtype_str, shape)
        return arr, dtype_str, shape

    def read_leading_slices(self, hf_name: str, indices: list[int]) -> tuple[np.ndarray, str, tuple[int, ...]]:
        """Read specific slices along axis 0 without downloading the entire tensor."""
        shard, data_base, dtype_str, shape, rel_start, _ = self.tensor_meta(hf_name)
        _, itemsize, _ = ST_DTYPES[dtype_str]
        slice_shape = shape[1:]
        slice_elems = int(np.prod(slice_shape, dtype=np.int64))
        slice_bytes = slice_elems * itemsize

        # Coalesce contiguous index runs into single HTTP range requests
        sorted_unique = sorted(set(indices))
        runs: list[tuple[int, int]] = []
        for idx in sorted_unique:
            if runs and idx == runs[-1][1]:
                runs[-1] = (runs[-1][0], idx + 1)
            else:
                runs.append((idx, idx + 1))

        fetched: dict[int, np.ndarray] = {}
        for r_start, r_end in runs:
            b_start = data_base + rel_start + r_start * slice_bytes
            b_end = data_base + rel_start + r_end * slice_bytes
            raw = self._read_range(shard, b_start, b_end)
            block = decode_safetensors_buffer(raw, dtype_str, (r_end - r_start, *slice_shape))
            for off, idx in enumerate(range(r_start, r_end)):
                fetched[idx] = block[off]

        stacked = np.stack([fetched[i] for i in indices], axis=0)
        return stacked, dtype_str, shape


def reorder_v_heads(arr: np.ndarray, axis: int, num_k_heads: int, num_v_per_k: int, head_dim: int) -> np.ndarray:
    """HF grouped V order (K0_v0, K0_v1, K1_v0, ...) -> GGUF tiled order (K0_v0, K1_v0, ..., K0_v1, ...)."""
    shape = list(arr.shape)
    if axis < 0:
        axis += len(shape)
    new_shape = shape[:axis] + [num_k_heads, num_v_per_k, head_dim] + shape[axis + 1 :]
    reshaped = arr.reshape(new_shape)
    perm = list(range(len(new_shape)))
    perm[axis], perm[axis + 1] = perm[axis + 1], perm[axis]
    return np.ascontiguousarray(reshaped.transpose(perm)).reshape(shape)


def compare_arrays(hf_arr: np.ndarray, gguf_arr: np.ndarray) -> dict[str, float]:
    a = hf_arr.astype(np.float64, copy=False).ravel()
    b = gguf_arr.astype(np.float64, copy=False).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Element count mismatch: hf={hf_arr.shape} ({a.size}) vs gguf={gguf_arr.shape} ({b.size})")
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    diff = b - a
    nd = float(np.linalg.norm(diff))
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    if na == 0.0 and nb == 0.0:
        cos = 1.0
        rel = 0.0
    elif na == 0.0 or nb == 0.0:
        cos = 0.0
        rel = float("inf")
    else:
        cos = float(np.dot(a, b) / (na * nb))
        rel = nd / na
    return {"cosine": cos, "rel_err": rel, "max_abs": max_abs, "hf_norm": na, "gguf_norm": nb}


def expected_min_cosine(gguf_dtype: str) -> float:
    if gguf_dtype in ("F32", "BF16", "F16", "Q8_0"):
        return 0.999
    if gguf_dtype == "Q6_K":
        return 0.998
    if gguf_dtype == "Q5_K":
        return 0.995
    if gguf_dtype in ("Q4_K", "IQ4_NL"):
        return 0.985
    return 0.98


@dataclass
class CheckResult:
    gguf_name: str
    gguf_dtype: str
    gguf_ne: list[int]
    hf_names: list[str]
    hf_shapes: list[list[int]]
    transform: str
    cosine: float
    rel_err: float
    max_abs: float
    passed: bool
    note: str = ""


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify GGUF qwen4exp tensors against HF BF16 safetensors.")
    parser.add_argument("--hf-config", type=Path, required=True, help="Path to HF config.json")
    parser.add_argument("--hf-index", type=Path, required=True, help="Path to model.safetensors.index.json")
    parser.add_argument("--hf-dir", type=Path, default=None, help="Optional local directory with safetensors shards")
    parser.add_argument(
        "--hf-base-url",
        type=str,
        default="https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main",
        help="Base resolve URL for HTTP range requests when shards are not local",
    )
    parser.add_argument("--gguf-s1", type=Path, required=True, help="Path to GGUF shard 1")
    parser.add_argument("--gguf-s2", type=Path, required=True, help="Path to GGUF shard 2 (PLE table)")
    parser.add_argument("--gguf-py", type=Path, required=True, help="Path to gguf-py directory")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent HTTP range workers")
    parser.add_argument("--json-out", type=Path, default=None, help="Output JSON report path")
    parser.add_argument("--md-out", type=Path, default=None, help="Output Markdown table path")
    args = parser.parse_args()

    sys.path.insert(0, str(args.gguf_py))
    import gguf  # type: ignore

    cfg = json.loads(args.hf_config.read_text(encoding="utf-8"))
    tc = cfg["text_config"]
    n_layers = int(tc["num_hidden_layers"])
    layer_types: list[str] = tc["layer_types"]
    num_k_heads = int(tc["linear_num_key_heads"])
    num_v_heads = int(tc["linear_num_value_heads"])
    head_k_dim = int(tc["linear_key_head_dim"])
    head_v_dim = int(tc["linear_value_head_dim"])
    num_v_per_k = num_v_heads // num_k_heads
    q_dim = num_k_heads * head_k_dim
    k_dim = num_k_heads * head_k_dim
    idx_q_dim = int(tc["indexer_n_heads"]) * int(tc["indexer_head_dim"])
    moe_inter = int(tc["moe_intermediate_size"])

    r1 = gguf.GGUFReader(str(args.gguf_s1))
    r2 = gguf.GGUFReader(str(args.gguf_s2))
    g1 = {t.name: t for t in r1.tensors}
    g2 = {t.name: t for t in r2.tensors}

    src = SafetensorsSource(args.hf_index, args.hf_dir, args.hf_base_url)

    def dequant_full(t) -> np.ndarray:
        return gguf.quants.dequantize(t.data, t.tensor_type)

    # Build the full list of check tasks. Each task returns a CheckResult.
    tasks: list[tuple[str, Any]] = []

    def add_simple(gguf_name: str, hf_name: str, transform: str, fn):
        def run() -> CheckResult:
            t = g1[gguf_name]
            g_arr = dequant_full(t)
            hf_raw, _, hf_shape = src.read_tensor(hf_name)
            hf_arr = fn(hf_raw)
            m = compare_arrays(hf_arr, g_arr)
            thr = expected_min_cosine(t.tensor_type.name)
            return CheckResult(
                gguf_name=gguf_name,
                gguf_dtype=t.tensor_type.name,
                gguf_ne=[int(x) for x in t.shape.tolist()],
                hf_names=[hf_name],
                hf_shapes=[list(hf_shape)],
                transform=transform,
                cosine=m["cosine"],
                rel_err=m["rel_err"],
                max_abs=m["max_abs"],
                passed=m["cosine"] >= thr,
            )

        tasks.append((gguf_name, run))

    def add_norm(gguf_name: str, hf_name: str, plus_one: bool):
        def run() -> CheckResult:
            t = g1[gguf_name]
            g_arr = dequant_full(t)
            hf_raw, _, hf_shape = src.read_tensor(hf_name)
            hf_arr = (hf_raw + 1.0) if plus_one else hf_raw
            m = compare_arrays(hf_arr, g_arr)
            # Negative control: check the opposite offset convention
            alt_arr = hf_raw if plus_one else (hf_raw + 1.0)
            m_alt = compare_arrays(alt_arr, g_arr)
            thr = expected_min_cosine(t.tensor_type.name)
            note = f"alt_offset_cos={m_alt['cosine']:.4f},alt_rel={m_alt['rel_err']:.4f}"
            return CheckResult(
                gguf_name=gguf_name,
                gguf_dtype=t.tensor_type.name,
                gguf_ne=[int(x) for x in t.shape.tolist()],
                hf_names=[hf_name],
                hf_shapes=[list(hf_shape)],
                transform="x + 1.0 (Qwen4MoeTextRMSNorm)" if plus_one else "identity (Qwen4MoeTextRMSNormGated, no +1)",
                cosine=m["cosine"],
                rel_err=m["rel_err"],
                max_abs=m["max_abs"],
                passed=(m["cosine"] >= thr) and (m["rel_err"] < m_alt["rel_err"]),
                note=note,
            )

        tasks.append((gguf_name, run))

    def add_concat2(gguf_name: str, hf_a: str, hf_b: str, transform: str, fn_a, fn_b):
        def run() -> CheckResult:
            t = g1[gguf_name]
            g_arr = dequant_full(t)
            ra, _, sa = src.read_tensor(hf_a)
            rb, _, sb = src.read_tensor(hf_b)
            hf_arr = np.concatenate([fn_a(ra), fn_b(rb)], axis=0)
            m = compare_arrays(hf_arr, g_arr)
            thr = expected_min_cosine(t.tensor_type.name)
            return CheckResult(
                gguf_name=gguf_name,
                gguf_dtype=t.tensor_type.name,
                gguf_ne=[int(x) for x in t.shape.tolist()],
                hf_names=[hf_a, hf_b],
                hf_shapes=[list(sa), list(sb)],
                transform=transform,
                cosine=m["cosine"],
                rel_err=m["rel_err"],
                max_abs=m["max_abs"],
                passed=m["cosine"] >= thr,
            )

        tasks.append((gguf_name, run))

    # 1. Output HC mixer
    add_norm("output_hc_norm.weight", "model.language_model.hyper_connection_mixer.hc_norm.weight", plus_one=True)
    add_simple(
        "output_hc_down.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        "identity",
        lambda x: x,
    )
    add_simple(
        "output_hc_up.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
        "identity",
        lambda x: x,
    )

    # 2. All 40 trunk layers: ALL hc_*, ALL norms, ALL A_log/dt_bias, ALL QSA indexer tensors,
    #    and EVERY non-expert tensor in layers 0, 1, 3.
    full_layers = {0, 1, 3}
    for il in range(n_layers):
        p = f"model.language_model.layers.{il}"
        is_linear = layer_types[il] == "linear_attention"

        # All HC tensors in all 40 layers
        add_norm(f"blk.{il}.hc_attn_norm.weight", f"{p}.attn_hyper_connection.hc_norm.weight", plus_one=True)
        add_concat2(
            f"blk.{il}.hc_attn_down_inject.weight",
            f"{p}.attn_hyper_connection.input_mix_weight_down.weight",
            f"{p}.attn_hyper_connection.block_inject_weight.weight",
            "cat([down, inject], dim=0)",
            lambda x: x,
            lambda x: x,
        )
        add_simple(
            f"blk.{il}.hc_attn_up.weight",
            f"{p}.attn_hyper_connection.input_mix_weight_up.weight",
            "identity",
            lambda x: x,
        )
        add_norm(f"blk.{il}.hc_ffn_norm.weight", f"{p}.mlp_hyper_connection.hc_norm.weight", plus_one=True)
        add_concat2(
            f"blk.{il}.hc_ffn_down_inject.weight",
            f"{p}.mlp_hyper_connection.input_mix_weight_down.weight",
            f"{p}.mlp_hyper_connection.block_inject_weight.weight",
            "cat([down, inject], dim=0)",
            lambda x: x,
            lambda x: x,
        )
        add_simple(
            f"blk.{il}.hc_ffn_up.weight",
            f"{p}.mlp_hyper_connection.input_mix_weight_up.weight",
            "identity",
            lambda x: x,
        )

        if is_linear:
            # All A_log, dt_bias, ssm_norm across all 30 linear layers
            add_simple(
                f"blk.{il}.ssm_a",
                f"{p}.linear_attn.A_log",
                "-exp(A_log) + V-head reorder (16,2)->(2,16)",
                lambda x: reorder_v_heads(-np.exp(x.astype(np.float32)), 0, num_k_heads, num_v_per_k, 1),
            )
            add_simple(
                f"blk.{il}.ssm_dt.bias",
                f"{p}.linear_attn.dt_bias",
                "V-head reorder (16,2)->(2,16)",
                lambda x: reorder_v_heads(x, 0, num_k_heads, num_v_per_k, 1),
            )
            add_norm(f"blk.{il}.ssm_norm.weight", f"{p}.linear_attn.norm.weight", plus_one=False)

            if il in full_layers:
                add_concat2(
                    f"blk.{il}.attn_qkv_gate.weight",
                    f"{p}.linear_attn.in_proj_qkv.weight",
                    f"{p}.linear_attn.in_proj_z.weight",
                    "V-reorder qkv[4096:] & z (16,2,128)->(2,16,128), cat dim=0",
                    lambda x: np.concatenate(
                        [
                            x[: q_dim + k_dim],
                            reorder_v_heads(x[q_dim + k_dim :], 0, num_k_heads, num_v_per_k, head_v_dim),
                        ],
                        axis=0,
                    ),
                    lambda x: reorder_v_heads(x, 0, num_k_heads, num_v_per_k, head_v_dim),
                )
                add_concat2(
                    f"blk.{il}.ssm_beta_alpha.weight",
                    f"{p}.linear_attn.in_proj_b.weight",
                    f"{p}.linear_attn.in_proj_a.weight",
                    "V-reorder b & a (16,2,1)->(2,16,1), cat dim=0",
                    lambda x: reorder_v_heads(x, 0, num_k_heads, num_v_per_k, 1),
                    lambda x: reorder_v_heads(x, 0, num_k_heads, num_v_per_k, 1),
                )
                add_simple(
                    f"blk.{il}.ssm_conv1d.weight",
                    f"{p}.linear_attn.conv1d.weight",
                    "squeeze(1) + V-reorder [4096:] (16,2,128)->(2,16,128)",
                    lambda x: np.concatenate(
                        [
                            x.squeeze(1)[: q_dim + k_dim],
                            reorder_v_heads(x.squeeze(1)[q_dim + k_dim :], 0, num_k_heads, num_v_per_k, head_v_dim),
                        ],
                        axis=0,
                    ),
                )
                add_simple(
                    f"blk.{il}.ssm_out.weight",
                    f"{p}.linear_attn.out_proj.weight",
                    "V-reorder dim=1 (16,2,128)->(2,16,128)",
                    lambda x: reorder_v_heads(x, 1, num_k_heads, num_v_per_k, head_v_dim),
                )
        else:
            # QSA layer: all norms + all indexer tensors across all 10 QSA layers
            add_norm(f"blk.{il}.attn_q_norm.weight", f"{p}.self_attn.q_norm.weight", plus_one=True)
            add_norm(f"blk.{il}.attn_k_norm.weight", f"{p}.self_attn.k_norm.weight", plus_one=True)
            add_norm(f"blk.{il}.indexer.q_norm.weight", f"{p}.self_attn.indexer.q_layernorm.weight", plus_one=True)
            add_norm(f"blk.{il}.indexer.k_norm.weight", f"{p}.self_attn.indexer.k_layernorm.weight", plus_one=True)

            # Read index_qk_proj once and check both q_proj and k_proj
            def make_indexer_check(layer_i: int, prefix: str):
                def run() -> list[CheckResult]:
                    hf_name = f"{prefix}.self_attn.indexer.index_qk_proj.weight"
                    qk, _, hf_shape = src.read_tensor(hf_name)
                    out = []
                    for sub, slc, desc in (
                        (f"blk.{layer_i}.indexer.q_proj.weight", qk[:idx_q_dim], f"slice [:{idx_q_dim}]"),
                        (f"blk.{layer_i}.indexer.k_proj.weight", qk[idx_q_dim:], f"slice [{idx_q_dim}:]"),
                    ):
                        t = g1[sub]
                        m = compare_arrays(slc, dequant_full(t))
                        out.append(
                            CheckResult(
                                gguf_name=sub,
                                gguf_dtype=t.tensor_type.name,
                                gguf_ne=[int(x) for x in t.shape.tolist()],
                                hf_names=[hf_name],
                                hf_shapes=[list(hf_shape)],
                                transform=desc,
                                cosine=m["cosine"],
                                rel_err=m["rel_err"],
                                max_abs=m["max_abs"],
                                passed=m["cosine"] >= expected_min_cosine(t.tensor_type.name),
                            )
                        )
                    return out

                return run

            tasks.append((f"blk.{il}.indexer.qk_proj", make_indexer_check(il, p)))

            if il in full_layers:
                add_simple(f"blk.{il}.attn_q.weight", f"{p}.self_attn.q_proj.weight", "identity", lambda x: x)
                add_simple(f"blk.{il}.attn_k.weight", f"{p}.self_attn.k_proj.weight", "identity", lambda x: x)
                add_simple(f"blk.{il}.attn_v.weight", f"{p}.self_attn.v_proj.weight", "identity", lambda x: x)
                add_simple(f"blk.{il}.attn_output.weight", f"{p}.self_attn.o_proj.weight", "identity", lambda x: x)

        # PLE layer (layer 1)
        if il == 1:
            add_simple(f"blk.{il}.ple_conv1d.weight", f"{p}.ple.conv1d.weight", "squeeze(1)", lambda x: x.squeeze(1))
            add_simple(f"blk.{il}.ple_key.weight", f"{p}.ple.key_proj.weight", "identity", lambda x: x)
            add_simple(f"blk.{il}.ple_value.weight", f"{p}.ple.value_proj.weight", "identity", lambda x: x)
            add_norm(f"blk.{il}.ple_norm_key.weight", f"{p}.ple.norm_key.weight", plus_one=True)
            add_norm(f"blk.{il}.ple_norm_query.weight", f"{p}.ple.norm_query.weight", plus_one=True)
            add_norm(f"blk.{il}.ple_norm_conv.weight", f"{p}.ple.norm_conv.weight", plus_one=True)

        # MoE router + shared experts in full layers 0, 1, 3
        if il in full_layers:
            add_simple(f"blk.{il}.ffn_gate_inp.weight", f"{p}.mlp.gate.weight", "identity", lambda x: x)
            add_simple(
                f"blk.{il}.ffn_gate_inp_shexp.weight",
                f"{p}.mlp.shared_expert_gate.weight",
                "squeeze(0)",
                lambda x: x.squeeze(0),
            )
            add_simple(
                f"blk.{il}.ffn_gate_shexp.weight", f"{p}.mlp.shared_expert.gate_proj.weight", "identity", lambda x: x
            )
            add_simple(
                f"blk.{il}.ffn_up_shexp.weight", f"{p}.mlp.shared_expert.up_proj.weight", "identity", lambda x: x
            )
            add_simple(
                f"blk.{il}.ffn_down_shexp.weight", f"{p}.mlp.shared_expert.down_proj.weight", "identity", lambda x: x
            )

    # 3. Sampled experts across 4 layers (layers 0, 1, 3 = Q4_K/Q5_K; layer 39 = Q5_K/Q6_K), 3 experts each
    expert_layers = [0, 1, 3, 39]
    expert_ids = [0, 127, 255]
    for il in expert_layers:
        p = f"model.language_model.layers.{il}"

        def make_experts_check(layer_i: int, prefix: str):
            def run() -> list[CheckResult]:
                out = []
                hf_gu_name = f"{prefix}.mlp.experts.gate_up_proj"
                hf_dn_name = f"{prefix}.mlp.experts.down_proj"
                hf_gu, _, gu_shape = src.read_leading_slices(hf_gu_name, expert_ids)
                hf_dn, _, dn_shape = src.read_leading_slices(hf_dn_name, expert_ids)

                t_gate = g1[f"blk.{layer_i}.ffn_gate_exps.weight"]
                t_up = g1[f"blk.{layer_i}.ffn_up_exps.weight"]
                t_dn = g1[f"blk.{layer_i}.ffn_down_exps.weight"]

                g_gate = np.stack([gguf.quants.dequantize(t_gate.data[e], t_gate.tensor_type) for e in expert_ids])
                g_up = np.stack([gguf.quants.dequantize(t_up.data[e], t_up.tensor_type) for e in expert_ids])
                g_dn = np.stack([gguf.quants.dequantize(t_dn.data[e], t_dn.tensor_type) for e in expert_ids])

                for name, t, hf_slice, g_slice, hf_n, hf_s, tr in (
                    (
                        f"blk.{layer_i}.ffn_gate_exps.weight{expert_ids}",
                        t_gate,
                        hf_gu[:, :moe_inter, :],
                        g_gate,
                        hf_gu_name,
                        gu_shape,
                        f"experts {expert_ids}, split dim=-2 [:{moe_inter}]",
                    ),
                    (
                        f"blk.{layer_i}.ffn_up_exps.weight{expert_ids}",
                        t_up,
                        hf_gu[:, moe_inter:, :],
                        g_up,
                        hf_gu_name,
                        gu_shape,
                        f"experts {expert_ids}, split dim=-2 [{moe_inter}:]",
                    ),
                    (
                        f"blk.{layer_i}.ffn_down_exps.weight{expert_ids}",
                        t_dn,
                        hf_dn,
                        g_dn,
                        hf_dn_name,
                        dn_shape,
                        f"experts {expert_ids}, identity",
                    ),
                ):
                    m = compare_arrays(hf_slice, g_slice)
                    out.append(
                        CheckResult(
                            gguf_name=name,
                            gguf_dtype=t.tensor_type.name,
                            gguf_ne=[int(x) for x in t.shape.tolist()],
                            hf_names=[hf_n],
                            hf_shapes=[list(hf_s)],
                            transform=tr,
                            cosine=m["cosine"],
                            rel_err=m["rel_err"],
                            max_abs=m["max_abs"],
                            passed=m["cosine"] >= expected_min_cosine(t.tensor_type.name),
                        )
                    )
                return out

            return run

        tasks.append((f"blk.{il}.experts", make_experts_check(il, p)))

    # 4. Sampled rows of token_embd and output (lm_head)
    vocab_rows = [
        0, 1, 2, 13, 198, 279, 846, 8678, 24342, 74455,
        100000, 150000, 200000, 248043, 248044, 248045, 248046, 248068, 248069, 248319,
    ]
    for gguf_n, hf_n in (
        ("token_embd.weight", "model.language_model.embed_tokens.weight"),
        ("output.weight", "lm_head.weight"),
    ):
        def make_vocab_check(gn: str, hn: str):
            def run() -> CheckResult:
                t = g1[gn]
                g_rows = np.stack([gguf.quants.dequantize(t.data[r], t.tensor_type) for r in vocab_rows])
                hf_rows, _, hf_shape = src.read_leading_slices(hn, vocab_rows)
                m = compare_arrays(hf_rows, g_rows)
                return CheckResult(
                    gguf_name=f"{gn} ({len(vocab_rows)} rows)",
                    gguf_dtype=t.tensor_type.name,
                    gguf_ne=[int(x) for x in t.shape.tolist()],
                    hf_names=[hn],
                    hf_shapes=[list(hf_shape)],
                    transform=f"identity (rows {vocab_rows[:4]}..{vocab_rows[-2:]})",
                    cosine=m["cosine"],
                    rel_err=m["rel_err"],
                    max_abs=m["max_abs"],
                    passed=m["cosine"] >= expected_min_cosine(t.tensor_type.name),
                )

            return run

        tasks.append((gguf_n, make_vocab_check(gguf_n, hf_n)))

    # 5. Sampled rows of per_layer_token_embd.weight across shards 0, 1, 2, 10, 63, 127
    #    (verifies numeric shard ordering and boundary alignment)
    def check_ple_table() -> list[CheckResult]:
        t_ple = g2["per_layer_token_embd.weight"]
        n_parts = int(tc["split_ngram_parts"])
        shard_offsets: list[tuple[int, int, str]] = []
        cum = 0
        for s_idx in range(n_parts):
            hn = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s_idx}.weight"
            _, _, _, sh, _, _ = src.tensor_meta(hn)
            shard_offsets.append((cum, cum + sh[0], hn))
            cum += sh[0]

        results = []
        sample_shards = [0, 1, 2, 10, 63, 127]
        for s_idx in sample_shards:
            g_start, g_end, hn = shard_offsets[s_idx]
            local_len = g_end - g_start
            # Sample first 2 rows, middle 2 rows, and near-end 2 rows (avoiding zero-padded tail of shard 127)
            if s_idx == 127:
                # padded_vocab = 160003584, total_vocab = 160003344 -> last 240 rows are padding
                local_rows = [0, 1, 1000, 100000, local_len - 300, local_len - 250]
            else:
                local_rows = [0, 1, 1000, local_len // 2, local_len - 2, local_len - 1]
            global_rows = [g_start + r for r in local_rows]
            hf_rows, _, hf_shape = src.read_leading_slices(hn, local_rows)
            g_rows = np.stack([gguf.quants.dequantize(t_ple.data[gr], t_ple.tensor_type) for gr in global_rows])
            m = compare_arrays(hf_rows, g_rows)
            results.append(
                CheckResult(
                    gguf_name=f"per_layer_token_embd.weight[shard_{s_idx}]",
                    gguf_dtype=t_ple.tensor_type.name,
                    gguf_ne=[int(x) for x in t_ple.shape.tolist()],
                    hf_names=[hn],
                    hf_shapes=[list(hf_shape)],
                    transform=f"numeric concat dim=0, global rows [{global_rows[0]}..{global_rows[-1]}]",
                    cosine=m["cosine"],
                    rel_err=m["rel_err"],
                    max_abs=m["max_abs"],
                    passed=m["cosine"] >= expected_min_cosine(t_ple.tensor_type.name),
                    note=f"total_concat_rows={cum}",
                )
            )
        return results

    tasks.append(("per_layer_token_embd.weight", check_ple_table))

    # 6. Exact check of checkpoint int64 PLE hash buffers vs GGUF metadata
    ple_buf_checks: dict[str, Any] = {}
    for buf_key, gguf_key in (
        ("model.language_model.layers.1.ple.ple_embedding.layer_multipliers", "qwen4exp.ple.layer_multipliers"),
        ("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets", "qwen4exp.ple.head_offsets"),
        ("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes", "qwen4exp.ple.head_vocab_sizes"),
    ):
        arr, dt, sh = src.read_tensor(buf_key)
        hf_vals = [int(x) for x in arr.tolist()]
        raw_gguf = r1.fields[gguf_key].contents()
        gguf_vals = [int(x) for x in (raw_gguf.tolist() if hasattr(raw_gguf, "tolist") else raw_gguf)]
        ple_buf_checks[gguf_key] = {
            "hf_name": buf_key,
            "hf_dtype": dt,
            "hf_shape": list(sh),
            "exact_match": hf_vals == gguf_vals,
        }

    # Execute all tensor checks concurrently
    t0 = time.monotonic()
    all_results: list[CheckResult] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(fn) for _, fn in tasks]
        for fut in futs:
            res = fut.result()
            if isinstance(res, list):
                all_results.extend(res)
            else:
                all_results.append(res)
    elapsed = time.monotonic() - t0

    all_results.sort(key=lambda r: r.gguf_name)
    failures = [r for r in all_results if not r.passed]
    buf_failures = [k for k, v in ple_buf_checks.items() if not v["exact_match"]]

    # Summarize by dtype
    by_dtype: dict[str, dict[str, Any]] = {}
    for r in all_results:
        d = by_dtype.setdefault(
            r.gguf_dtype,
            {"count": 0, "passed": 0, "min_cosine": 1.0, "max_rel_err": 0.0, "worst_tensor": ""},
        )
        d["count"] += 1
        d["passed"] += int(r.passed)
        if r.cosine < d["min_cosine"]:
            d["min_cosine"] = r.cosine
            d["worst_tensor"] = r.gguf_name
        if r.rel_err > d["max_rel_err"]:
            d["max_rel_err"] = r.rel_err

    report = {
        "elapsed_seconds": round(elapsed, 2),
        "bytes_fetched_http": src.bytes_fetched_http,
        "bytes_read_local": src.bytes_read_local,
        "total_checked": len(all_results),
        "total_passed": len(all_results) - len(failures),
        "failures_count": len(failures),
        "ple_buffer_checks": ple_buf_checks,
        "summary_by_dtype": by_dtype,
        "failures": [r.__dict__ for r in failures],
        "tensors": [r.__dict__ for r in all_results],
    }

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Qwen4 Tensor Map: HF BF16 vs GGUF UD-Q4_K_XL",
            "",
            f"Checked **{len(all_results)}** tensors/slices in {elapsed:.1f}s "
            f"(HTTP fetched {src.bytes_fetched_http / 1e6:.1f} MB, local read {src.bytes_read_local / 1e6:.1f} MB). "
            f"Passed: **{len(all_results) - len(failures)}/{len(all_results)}**.",
            "",
            "## Summary by GGUF dtype",
            "",
            "| GGUF dtype | Checked | Passed | Min cosine | Max rel err | Worst tensor |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for dt, st in sorted(by_dtype.items()):
            lines.append(
                f"| `{dt}` | {st['count']} | {st['passed']} | {st['min_cosine']:.6f} | "
                f"{st['max_rel_err']:.6f} | `{st['worst_tensor']}` |"
            )
        lines.extend(
            [
                "",
                "## Per-tensor results",
                "",
                "| GGUF tensor | Dtype | GGUF ne | HF shape(s) | Transform | Cosine | Rel err | Pass |",
                "|---|---|---|---|---|---:|---:|:---:|",
            ]
        )
        for r in all_results:
            sh_str = ", ".join(str(s) for s in r.hf_shapes)
            lines.append(
                f"| `{r.gguf_name}` | `{r.gguf_dtype}` | `{r.gguf_ne}` | `{sh_str}` | "
                f"{r.transform} | {r.cosine:.6f} | {r.rel_err:.6f} | {'PASS' if r.passed else 'FAIL'} |"
            )
        args.md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        f"Checked {len(all_results)} tensors in {elapsed:.1f}s "
        f"(HTTP {src.bytes_fetched_http / 1e6:.1f} MB, local {src.bytes_read_local / 1e6:.1f} MB)"
    )
    print("PLE checkpoint int64 buffers vs GGUF KV:")
    for k, v in ple_buf_checks.items():
        print(f"  [{'OK' if v['exact_match'] else 'MISMATCH'}] {k} ({v['hf_dtype']} {v['hf_shape']})")
    print("Summary by GGUF dtype:")
    for dt, st in sorted(by_dtype.items()):
        print(
            f"  {dt:7s}: {st['passed']:3d}/{st['count']:3d} passed | "
            f"min_cos={st['min_cosine']:.6f} | max_rel={st['max_rel_err']:.6f} | worst={st['worst_tensor']}"
        )
    if failures:
        print(f"FAILURES ({len(failures)}):")
        for r in failures[:20]:
            print(f"  FAIL {r.gguf_name} ({r.gguf_dtype}): cos={r.cosine:.6f} rel={r.rel_err:.6f} {r.note}")

    return 0 if (not failures and not buf_failures) else 1


if __name__ == "__main__":
    raise SystemExit(main())
