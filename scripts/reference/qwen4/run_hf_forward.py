#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "transformers==5.26.0",
#     "torch",
#     "safetensors",
#     "numpy",
# ]
# ///
"""Run HF transformers Qwen4MoeForCausalLM (CPU BF16, meta+mmap) and emit oracle-compatible captures.

Loads text weights from sharded BF16 safetensors via zero-copy mmap assignment on a
meta-device model, keeping the 41 GB PLE n-gram table sharded and mmap-backed so only
touched rows become resident. Writes GLMREF01 logits, GLMCAP01 named graph captures
matching qwen4_oracle record names/shapes/dtypes, and an OUTPUT.manifest.json with
exact float64 teacher-forced mean NLL over all N-1 next-token transitions.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import resource
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from torch import nn
import transformers.models.qwen4_moe.modeling_qwen4_moe as qwen4_mod
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeForCausalLM,
    Qwen4MoeTextRotaryEmbedding,
)


def parse_step_spec(spec: str, count: int) -> list[int]:
    if not spec:
        return list(range(count))
    steps: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi or lo < 0 or hi >= count:
                raise ValueError(f"Step range {part!r} out of bounds for count={count}")
            steps.update(range(lo, hi + 1))
        else:
            s = int(part)
            if s < 0 or s >= count:
                raise ValueError(f"Step {s} out of bounds for count={count}")
            steps.add(s)
    return sorted(steps)


def check_memory_pressure() -> str:
    if sys.platform != "darwin":
        return "non-darwin"
    proc = subprocess.run(["memory_pressure"], capture_output=True, text=True, check=False)
    out = proc.stdout + proc.stderr
    free_line = next((ln.strip() for ln in out.splitlines() if "free percentage" in ln.lower()), "")
    if "critical" in out.lower() or "warn" in out.lower():
        raise RuntimeError(f"memory_pressure is not normal: {free_line or out.strip()[-200:]}")
    return free_line or "normal"


class ShardedMmapEmbedding(nn.Module):
    """Gather rows directly from 128 mmap-backed PLE safetensors shards without copying 41 GB."""

    def __init__(self, shards: list[torch.Tensor], output_dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.shards = shards
        self.output_dtype = output_dtype or shards[0].dtype
        self.offsets: list[int] = []
        cum = 0
        for s in shards:
            self.offsets.append(cum)
            cum += int(s.shape[0])
        self.total_rows = cum
        self.embed_dim = int(shards[0].shape[1])
        # Dummy 1-element weight on CPU so HF's `self.ngram_embedding.weight.device` check sees CPU.
        self.weight = nn.Parameter(torch.empty(1, 1, dtype=self.output_dtype), requires_grad=False)
        self.last_indices: torch.Tensor | None = None

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        self.last_indices = indices.detach().cpu().clone()
        flat = indices.reshape(-1).tolist()
        out = torch.empty((len(flat), self.embed_dim), dtype=self.output_dtype, device="cpu")
        for i, row_id in enumerate(flat):
            s_idx = bisect.bisect_right(self.offsets, row_id) - 1
            local_row = row_id - self.offsets[s_idx]
            out[i] = self.shards[s_idx][local_row]
        return out.reshape(*indices.shape, self.embed_dim)


class _ScopedFloat32Cast:
    """Temporarily cast a module's floating params/buffers to float32 for one forward pass, then restore mmap BF16."""

    def __init__(self, mod: nn.Module) -> None:
        self.mod = mod
        self.saved_params: list[tuple[nn.Module, str, nn.Parameter]] = []
        self.saved_buffers: list[tuple[nn.Module, str, torch.Tensor]] = []

    def enter(self, _m, _inp) -> None:
        self.saved_params.clear()
        self.saved_buffers.clear()
        for sub in self.mod.modules():
            for k, p in list(sub._parameters.items()):
                if p is not None and p.is_floating_point() and p.dtype != torch.float32:
                    self.saved_params.append((sub, k, p))
                    sub._parameters[k] = nn.Parameter(p.data.to(torch.float32), requires_grad=False)
            for k, b in list(sub._buffers.items()):
                if b is not None and b.is_floating_point() and b.dtype != torch.float32:
                    self.saved_buffers.append((sub, k, b))
                    sub._buffers[k] = b.to(torch.float32)

    def exit(self, _m, _inp, _out) -> None:
        for sub, k, p in self.saved_params:
            sub._parameters[k] = p
        for sub, k, b in self.saved_buffers:
            sub._buffers[k] = b
        self.saved_params.clear()
        self.saved_buffers.clear()


def load_mmap_model(
    config_path: Path,
    bf16_dir: Path,
    attn_implementation: str = "eager",
    compute_dtype: str = "bf16",
) -> tuple[Qwen4MoeForCausalLM, list[Any], ShardedMmapEmbedding]:
    cfg = Qwen4MoeConfig.from_json_file(str(config_path))
    tc = cfg.text_config
    tc._attn_implementation = attn_implementation

    index_path = bf16_dir / "model.safetensors.index.json"
    weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]

    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(tc)

    handles: dict[str, Any] = {}

    def get_tensor(shard: str, key: str) -> torch.Tensor:
        h = handles.get(shard)
        if h is None:
            h = safe_open(str(bf16_dir / shard), framework="pt", device="cpu")
            handles[shard] = h
        return h.get_tensor(key)

    sd: dict[str, torch.Tensor] = {}
    ple_shard_specs: dict[int, tuple[str, str]] = {}
    for ckpt_key, shard in weight_map.items():
        if ckpt_key.startswith("mtp.") or ckpt_key.startswith("model.visual."):
            continue
        if ".ngram_embedding.shard_" in ckpt_key:
            s_idx = int(ckpt_key.rpartition(".shard_")[2].partition(".")[0])
            ple_shard_specs[s_idx] = (shard, ckpt_key)
            continue
        model_key = (
            ckpt_key.replace("model.language_model.", "model.", 1)
            if ckpt_key.startswith("model.language_model.")
            else ckpt_key
        )
        sd[model_key] = get_tensor(shard, ckpt_key)

    res = model.load_state_dict(sd, strict=False, assign=True)
    expected_missing = ["model.layers.1.ple.ple_embedding.ngram_embedding.weight"]
    if res.missing_keys != expected_missing or res.unexpected_keys:
        raise RuntimeError(
            f"Unexpected state_dict mismatch: missing={res.missing_keys}, unexpected={res.unexpected_keys}"
        )

    # Materialize non-persistent rotary inv_freq buffers on CPU.
    inv_freq, attn_scaling = Qwen4MoeTextRotaryEmbedding.compute_default_rope_parameters(tc)
    model.model.rotary_emb.inv_freq = nn.Buffer(inv_freq, persistent=False)
    model.model.rotary_emb.original_inv_freq = nn.Buffer(inv_freq.clone(), persistent=False)
    model.model.rotary_emb.attention_scaling = attn_scaling

    # Replace the 41 GB meta nn.Embedding with a zero-copy sharded mmap gather module.
    n_parts = int(tc.split_ngram_parts)
    if len(ple_shard_specs) != n_parts:
        raise RuntimeError(f"Expected {n_parts} PLE shards, found {len(ple_shard_specs)}")
    ple_tensors = [get_tensor(*ple_shard_specs[i]) for i in range(n_parts)]
    out_dt = torch.float32 if compute_dtype == "fp32" else None
    sharded_ple = ShardedMmapEmbedding(ple_tensors, output_dtype=out_dt)
    ple_layer_idx = tc.ple_layer_ids[0] - 1
    model.model.layers[ple_layer_idx].ple.ple_embedding.ngram_embedding = sharded_ple

    # Verify zero remaining meta parameters or buffers.
    for name, p in model.named_parameters():
        if p.device.type != "cpu":
            raise RuntimeError(f"Parameter {name} still on {p.device}")
    for name, b in model.named_buffers():
        if b.device.type != "cpu":
            raise RuntimeError(f"Buffer {name} still on {b.device}")

    model.eval()
    return model, list(handles.values()), sharded_ple


class GLMCapWriter:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = path.open("wb")
        self.f.write(b"GLMCAP01")
        self.per_name: dict[str, int] = {}

    def write_record(
        self,
        step: int,
        layer: int,
        name: str,
        ggml_type: int,
        ne: tuple[int, int, int, int],
        arr: np.ndarray,
        occurrence: int = 0,
    ) -> None:
        raw_layer = 0xFFFFFFFF if layer < 0 else int(layer)
        name_b = name.encode("utf-8")
        if ggml_type == 0:
            buf = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        elif ggml_type == 26:
            buf = np.ascontiguousarray(arr, dtype="<i4").tobytes()
        else:
            raise ValueError(f"Unsupported ggml_type {ggml_type}")
        expected_n = int(ne[0] * ne[1] * ne[2] * ne[3]) * 4
        if len(buf) != expected_n:
            raise ValueError(f"{name} step={step} layer={layer}: payload {len(buf)} != expected {expected_n} for {ne}")
        self.f.write(struct.pack("<IIII", int(step), raw_layer, int(occurrence), len(name_b)))
        self.f.write(name_b)
        self.f.write(struct.pack("<I", int(ggml_type)))
        self.f.write(struct.pack("<4q", *ne))
        self.f.write(struct.pack("<q", len(buf)))
        self.f.write(buf)
        self.per_name[name] = self.per_name.get(name, 0) + 1

    def close(self) -> None:
        self.f.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run HF Qwen4 BF16 CPU forward and emit GLMREF01/GLMCAP01.")
    parser.add_argument("--hf-config", type=Path, required=True, help="Path to HF config.json")
    parser.add_argument("--bf16-dir", type=Path, required=True, help="Path to HF BF16 safetensors directory")
    parser.add_argument("--tokens-file", type=Path, required=True, help="Whitespace-separated token IDs file")
    parser.add_argument("--output", type=Path, required=True, help="Output GLMREF01 logits file path")
    parser.add_argument("--steps", type=str, default="", help="Capture step spec (default: all steps)")
    parser.add_argument("--logit-steps", type=str, default="", help="Logit step spec (default: all steps)")
    parser.add_argument(
        "--l-last-layers",
        type=str,
        default="all",
        choices=("default", "all"),
        help="Layers for l_last captures: default (0,1,3,19,39) or all (0..39)",
    )
    parser.add_argument("--threads", type=int, default=0, help="PyTorch intra-op threads (0 = PyTorch default)")
    parser.add_argument(
        "--compute-dtype",
        type=str,
        default="bf16",
        choices=("bf16", "fp32"),
        help="Compute dtype: bf16 (native BF16) or fp32 (cast BF16 weights per-layer to FP32)",
    )
    parser.add_argument("--lm-head-chunk", type=int, default=64, help="Chunk size for lm_head projection")
    parser.add_argument("--skip-mem-check", action="store_true", help="Skip macOS memory_pressure check")
    args = parser.parse_args()

    mem_status = "skipped" if args.skip_mem_check else check_memory_pressure()
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    token_ids = [int(x) for x in args.tokens_file.read_text(encoding="utf-8").split()]
    seq_len = len(token_ids)
    cap_steps = parse_step_spec(args.steps, seq_len)
    logit_steps = parse_step_spec(args.logit_steps, seq_len)
    logit_step_set = set(logit_steps)

    print(
        f"[hf] tokens={seq_len}, cap_steps={len(cap_steps)}, logit_steps={len(logit_steps)}, "
        f"threads={torch.get_num_threads()}, mem={mem_status}",
        flush=True,
    )

    t_load0 = time.monotonic()
    model, _handles, sharded_ple = load_mmap_model(
        args.hf_config, args.bf16_dir, attn_implementation="eager", compute_dtype=args.compute_dtype
    )
    t_load = time.monotonic() - t_load0
    tc = model.config
    n_layers = int(tc.num_hidden_layers)
    n_embd = int(tc.hidden_size)
    hc = int(tc.hc_count)
    ple_layer_idx = tc.ple_layer_ids[0] - 1
    compress_ratio = int(tc.indexer_compress_ratio)
    k_blocks = int(tc.indexer_budget) // compress_ratio
    l_last_layers = (
        sorted({0, 1, 3, n_layers // 2 - 1, n_layers - 1}) if args.l_last_layers == "default" else list(range(n_layers))
    )
    l_last_set = set(l_last_layers)

    rss_load_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    print(f"[hf] loaded meta+mmap in {t_load:.2f}s (peak RSS {rss_load_mb:.1f} MB)", flush=True)

    cap_path = Path(str(args.output) + ".captures")
    cap_writer = GLMCapWriter(cap_path)

    # Buffers for PLE intermediates at the captured steps
    ple_cache: dict[str, torch.Tensor] = {}
    active_indexer_layer = [-1]
    hooks: list[Any] = []

    ple_mod = model.model.layers[ple_layer_idx].ple

    def on_ple_embd(_m, _inp, out):
        idx_t = sharded_ple.last_indices  # (1, T, 16)
        assert idx_t is not None
        out_f32 = out[0].detach().to(torch.float32).cpu().numpy()
        idx_i32 = idx_t[0].numpy().astype(np.int32)
        for s in cap_steps:
            cap_writer.write_record(s, -1, "ple_rows", 26, (idx_i32.shape[1], 1, 1, 1), idx_i32[s])
            cap_writer.write_record(s, -1, "ple_embd", 0, (out_f32.shape[1], 1, 1, 1), out_f32[s])

    def on_ple_norm_key(_m, _inp, out):
        ple_cache["key_normed"] = out[0, cap_steps].detach().clone()

    def on_ple_norm_query(_m, _inp, out):
        ple_cache["query_normed"] = out[0, cap_steps].detach().clone()

    def on_ple_norm_conv_pre(_m, inp):
        gv = inp[0][0, cap_steps].detach().to(torch.float32).cpu().numpy()  # (len(cap_steps), hc*n_embd)
        kn = ple_cache.pop("key_normed").unflatten(-1, (hc, n_embd))
        qn = ple_cache.pop("query_normed").unflatten(-1, (hc, n_embd))
        g = (kn * qn).sum(dim=-1, keepdim=True) / math.sqrt(n_embd)
        g = g.abs().clamp_min(1e-6).sqrt() * g.sign()
        pg = torch.sigmoid(g).to(torch.float32).cpu().numpy()  # (len(cap_steps), hc, 1)
        for i, s in enumerate(cap_steps):
            cap_writer.write_record(s, ple_layer_idx, "ple_gate", 0, (1, hc, 1, 1), pg[i])
            cap_writer.write_record(
                s, ple_layer_idx, "ple_gated_value", 0, (n_embd, hc, 1, 1), gv[i].reshape(hc, n_embd)
            )

    orig_short_conv = ple_mod._short_conv

    def wrapped_short_conv(hidden_states, cache, **kwargs):
        out = orig_short_conv(hidden_states, cache, **kwargs)
        co = out[0, cap_steps].detach().to(torch.float32).cpu().numpy()
        for i, s in enumerate(cap_steps):
            cap_writer.write_record(
                s, ple_layer_idx, "ple_conv_out", 0, (n_embd, hc, 1, 1), co[i].reshape(hc, n_embd)
            )
        return out

    ple_mod._short_conv = wrapped_short_conv  # type: ignore[method-assign]
    hooks.append(ple_mod.ple_embedding.register_forward_hook(on_ple_embd))
    hooks.append(ple_mod.norm_key.register_forward_hook(on_ple_norm_key))
    hooks.append(ple_mod.norm_query.register_forward_hook(on_ple_norm_query))
    hooks.append(ple_mod.norm_conv.register_forward_pre_hook(on_ple_norm_conv_pre))

    # Wrap select_compression_indices so we capture exact HF scores & selections unmodified.
    orig_select_compression_indices = qwen4_mod.select_compression_indices

    def wrapped_select_compression_indices(scores, attention_mask, budget, group_size, include_tail=True):
        indices = orig_select_compression_indices(
            scores, attention_mask, budget, group_size, include_tail=include_tail
        )
        il = active_indexer_layer[0]
        if il >= 0:
            sc_cpu = scores[0].detach().to(torch.float32).cpu().numpy()  # (seq_len, n_groups)
            idx_cpu = indices[0].detach().to(torch.int64).cpu().numpy()  # (seq_len, budget + group_size - 1)
            for s in cap_steps:
                n_vis = (s + 1) // compress_ratio
                if n_vis == 0:
                    cap_writer.write_record(
                        s, il, "indexer_score", 0, (1, 1, 1, 1), np.array([-np.inf], dtype=np.float32)
                    )
                    cap_writer.write_record(
                        s, il, "indexer_top_k", 26, (1, 1, 1, 1), np.array([0], dtype=np.int32)
                    )
                else:
                    row_scores = sc_cpu[s, :n_vis].astype(np.float32)
                    cap_writer.write_record(s, il, "indexer_score", 0, (n_vis, 1, 1, 1), row_scores)
                    exp_k = min(n_vis, k_blocks)
                    block_cells = idx_cpu[s, : exp_k * compress_ratio].reshape(exp_k, compress_ratio)
                    if np.any(block_cells < 0):
                        raise RuntimeError(f"Unexpected negative block cell in HF topk at step={s}, layer={il}")
                    blocks = (block_cells[:, 0] // compress_ratio).astype(np.int32)
                    cap_writer.write_record(s, il, "indexer_top_k", 26, (exp_k, 1, 1, 1), blocks)

                # Build canonical 0.0 / -inf selection mask over [0, s] directly from HF's returned cell indices.
                sel_mask = np.full((s + 1,), -np.inf, dtype=np.float32)
                valid_cells = idx_cpu[s][idx_cpu[s] >= 0]
                sel_mask[valid_cells] = 0.0
                cap_writer.write_record(s, il, "indexer_sel", 0, (s + 1, 1, 1, 1), sel_mask)
        return indices

    qwen4_mod.select_compression_indices = wrapped_select_compression_indices

    t_fwd0 = time.monotonic()
    if args.compute_dtype == "fp32":
        # Cast gathered token embeddings to FP32 without copying the 1 GB embedding table.
        hooks.append(model.model.embed_tokens.register_forward_hook(lambda _m, _i, o: o.to(torch.float32)))
        hc_cast = _ScopedFloat32Cast(model.model.hyper_connection_mixer)
        hooks.append(model.model.hyper_connection_mixer.register_forward_pre_hook(hc_cast.enter))
        hooks.append(model.model.hyper_connection_mixer.register_forward_hook(hc_cast.exit))

    for il, layer in enumerate(model.model.layers):
        if args.compute_dtype == "fp32":
            lcast = _ScopedFloat32Cast(layer)
            hooks.append(layer.register_forward_pre_hook(lcast.enter))
            hooks.append(layer.register_forward_hook(lcast.exit))
        if getattr(layer, "self_attn", None) is not None:
            def make_idx_pre(layer_i: int):
                def _pre(_m, _inp):
                    active_indexer_layer[0] = layer_i
                return _pre

            def _idx_post(_m, _inp, _out):
                active_indexer_layer[0] = -1

            hooks.append(layer.self_attn.indexer.register_forward_pre_hook(make_idx_pre(il)))
            hooks.append(layer.self_attn.indexer.register_forward_hook(_idx_post))

        def make_layer_hook(layer_i: int):
            def _post(_m, _inp, out):
                if layer_i in l_last_set:
                    arr = out[0, cap_steps].detach().to(torch.float32).cpu().numpy()
                    for i, s in enumerate(cap_steps):
                        cap_writer.write_record(
                            s, layer_i, "l_last", 0, (n_embd, hc, 1, 1), arr[i].reshape(hc, n_embd)
                        )
                elapsed = time.monotonic() - t_fwd0
                rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)
                if layer_i in (0, 1, 3, 9, 19, 29, 39):
                    print(f"[hf] layer {layer_i:2d}/{n_layers - 1} done in {elapsed:6.1f}s (peak RSS {rss_gb:.1f} GB)", flush=True)

            return _post

        hooks.append(layer.register_forward_hook(make_layer_hook(il)))

    def on_result_norm(_m, _inp, out):
        arr = out[0, cap_steps].detach().to(torch.float32).cpu().numpy()
        for i, s in enumerate(cap_steps):
            cap_writer.write_record(s, -1, "result_norm", 0, (n_embd, 1, 1, 1), arr[i])

    hooks.append(model.model.hyper_connection_mixer.register_forward_hook(on_result_norm))

    input_ids = torch.tensor([token_ids], dtype=torch.long, device="cpu")
    try:
        with torch.no_grad():
            outputs = model.model(input_ids=input_ids, use_cache=False)
            last_hidden = outputs.last_hidden_state[0]  # (seq_len, n_embd), BF16
    finally:
        for h in hooks:
            h.remove()
        ple_mod._short_conv = orig_short_conv  # type: ignore[method-assign]
        qwen4_mod.select_compression_indices = orig_select_compression_indices
        cap_writer.close()

    t_trunk = time.monotonic() - t_fwd0
    print(f"[hf] trunk forward finished in {t_trunk:.1f}s; projecting lm_head in chunks of {args.lm_head_chunk}...", flush=True)

    vocab_size = int(tc.vocab_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    nll_sum = 0.0
    nll_count = 0
    written_logits = 0

    t_lm0 = time.monotonic()
    lm_w = model.lm_head.weight.to(torch.float32) if args.compute_dtype == "fp32" else model.lm_head.weight
    with args.output.open("wb") as f_out, torch.no_grad():
        f_out.write(b"GLMREF01")
        f_out.write(struct.pack("<II", vocab_size, len(logit_steps)))
        for start in range(0, seq_len, args.lm_head_chunk):
            end = min(seq_len, start + args.lm_head_chunk)
            chunk_logits = torch.nn.functional.linear(last_hidden[start:end], lm_w).to(torch.float32).cpu().numpy()
            for off in range(end - start):
                pos = start + off
                row = chunk_logits[off]
                if not np.all(np.isfinite(row)):
                    raise RuntimeError(f"Non-finite HF logits at step {pos}")
                if pos + 1 < seq_len:
                    r64 = row.astype(np.float64)
                    m = float(np.max(r64))
                    log_z = m + math.log(float(np.sum(np.exp(r64 - m))))
                    nll_sum += log_z - float(r64[token_ids[pos + 1]])
                    nll_count += 1
                if pos in logit_step_set:
                    f_out.write(struct.pack("<II", pos, token_ids[pos]))
                    f_out.write(np.ascontiguousarray(row, dtype="<f4").tobytes())
                    written_logits += 1

    t_lm = time.monotonic() - t_lm0
    t_total = time.monotonic() - t_fwd0
    peak_rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)
    mean_nll = nll_sum / nll_count if nll_count > 0 else float("nan")

    manifest = {
        "engine": f"hf-transformers-5.26.0-cpu-{args.compute_dtype}",
        "compute_dtype": args.compute_dtype,
        "attn_implementation": "eager",
        "vocab": vocab_size,
        "token_count": seq_len,
        "capture_steps": cap_steps,
        "logit_steps": logit_steps,
        "l_last_layers": l_last_layers,
        "capture_records": cap_writer.per_name,
        "teacher_forced_nll": {"count": nll_count, "mean": mean_nll},
        "timing_seconds": {
            "load": round(t_load, 2),
            "trunk": round(t_trunk, 2),
            "lm_head": round(t_lm, 2),
            "total_forward": round(t_total, 2),
        },
        "peak_rss_gb": round(peak_rss_gb, 2),
    }
    manifest_path = Path(str(args.output) + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"[hf] done in {t_total:.1f}s (lm_head {t_lm:.1f}s), wrote {written_logits} logit rows, "
        f"teacher_forced_mean_nll={mean_nll:.8f} (count={nll_count}), peak_rss={peak_rss_gb:.2f} GB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
