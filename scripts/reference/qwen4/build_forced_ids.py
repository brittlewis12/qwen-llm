#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["transformers==5.24.0", "tiktoken==0.12.0"]
# ///
"""Build deterministic Qwen4 forced-token-id corpora (v2 calibration, v3 frontier).

Loads the official Qwen4 tokenizer (`tokenization_qwen4.py`, tiktoken) and chat
encoder (`encoding_qwen4.py`) directly from a hash-pinned HF_DIR (without
`AutoTokenizer(trust_remote_code=True)`, which requires `xgrammar`).

Sources are fixed, license-clean excerpts from this repository plus short
authored CJK technical prose. Every source excerpt is recorded with its exact
line range and SHA-256 hash in the sidecar JSON alongside token counts and
notable positions (`<|endoftext|>` = 248044 and its successors).

Usage:
  uv run scripts/reference/qwen4/build_forced_ids.py HF_DIR --out-dir OUT_DIR
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import tiktoken  # noqa: E402
import transformers  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
EOS_EOT_ID = 248044
EOS_EOT_TEXT = "<|endoftext|>"

TOKENIZER_HASHES = {
    "tiktoken.model": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
    "tokenization_qwen4.py": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
    "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
    "tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
}

V2_MIN_TOKENS = 512
V3_MIN_TOKENS = 4200

# Original CJK technical prose authored specifically for these corpora.
V2_CJK_ASSISTANT = (
    "该追踪缓冲区按目标位置记录每一层与各阶段的张量切片，确保在单步前向传播中"
    "可以精确对齐残差流与门控输出。日本語でも同様に、各レイヤーの出力と選択マスクを"
    "位置ごとに厳密に比較し、数値誤差の上界を事前に確定します。"
)
V2_CJK_FOLLOWUP = (
    "请简要说明在新会话边界之后，N-gram 哈希窗口为何需要重置，并列出两个关键边界条件。"
)
V3_OPENING_PROSE = (
    "Qwen4 sparse-attention and per-layer embedding calibration document.\n"
    "本文件用于测试长上下文跨稀疏注意力选择边界（2051 与 4096）时的数值一致性，"
    "并在文首设置独立的文档边界以验证 N-gram 历史重置。\n"
)

INSPECT_TRACE_TOOL = {
    "type": "function",
    "function": {
        "name": "inspect_trace_stage",
        "description": "Inspect recorded tensor metadata for a layer and phase.",
        "parameters": {
            "type": "object",
            "properties": {
                "layer": {"type": "integer", "description": "Zero-based layer index"},
                "phase": {
                    "type": "string",
                    "enum": ["LayerInput", "AttentionOutput", "LayerOutput", "PleOutput"],
                },
            },
            "required": ["layer", "phase"],
        },
    },
}

READ_DOC_TOOL = {
    "type": "function",
    "function": {
        "name": "read_doc_section",
        "description": "Read a line range from a repository documentation file.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start_line": {"type": "integer"},
                "end_line": {"type": "integer"},
            },
            "required": ["path", "start_line", "end_line"],
        },
    },
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_tokenizer_files(directory: Path) -> None:
    for name, expected in TOKENIZER_HASHES.items():
        path = directory / name
        if not path.is_file():
            raise RuntimeError(f"missing official tokenizer file: {name}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise RuntimeError(f"hash mismatch for {name}: got {digest}, expected {expected}")


def load_reference_module(directory: Path):
    """Import encoding_qwen4 and tokenization_qwen4 directly as a package."""
    package = types.ModuleType("qwen4_reference")
    package.__path__ = [str(directory)]
    sys.modules[package.__name__] = package
    for name in ("encoding_qwen4", "tokenization_qwen4"):
        spec = importlib.util.spec_from_file_location(
            f"{package.__name__}.{name}", directory / f"{name}.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return sys.modules[f"{package.__name__}.tokenization_qwen4"]


def read_repo_slice(rel_path: str, start_line: int, end_line: int) -> tuple[str, dict[str, Any]]:
    path = ROOT / rel_path
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    if start_line < 1 or end_line > len(lines) or start_line > end_line:
        raise RuntimeError(f"invalid line slice {rel_path}:{start_line}-{end_line} (len={len(lines)})")
    text = "".join(lines[start_line - 1 : end_line])
    meta = {
        "kind": "repo_file",
        "path": rel_path,
        "start_line": start_line,
        "end_line": end_line,
        "bytes": len(text.encode("utf-8")),
        "sha256": sha256_text(text),
    }
    return text, meta


def encode_chat(tok, encoder, messages, tools=None, **options) -> tuple[list[int], str]:
    segments = encoder.encode(messages, tools, **options)
    ids: list[int] = []
    for seg in segments:
        ids.extend(tok.tokenize_segment(seg.text, allow_special=seg.allow_special))
    rendered = "".join(seg.text for seg in segments)
    return ids, rendered


def build_v2(tok, encoder) -> tuple[list[int], dict[str, Any]]:
    code_excerpt, code_meta = read_repo_slice(
        "crates/qwen-llm/src/qwen4exp_composition_trace.rs", 1, 16
    )
    doc_excerpt, doc_meta = read_repo_slice("scripts/reference/glm53/README.md", 1, 9)

    session1_messages = [
        {"role": "system", "content": "You are a systems engineer verifying numerical traces."},
        {
            "role": "user",
            "content": (
                "Review this composition trace definition and explain how records are indexed:\n\n"
                f"```rust\n{code_excerpt}```"
            ),
        },
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Let me inspect layer 1 PLE output and check the oracle README format notes.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "inspect_trace_stage",
                        "arguments": {"layer": 1, "phase": "PleOutput"},
                    },
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {
                        "name": "read_doc_section",
                        "arguments": {
                            "path": "scripts/reference/glm53/README.md",
                            "start_line": 1,
                            "end_line": 9,
                        },
                    },
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": '{"layer": 1, "phase": "PleOutput", "width": 8192, "ordinal": 3}',
        },
        {
            "role": "tool",
            "tool_call_id": "call_2",
            "content": doc_excerpt,
        },
        {
            "role": "assistant",
            "reasoning_content": "Both the Rust struct and the reference README align on record layout.",
            "content": (
                f"{V2_CJK_ASSISTANT}\n\n"
                "Each `Qwen4ExpCompositionTraceRecord` addresses a contiguous `width`-float slice at "
                "`ordinal * maximum_width` inside `Qwen4ExpCompositionTraceBanks::values`, aligned "
                "against serial `n_batch = 1` reference captures."
            ),
        },
    ]

    ids1, rendered1 = encode_chat(
        tok,
        encoder,
        session1_messages,
        tools=[INSPECT_TRACE_TOOL, READ_DOC_TOOL],
        add_generation_prompt=False,
    )

    eot_ids = tok.tokenize_segment(EOS_EOT_TEXT, allow_special=True)
    if eot_ids != [EOS_EOT_ID]:
        raise RuntimeError(f"expected [{EOS_EOT_ID}] for {EOS_EOT_TEXT}, got {eot_ids}")

    session2_messages = [
        {"role": "user", "content": V2_CJK_FOLLOWUP},
    ]
    ids2, rendered2 = encode_chat(
        tok,
        encoder,
        session2_messages,
        tools=None,
        add_generation_prompt=True,
    )

    ids = ids1 + eot_ids + ids2
    if len(ids) < V2_MIN_TOKENS:
        raise RuntimeError(f"v2 has {len(ids)} tokens, below required {V2_MIN_TOKENS}")

    eot_positions = [i for i, tid in enumerate(ids) if tid == EOS_EOT_ID]
    if len(eot_positions) != 1:
        raise RuntimeError(f"v2 expected exactly one {EOS_EOT_ID} boundary, found {eot_positions}")
    eos_pos = eot_positions[0]
    if eos_pos + 2 >= len(ids):
        raise RuntimeError("v2 missing tokens after 248044 boundary")

    full_rendered = rendered1 + EOS_EOT_TEXT + rendered2
    sidecar = {
        "name": "forced-ids-v2",
        "purpose": "calibration corpus (>=512 tokens): chat turns with prose, code, CJK, tool-call markup, and one <|endoftext|> (248044) boundary",
        "token_count": len(ids),
        "ids_sha256": sha256_text(" ".join(str(x) for x in ids)),
        "rendered_sha256": sha256_text(full_rendered),
        "tokenizer": {
            "transformers": transformers.__version__,
            "tiktoken": tiktoken.__version__,
            "vocab_size": tok.vocab_size,
            "file_sha256": TOKENIZER_HASHES,
        },
        "sources": [
            code_meta,
            doc_meta,
            {
                "kind": "authored_inline",
                "name": "v2_cjk_assistant",
                "bytes": len(V2_CJK_ASSISTANT.encode("utf-8")),
                "sha256": sha256_text(V2_CJK_ASSISTANT),
            },
            {
                "kind": "authored_inline",
                "name": "v2_cjk_followup",
                "bytes": len(V2_CJK_FOLLOWUP.encode("utf-8")),
                "sha256": sha256_text(V2_CJK_FOLLOWUP),
            },
        ],
        "notable_positions": {
            "endoftext_248044": eos_pos,
            "after_endoftext_1": eos_pos + 1,
            "after_endoftext_2": eos_pos + 2,
            "endoftext_window_ids": ids[eos_pos : eos_pos + 3],
            "last_position": len(ids) - 1,
            "last_token_id": ids[-1],
        },
    }
    return ids, sidecar


def build_v3(tok) -> tuple[list[int], dict[str, Any]]:
    # Opening section before the <|endoftext|> (248044) boundary.
    opening_ids = tok.tokenize_segment(V3_OPENING_PROSE, allow_special=False)
    eot_ids = tok.tokenize_segment(EOS_EOT_TEXT, allow_special=True)
    if eot_ids != [EOS_EOT_ID]:
        raise RuntimeError(f"expected [{EOS_EOT_ID}] for {EOS_EOT_TEXT}, got {eot_ids}")

    # Long license-clean technical document built from repository docs + source.
    doc1, doc1_meta = read_repo_slice("docs/QWEN4-BRINGUP.md", 1, 128)
    doc2, doc2_meta = read_repo_slice("crates/qwen-llm/src/qwen4exp_composition_trace.rs", 1, 45)
    long_doc = doc1 + "\n\n---\n\n" + doc2
    long_ids = tok.tokenize_segment(long_doc, allow_special=False)

    ids = opening_ids + eot_ids + long_ids
    if len(ids) < V3_MIN_TOKENS:
        raise RuntimeError(f"v3 has {len(ids)} tokens, below required {V3_MIN_TOKENS}")

    eot_positions = [i for i, tid in enumerate(ids) if tid == EOS_EOT_ID]
    if len(eot_positions) != 1:
        raise RuntimeError(f"v3 expected exactly one {EOS_EOT_ID} boundary, found {eot_positions}")
    eos_pos = eot_positions[0]

    # Recommended filtered step list for v3 frontier runs:
    # 0-3, 8-10, 248044 + two after it, 2045-2060, 4090-4100, last.
    step_set = (
        set(range(0, 4))
        | set(range(8, 11))
        | {eos_pos, eos_pos + 1, eos_pos + 2}
        | set(range(2045, 2061))
        | set(range(4090, 4101))
        | {len(ids) - 1}
    )
    recommended_steps = sorted(step_set)

    full_text = V3_OPENING_PROSE + EOS_EOT_TEXT + long_doc
    sidecar = {
        "name": "forced-ids-v3",
        "purpose": "frontier corpus (>=4200 tokens): long technical document crossing QSA selection frontier (2051) and 4096, with one <|endoftext|> (248044) boundary",
        "token_count": len(ids),
        "ids_sha256": sha256_text(" ".join(str(x) for x in ids)),
        "rendered_sha256": sha256_text(full_text),
        "tokenizer": {
            "transformers": transformers.__version__,
            "tiktoken": tiktoken.__version__,
            "vocab_size": tok.vocab_size,
            "file_sha256": TOKENIZER_HASHES,
        },
        "sources": [
            {
                "kind": "authored_inline",
                "name": "v3_opening_prose",
                "bytes": len(V3_OPENING_PROSE.encode("utf-8")),
                "sha256": sha256_text(V3_OPENING_PROSE),
            },
            doc1_meta,
            doc2_meta,
        ],
        "notable_positions": {
            "endoftext_248044": eos_pos,
            "after_endoftext_1": eos_pos + 1,
            "after_endoftext_2": eos_pos + 2,
            "endoftext_window_ids": ids[eos_pos : eos_pos + 3],
            "qsa_frontier": 2051,
            "context_4096": 4096,
            "last_position": len(ids) - 1,
            "last_token_id": ids[-1],
        },
        "recommended_steps": recommended_steps,
    }
    return ids, sidecar


def write_corpus(out_dir: Path, stem: str, ids: list[int], sidecar: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_path = out_dir / f"{stem}.txt"
    json_path = out_dir / f"{stem}.json"
    txt_path.write_text(" ".join(str(x) for x in ids) + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(sidecar, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"wrote {txt_path.name} ({len(ids)} ids, 248044@{sidecar['notable_positions']['endoftext_248044']}) "
        f"and {json_path.name}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hf_dir", type=Path, help="Directory with official Qwen4 tokenizer/encoder files")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for forced-ids-v2/v3")
    args = parser.parse_args()

    hf_dir = args.hf_dir.expanduser()
    verify_tokenizer_files(hf_dir)
    module = load_reference_module(hf_dir)
    tok = module.Qwen4Tokenizer.from_pretrained(str(hf_dir))
    encoder = module.Qwen4ChatEncoder(tok)

    v2_ids, v2_meta = build_v2(tok, encoder)
    v3_ids, v3_meta = build_v3(tok)

    write_corpus(args.out_dir, "forced-ids-v2", v2_ids, v2_meta)
    write_corpus(args.out_dir, "forced-ids-v3", v3_ids, v3_meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
