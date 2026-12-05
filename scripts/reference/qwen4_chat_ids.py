# /// script
# requires-python = ">=3.11"
# dependencies = ["transformers==5.24.0", "tiktoken==0.12.0"]
# ///
"""Official Qwen4 chat-encoder ids for a `qwen run --messages` style document.

CPU-only. Loads the model repository's own tokenizer and chat encoder from
HF_DIR (as `generate_qwen4_tokenizer_fixtures.py` does), renders the document
with a generation prompt, and prints the token count, the SHA-256 of the ids
as little-endian i32 (the digest `qwen run` reports as `prompt_sha256`) and,
with `--text`, the rendered string.

    uv run scripts/reference/qwen4_chat_ids.py HF_DIR DOC.json \
        [--effort high] [--no-thinking] [--text]

DOC.json is a message array or {"messages": [...], "tools": [...]}. A bare
`--user TEXT` document can be written as [{"role":"user","content":TEXT}].
"""

import argparse
import hashlib
import importlib.util
import json
import struct
import sys
import types
from pathlib import Path


def load_reference_module(directory):
    package = types.ModuleType("qwen4_reference")
    package.__path__ = [str(directory)]
    sys.modules[package.__name__] = package
    for name in ("encoding_qwen4", "tokenization_qwen4"):
        spec = importlib.util.spec_from_file_location(
            f"{package.__name__}.{name}", directory / f"{name}.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return sys.modules[f"{package.__name__}.tokenization_qwen4"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hf_dir", type=Path)
    parser.add_argument("doc", type=Path)
    parser.add_argument("--effort", default=None)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--text", action="store_true")
    args = parser.parse_args()

    directory = args.hf_dir.expanduser()
    module = load_reference_module(directory)
    tok = module.Qwen4Tokenizer.from_pretrained(str(directory))
    encoder = module.Qwen4ChatEncoder(tok)

    doc = json.loads(args.doc.read_text())
    if isinstance(doc, list):
        messages, tools = doc, None
    else:
        messages, tools = doc["messages"], doc.get("tools")
    options = {"add_generation_prompt": True}
    if args.effort is not None:
        options["reasoning_effort"] = args.effort
    if args.no_thinking:
        options["enable_thinking"] = False
    segments = encoder.encode(messages, tools, **options)
    ids = []
    for segment in segments:
        ids.extend(
            tok.tokenize_segment(segment.text, allow_special=segment.allow_special)
        )
    digest = hashlib.sha256(b"".join(struct.pack("<i", i) for i in ids)).hexdigest()
    print(f"tokens={len(ids)} sha256={digest}")
    if args.text:
        print("".join(s.text for s in segments))


if __name__ == "__main__":
    main()
