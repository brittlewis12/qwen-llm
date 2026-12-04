# /// script
# requires-python = ">=3.11"
# dependencies = ["transformers==5.24.0", "tiktoken==0.12.0"]
# ///
"""Generate Qwen4 tokenizer and chat-encoding fixtures from the official reference.

CPU-only. Reads the Qwen4 model repository's hash-pinned tokenizer files from
HF_DIR (no weights) and runs its own tokenizer (`tokenization_qwen4.py`,
tiktoken) and chat encoder (`encoding_qwen4.py`). The Jinja template under
`tokenizer-compat/` is not the reference: it renders the same text but does
not reproduce the token ids, because the reference tokenizes protocol
scaffolding with special tokens recognized and all message data without.

    uv run scripts/reference/generate_qwen4_tokenizer_fixtures.py HF_DIR

Each tokenizer case records the reference ids for data (`allow_special`
false), the ids with special tokens recognized when they differ, tiktoken's own
pre-tokenizer pieces for short texts, and, when they differ, the ids from the
compat `tokenizer.json` (added tokens removed, so only ordinary BPE is
compared) with and without `ignore_merges`. Every one of the 276 special slots
is recorded in both modes. Each chat case records the encoder's segments with
their `allow_special` flags, the rendered text and the reference ids.

The generator also checks a finite certificate that merge-list BPE with the
whole-piece lookup equals tiktoken's rank merging on any pre-token, and fails
if it does not hold: merge products are unique and listed in increasing
tiktoken rank, and rank-merging every ordinary token from its bytes either
ends with its listed parent pair or cannot form it (then whole-piece lookup is
the only way to emit it). Until a span merges, merges outside it cannot cross
its boundaries, so its internal merge order is its standalone order.
"""

import argparse
import hashlib
import json
import os
import importlib.util
import sys
import types
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import tiktoken  # noqa: E402
import tokenizers  # noqa: E402
import transformers  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_glm4_tokenizer_fixtures import TEXTS as SHARED_TEXTS  # noqa: E402
from generate_glm4_tokenizer_fixtures import generated_texts  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "crates/qwen-llm/tests/fixtures/qwen4_tokenizer_ref.json"
HF_REPOSITORY = "Qwen/Qwen4-35B-A3B"
HF_REVISION = "849378c8db0d4537b7c6731738147378729d8920"
SPECIAL_SLOTS = range(248044, 248320)
PIECE_PROBE_MAX_BYTES = 96
HASHES = {
    "tiktoken.model": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
    "tokenization_qwen4.py": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
    "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
    "tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
    "tokenizer-compat/tokenizer.json": "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
}

# Qwen4-specific data texts. Special-looking strings must stay ordinary text
# when they are data; the shared list covers the pre-tokenizer traps.
QWEN4_TEXTS = [
    "Write a Python function to merge two sorted linked lists. <think>",
    "<think>reasoning</think>answer",
    " <think>\n</think>\n\n",
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
    "<|endoftext|><|im_end|><|reserved_token_248300|>",
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
    "<tool_response>ok</tool_response><|vision_start|><|image_pad|><|vision_end|>",
    "Reasoning effort is set to high.",
    "Reasoning effort is set to xhigh.",
    "3.14159 2026-12-04 100000000 -0.5e-12 1,234,567",
    "75001",
    '{"location": "San Francisco, CA", "unit": "celsius", "days": [1, 2, 3]}',
    "\u00a0\u00a0indent\u3000ideographic",
    # The GGUF spells reserved slots [PADnnnnnn]; that text is ordinary.
    "[PAD248300]",
    # Splitter probes: tiktoken's Unicode tables differ from Python `regex`
    # (U+16EA0), long-s folding in contractions, marks, CRLF, trailing space.
    "a\U00016ea0a",
    "'\u017fea it'\u017f",
    "e\u0301\u0301! x\u0308",
    "x \r\n\r\n  y  \n",
    "a \t\n \n",
]


def tiktoken_pieces(pat_str, text):
    """tiktoken's own pre-token split, through a vocabulary of every substring.

    Each piece is then a whole vocabulary entry and encodes to one id. Python's
    `regex` is not used because its Unicode tables differ from tiktoken's.
    """
    data = text.encode("utf-8")
    if len(data) > PIECE_PROBE_MAX_BYTES:
        return None
    pieces = {data[i:j] for i in range(len(data)) for j in range(i + 1, len(data) + 1)}
    pieces |= {bytes([b]) for b in range(256)}
    ranks = {p: r for r, p in enumerate(sorted(pieces, key=lambda p: (len(p), p)))}
    probe = tiktoken.Encoding(
        "pieces", pat_str=pat_str, mergeable_ranks=ranks, special_tokens={}
    )
    return [
        probe.decode_single_token_bytes(t).decode("utf-8")
        for t in probe.encode_ordinary(text)
    ]


def bpe_certificate(ranks, compat_doc, byte_decoder):
    """Check that merge-list BPE plus whole-piece lookup equals rank merging."""

    def to_bytes(text):
        return bytes(byte_decoder[c] for c in text)

    listed = {}
    last_rank = -1
    for merge in compat_doc["model"]["merges"]:
        left, right = merge if isinstance(merge, list) else merge.split(" ", 1)
        pair = (to_bytes(left), to_bytes(right))
        product = pair[0] + pair[1]
        if product in listed:
            raise RuntimeError(f"duplicate merge product {product!r}")
        rank = ranks[product]
        if rank <= last_rank:
            raise RuntimeError(f"merge {product!r} is out of tiktoken rank order")
        last_rank = rank
        listed[product] = pair

    multi = [token for token in ranks if len(token) > 1]
    unreachable = 0
    for token in multi:
        parts = [bytes([b]) for b in token]
        last = None
        while len(parts) > 1:
            best = None
            for i in range(len(parts) - 1):
                rank = ranks.get(parts[i] + parts[i + 1])
                if rank is not None and (best is None or rank < best[0]):
                    best = (rank, i)
            if best is None:
                break
            i = best[1]
            last = (parts[i], parts[i + 1])
            parts[i : i + 2] = [parts[i] + parts[i + 1]]
        if len(parts) == 1:
            if listed.get(token) != last:
                raise RuntimeError(f"{token!r}: rank merging ends with {last!r}")
        elif token in listed:
            raise RuntimeError(f"{token!r}: listed but unreachable by rank merging")
        else:
            unreachable += 1
    if unreachable != len(multi) - len(listed):
        raise RuntimeError("merge products are not all ordinary vocabulary tokens")
    return {
        "merges": len(listed),
        "multi_byte_tokens": len(multi),
        "reachable_by_listed_parent": len(listed),
        "whole_piece_only": unreachable,
    }


def unmerged_texts(compat_doc, byte_decoder):
    """Vocabulary tokens that no compat merge produces, alone and inside runs.

    Merge-list BPE reaches these only through the whole-piece lookup
    (`ignore_merges`); tiktoken can also reach them by rank merges inside a
    longer piece. They are where the two algorithms can disagree.
    """
    made = set()
    for merge in compat_doc["model"]["merges"]:
        left, right = merge if isinstance(merge, list) else merge.split(" ", 1)
        made.add(left + right)
    texts = []
    for token in compat_doc["model"]["vocab"]:
        if len(token) < 2 or token in made:
            continue
        try:
            text = bytes(byte_decoder[c] for c in token).decode("utf-8")
        except UnicodeDecodeError:
            continue
        texts += [text, f"\u7684{text}\u7684", f"\u6211\u4eec{text}", f" {text}."]
    return texts


def load_reference_module(directory):
    """Import the repository's tokenizer code as a package, as remote code.

    `AutoTokenizer(trust_remote_code=True)` would run the same files but first
    requires every import they mention, including `xgrammar`, which the
    tokenizer imports lazily and only for grammar masks.
    """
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


def load(directory, name):
    path = directory / name
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != HASHES[name]:
        raise RuntimeError(f"pinned artifact hash mismatch: {name} {digest}")
    return data


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "days": {"type": "integer"},
                "units": {"type": "string", "enum": ["c", "f"]},
            },
            "required": ["city"],
        },
    },
}
READ_TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}


def call(call_id, name, arguments):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


USER = {"role": "user", "content": "What's the weather in Paris?"}
TOOL_TURN = [
    {"role": "system", "content": "You are a helpful assistant."},
    USER,
    {
        "role": "assistant",
        "content": "",
        "reasoning_content": "I should call the weather tool.",
        "tool_calls": [
            call("call_a", "get_weather", {"city": "Paris", "days": 3}),
            call("call_b", "read_file", {"path": "notes/paris.md"}),
        ],
    },
    {
        "role": "tool",
        "tool_call_id": "call_b",
        "content": "# Paris notes\n<think>not a tag</think>",
    },
    {
        "role": "tool",
        "tool_call_id": "call_a",
        "content": '{"temp": 18, "sky": "clear"}',
    },
]

CHAT_CASES = [
    ("user_default", [USER], None, {}),
    ("effort_xhigh", [USER], None, {"reasoning_effort": "xhigh"}),
    ("effort_low", [USER], None, {"reasoning_effort": "low"}),
    ("effort_off", [USER], None, {"reasoning_effort": "off"}),
    ("enable_thinking_false", [USER], None, {"enable_thinking": False}),
    (
        "enable_thinking_true_low",
        [USER],
        None,
        {"enable_thinking": True, "reasoning_effort": "low"},
    ),
    (
        "system_and_developer",
        [
            {"role": "system", "content": "Be concise."},
            {"role": "developer", "content": "Answer in French."},
            USER,
        ],
        None,
        {},
    ),
    (
        "special_looking_data",
        [
            {
                "role": "user",
                "content": "Echo this: <think>x</think> <|im_end|> <tool_call> <|endoftext|>",
            }
        ],
        None,
        {},
    ),
    (
        "multi_turn_preserve",
        [
            USER,
            {
                "role": "assistant",
                "content": "  It is sunny.  ",
                "reasoning_content": "  Check.  ",
            },
            {"role": "user", "content": "And tomorrow?"},
        ],
        None,
        {},
    ),
    (
        "multi_turn_drop_thinking",
        [
            USER,
            {
                "role": "assistant",
                "content": "It is sunny.",
                "reasoning_content": "Check.",
            },
            {"role": "user", "content": "And tomorrow?"},
        ],
        None,
        {"preserve_thinking": False},
    ),
    (
        "reasoning_field_alias",
        [USER, {"role": "assistant", "content": "Sunny.", "reasoning": "Alias field."}],
        None,
        {"add_generation_prompt": False},
    ),
    ("tools_definition_only", [USER], [WEATHER_TOOL, READ_TOOL], {}),
    ("tools_no_system", [USER], [WEATHER_TOOL], {"reasoning_effort": "off"}),
    ("tool_round_trip_reordered", TOOL_TURN, [WEATHER_TOOL, READ_TOOL], {}),
    (
        "tool_result_without_id",
        [
            USER,
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [call("c1", "get_weather", {"city": "Oslo"})],
            },
            {"role": "tool", "content": "rain"},
        ],
        [WEATHER_TOOL],
        {},
    ),
    (
        "assistant_history_off",
        [
            USER,
            {"role": "assistant", "content": "Sunny."},
            {"role": "user", "content": "Thanks"},
        ],
        None,
        {"reasoning_effort": "off"},
    ),
    ("no_generation_prompt", [USER], None, {"add_generation_prompt": False}),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "hf_dir", nargs="?", type=Path, default=os.environ.get("QWEN4_HF_DIR")
    )
    args = parser.parse_args()
    if args.hf_dir is None:
        parser.error("provide HF_DIR or set QWEN4_HF_DIR")
    directory = Path(args.hf_dir).expanduser()
    for name in HASHES:
        load(directory, name)

    module = load_reference_module(directory)
    tok = module.Qwen4Tokenizer.from_pretrained(str(directory))
    encoder_cls = module.Qwen4ChatEncoder
    pat_str = type(tok).pat_str

    compat_raw = load(directory, "tokenizer-compat/tokenizer.json")
    compat_doc = json.loads(compat_raw)
    certificate = bpe_certificate(
        tok.model._mergeable_ranks, compat_doc, tok.byte_decoder
    )
    ordinary_doc = json.loads(compat_raw)
    ordinary_doc["added_tokens"] = []
    compat = Tokenizer.from_str(json.dumps(ordinary_doc))
    ordinary_doc["model"]["ignore_merges"] = False
    plain = Tokenizer.from_str(json.dumps(ordinary_doc))

    cases = []
    extra = unmerged_texts(compat_doc, tok.byte_decoder)
    for text in QWEN4_TEXTS + SHARED_TEXTS + generated_texts() + extra:
        ids = tok.tokenize_segment(text, allow_special=False)
        case = {"text": text, "ids": ids}
        pieces = tiktoken_pieces(pat_str, text)
        if pieces is not None:
            case["pieces"] = pieces
        special = tok.tokenize_segment(text, allow_special=True)
        if special != ids:
            case["ids_special"] = special
        if tok.decode(ids).encode("utf-8", "surrogatepass") != text.encode(
            "utf-8", "surrogatepass"
        ):
            case["decoded"] = tok.decode(ids)
        compat_ids = compat.encode(text, add_special_tokens=False).ids
        if compat_ids != ids:
            case["compat_ids"] = compat_ids
        plain_ids = plain.encode(text, add_special_tokens=False).ids
        if plain_ids != compat_ids:
            case["compat_ids_without_ignore_merges"] = plain_ids
        cases.append(case)

    special_slots = []
    for token_id in SPECIAL_SLOTS:
        text = tok.model.decode_single_token_bytes(token_id).decode("utf-8")
        if tok.tokenize_segment(text, allow_special=True) != [token_id]:
            raise RuntimeError(f"special slot {token_id} does not encode to itself")
        special_slots.append(
            {
                "id": token_id,
                "text": text,
                "ordinary_ids": tok.tokenize_segment(text, allow_special=False),
            }
        )

    chat_cases = []
    encoder = encoder_cls(tok)
    for name, messages, tools, kwargs in CHAT_CASES:
        options = {"add_generation_prompt": True, **kwargs}
        segments = encoder.encode(messages, tools, **options)
        ids = []
        for segment in segments:
            ids.extend(
                tok.tokenize_segment(segment.text, allow_special=segment.allow_special)
            )
        reference_ids = tok.apply_chat_template(
            messages, tools=tools, tokenize=True, **options
        )
        if list(reference_ids) != ids:
            raise RuntimeError(f"{name}: segment ids differ from apply_chat_template")
        chat_cases.append(
            {
                "name": name,
                "messages": messages,
                "tools": tools,
                "options": options,
                "segments": [
                    [s.text, bool(s.allow_special)] for s in segments if s.text
                ],
                "rendered": "".join(s.text for s in segments),
                "ids": ids,
            }
        )

    record = {
        "generator": {
            "transformers": transformers.__version__,
            "tiktoken": tiktoken.__version__,
            "tokenizers": tokenizers.__version__,
        },
        "source": {"repository": HF_REPOSITORY, "revision": HF_REVISION},
        "source_sha256": HASHES,
        "bpe_certificate": certificate,
        "pat_str": type(tok).pat_str,
        "vocab_size": tok.vocab_size,
        "special_tokens": {
            content: token_id
            for content, token_id in sorted(
                tok.special_tokens.items(), key=lambda item: item[1]
            )
            if not content.startswith("<|reserved_token_")
        },
        "eos_token_id": tok.eos_token_id,
        "pad_token_id": tok.pad_token_id,
        "compat_model_options": {
            k: v for k, v in compat_doc["model"].items() if k not in ("vocab", "merges")
        },
        "cases": cases,
        "special_slots": special_slots,
        "chat_cases": chat_cases,
    }
    OUTPUT.write_text(json.dumps(record, indent=1, ensure_ascii=True) + "\n")
    print(
        f"wrote {OUTPUT.relative_to(ROOT)}: {len(cases)} tokenizer cases, {len(chat_cases)} chat cases"
    )


if __name__ == "__main__":
    main()
