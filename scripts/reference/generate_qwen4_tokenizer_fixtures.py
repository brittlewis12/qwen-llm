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

`parse_cases` records response-parser cases: ids (from the encoder for
assistant history, or tokenized generator-style output), the byte pieces of
every id used, the official `parse_assistant_response_ids` result (or its
error), the schema-coerced result the native parser must produce (the
detector's own `_decode_value` applied to the raw parameter text, with
undeclared parameters left as strings), and the parameters where the two
differ. The detector's code runs unmodified; only the SGLang base classes it
imports are stubbed.

`parse_mutation_cases` is a differential set: base calls, reasoning and
stop positions mutated (dropped, doubled and CRLF newlines, missing closing
tags, a value containing a newline before `</parameter>`, a stop id at every
position inside a call, budget truncation, control ids where they do not
belong). Each case records the official parser's result or error and the
result the native parser must produce, computed by a separate Python
statement of the native policy built from the official regexes and the
detector's coercion. A case where the two disagree must name the deliberate
divergence (a closed vocabulary); an unexplained disagreement fails the
generator.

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
# Checked but not recorded in `source_sha256`, which stays as it was.
DETECTOR_SHA256 = "c2d6667ed07497bda43030ad7e5b971d5248dd36a1e95f85fa2d80c8f42c3e05"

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


LOOKUP_TOOL = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Typed parameters.",
        "parameters": {
            "type": "object",
            "properties": {
                "zip": {"type": "string"},
                "days": {"type": "integer"},
                "ratio": {"type": "number"},
                "metric": {"type": "boolean"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "where": {"type": "object"},
                "nothing": {"type": "null"},
                "free": {"description": "no declared type"},
            },
        },
    },
}
PARSE_TOOLS = [WEATHER_TOOL, LOOKUP_TOOL]
THINK_OPEN_ID, THINK_CLOSE_ID = 248068, 248069
TOOL_OPEN_ID, TOOL_CLOSE_ID, IM_END_ID = 248058, 248059, 248046
NASTY = "</tool_call><tool_call>\n</function>\n x</parameter></think><think><|im_end|>"


def load_detector(directory):
    """The official detector module, with only SGLang's base classes stubbed."""
    data = (directory / "qwen4_detector.py").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != DETECTOR_SHA256:
        raise RuntimeError(f"pinned artifact hash mismatch: qwen4_detector.py {digest}")
    stubs = {
        "sglang": {},
        "sglang.srt": {},
        "sglang.srt.function_call": {},
        "sglang.srt.function_call.base_format_detector": {
            "BaseFormatDetector": type("BaseFormatDetector", (), {})
        },
        "sglang.srt.function_call.core_types": {
            "StreamingParseResult": type("StreamingParseResult", (), {}),
            "ToolCallItem": type("ToolCallItem", (), {}),
        },
    }
    added = []
    for name, attrs in stubs.items():
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__dict__.update(attrs)
            sys.modules[name] = module
            added.append(name)
    try:
        spec = importlib.util.spec_from_file_location(
            "qwen4_detector_reference", directory / "qwen4_detector.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        for name in added:
            del sys.modules[name]
    return module


def error_kind(message):
    for needle, kind in (
        ("missing </think>", "incomplete_think"),
        ("missing </tool_call>", "incomplete_tool_call"),
        ("invalid tool-call", "malformed_tool_call"),
    ):
        if needle in message:
            return kind
    raise RuntimeError(f"unclassified official error: {message}")


def build_parse_cases(directory, tok, encoder, encoding, detector):
    """Parser reference cases. `start` is where the first id sits: `body`
    (an encoder-rendered assistant turn, official input as is), `reasoning`
    (the prompt ended in `<think>`; the official parser is given the same ids
    behind a `<think>` id) or `content` (the prompt closed the block)."""
    tools_norm = encoder._normalize_tools(PARSE_TOOLS)

    def schemas_for(name):
        return detector._properties(name, tools_norm)

    def segs_ids(segments):
        out = []
        for text, special in segments:
            out.extend(tok.tokenize_segment(text, allow_special=special))
        return out

    def spans(ids):
        """The official id parser's own call spans, as decoded text."""
        end = ids.index(IM_END_ID) if IM_END_ID in ids else len(ids)
        ids = ids[:end]
        first = next((i for i, t in enumerate(ids) if t == TOOL_OPEN_ID), len(ids))
        out, pos = [], first
        while pos < len(ids):
            close = ids.index(TOOL_CLOSE_ID, pos + 1)
            out.append(tok.decode(ids[pos + 1 : close]))
            pos = next(
                (i for i in range(close + 1, len(ids)) if ids[i] == TOOL_OPEN_ID),
                len(ids),
            )
        return out

    def expected_calls(ids):
        """Schema-coerced calls via the detector's own helpers on raw text."""
        calls = []
        for text in spans(ids):
            match = encoding._TOOLCALL_RE.fullmatch(
                encoding.TOOL_CALL_O + text + encoding.TOOL_CALL_C
            )
            name, body = match.group("name"), match.group("body")
            properties = schemas_for(name)
            arguments = {}
            for arg in detector._ARG_RE.finditer(body):
                key, raw = arg.group("key"), arg.group("value")
                arguments[key] = (
                    detector._decode_value(raw, properties[key])
                    if key in properties
                    else raw
                )
            calls.append({"name": name, "arguments": arguments})
        return calls

    def make(name, start, ids, tools=PARSE_TOOLS):
        official_ids = [THINK_OPEN_ID] + ids if start == "reasoning" else ids
        try:
            official = encoding.parse_assistant_response_ids(official_ids, tok)
        except ValueError as exc:
            official = {"error": str(exc)}
            expected = {"error": error_kind(str(exc))}
            coerced = []
        else:
            expected = {
                "reasoning_content": official["reasoning_content"],
                "content": official["content"],
                "tool_calls": expected_calls(official_ids),
            }
            coerced = [
                f"{i}.{key}"
                for i, (got, want) in enumerate(
                    zip(expected["tool_calls"], official["tool_calls"])
                )
                for key, value in got["arguments"].items()
                if value != want["arguments"][key]
                or type(value) is not type(want["arguments"][key])
            ]
        return {
            "name": name,
            "start": start,
            "tools": tools,
            "ids": ids,
            "pieces": {
                str(i): tok.model.decode_single_token_bytes(i).hex()
                for i in sorted(set(ids))
            },
            "official": official,
            "expected": expected,
            "coerced": coerced,
        }

    def history(name, message):
        """An assistant turn as the encoder renders it, after its header."""
        segments = encoder.encode(
            [{"role": "user", "content": "q"}, message], PARSE_TOOLS
        )
        header = max(
            i for i, s in enumerate(segments) if s.text == "<|im_start|>assistant\n"
        )
        ids = []
        for s in segments[header + 1 :]:
            ids.extend(tok.tokenize_segment(s.text, allow_special=s.allow_special))
        return make(name, "body", ids)

    def tc(name, arguments):
        return {
            "id": f"call_{name}",
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        }

    def call(name, params):
        """A call as generated: open tag, one body, close tag."""
        body = f"<function={name}>\n" + "".join(
            f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params
        )
        return [("<tool_call>\n", True), (body + "</function>\n", False), ("</tool_call>", True)]

    stop = [("<|im_end|>", True)]
    cases = [
        history(
            "history_reasoning_and_content",
            {"role": "assistant", "content": "  Sure.  ", "reasoning_content": " Think <think> hard. "},
        ),
        history("history_empty_reasoning", {"role": "assistant", "content": "Hi"}),
        history(
            "history_call_with_content",
            {
                "role": "assistant",
                "content": "Checking.",
                "reasoning_content": "Need the weather.",
                "tool_calls": [tc("get_weather", {"city": "Paris", "days": 3})],
            },
        ),
        history(
            "history_parallel_calls",
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    tc("get_weather", {"city": "Paris"}),
                    tc("lookup", {"zip": "75001", "days": 2}),
                ],
            },
        ),
        history(
            "history_json_and_null_values",
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    tc(
                        "lookup",
                        {
                            "zip": "75001",
                            "days": 75001,
                            "ratio": 1.5,
                            "metric": True,
                            "tags": ["a", "b"],
                            "where": {"k": None, "n": [1, 2.5]},
                            "nothing": None,
                            "free": "75001",
                        },
                    )
                ],
            },
        ),
        history(
            "history_closing_tag_spellings_in_values",
            {
                "role": "assistant",
                "content": "Done </think> <tool_call> text",
                "tool_calls": [
                    tc("get_weather", {"city": NASTY, "units": "c</parameter>f"})
                ],
            },
        ),
        history(
            "history_multiline_values",
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    tc(
                        "get_weather",
                        {"city": "a\nb\n", "units": "", "days": "  7  "},
                    )
                ],
            },
        ),
        history(
            "history_unicode_values",
            {
                "role": "assistant",
                "content": "\u00e9t\u00e9 \u6771\u4eac \U0001f600",
                "tool_calls": [tc("get_weather", {"city": "Z\u00fcrich \u6771\u4eac \U0001f600"})],
            },
        ),
        make(
            "generated_reasoning_then_content",
            "reasoning",
            segs_ids([("I think so.", False), ("</think>", True), ("\n\nAnswer.", False)] + stop),
        ),
        make(
            "generated_immediate_close",
            "reasoning",
            segs_ids([("</think>", True), ("Hi", False)] + stop),
        ),
        make(
            "generated_off_mode_content",
            "content",
            segs_ids([("Sunny.", False)] + stop),
        ),
        make(
            "generated_adjacent_calls",
            "reasoning",
            segs_ids(
                [("Plan.", False), ("</think>", True)]
                + call("lookup", [("zip", "75001"), ("days", "3")])
                + call("get_weather", [("city", "Oslo")])
                + stop
            ),
        ),
        make(
            "generated_numeric_forms",
            "content",
            segs_ids(
                call(
                    "lookup",
                    [
                        ("zip", "00501"),
                        ("days", "3.0"),
                        ("ratio", "1.50"),
                        ("metric", "true"),
                        ("tags", '["x","y"]'),
                        ("where", '{"a":1}'),
                        ("nothing", "null"),
                        ("free", "42"),
                        ("undeclared", "42"),
                    ],
                )
                + stop
            ),
        ),
        make(
            "generated_type_mismatches_stay_text",
            "content",
            segs_ids(
                call(
                    "lookup",
                    [("days", "many"), ("ratio", "x"), ("metric", "1"), ("tags", "a"), ("where", "[]")],
                )
                + stop
            ),
        ),
        make(
            "generated_unknown_function",
            "content",
            segs_ids(call("not_declared", [("n", "3")]) + stop),
        ),
        make(
            "error_unclosed_think",
            "reasoning",
            segs_ids([("never closes", False)] + stop),
        ),
        make(
            "error_unclosed_call",
            "content",
            segs_ids(
                [("<tool_call>\n", True), ("<function=lookup>\n<parameter=zip>\n1\n", False)]
                + stop
            ),
        ),
        make(
            "error_malformed_call",
            "content",
            segs_ids(
                [("<tool_call>\n", True), ("not a function call", False), ("</tool_call>", True)]
                + stop
            ),
        ),
    ]
    for case in cases:
        # An error case that is not an error, or the reverse, is a bug here.
        if case["name"].startswith("error_") != ("error" in case["official"]):
            raise RuntimeError(f"{case['name']}: unexpected official outcome")
    return cases


ENDOFTEXT_ID = 248044
DIVERGENCES = {
    # Official raised; the native parser returns what it parsed.
    "partial_results",
    # Official raised on a malformed call; the native parser goes on to later calls.
    "continues_after_malformed_call",
    # Official ran a call whose body had leftover text; native calls it malformed.
    "leftover_text_malformed",
    # `<|endoftext|>` is a stop natively and text to the official parser.
    "endoftext_stop",
    # Official runs a call whose function name or parameter key is empty or
    # holds `<`, `>` or a line break (typically a dropped newline merging two
    # tags); native calls it malformed.
    "bad_identifier_malformed",
    # A call over the configured byte limit is malformed natively.
    "call_size_limit",
    # Official drops text after a call; native reports it as a diagnostic.
    "after_call_text_diagnostic",
}


def build_mutation_cases(tok, encoding, encoder, detector):
    tools_norm = encoder._normalize_tools(PARSE_TOOLS)
    declared = {t["function"]["name"] for t in tools_norm}

    def props(name):
        return detector._properties(name, tools_norm)

    def piece(i):
        return tok.model.decode_single_token_bytes(i)

    def lossy(bs):
        return bytes(bs).decode("utf-8", "replace")

    def tokens(segments):
        out = []
        for text, special in segments:
            out.extend(tok.tokenize_segment(text, allow_special=special))
        return out

    def policy_call(text, limit):
        """Native call policy: the official patterns, then the body fully
        accounted for, then schema coercion. Returns (call, None) or
        (None, (kind, detail))."""
        if limit is not None and len(text.encode("utf-8")) > limit:
            return None, ("too_large", "over the limit")
        m = encoding._TOOLCALL_RE.fullmatch(
            encoding.TOOL_CALL_O + text + encoding.TOOL_CALL_C
        )
        if m is None:
            return None, ("markup", "no match")
        name, body = m.group("name"), m.group("body")
        def identifier(text):
            return text != "" and not any(c in text for c in "<>\n\r")

        if not identifier(name):
            return None, ("bad_identifier", "name")
        previous = 0
        pairs = []
        for arg in encoding._PARAMETER_RE.finditer(body):
            if body[previous : arg.start()].strip():
                return None, ("leftover_text", body[previous : arg.start()])
            previous = arg.end()
            pairs.append((arg.group("key"), arg.group("value")))
        if body[previous:].strip():
            return None, ("leftover_text", body[previous:])
        for key, _ in pairs:
            if not identifier(key):
                return None, ("bad_identifier", "key")
        properties = props(name)
        arguments, duplicates = {}, []
        for key, raw in pairs:
            if key in arguments and key not in duplicates:
                duplicates.append(key)
            arguments[key] = (
                detector._decode_value(raw, properties[key]) if key in properties else raw
            )
        return {
            "name": name,
            "arguments": arguments,
            "declared": name in declared,
            "duplicate_keys": duplicates,
        }, None

    def policy(ids, start, limit):
        state = {"body": "start", "reasoning": "reasoning", "content": "content"}[start]
        reasoning = "" if start == "reasoning" else None
        content, calls, malformed, details = "", [], [], []
        after, after_total = "", ""
        pending, call_bytes = bytearray(), bytearray()
        stop = None

        def flush():
            nonlocal pending, reasoning, content, after
            text = lossy(pending)
            pending = bytearray()
            if state == "reasoning":
                reasoning = (reasoning or "") + text
            elif state in ("content", "start"):
                content += text
            elif state == "aftercall":
                after += text

        def flush_all():
            nonlocal after, after_total
            flush()
            if state == "aftercall" and after.strip():
                after_total += after
            after = ""

        for i in ids:
            if state == "start":
                if i == THINK_OPEN_ID:
                    state, reasoning = "reasoning", ""
                    continue
                state = "content"
            if i in (IM_END_ID, ENDOFTEXT_ID):
                if state != "incall":
                    flush_all()
                stop = i
                break
            if state == "reasoning" and i == THINK_CLOSE_ID:
                flush_all()
                state = "content"
            elif state in ("content", "aftercall") and i == TOOL_OPEN_ID:
                flush_all()
                state, call_bytes = "incall", bytearray()
            elif state == "incall" and i == TOOL_CLOSE_ID:
                call, bad = policy_call(lossy(call_bytes), limit)
                if bad is None:
                    calls.append(call)
                else:
                    malformed.append(bad[0])
                    details.append(bad[1])
                state, call_bytes = "aftercall", bytearray()
            elif state == "incall":
                call_bytes += piece(i)
            else:
                pending += piece(i)
        open_block = None
        if state != "incall":
            flush_all()
        if state == "reasoning":
            open_block = "think"
        elif state == "incall":
            open_block = "tool_call"
        return {
            "reasoning_content": reasoning,
            "content": content or None,
            "tool_calls": calls,
            "malformed": malformed,
            "malformed_details": details,
            "after_call_text": after_total,
            "termination": "exhausted" if stop is None else f"stop:{stop}",
            "open_block": open_block,
        }

    def policy_error(result):
        if result["malformed"]:
            return "malformed_tool_call"
        return {"think": "incomplete_think", "tool_call": "incomplete_tool_call"}.get(
            result["open_block"]
        )

    pieces = {}
    cases = []

    def add(group, name, start, ids, limit=None):
        official_ids = [THINK_OPEN_ID] + ids if start == "reasoning" else ids
        try:
            official = encoding.parse_assistant_response_ids(official_ids, tok)
            official_kind = None
        except ValueError as exc:
            official = {"error": str(exc)}
            official_kind = error_kind(str(exc))
        expected = policy(ids, start, limit)
        div = set()
        got_error = policy_error(expected)
        has_items = bool(
            expected["reasoning_content"] or expected["content"] or expected["tool_calls"]
        )
        eot = expected["termination"] == f"stop:{ENDOFTEXT_ID}"
        if eot:
            # Official reads the id as text and carries on: nothing past it
            # is comparable.
            div.add("endoftext_stop")
        elif official_kind is not None:
            if got_error != official_kind:
                raise RuntimeError(f"{name}: error kind {got_error} vs official {official_kind}")
            if has_items:
                div.add("partial_results")
            if official_kind == "malformed_tool_call" and (
                expected["tool_calls"] or len(expected["malformed"]) > 1
            ):
                div.add("continues_after_malformed_call")
        else:
            kinds = expected["malformed"]
            explained = (
                kinds.count("too_large")
                + kinds.count("leftover_text")
                + kinds.count("bad_identifier")
            )
            if "leftover_text" in kinds:
                div.add("leftover_text_malformed")
            if "bad_identifier" in kinds:
                div.add("bad_identifier_malformed")
            if len(kinds) != explained or expected["open_block"] is not None:
                raise RuntimeError(f"{name}: unexplained native error {got_error}")
        if "too_large" in expected["malformed"]:
            div.add("call_size_limit")
        if expected["after_call_text"]:
            div.add("after_call_text_diagnostic")
        coerced = []
        if official_kind is None and not div:
            if (
                expected["reasoning_content"] != official["reasoning_content"]
                or expected["content"] != official["content"]
                or len(expected["tool_calls"]) != len(official["tool_calls"])
            ):
                raise RuntimeError(f"{name}: unexplained disagreement with the official parser")
            for k, (got, want) in enumerate(zip(expected["tool_calls"], official["tool_calls"])):
                if got["name"] != want["name"] or list(got["arguments"]) != list(want["arguments"]):
                    raise RuntimeError(f"{name}: call {k} differs structurally")
                for key, value in got["arguments"].items():
                    if value != want["arguments"][key] or type(value) is not type(want["arguments"][key]):
                        coerced.append(f"{k}.{key}")
        expected.pop("malformed_details")
        for i in ids:
            pieces[str(i)] = piece(i).hex()
        cases.append(
            {
                "name": f"{group}/{name}",
                "group": group,
                "start": start,
                "tools": PARSE_TOOLS,
                "max_call_bytes": limit,
                "ids": ids,
                "official": official,
                "expected": expected,
                "divergence": sorted(div),
                "coerced": coerced,
            }
        )

    # ---- base material ------------------------------------------------------
    inner = (
        "\n<function=get_weather>\n"
        "<parameter=city>\nParis\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n"
        "</function>\n"
    )

    def call_from(text):
        return [("<tool_call>", True), (text, False), ("</tool_call>", True)]

    def with_call(text, before="Looking.", after=()):
        return tokens(
            [(before, False)] + call_from(text) + list(after) + [("<|im_end|>", True)]
        )

    add("baseline", "one_call", "content", with_call(inner))
    add("baseline", "reasoning_call", "reasoning",
        tokens([("hm", False), ("</think>", True)] + call_from(inner) + [("<|im_end|>", True)]))

    # ---- newline mutations: every newline dropped, doubled, made CRLF --------
    spots = [i for i, c in enumerate(inner) if c == "\n"]
    for n, at in enumerate(spots):
        add("newline", f"drop_{n}", "content", with_call(inner[:at] + inner[at + 1 :]))
        add("newline", f"double_{n}", "content", with_call(inner[:at] + "\n\n" + inner[at + 1 :]))
        add("newline", f"crlf_{n}", "content", with_call(inner[:at] + "\r\n" + inner[at + 1 :]))

    # ---- missing or damaged markup -------------------------------------------
    damage = {
        "no_function_close": inner.replace("</function>\n", ""),
        "no_function_close_newline": inner.replace("</function>\n", "</function>"),
        "no_first_parameter_close": inner.replace("Paris\n</parameter>\n", "Paris\n", 1),
        "no_last_parameter_close": inner.replace("3\n</parameter>\n", "3\n"),
        "no_function_line": inner.replace("<function=get_weather>\n", ""),
        "unterminated_function_line": inner.replace("<function=get_weather>", "<function=get_weather"),
        "empty_function_name": inner.replace("get_weather", ""),
        "name_with_spaces": inner.replace("get_weather", " get_weather "),
        "no_parameters": "\n<function=get_weather>\n</function>\n",
        "junk_only": "\nnot a call at all",
        "empty_call": "",
        "parameter_without_equals": inner.replace("<parameter=city>", "<parameter city>"),
        "key_with_gt": inner.replace("<parameter=city>", "<parameter=ci>ty>"),
        "indented_parameter": inner.replace("<parameter=days>", " <parameter=days>"),
        "junk_between_parameters": inner.replace("</parameter>\n<parameter=days>", "</parameter>\nnote\n<parameter=days>"),
        "junk_before_parameters": inner.replace("<function=get_weather>\n", "<function=get_weather>\nnote\n"),
        "junk_after_parameters": inner.replace("</function>", "note\n</function>"),
        "duplicate_key": inner.replace("<parameter=days>\n3", "<parameter=city>\nOslo"),
        "unknown_function": inner.replace("get_weather", "format_disk"),
        "empty_value": inner.replace("\nParis\n", "\n\n"),
        "value_trailing_cr": inner.replace("Paris", "Paris\r"),
        "crlf_throughout": inner.replace("\n", "\r\n"),
    }
    for name, text in damage.items():
        add("markup", name, "content", with_call(text))

    # ---- a value that contains "\n</parameter>" ---------------------------------
    tail = "\n<function=get_weather>\n<parameter=city>\n{}\n</parameter>\n</function>\n"
    for name, value in {
        "tail_text": "A\n</parameter>\nrm -rf /",
        "tail_then_parameter": "A\n</parameter>\n<parameter=days>\n99",
        "value_is_only_the_close": "\n</parameter>",
        "close_without_newline_is_fine": "A</parameter>B",
        "close_with_space_is_fine": "A\n </parameter>",
        "whole_call_spelled": "</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=x>",
    }.items():
        add("value_close", name, "content", with_call(tail.format(value)))

    # ---- a stop id at every position inside a call --------------------------------
    full = with_call(inner, before="")[:-1]
    open_at = full.index(TOOL_OPEN_ID)
    for k in range(open_at + 1, len(full)):
        add("stop_in_call", f"im_end_at_{k - open_at}", "content", full[:k] + [IM_END_ID] + full[k:])
    for k in (open_at + 3, len(full) - 2):
        add("stop_in_call", f"endoftext_at_{k - open_at}", "content", full[:k] + [ENDOFTEXT_ID] + full[k:])
    add("stop_in_call", "im_end_after_close", "content", full + [IM_END_ID, 1, 2, 3])

    # ---- budget truncation: no stop id ---------------------------------------------
    think = tokens([("Let me think about it carefully.", False), ("</think>", True), ("Answer.", False)])
    for k in (0, 1, 3, 5, len(think) - 3):
        add("budget", f"reasoning_cut_{k}", "reasoning", think[:k])
    everything = tokens(
        [("hm", False), ("</think>", True), ("Okay.", False)] + call_from(inner) + call_from(inner)
    )
    open_second = len(everything) - (len(tokens(call_from(inner))))
    for k in (open_second, open_second + 1, open_second + 4, open_second + 12, len(everything) - 1, len(everything)):
        add("budget", f"second_call_cut_{k - open_second}", "reasoning", everything[:k])
    emoji = tok.tokenize_segment("ok \U0001f600", allow_special=False)
    if len(emoji) > 2:
        add("budget", "cut_inside_a_character", "content", emoji[:-1])

    # ---- control ids where they do not belong -----------------------------------------
    add("control", "tool_call_inside_reasoning", "reasoning",
        tokens([("plan ", False), ("<tool_call>", True), ("x", False), ("</think>", True), ("done", False), ("<|im_end|>", True)]))
    add("control", "call_without_think_close", "reasoning",
        tokens([("plan", False)] + call_from(inner) + [("<|im_end|>", True)]))
    add("control", "think_never_closed_then_stop", "reasoning",
        tokens([("plan", False), ("<|im_end|>", True)]))
    add("control", "think_open_in_reasoning", "reasoning",
        tokens([("a ", False), ("<think>", True), (" b", False), ("</think>", True), ("c", False), ("<|im_end|>", True)]))
    add("control", "think_open_in_content", "content",
        tokens([("a ", False), ("<think>", True), (" b", False), ("<|im_end|>", True)]))
    add("control", "think_close_in_content", "content",
        tokens([("a ", False), ("</think>", True), (" b", False), ("<|im_end|>", True)]))
    add("control", "second_think_close", "reasoning",
        tokens([("a", False), ("</think>", True), ("b", False), ("</think>", True), ("c", False), ("<|im_end|>", True)]))
    add("control", "tool_close_in_content", "content",
        tokens([("a ", False), ("</tool_call>", True), (" b", False), ("<|im_end|>", True)]))
    add("control", "tool_open_inside_call", "content",
        tokens([("<tool_call>", True), ("\n<function=get_weather>\n", False), ("<tool_call>", True), (inner[26:], False), ("</tool_call>", True), ("<|im_end|>", True)]))
    add("control", "think_ids_inside_call", "content",
        tokens([("<tool_call>", True), ("\n<function=get_weather>\n<parameter=city>\n", False), ("<think>", True), ("</think>", True), ("\n</parameter>\n</function>\n", False), ("</tool_call>", True), ("<|im_end|>", True)]))
    add("control", "special_text_ids_in_value", "content",
        tokens([("<tool_call>", True), ("\n<function=get_weather>\n<parameter=city>\n", False), ("<|im_start|>", True), ("<|vision_pad|>", True), ("\n</parameter>\n</function>\n", False), ("</tool_call>", True), ("<|im_end|>", True)]))
    add("control", "text_after_call", "content",
        with_call(inner, after=[("Hope that helps!", False)]))
    add("control", "whitespace_after_call", "content",
        with_call(inner, after=[("\n\n", False)]))
    add("control", "text_between_calls", "content",
        tokens(call_from(inner) + [("and then", False)] + call_from(inner) + [("<|im_end|>", True)]))
    add("control", "adjacent_calls", "content",
        tokens(call_from(inner) + call_from(inner.replace("Paris", "Oslo")) + [("<|im_end|>", True)]))
    add("control", "malformed_then_valid", "content",
        tokens(call_from("\njunk") + call_from(inner) + [("<|im_end|>", True)]))
    add("control", "valid_then_malformed", "content",
        tokens(call_from(inner) + call_from("\njunk") + [("<|im_end|>", True)]))
    add("control", "two_malformed", "content",
        tokens(call_from("\njunk") + call_from(inner.replace("</function>\n", "")) + [("<|im_end|>", True)]))
    add("control", "body_without_think", "body", with_call(inner))
    add("control", "body_think_then_call", "body",
        tokens([("<think>", True), ("r", False), ("</think>", True)] + call_from(inner) + [("<|im_end|>", True)]))
    add("control", "empty_response", "content", [])
    add("control", "only_stop", "content", [IM_END_ID])
    add("control", "empty_reasoning_then_stop", "reasoning", tokens([("</think>", True), ("<|im_end|>", True)]))
    add("control", "history_end_newline", "body",
        tokens([("<think>", True), ("</think>", True), ("hi", False), ("<|im_end|>", True), ("\n", True)]))

    # ---- the call byte limit ---------------------------------------------------------------
    size = len(inner.encode())
    add("limit", "exactly_at_limit", "content", with_call(inner), limit=size)
    add("limit", "one_over_limit", "content", with_call(inner), limit=size - 1)
    add("limit", "oversize_then_valid", "content",
        tokens(call_from(inner.replace("Paris", "P" * 400)) + call_from(inner) + [("<|im_end|>", True)]), limit=size + 100)
    add("limit", "unclosed_oversize", "content",
        tokens([("<tool_call>", True), ("\n<function=get_weather>\n<parameter=city>\n" + "z" * 300, False), ("<|im_end|>", True)]), limit=64)
    return {"pieces": pieces, "cases": cases}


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

    detector = load_detector(directory)
    encoding = sys.modules[f"{tok.__class__.__module__.rsplit('.', 1)[0]}.encoding_qwen4"]
    parse_cases = build_parse_cases(directory, tok, encoder, encoding, detector)

    mutation_cases = build_mutation_cases(tok, encoding, encoder, detector)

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
        "parse_cases": parse_cases,
        "parse_mutation_cases": mutation_cases,
    }
    OUTPUT.write_text(json.dumps(record, indent=1, ensure_ascii=True) + "\n")
    print(
        f"wrote {OUTPUT.relative_to(ROOT)}: {len(cases)} tokenizer cases, {len(chat_cases)} chat cases, {len(parse_cases)} parse cases, {len(mutation_cases['cases'])} mutation cases"
    )


if __name__ == "__main__":
    main()
