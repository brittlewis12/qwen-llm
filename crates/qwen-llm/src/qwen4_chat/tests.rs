use super::*;
use crate::tool_schema::python_json;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::result::Result;

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../tests/fixtures/qwen4_tokenizer_ref.json"
    ))
    .unwrap()
}

fn tools_of(value: &Value) -> Tools {
    Tools::from_json(Some(value)).unwrap()
}

// ---- a stand-in tokenizer -------------------------------------------------
//
// Ordinary text is one id per UTF-8 byte (ids 0..=255), so a character can
// span tokens. Special-token text is matched only in special mode and maps
// to its released id. Real id equality needs the real tokenizer (see the
// ignored witness test below); this exercises routing, framing and streaming.

struct Bytes {
    specials: Vec<(String, i32)>,
}

impl Bytes {
    fn new() -> Self {
        let mut specials: Vec<(String, i32)> = fixture()["special_tokens"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(text, id)| (text.clone(), id.as_i64().unwrap() as i32))
            .collect();
        specials.sort_by_key(|(text, _)| std::cmp::Reverse(text.len()));
        Self { specials }
    }

    fn text(text: &str) -> Vec<i32> {
        text.bytes().map(i32::from).collect()
    }

    fn special_text(&self, id: i32) -> Option<&str> {
        self.specials
            .iter()
            .find(|(_, special)| *special == id)
            .map(|(text, _)| text.as_str())
    }
}

impl SegmentEncoder for Bytes {
    type Error = String;

    fn encode_special(&self, text: &str) -> Result<Vec<i32>, String> {
        let mut ids = Vec::new();
        let mut rest = text;
        'outer: while !rest.is_empty() {
            for (special, id) in &self.specials {
                if let Some(after) = rest.strip_prefix(special.as_str()) {
                    ids.push(*id);
                    rest = after;
                    continue 'outer;
                }
            }
            let c = rest.chars().next().unwrap();
            ids.extend(Self::text(&rest[..c.len_utf8()]));
            rest = &rest[c.len_utf8()..];
        }
        Ok(ids)
    }

    fn encode_ordinary(&self, text: &str) -> Result<Vec<i32>, String> {
        Ok(Self::text(text))
    }
}

impl TokenBytes for Bytes {
    fn token_bytes(&self, id: i32) -> Result<Vec<u8>, crate::tokenizer::TokError> {
        if (0..256).contains(&id) {
            return Ok(vec![id as u8]);
        }
        self.special_text(id)
            .map(|text| text.as_bytes().to_vec())
            .ok_or(crate::tokenizer::TokError::InvalidToken(id))
    }
}

/// Ids for generated output: `Piece::T` is ordinary text, `Piece::Id` a
/// control id.
enum Piece<'a> {
    T(&'a str),
    Id(i32),
}

fn ids(pieces: &[Piece]) -> Vec<i32> {
    pieces
        .iter()
        .flat_map(|piece| match piece {
            Piece::T(text) => Bytes::text(text),
            Piece::Id(id) => vec![*id],
        })
        .collect()
}

fn weather_tools() -> Tools {
    tools_of(&json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {
                "city": {"type": "string"},
                "zip": {"type": "string"},
                "days": {"type": "integer"},
                "ratio": {"type": "number"},
                "metric": {"type": "boolean"},
                "tags": {"type": "array"},
                "where": {"type": "object"},
                "nothing": {"type": "null"},
                "free": {"description": "no type"},
                "either": {"type": ["integer", "string"]},
                "union": {"anyOf": [{"type": "null"}, {"type": "integer"}]},
                "choice": {"enum": ["a", "b"]},
            }}
        }
    }]))
}

fn call_text(name: &str, params: &[(&str, &str)]) -> String {
    let mut text = format!("\n<function={name}>\n");
    for (key, value) in params {
        text.push_str(&format!("<parameter={key}>\n{value}\n</parameter>\n"));
    }
    text.push_str("</function>\n");
    text
}

fn call_ids(name: &str, params: &[(&str, &str)]) -> Vec<i32> {
    ids(&[
        Piece::Id(TOOL_CALL_OPEN_ID),
        Piece::T(&call_text(name, params)),
        Piece::Id(TOOL_CALL_CLOSE_ID),
    ])
}

fn parse(start: ResponseStart, tools: &Tools, ids: &[i32]) -> Result<Parsed, ParseError> {
    let parsed = parse_ids(&Bytes::new(), start, tools, ParserLimits::unbounded(), ids)?;
    match parsed.error() {
        Some(error) => Err(error),
        None => Ok(parsed),
    }
}

fn args(call: &ToolCallOut) -> String {
    python_json(&Value::Object(call.arguments.clone())).unwrap()
}

// ---- renderer: the fixture -------------------------------------------------

fn effort(value: Option<&Value>) -> Option<Effort> {
    value.map(|v| Effort::parse(v.as_str().unwrap()).unwrap())
}

fn options_of(options: &Value) -> RenderOptions {
    RenderOptions {
        enable_thinking: options.get("enable_thinking").map(|v| v.as_bool().unwrap()),
        reasoning_effort: effort(options.get("reasoning_effort")),
        preserve_thinking: options
            .get("preserve_thinking")
            .is_none_or(|v| v.as_bool().unwrap()),
        add_generation_prompt: options["add_generation_prompt"].as_bool().unwrap(),
    }
}

fn render_case(case: &Value) -> Vec<Segment> {
    let messages: Vec<Message> = case["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| Message::from_json(m).unwrap())
        .collect();
    let tools = tools_of(&case["tools"]);
    render(&messages, &tools, options_of(&case["options"])).unwrap()
}

#[test]
fn fixture_pins_the_control_ids() {
    let f = fixture();
    let special = &f["special_tokens"];
    for (text, id) in [
        (IM_START, IM_START_ID),
        (IM_END, IM_END_ID),
        (THINK_OPEN, THINK_OPEN_ID),
        (THINK_CLOSE, THINK_CLOSE_ID),
        (TOOL_CALL_OPEN, TOOL_CALL_OPEN_ID),
        (TOOL_CALL_CLOSE, TOOL_CALL_CLOSE_ID),
        ("<|endoftext|>", ENDOFTEXT_ID),
    ] {
        assert_eq!(special[text], json!(id), "{text}");
    }
    assert_eq!(f["eos_token_id"], json!(IM_END_ID));
    assert_eq!(f["pad_token_id"], json!(ENDOFTEXT_ID));
    assert_eq!(STOP_IDS, [IM_END_ID, ENDOFTEXT_ID]);
}

#[test]
fn renders_every_chat_case_segment_for_segment() {
    let f = fixture();
    let cases = f["chat_cases"].as_array().unwrap();
    assert_eq!(cases.len(), 17);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let segments = render_case(case);
        let expected: Vec<(&str, bool)> = case["segments"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| (s[0].as_str().unwrap(), s[1].as_bool().unwrap()))
            .collect();
        let actual: Vec<(&str, bool)> = segments
            .iter()
            .map(|s| (s.text.as_str(), s.special))
            .collect();
        assert_eq!(actual, expected, "{name}: segments");
        assert_eq!(
            render_text(&segments),
            case["rendered"].as_str().unwrap(),
            "{name}: rendered"
        );
        assert!(segments.iter().all(|s| !s.text.is_empty()), "{name}");
    }
}

// ---- renderer: behaviors the fixture does not pin ---------------------------

fn render_str(messages: &[Message], tools: &Tools, options: RenderOptions) -> String {
    render_text(&render(messages, tools, options).unwrap())
}

#[test]
fn thinking_controls_follow_the_encoder_table() {
    use Effort::*;
    let efforts = [None, Some(Off), Some(Low), Some(High), Some(XHigh)];
    // THINKING_MAPPING, row by row; `None` is a conflict.
    let expected = |enable: Option<bool>, effort: Option<Effort>| match (enable, effort) {
        (None | Some(true), None) => Some(High),
        (None, e) => e,
        (Some(false), None | Some(Off)) => Some(Off),
        (Some(false), Some(_)) => None,
        (Some(true), Some(Off)) => None,
        (Some(true), e) => e,
    };
    for enable in [None, Some(false), Some(true)] {
        for effort in efforts {
            let got = resolve_effort(enable, effort);
            match expected(enable, effort) {
                Some(want) => assert_eq!(got.unwrap(), want, "{enable:?} {effort:?}"),
                None => assert_eq!(
                    got.unwrap_err().code(),
                    "qwen4_chat_effort",
                    "{enable:?} {effort:?}"
                ),
            }
        }
    }
    assert_eq!(
        Effort::parse("medium").unwrap_err().code(),
        "qwen4_chat_effort"
    );
}

#[test]
fn developer_is_system_anywhere_and_media_is_refused() {
    let messages = [
        json!({"role": "user", "content": "hi"}),
        json!({"role": "developer", "content": "late rule"}),
    ]
    .map(|m| Message::from_json(&m).unwrap());
    let text = render_str(&messages, &Tools::none(), RenderOptions::default());
    assert!(text.ends_with("<|im_start|>system\nlate rule<|im_end|>\n"));
    for kind in [
        "image",
        "image_url",
        "video",
        "video_url",
        "audio",
        "audio_url",
    ] {
        let message = json!({"role": "user", "content": [{"type": kind}]});
        assert_eq!(
            Message::from_json(&message).unwrap_err().code(),
            "qwen4_chat_media",
            "{kind}"
        );
    }
    let unknown = json!({"role": "user", "content": [{"type": "hologram"}]});
    assert_eq!(
        Message::from_json(&unknown).unwrap_err().code(),
        "qwen4_chat_input"
    );
    let role = json!({"role": "narrator", "content": "x"});
    assert!(Message::from_json(&role).is_err());
}

#[test]
fn content_parts_stay_separate_data_segments_and_assistant_edges_trim() {
    let messages = [
        json!({"role": "user", "content": [{"type": "text", "text": "a "}, "b", {"type": "text", "text": ""}]}),
        json!({"role": "assistant", "content": [" \n", " x ", "y\t", " "]}),
    ]
    .map(|m| Message::from_json(&m).unwrap());
    let segments = render(&messages, &Tools::none(), RenderOptions::default()).unwrap();
    let data: Vec<&str> = segments
        .iter()
        .filter(|s| !s.special)
        .map(|s| s.text.as_str())
        .collect();
    // User parts verbatim and separate; assistant: first part emptied and
    // dropped, the next left-trimmed, the last right-trimmed past empties.
    assert_eq!(
        data,
        ["Reasoning effort is set to high.", "a ", "b", "x ", "y"]
    );
}

#[test]
fn preserve_thinking_false_keeps_everything_without_a_user_turn() {
    let assistant = Message::assistant("done", "secret", Vec::new());
    let drop = RenderOptions {
        preserve_thinking: false,
        ..RenderOptions::default()
    };
    let only = [assistant.clone()];
    assert!(render_str(&only, &Tools::none(), drop).contains("<think>secret</think>done"));
    // A turn after the last user turn keeps its reasoning too.
    let both = [Message::user("q"), assistant.clone()];
    assert!(render_str(&both, &Tools::none(), drop).contains("<think>secret</think>done"));
    let before = [Message::user("q"), assistant, Message::user("q2")];
    let text = render_str(&before, &Tools::none(), drop);
    assert!(text.contains("<think></think>done") && !text.contains("secret"));
}

#[test]
fn reasoning_alias_needs_an_absent_reasoning_content_key() {
    let render_one = |m: Value| {
        render_str(
            &[Message::from_json(&m).unwrap()],
            &Tools::none(),
            RenderOptions::default(),
        )
    };
    assert!(
        render_one(json!({"role": "assistant", "content": "c", "reasoning": "r"}))
            .contains("<think>r</think>c")
    );
    // An explicit null `reasoning_content` wins over the alias.
    assert!(
        render_one(json!({"role": "assistant", "content": "c", "reasoning_content": null, "reasoning": "r"}))
            .contains("<think></think>c")
    );
    // Reasoning as parts, and a stringified non-text part.
    assert!(
        render_one(json!({"role": "assistant", "reasoning_content": ["a", {"type": "text", "text": "b"}, {"type": "x", "v": 1}]}))
            .contains("<think>ab{\"type\": \"x\", \"v\": 1}</think>")
    );
}

#[test]
fn tool_results_reorder_only_when_every_id_resolves() {
    let calls = vec![
        ToolCall::new(Some("a".to_owned()), "f", vec![]),
        ToolCall::new(None, "f", vec![]),
        ToolCall::new(Some("c".to_owned()), "f", vec![]),
    ];
    let render_results = |ids: &[Option<&str>]| {
        let mut messages = vec![
            Message::user("q"),
            Message::assistant("", "", calls.clone()),
        ];
        for (i, id) in ids.iter().enumerate() {
            messages.push(Message::tool(*id, &format!("r{i}")));
        }
        let text = render_str(&messages, &Tools::none(), RenderOptions::default());
        text.split("<|im_start|>tool\n")
            .skip(1)
            .map(|t| t.split('\n').next().unwrap().to_owned())
            .collect::<Vec<_>>()
    };
    assert_eq!(render_results(&[Some("c"), Some("a")]), ["r1", "r0"]);
    // An unknown or missing id leaves the whole run alone.
    assert_eq!(
        render_results(&[Some("c"), Some("a"), Some("zz")]),
        ["r0", "r1", "r2"]
    );
    assert_eq!(render_results(&[Some("c"), None]), ["r0", "r1"]);
    // The id-less call still counts as position 2: `c` is third.
    assert_eq!(
        render_results(&[Some("c"), Some("a"), Some("a")]),
        ["r1", "r2", "r0"]
    );
    // Duplicate ids keep their first position; equal keys keep run order.
    // A run later, after a user turn, still resolves against the last
    // assistant (the index persists until another assistant turn).
    let mut messages = vec![
        Message::user("q"),
        Message::assistant("", "", calls.clone()),
    ];
    messages.push(Message::user("again"));
    messages.push(Message::tool(Some("c"), "late-c"));
    messages.push(Message::tool(Some("a"), "late-a"));
    let text = render_str(&messages, &Tools::none(), RenderOptions::default());
    assert!(text.find("late-a").unwrap() < text.find("late-c").unwrap());
}

#[test]
fn tool_id_accepts_the_legacy_id_key_and_scalars() {
    let message = Message::from_json(&json!({"role": "tool", "id": 7, "content": "x"})).unwrap();
    assert_eq!(message.tool_call_id.as_deref(), Some("7"));
    // `tool_call_id` present, even null, is authoritative.
    let message = Message::from_json(
        &json!({"role": "tool", "tool_call_id": null, "id": "a", "content": "x"}),
    )
    .unwrap();
    assert_eq!(message.tool_call_id, None);
    assert!(
        Message::from_json(&json!({"role": "tool", "tool_call_id": ["a"], "content": "x"}))
            .is_err()
    );
}

#[test]
fn arguments_render_as_python_json() {
    let render_args = |arguments: Value| {
        let call = json!({"id": "c", "function": {"name": "f", "arguments": arguments}});
        let message = Message::assistant("", "", vec![ToolCall::from_json(&call).unwrap()]);
        render_str(&[message], &Tools::none(), RenderOptions::default())
    };
    let body = |text: &str| {
        text.split("<tool_call>\n")
            .nth(1)
            .unwrap()
            .split("</tool_call>")
            .next()
            .unwrap()
            .to_owned()
    };
    let want = "<function=f>\n<parameter=s>\n75001\n</parameter>\n<parameter=o>\n{\"a\": [1, 2.5, null, true], \"é\": \"x\\ny\"}\n</parameter>\n<parameter=n>\nnull\n</parameter>\n<parameter=f>\n1e-05\n</parameter>\n<parameter=g>\n1e+16\n</parameter>\n<parameter=h>\n100000.0\n</parameter>\n<parameter=z>\n0\n</parameter>\n</function>\n";
    let object = json!({
        "s": "75001",
        "o": {"a": [1, 2.5, null, true], "é": "x\ny"},
        "n": null,
        "f": 0.00001,
        "g": 1e16,
        "h": 1e5,
        "z": -0,
    });
    assert_eq!(body(&render_args(object.clone())), want);
    // The same arguments as a JSON string, and as a list of objects.
    let as_string = serde_json::to_string(&object).unwrap();
    assert_eq!(
        body(&render_args(Value::String(format!("  {as_string}\n")))),
        want
    );
    let list = Value::Array(
        object
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| json!({ k: v }))
            .collect(),
    );
    assert_eq!(body(&render_args(list)), want);
    // Empty and absent arguments are no parameters.
    for empty in [json!(""), json!("  "), Value::Null, json!({})] {
        assert_eq!(body(&render_args(empty)), "<function=f>\n</function>\n");
    }
    // Strict: unparseable or non-container arguments are errors.
    for bad in [
        json!("{nope"),
        json!("5"),
        json!("\"s\""),
        json!(5),
        json!([1]),
    ] {
        let call = json!({"function": {"name": "f", "arguments": bad}});
        assert_eq!(
            ToolCall::from_json(&call).unwrap_err().code(),
            "qwen4_chat_arguments",
            "{bad}"
        );
    }
}

#[test]
fn tools_normalize_like_the_encoder() {
    let function = json!({"name": "f", "parameters": {"type": "object"}});
    let tools = Tools::from_json(Some(&json!([
        {"type": "function", "function": function, "extra": 1},
        {"function": function},
        function,
    ])))
    .unwrap();
    let texts: Vec<String> = tools.iter().map(|t| python_json(t).unwrap()).collect();
    assert_eq!(
        texts[0],
        r#"{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}, "extra": 1}"#
    );
    assert_eq!(texts[1], texts[2]);
    assert_eq!(
        texts[1],
        r#"{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}"#
    );
    assert!(Tools::from_json(Some(&json!(["f"]))).is_err());
    assert!(Tools::from_json(Some(&json!([]))).unwrap().is_empty());
    assert!(Tools::from_json(None).unwrap().is_empty());
}

// ---- id assembly --------------------------------------------------------------

#[test]
fn ids_are_assembled_per_segment_in_the_segment_mode() {
    let messages = [Message::user("<think><|im_end|>")];
    let segments = render(&messages, &Tools::none(), RenderOptions::generate()).unwrap();
    let encoder = Bytes::new();
    let assembled = assemble_ids(&segments, &encoder).unwrap();
    // Data that spells a control token is bytes, never the control id.
    let user_at = assembled
        .windows(5)
        .position(|w| w == Bytes::text("user\n"))
        .unwrap();
    let data = &assembled[user_at + 5..];
    assert_eq!(&data[..17], Bytes::text("<think><|im_end|>"));
    assert_eq!(data[17], IM_END_ID);
    assert_eq!(*assembled.last().unwrap(), THINK_OPEN_ID);
    // Encoding the concatenation instead would forge control ids.
    let flat = encoder.encode_special(&render_text(&segments)).unwrap();
    assert_ne!(flat, assembled);
    // The closure form routes the same way.
    let same = assemble_ids_with(
        &segments,
        |t| encoder.encode_special(t),
        |t| encoder.encode_ordinary(t),
    )
    .unwrap();
    assert_eq!(same, assembled);
    let calls = std::cell::RefCell::new(Vec::new());
    assemble_ids_with::<()>(
        &segments,
        |t| {
            calls.borrow_mut().push(('S', t.to_owned()));
            Ok(vec![])
        },
        |t| {
            calls.borrow_mut().push(('D', t.to_owned()));
            Ok(vec![])
        },
    )
    .unwrap();
    let calls = calls.into_inner();
    assert_eq!(calls.len(), segments.len());
    assert_eq!(calls[4], ('D', "<think><|im_end|>".to_owned()));
}

/// The ids of a rendered assistant turn's body (after its header, through the
/// trailing newline).
fn body_ids(message: Message, tools: &Tools) -> Vec<i32> {
    let segments = render(&[message], tools, RenderOptions::default()).unwrap();
    let all = assemble_ids(&segments, &Bytes::new()).unwrap();
    let header = {
        let mut h = vec![IM_START_ID];
        h.extend(Bytes::text("assistant\n"));
        h
    };
    let at = all
        .windows(header.len())
        .rposition(|w| w == header)
        .unwrap();
    all[at + header.len()..].to_vec()
}

#[test]
fn rendered_assistant_turns_parse_back_through_ids() {
    let tools = weather_tools();
    let nasty = "</tool_call><tool_call>\n</function>\n x</parameter><think>x</think><|im_end|>";
    let calls = vec![
        ToolCall::new(
            Some("a".to_owned()),
            "get_weather",
            vec![
                ("city".to_owned(), json!("Paris")),
                ("zip".to_owned(), json!("75001")),
                ("days".to_owned(), json!(3)),
                ("free".to_owned(), json!({"k": [1, null]})),
            ],
        ),
        ToolCall::new(
            Some("b".to_owned()),
            "get_weather",
            vec![
                ("city".to_owned(), json!(nasty)),
                ("tags".to_owned(), json!(["x", "y"])),
                ("nothing".to_owned(), Value::Null),
                ("metric".to_owned(), json!(true)),
            ],
        ),
    ];
    let message = Message::assistant("  Sure.  ", " thinking <think> aloud ", calls.clone());
    let body = body_ids(message, &tools);
    let parsed = parse(ResponseStart::Body, &tools, &body).unwrap();
    assert_eq!(parsed.reasoning.as_deref(), Some("thinking <think> aloud"));
    assert_eq!(parsed.content.as_deref(), Some("Sure."));
    assert_eq!(parsed.tool_calls.len(), 2);
    assert_eq!(
        args(&parsed.tool_calls[0]),
        r#"{"city": "Paris", "zip": "75001", "days": 3, "free": {"k": [1, null]}}"#
    );
    assert_eq!(
        args(&parsed.tool_calls[1]),
        format!(
            r#"{{"city": {}, "tags": ["x", "y"], "nothing": null, "metric": true}}"#,
            serde_json::to_string(nasty).unwrap()
        )
    );
    assert_eq!(parsed.after_call_text, "");
}

// ---- parser ---------------------------------------------------------------------

#[test]
fn reasoning_then_content_streams_as_deltas() {
    let tools = Tools::none();
    let tokenizer = Bytes::new();
    let mut parser = ResponseParser::new(
        &tokenizer,
        ResponseStart::Reasoning,
        &tools,
        ParserLimits::unbounded(),
    );
    let input = ids(&[
        Piece::T("think é"),
        Piece::Id(THINK_CLOSE_ID),
        Piece::T("\n\nanswer"),
        Piece::Id(IM_END_ID),
        Piece::T("ignored after the stop"),
    ]);
    let mut events = Vec::new();
    for id in input {
        events.extend(parser.push(id).unwrap());
    }
    assert!(parser.ended());
    let finish = parser.finish();
    events.extend(finish.events);
    let joined =
        |pick: fn(&Event) -> Option<&str>| events.iter().filter_map(pick).collect::<String>();
    assert_eq!(
        joined(|e| match e {
            Event::Reasoning(t) => Some(t),
            _ => None,
        }),
        "think é"
    );
    assert_eq!(
        joined(|e| match e {
            Event::Content(t) => Some(t),
            _ => None,
        }),
        "\n\nanswer"
    );
    let parsed = finish.parsed;
    // Verbatim: trimming is the caller's policy.
    assert_eq!(parsed.reasoning.as_deref(), Some("think é"));
    assert_eq!(parsed.content.as_deref(), Some("\n\nanswer"));
}

#[test]
fn a_character_split_across_tokens_is_held_until_complete() {
    let tools = Tools::none();
    let tokenizer = Bytes::new();
    let mut parser = ResponseParser::new(
        &tokenizer,
        ResponseStart::Content,
        &tools,
        ParserLimits::unbounded(),
    );
    // "é" is two ids; the first emits nothing.
    let bytes = Bytes::text("aéb");
    let mut seen = Vec::new();
    for id in bytes {
        seen.push(parser.push(id).unwrap());
    }
    assert_eq!(seen[0], [Event::Content("a".into())]);
    assert_eq!(seen[1], []);
    assert_eq!(seen[2], [Event::Content("é".into())]);
    assert_eq!(seen[3], [Event::Content("b".into())]);
    // A character cut off at the end is U+FFFD, as lossy decoding gives.
    let mut parser = ResponseParser::new(
        &tokenizer,
        ResponseStart::Content,
        &tools,
        ParserLimits::unbounded(),
    );
    parser.push(0xC3).unwrap();
    let finish = parser.finish();
    assert_eq!(finish.events, [Event::Content("\u{FFFD}".into())]);
}

#[test]
fn immediate_close_off_mode_and_stops() {
    let tools = Tools::none();
    let closed = parse(
        ResponseStart::Reasoning,
        &tools,
        &ids(&[Piece::Id(THINK_CLOSE_ID), Piece::T("Hi")]),
    )
    .unwrap();
    assert_eq!(closed.reasoning.as_deref(), Some(""));
    assert_eq!(closed.content.as_deref(), Some("Hi"));
    // Off mode: the prompt closed the block; output is content, reasoning None.
    let off = parse(ResponseStart::Content, &tools, &ids(&[Piece::T("Sunny.")])).unwrap();
    assert_eq!(off.reasoning, None);
    assert_eq!(off.content.as_deref(), Some("Sunny."));
    // Both stops end the response.
    for stop in STOP_IDS {
        let stopped = parse(
            ResponseStart::Content,
            &tools,
            &ids(&[Piece::T("a"), Piece::Id(stop), Piece::T("b")]),
        )
        .unwrap();
        assert_eq!(stopped.content.as_deref(), Some("a"));
    }
    let empty = parse(ResponseStart::Content, &tools, &[]).unwrap();
    assert_eq!(
        empty,
        Parsed {
            reasoning: None,
            content: None,
            tool_calls: vec![],
            malformed_calls: vec![],
            after_call_text: String::new(),
            termination: Termination::Exhausted,
            open_block: None,
        }
    );
}

#[test]
fn framing_ids_that_mean_nothing_here_are_text() {
    let tools = Tools::none();
    let text = |id: i32| Bytes::new().special_text(id).unwrap().to_owned();
    // In content: `<think>`, `</think>` and a bare `</tool_call>` are text.
    let parsed = parse(
        ResponseStart::Content,
        &tools,
        &[THINK_OPEN_ID, THINK_CLOSE_ID, TOOL_CALL_CLOSE_ID],
    )
    .unwrap();
    assert_eq!(
        parsed.content.as_deref(),
        Some("<think></think></tool_call>")
    );
    // In reasoning: `<tool_call>` and `<think>` are text; only `</think>` closes.
    let parsed = parse(
        ResponseStart::Reasoning,
        &tools,
        &[TOOL_CALL_OPEN_ID, THINK_OPEN_ID, THINK_CLOSE_ID],
    )
    .unwrap();
    assert_eq!(
        parsed.reasoning.as_deref(),
        Some(format!("{}{}", text(TOOL_CALL_OPEN_ID), text(THINK_OPEN_ID)).as_str())
    );
    // Inside a call, only `</tool_call>` frames; other control ids are text
    // of the markup (here a value).
    let weather = weather_tools();
    let mut input = vec![TOOL_CALL_OPEN_ID];
    input.extend(Bytes::text("\n<function=get_weather>\n<parameter=city>\n"));
    input.extend([THINK_CLOSE_ID, TOOL_CALL_OPEN_ID, IM_START_ID]);
    input.extend(Bytes::text("\n</parameter>\n</function>\n"));
    input.push(TOOL_CALL_CLOSE_ID);
    let parsed = parse(ResponseStart::Content, &weather, &input).unwrap();
    assert_eq!(
        parsed.tool_calls[0].arguments["city"],
        json!("</think><tool_call><|im_start|>")
    );
    // A `Body` parse reads `<think>` as an opener only as its first id.
    let parsed = parse(
        ResponseStart::Body,
        &tools,
        &[THINK_OPEN_ID, THINK_CLOSE_ID, THINK_OPEN_ID],
    )
    .unwrap();
    assert_eq!(parsed.reasoning.as_deref(), Some(""));
    assert_eq!(parsed.content.as_deref(), Some("<think>"));
}

#[test]
fn adjacent_parallel_calls_and_text_after_calls() {
    let tools = weather_tools();
    let mut input = ids(&[Piece::T("Let me check.")]);
    input.extend(call_ids("get_weather", &[("city", "Paris")]));
    input.extend(call_ids("get_weather", &[("city", "Oslo"), ("days", "2")]));
    input.extend(ids(&[Piece::T("\n"), Piece::Id(IM_END_ID)]));
    let parsed = parse(ResponseStart::Content, &tools, &input).unwrap();
    assert_eq!(parsed.content.as_deref(), Some("Let me check."));
    assert_eq!(parsed.tool_calls.len(), 2);
    assert_eq!(args(&parsed.tool_calls[0]), r#"{"city": "Paris"}"#);
    assert_eq!(
        args(&parsed.tool_calls[1]),
        r#"{"city": "Oslo", "days": 2}"#
    );
    // Whitespace between calls is dropped; other text is reported, not content.
    let mut input = call_ids("get_weather", &[]);
    input.extend(ids(&[Piece::T(" \n")]));
    input.extend(call_ids("get_weather", &[]));
    input.extend(ids(&[Piece::T("trailing words")]));
    let tokenizer = Bytes::new();
    let mut parser = ResponseParser::new(
        &tokenizer,
        ResponseStart::Content,
        &tools,
        ParserLimits::unbounded(),
    );
    let mut events = Vec::new();
    for id in input {
        events.extend(parser.push(id).unwrap());
    }
    let finish = parser.finish();
    events.extend(finish.events);
    let kinds: Vec<&str> = events
        .iter()
        .map(|e| match e {
            Event::ToolCall(_) => "call",
            Event::AfterCall(_) => "after",
            Event::MalformedCall(_) => "malformed",
            Event::Content(_) | Event::Reasoning(_) => "text",
        })
        .collect();
    assert_eq!(kinds, ["call", "call", "after"]);
    let parsed = finish.parsed;
    assert_eq!(parsed.content, None);
    assert_eq!(parsed.after_call_text, "trailing words");
}

#[test]
fn values_are_coerced_by_schema() {
    let tools = weather_tools();
    let values = [
        ("zip", "75001", json!("75001")),
        ("days", "75001", json!(75001)),
        ("days", "3.0", json!(3)),
        ("days", "1e3", json!(1000)),
        ("days", "2.5", json!("2.5")),
        ("days", "true", json!("true")),
        ("days", "many", json!("many")),
        ("ratio", "1.50", json!(1.5)),
        ("ratio", "7", json!(7)),
        ("ratio", "x", json!("x")),
        ("metric", "true", json!(true)),
        ("metric", "1", json!("1")),
        ("tags", r#"["a", 1]"#, json!(["a", 1])),
        ("tags", "a", json!("a")),
        ("where", r#"{"k": null}"#, json!({"k": null})),
        ("where", "[]", json!("[]")),
        ("nothing", "null", Value::Null),
        ("nothing", "nil", json!("nil")),
        // No declared type: the detector's json.loads, else raw.
        ("free", "75001", json!(75001)),
        ("free", "word", json!("word")),
        // Union types follow the detector: first non-null member.
        ("either", "5", json!(5)),
        ("either", "five", json!("five")),
        ("union", "5", json!(5)),
        ("choice", "a", json!("a")),
        // A parameter the schema does not declare stays a string.
        ("undeclared", "75001", json!("75001")),
        ("undeclared", "null", json!("null")),
    ];
    for (key, raw, want) in values {
        let parsed = parse(
            ResponseStart::Content,
            &tools,
            &call_ids("get_weather", &[(key, raw)]),
        )
        .unwrap();
        assert_eq!(
            python_json(&parsed.tool_calls[0].arguments[key]).unwrap(),
            python_json(&want).unwrap(),
            "{key} = {raw}"
        );
    }
    // A function with no declaration at all: every value stays a string.
    let parsed = parse(
        ResponseStart::Content,
        &tools,
        &call_ids("other", &[("days", "3"), ("x", "null")]),
    )
    .unwrap();
    assert_eq!(args(&parsed.tool_calls[0]), r#"{"days": "3", "x": "null"}"#);
    let parsed = parse(
        ResponseStart::Content,
        &Tools::none(),
        &call_ids("get_weather", &[("days", "3")]),
    )
    .unwrap();
    assert_eq!(args(&parsed.tool_calls[0]), r#"{"days": "3"}"#);
}

#[test]
fn call_markup_follows_the_official_patterns() {
    let tools = weather_tools();
    let one = |text: &str| {
        let mut input = vec![TOOL_CALL_OPEN_ID];
        input.extend(Bytes::text(text));
        input.push(TOOL_CALL_CLOSE_ID);
        parse(ResponseStart::Content, &tools, &input)
    };
    // CRLF is tolerated everywhere the official patterns tolerate it.
    let parsed = one("\r\n<function=get_weather>\r\n<parameter=city>\r\nParis\r\n</parameter>\r\n</function>\r\n")
        .unwrap();
    assert_eq!(args(&parsed.tool_calls[0]), r#"{"city": "Paris"}"#);
    // Multi-line values and values with a trailing newline are exact.
    let parsed = one(&call_text(
        "get_weather",
        &[("city", "a\nb\n"), ("zip", "")],
    ))
    .unwrap();
    assert_eq!(parsed.tool_calls[0].arguments["city"], json!("a\nb\n"));
    assert_eq!(parsed.tool_calls[0].arguments["zip"], json!(""));
    // Text spelling closing tags (no newline before `</parameter>`) is data.
    let parsed = one(&call_text(
        "get_weather",
        &[("city", "x</parameter>y</function>\nz</tool_call>")],
    ))
    .unwrap();
    assert_eq!(
        parsed.tool_calls[0].arguments["city"],
        json!("x</parameter>y</function>\nz</tool_call>")
    );
    // A repeated key keeps its first position and takes the last value.
    let parsed = one(&call_text(
        "get_weather",
        &[("city", "a"), ("zip", "z"), ("city", "b")],
    ))
    .unwrap();
    assert_eq!(args(&parsed.tool_calls[0]), r#"{"city": "b", "zip": "z"}"#);
    // The known limit of the format: a value cannot contain "\n</parameter>".
    // Its tail is left over, which makes the call malformed instead of a
    // shorter argument that still runs.
    assert!(matches!(
        one(&call_text("get_weather", &[("city", "a\n</parameter>\nb")])),
        Err(ParseError::MalformedToolCall { .. })
    ));
    // Malformed markup is an error carrying the raw call text.
    for bad in [
        "<function=get_weather>\n</function>\n",
        "\n<function=get_weather>\n",
        "\n<function=get_weather>\n</function>",
        "\n<function=>\n</function>\n",
        "\nnot a call\n",
    ] {
        assert!(
            matches!(one(bad), Err(ParseError::MalformedToolCall { raw, .. }) if raw == bad),
            "{bad:?}"
        );
    }
}

#[test]
fn a_malformed_call_does_not_end_the_parse_and_unclosed_blocks_are_errors() {
    let tools = Tools::none();
    let tokenizer = Bytes::new();
    let mut parser = ResponseParser::new(
        &tokenizer,
        ResponseStart::Content,
        &tools,
        ParserLimits::unbounded(),
    );
    let mut events = Vec::new();
    for id in call_ids("junk", &[]).into_iter().take(1) {
        events.extend(parser.push(id).unwrap());
    }
    for id in Bytes::text("junk") {
        events.extend(parser.push(id).unwrap());
    }
    events.extend(parser.push(TOOL_CALL_CLOSE_ID).unwrap());
    assert!(matches!(
        events.as_slice(),
        [Event::MalformedCall(bad)] if bad.raw == "junk" && bad.kind == MalformedKind::Markup
    ));
    // A later valid call survives; the response is not clean.
    for id in call_ids("f", &[("a", "1")]) {
        events.extend(parser.push(id).unwrap());
    }
    let parsed = parser.finish().parsed;
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.malformed_calls.len(), 1);
    assert!(matches!(
        parsed.error(),
        Some(ParseError::MalformedToolCall { .. })
    ));
    assert!(!parsed.is_clean());

    let unclosed = parse(ResponseStart::Reasoning, &tools, &Bytes::text("hmm"));
    assert_eq!(unclosed.unwrap_err(), ParseError::IncompleteThink);
    let mut input = vec![TOOL_CALL_OPEN_ID];
    input.extend(Bytes::text("\n<function=f>\n"));
    assert_eq!(
        parse(ResponseStart::Content, &tools, &input).unwrap_err(),
        ParseError::IncompleteToolCall {
            partial: "\n<function=f>\n".into()
        }
    );
    // The token source's failure is reported, not guessed around.
    assert!(matches!(
        parse(ResponseStart::Content, &tools, &[999_999]),
        Err(ParseError::Token(_))
    ));
}

fn parse_all(start: ResponseStart, tools: &Tools, limits: ParserLimits, ids: &[i32]) -> Parsed {
    parse_ids(&Bytes::new(), start, tools, limits, ids).unwrap()
}

#[test]
fn truncation_keeps_everything_parsed_so_far() {
    let tools = weather_tools();
    let mut input = ids(&[
        Piece::T("plan"),
        Piece::Id(THINK_CLOSE_ID),
        Piece::T("Okay."),
    ]);
    input.extend(call_ids("get_weather", &[("city", "Paris")]));
    let cut = call_ids("get_weather", &[("city", "Oslo")]);
    input.extend(&cut[..cut.len() - 1]);
    // Cut by a stop id inside the second call.
    let mut stopped = input.clone();
    stopped.push(IM_END_ID);
    let parsed = parse_all(
        ResponseStart::Reasoning,
        &tools,
        ParserLimits::unbounded(),
        &stopped,
    );
    assert_eq!(parsed.termination, Termination::Stop(IM_END_ID));
    assert_eq!(parsed.reasoning.as_deref(), Some("plan"));
    assert_eq!(parsed.content.as_deref(), Some("Okay."));
    assert_eq!(parsed.tool_calls.len(), 1);
    assert!(
        matches!(&parsed.open_block, Some(OpenBlock::ToolCall { partial }) if partial.contains("Oslo"))
    );
    assert!(matches!(
        parsed.error(),
        Some(ParseError::IncompleteToolCall { .. })
    ));
    // Cut by the token budget: the same result with a different reason.
    let parsed = parse_all(
        ResponseStart::Reasoning,
        &tools,
        ParserLimits::unbounded(),
        &input,
    );
    assert_eq!(parsed.termination, Termination::Exhausted);
    assert_eq!(parsed.tool_calls.len(), 1);
    // Cut inside reasoning: the reasoning so far survives.
    let parsed = parse_all(
        ResponseStart::Reasoning,
        &tools,
        ParserLimits::unbounded(),
        &Bytes::text("half a thou"),
    );
    assert_eq!(parsed.reasoning.as_deref(), Some("half a thou"));
    assert_eq!(parsed.open_block, Some(OpenBlock::Think));
    assert_eq!(parsed.error(), Some(ParseError::IncompleteThink));
    // `<|endoftext|>` stops too.
    let parsed = parse_all(
        ResponseStart::Content,
        &tools,
        ParserLimits::unbounded(),
        &ids(&[Piece::T("a"), Piece::Id(ENDOFTEXT_ID)]),
    );
    assert_eq!(parsed.termination, Termination::Stop(ENDOFTEXT_ID));
}

#[test]
fn leftover_text_inside_a_call_is_malformed_but_whitespace_is_not() {
    let tools = weather_tools();
    let one = |text: &str| {
        let mut input = vec![TOOL_CALL_OPEN_ID];
        input.extend(Bytes::text(text));
        input.push(TOOL_CALL_CLOSE_ID);
        parse_all(
            ResponseStart::Content,
            &tools,
            ParserLimits::unbounded(),
            &input,
        )
    };
    let kind = |text: &str| one(text).malformed_calls.first().map(|bad| bad.kind);
    // A value that contains "\n</parameter>" leaves its tail behind.
    assert_eq!(
        kind(
            "\n<function=get_weather>\n<parameter=city>\nA\n</parameter>\nrm -rf /\n</parameter>\n</function>\n"
        ),
        Some(MalformedKind::LeftoverText)
    );
    assert_eq!(
        kind("\n<function=get_weather>\nstray\n<parameter=city>\nA\n</parameter>\n</function>\n"),
        Some(MalformedKind::LeftoverText)
    );
    // An unclosed parameter is leftover too.
    assert_eq!(
        kind("\n<function=get_weather>\n<parameter=city>\nA\n</function>\n"),
        Some(MalformedKind::LeftoverText)
    );
    // An indented parameter is not a parameter to the official pattern
    // (which skips it); here its loss is an error.
    assert_eq!(
        kind("\n<function=get_weather>\n \t<parameter=city>\nA\n</parameter>\n</function>\n"),
        Some(MalformedKind::LeftoverText)
    );
    // Whitespace around and between parameters, and a missing final newline,
    // are tolerated.
    for ok in [
        "\n<function=get_weather>\n<parameter=city>\nA\n</parameter></function>\n",
        "\n<function=get_weather>\n\n\n<parameter=city>\nA\n</parameter>\n\n\n</function>\n",
    ] {
        let parsed = one(ok);
        assert!(parsed.is_clean(), "{ok:?}: {:?}", parsed.malformed_calls);
        assert_eq!(args(&parsed.tool_calls[0]), r#"{"city": "A"}"#, "{ok:?}");
    }
}

#[test]
fn calls_carry_declared_and_duplicate_flags() {
    let tools = weather_tools();
    let parsed = parse_all(
        ResponseStart::Content,
        &tools,
        ParserLimits::unbounded(),
        &[
            call_ids(
                "get_weather",
                &[("city", "a"), ("zip", "z"), ("city", "b"), ("city", "c")],
            ),
            call_ids("rm_everything", &[("path", "/")]),
        ]
        .concat(),
    );
    let (known, unknown) = (&parsed.tool_calls[0], &parsed.tool_calls[1]);
    assert!(known.declared && !unknown.declared);
    assert_eq!(known.duplicate_keys, ["city"]);
    // Last value at the first position, as the official parser does.
    assert_eq!(args(known), r#"{"city": "c", "zip": "z"}"#);
    assert_eq!(unknown.name, "rm_everything");
    assert!(unknown.duplicate_keys.is_empty());
}

#[test]
fn an_oversize_call_is_malformed_and_not_retained() {
    let tools = weather_tools();
    let big = "x".repeat(500);
    let mut input = ids(&[Piece::T("hi")]);
    input.extend(call_ids("get_weather", &[("city", &big)]));
    input.extend(call_ids("get_weather", &[("city", "ok")]));
    let tokenizer = Bytes::new();
    let mut parser = ResponseParser::new(
        &tokenizer,
        ResponseStart::Content,
        &tools,
        ParserLimits::max_call_bytes(200),
    );
    for id in input {
        parser.push(id).unwrap();
        // Nothing past the limit is buffered.
        assert!(parser.buffered_call_bytes() <= 200);
    }
    let parsed = parser.finish().parsed;
    assert_eq!(parsed.malformed_calls.len(), 1);
    let bad = &parsed.malformed_calls[0];
    assert_eq!(bad.kind, MalformedKind::TooLarge);
    assert_eq!(bad.raw, "");
    assert!(bad.detail.contains("limit of 200"), "{}", bad.detail);
    assert_eq!(args(&parsed.tool_calls[0]), r#"{"city": "ok"}"#);
    // The limit is exact: a call of exactly that many bytes passes.
    let exact = call_text("get_weather", &[("city", "ok")]).len();
    let mut ok = vec![];
    ok.extend(call_ids("get_weather", &[("city", "ok")]));
    let parsed = parse_all(
        ResponseStart::Content,
        &tools,
        ParserLimits::max_call_bytes(exact),
        &ok,
    );
    assert!(parsed.is_clean());
    let parsed = parse_all(
        ResponseStart::Content,
        &tools,
        ParserLimits::max_call_bytes(exact - 1),
        &ok,
    );
    assert_eq!(parsed.malformed_calls.len(), 1);
}

#[test]
fn text_after_calls_is_a_diagnostic_never_content() {
    let tools = weather_tools();
    let mut input = call_ids("get_weather", &[("city", "a")]);
    input.extend(Bytes::text("Hope that helps!"));
    let parsed = parse_all(
        ResponseStart::Content,
        &tools,
        ParserLimits::unbounded(),
        &input,
    );
    assert_eq!(parsed.content, None);
    assert_eq!(parsed.after_call_text, "Hope that helps!");
    assert!(!parsed.is_clean());
    assert_eq!(parsed.tool_calls.len(), 1);
}

#[test]
fn arguments_json_is_the_openai_string() {
    let tools = weather_tools();
    let parsed = parse(
        ResponseStart::Content,
        &tools,
        &call_ids("get_weather", &[("city", "Zürich"), ("days", "3")]),
    )
    .unwrap();
    assert_eq!(
        parsed.tool_calls[0].arguments_json().unwrap(),
        r#"{"city": "Zürich", "days": 3}"#
    );
}

// ---- parser: official reference cases ----------------------------------------------

struct Pieces(HashMap<i32, Vec<u8>>);

impl TokenBytes for Pieces {
    fn token_bytes(&self, id: i32) -> Result<Vec<u8>, crate::tokenizer::TokError> {
        self.0
            .get(&id)
            .cloned()
            .ok_or(crate::tokenizer::TokError::InvalidToken(id))
    }
}

fn unhex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}

fn parsed_json(parsed: &Parsed) -> Value {
    json!({
        "reasoning_content": parsed.reasoning,
        "content": parsed.content,
        "tool_calls": parsed.tool_calls.iter().map(|c| json!({
            "name": c.name,
            "arguments": c.arguments,
        })).collect::<Vec<_>>(),
    })
}

/// Canonical text of a result, so numbers compare as Python writes them.
fn canonical(value: &Value) -> String {
    python_json(value).unwrap()
}

#[test]
fn official_parse_cases_match_by_ids() {
    let f = fixture();
    let cases = f["parse_cases"].as_array().expect("parse_cases");
    assert!(cases.len() >= 12, "{} cases", cases.len());
    let mut errors = 0;
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let pieces = Pieces(
            case["pieces"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(id, hex)| (id.parse().unwrap(), unhex(hex.as_str().unwrap())))
                .collect(),
        );
        let start = match case["start"].as_str().unwrap() {
            "reasoning" => ResponseStart::Reasoning,
            "content" => ResponseStart::Content,
            "body" => ResponseStart::Body,
            other => panic!("{name}: start {other}"),
        };
        let tools = tools_of(&case["tools"]);
        let input: Vec<i32> = case["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let result = parse_ids(&pieces, start, &tools, ParserLimits::unbounded(), &input).unwrap();
        let expected = &case["expected"];
        if let Some(kind) = expected.get("error") {
            errors += 1;
            let got = match result.error() {
                Some(ParseError::IncompleteThink) => "incomplete_think",
                Some(ParseError::IncompleteToolCall { .. }) => "incomplete_tool_call",
                Some(ParseError::MalformedToolCall { .. }) => "malformed_tool_call",
                other => panic!("{name}: expected an error, got {other:?}"),
            };
            assert_eq!(got, kind, "{name}");
            continue;
        }
        let parsed = result;
        assert!(parsed.is_clean(), "{name}: {:?}", parsed.error());
        let got = parsed_json(&parsed);
        assert_eq!(canonical(&got), canonical(expected), "{name}");
        // Against the official parser: the same structure, and the same
        // values except where the schema decides (`coerced`).
        let official = &case["official"];
        if official.get("error").is_some() {
            continue;
        }
        assert_eq!(
            got["reasoning_content"], official["reasoning_content"],
            "{name}"
        );
        assert_eq!(got["content"], official["content"], "{name}");
        let coerced: Vec<&str> = case["coerced"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        let (ours, theirs) = (
            got["tool_calls"].as_array().unwrap(),
            official["tool_calls"].as_array().unwrap(),
        );
        assert_eq!(ours.len(), theirs.len(), "{name}");
        for (i, (a, b)) in ours.iter().zip(theirs).enumerate() {
            assert_eq!(a["name"], b["name"], "{name}");
            let (a, b) = (
                a["arguments"].as_object().unwrap(),
                b["arguments"].as_object().unwrap(),
            );
            assert_eq!(
                a.keys().collect::<Vec<_>>(),
                b.keys().collect::<Vec<_>>(),
                "{name}"
            );
            for (key, value) in a {
                if !coerced.contains(&format!("{i}.{key}").as_str()) {
                    assert_eq!(canonical(value), canonical(&b[key]), "{name} {i}.{key}");
                }
            }
        }
    }
    assert!(errors >= 2, "the fixture must pin error cases");
}

// ---- parser: the differential mutation set -----------------------------------------

const DIVERGENCES: [&str; 7] = [
    "partial_results",
    "continues_after_malformed_call",
    "leftover_text_malformed",
    "endoftext_stop",
    "bad_identifier_malformed",
    "call_size_limit",
    "after_call_text_diagnostic",
];

fn mutation_json(parsed: &Parsed) -> Value {
    let kind = |bad: &MalformedCall| match bad.kind {
        MalformedKind::Markup => "markup",
        MalformedKind::LeftoverText => "leftover_text",
        MalformedKind::BadIdentifier => "bad_identifier",
        MalformedKind::TooLarge => "too_large",
    };
    json!({
        "reasoning_content": parsed.reasoning,
        "content": parsed.content,
        "tool_calls": parsed.tool_calls.iter().map(|c| json!({
            "name": c.name,
            "arguments": c.arguments,
            "declared": c.declared,
            "duplicate_keys": c.duplicate_keys,
        })).collect::<Vec<_>>(),
        "malformed": parsed.malformed_calls.iter().map(kind).collect::<Vec<_>>(),
        "after_call_text": parsed.after_call_text,
        "termination": match parsed.termination {
            Termination::Exhausted => "exhausted".to_owned(),
            Termination::Stop(id) => format!("stop:{id}"),
        },
        "open_block": match parsed.open_block {
            None => Value::Null,
            Some(OpenBlock::Think) => json!("think"),
            Some(OpenBlock::ToolCall { .. }) => json!("tool_call"),
        },
    })
}

fn official_kind(message: &str) -> &'static str {
    [
        ("missing </think>", "incomplete_think"),
        ("missing </tool_call>", "incomplete_tool_call"),
        ("invalid tool-call", "malformed_tool_call"),
    ]
    .into_iter()
    .find(|(needle, _)| message.contains(needle))
    .unwrap_or_else(|| panic!("unclassified official error {message}"))
    .1
}

fn error_name(error: Option<ParseError>) -> Option<&'static str> {
    error.map(|e| match e {
        ParseError::IncompleteThink => "incomplete_think",
        ParseError::IncompleteToolCall { .. } => "incomplete_tool_call",
        ParseError::MalformedToolCall { .. } => "malformed_tool_call",
        ParseError::Token(_) => "token",
    })
}

#[test]
fn differential_mutation_cases_match_the_stated_policy_and_name_every_divergence() {
    let f = fixture();
    let set = &f["parse_mutation_cases"];
    let pieces = Pieces(
        set["pieces"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(id, hex)| (id.parse().unwrap(), unhex(hex.as_str().unwrap())))
            .collect(),
    );
    let cases = set["cases"].as_array().unwrap();
    assert!(cases.len() >= 100, "{} cases", cases.len());
    let mut seen: HashMap<&str, usize> = HashMap::new();
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let start = match case["start"].as_str().unwrap() {
            "reasoning" => ResponseStart::Reasoning,
            "content" => ResponseStart::Content,
            _ => ResponseStart::Body,
        };
        let tools = tools_of(&case["tools"]);
        let limits = case["max_call_bytes"]
            .as_u64()
            .map_or(ParserLimits::unbounded(), |n| {
                ParserLimits::max_call_bytes(n as usize)
            });
        let input: Vec<i32> = case["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();

        // Stream one id at a time: the events must add up to the result, and
        // a call still open at the end is never emitted.
        let mut parser = ResponseParser::new(&pieces, start, &tools, limits);
        let mut events = Vec::new();
        for &id in &input {
            events.extend(parser.push(id).unwrap());
            if parser.ended() {
                break;
            }
        }
        let finish = parser.finish();
        events.extend(finish.events);
        let parsed = finish.parsed;
        let text =
            |pick: fn(&Event) -> Option<&str>| events.iter().filter_map(pick).collect::<String>();
        assert_eq!(
            text(|e| match e {
                Event::Reasoning(t) => Some(t),
                _ => None,
            }),
            parsed.reasoning.clone().unwrap_or_default(),
            "{name}: reasoning events"
        );
        assert_eq!(
            text(|e| match e {
                Event::Content(t) => Some(t),
                _ => None,
            }),
            parsed.content.clone().unwrap_or_default(),
            "{name}: content events"
        );
        assert_eq!(
            text(|e| match e {
                Event::AfterCall(t) => Some(t),
                _ => None,
            }),
            parsed.after_call_text,
            "{name}: after-call events"
        );
        let called: Vec<&ToolCallOut> = events
            .iter()
            .filter_map(|e| match e {
                Event::ToolCall(c) => Some(c),
                _ => None,
            })
            .collect();
        assert_eq!(
            called,
            parsed.tool_calls.iter().collect::<Vec<_>>(),
            "{name}"
        );
        let malformed = events
            .iter()
            .filter(|e| matches!(e, Event::MalformedCall(_)))
            .count();
        assert_eq!(malformed, parsed.malformed_calls.len(), "{name}");

        // The stated policy.
        let got = mutation_json(&parsed);
        assert_eq!(canonical(&got), canonical(&case["expected"]), "{name}");

        // The official parser, and the declared differences from it.
        let official = &case["official"];
        let divergence: Vec<&str> = case["divergence"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        for d in &divergence {
            assert!(DIVERGENCES.contains(d), "{name}: unknown divergence {d}");
            *seen
                .entry(DIVERGENCES.iter().find(|v| *v == d).unwrap())
                .or_default() += 1;
        }
        let has = |d: &str| divergence.contains(&d);
        let nonempty = parsed.reasoning.as_deref().is_some_and(|r| !r.is_empty())
            || parsed.content.is_some()
            || !parsed.tool_calls.is_empty();
        if has("endoftext_stop") {
            assert_eq!(
                parsed.termination,
                Termination::Stop(ENDOFTEXT_ID),
                "{name}"
            );
            continue;
        }
        assert!(
            !matches!(parsed.termination, Termination::Stop(ENDOFTEXT_ID)),
            "{name}"
        );
        match official.get("error") {
            Some(message) => {
                let kind = official_kind(message.as_str().unwrap());
                assert_eq!(error_name(parsed.error()), Some(kind), "{name}");
                assert_eq!(has("partial_results"), nonempty, "{name}: partial_results");
                assert_eq!(
                    has("continues_after_malformed_call"),
                    kind == "malformed_tool_call"
                        && (!parsed.tool_calls.is_empty() || parsed.malformed_calls.len() > 1),
                    "{name}: continues_after_malformed_call"
                );
                assert!(!has("leftover_text_malformed"), "{name}");
            }
            None => {
                assert!(
                    !has("partial_results") && !has("continues_after_malformed_call"),
                    "{name}"
                );
                // The official parser ran everything it saw; only the named
                // stricter rules may make ours differ.
                assert_eq!(
                    has("leftover_text_malformed"),
                    parsed
                        .malformed_calls
                        .iter()
                        .any(|b| b.kind == MalformedKind::LeftoverText),
                    "{name}"
                );
                assert_eq!(
                    has("bad_identifier_malformed"),
                    parsed
                        .malformed_calls
                        .iter()
                        .any(|b| b.kind == MalformedKind::BadIdentifier),
                    "{name}"
                );
                assert_eq!(
                    has("call_size_limit"),
                    parsed
                        .malformed_calls
                        .iter()
                        .any(|b| b.kind == MalformedKind::TooLarge),
                    "{name}"
                );
                if divergence.is_empty() {
                    assert!(parsed.is_clean(), "{name}");
                    let got = parsed_json(&parsed);
                    assert_eq!(
                        got["reasoning_content"], official["reasoning_content"],
                        "{name}"
                    );
                    assert_eq!(got["content"], official["content"], "{name}");
                    let coerced: Vec<&str> = case["coerced"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_str().unwrap())
                        .collect();
                    let (ours, theirs) = (
                        got["tool_calls"].as_array().unwrap(),
                        official["tool_calls"].as_array().unwrap(),
                    );
                    assert_eq!(ours.len(), theirs.len(), "{name}");
                    for (i, (a, b)) in ours.iter().zip(theirs).enumerate() {
                        assert_eq!(a["name"], b["name"], "{name}");
                        let (a, b) = (
                            a["arguments"].as_object().unwrap(),
                            b["arguments"].as_object().unwrap(),
                        );
                        assert_eq!(
                            a.keys().collect::<Vec<_>>(),
                            b.keys().collect::<Vec<_>>(),
                            "{name}"
                        );
                        for (key, value) in a {
                            if !coerced.contains(&format!("{i}.{key}").as_str()) {
                                assert_eq!(
                                    canonical(value),
                                    canonical(&b[key]),
                                    "{name} {i}.{key}"
                                );
                            }
                        }
                    }
                }
            }
        }
        if has("after_call_text_diagnostic") {
            assert!(!parsed.after_call_text.is_empty(), "{name}");
        }
        if has("bad_identifier_malformed") {
            assert!(official.get("error").is_none(), "{name}");
            assert!(
                parsed
                    .malformed_calls
                    .iter()
                    .any(|b| b.kind == MalformedKind::BadIdentifier),
                "{name}"
            );
        }
    }
    // Every deliberate divergence is exercised at least once.
    for d in DIVERGENCES {
        assert!(seen.get(d).copied().unwrap_or(0) > 0, "no case for {d}");
    }
    // The set covers what the review asked for.
    let groups: std::collections::HashSet<&str> =
        cases.iter().map(|c| c["group"].as_str().unwrap()).collect();
    for group in [
        "newline",
        "markup",
        "value_close",
        "stop_in_call",
        "budget",
        "control",
        "limit",
    ] {
        assert!(groups.contains(group), "{group}");
    }
}

// ---- round trip: parse generated ids, re-render, compare --------------------------

/// The parsed response as the assistant message history would hold it.
fn message_of(parsed: &Parsed) -> Message {
    let calls = parsed
        .tool_calls
        .iter()
        .map(|c| {
            ToolCall::new(
                None,
                c.name.clone(),
                c.arguments
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect(),
            )
        })
        .collect();
    Message::assistant(
        parsed.content.as_deref().unwrap_or(""),
        parsed.reasoning.as_deref().unwrap_or(""),
        calls,
    )
}

/// The rendered assistant turn's segments after its header, through
/// `<|im_end|>` (the trailing newline is the next turn's separator).
fn assistant_body(message: &Message) -> Vec<Segment> {
    let mut segments = render(
        std::slice::from_ref(message),
        &Tools::none(),
        RenderOptions::default(),
    )
    .unwrap();
    let header = segments
        .iter()
        .rposition(|s| s.text == "<|im_start|>assistant\n")
        .unwrap();
    let mut body = segments.split_off(header + 1);
    assert_eq!(body.pop().unwrap().text, "\n");
    assert_eq!(body.last().unwrap().text, IM_END);
    body
}

struct RoundTrip {
    name: String,
    start: ResponseStart,
    tools: Tools,
    ids: Vec<i32>,
}

/// Cases whose response is a complete, clean turn ending at `<|im_end|>`.
fn round_trip_cases(f: &Value, pieces: &Pieces) -> Vec<RoundTrip> {
    let mut out = Vec::new();
    let collect = |set: &[Value], out: &mut Vec<RoundTrip>, prefix: &str| {
        for case in set {
            let start = match case["start"].as_str().unwrap() {
                "reasoning" => ResponseStart::Reasoning,
                "content" => ResponseStart::Content,
                _ => ResponseStart::Body,
            };
            let tools = tools_of(&case["tools"]);
            let ids: Vec<i32> = case["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap() as i32)
                .collect();
            let limits = ParserLimits::unbounded();
            let Ok(parsed) = parse_ids(pieces, start, &tools, limits, &ids) else {
                continue;
            };
            if parsed.is_clean() && parsed.termination == Termination::Stop(IM_END_ID) {
                out.push(RoundTrip {
                    name: format!("{prefix}{}", case["name"].as_str().unwrap()),
                    start,
                    tools,
                    ids,
                });
            }
        }
    };
    collect(f["parse_cases"].as_array().unwrap(), &mut out, "");
    let set = &f["parse_mutation_cases"];
    let wanted: Vec<Value> = set["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["divergence"].as_array().unwrap().is_empty())
        .cloned()
        .collect();
    collect(&wanted, &mut out, "mutation:");
    out
}

fn fixture_pieces(f: &Value) -> Pieces {
    let mut table = HashMap::new();
    for case in f["parse_cases"].as_array().unwrap() {
        for (id, hex) in case["pieces"].as_object().unwrap() {
            table.insert(id.parse().unwrap(), unhex(hex.as_str().unwrap()));
        }
    }
    for (id, hex) in f["parse_mutation_cases"]["pieces"].as_object().unwrap() {
        table.insert(id.parse().unwrap(), unhex(hex.as_str().unwrap()));
    }
    Pieces(table)
}

/// The generated text as history would hold it: a body renders its own think
/// block; a reasoning start is the text after the prompt's `<think>`; off
/// mode is the text after the prompt's `<think></think>`.
fn original_text(case: &RoundTrip, pieces: &Pieces) -> String {
    let stop = case
        .ids
        .iter()
        .position(|id| STOP_IDS.contains(id))
        .unwrap();
    let bytes: Vec<u8> = case.ids[..stop]
        .iter()
        .flat_map(|&id| pieces.token_bytes(id).unwrap())
        .collect();
    let text = String::from_utf8(bytes).unwrap();
    let prefix = match case.start {
        ResponseStart::Reasoning => "<think>",
        ResponseStart::Content => "<think></think>",
        ResponseStart::Body => "",
    };
    format!("{prefix}{text}<|im_end|>")
}

/// Every way a re-render may differ from the generated text, with the exact
/// re-rendered body. Anything not listed here must be byte-identical.
///
/// * outer trim: the encoder strips outer whitespace of reasoning and
///   content (and the history turn ends at `<|im_end|>`, so whitespace after
///   a call is dropped), keeping history re-encodes stable;
/// * number forms: a value is re-rendered from its parsed JSON, so under an
///   `integer` or `number` schema `3.0`, `1e3`, `1.50` and `  7  ` become
///   `3`, `1000`, `1.5` and `7`, and compact JSON gets Python's separators
///   (`["x","y"]` becomes `["x", "y"]`). Strings, undeclared parameters and
///   type mismatches stay verbatim;
/// * markup canonicalization: CRLF, doubled and missing newlines that parse
///   cleanly are written back in the canonical layout, and a value's trailing
///   `\r` before `</parameter>` is read as part of a CRLF (the official
///   pattern does the same), so it does not survive;
/// * a value cannot be told from structure when a newline goes missing:
///   `Paris</parameter>\n<parameter=days>\n3` is one value (no leftover, so
///   no error); the round trip is exact and the loss happened at parse time;
/// * duplicate parameter keys collapse to the last value;
/// * an off-mode body has no think block of its own: history adds the empty
///   one the prompt had.
fn documented_rendering(
    name: &str,
    baseline: &str,
    original: &str,
) -> Option<(&'static str, String)> {
    const NUMERIC: &str = "<think></think><tool_call>\n<function=lookup>\n<parameter=zip>\n00501\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=ratio>\n1.5\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n<parameter=tags>\n[\"x\", \"y\"]\n</parameter>\n<parameter=where>\n{\"a\": 1}\n</parameter>\n<parameter=nothing>\nnull\n</parameter>\n<parameter=free>\n42\n</parameter>\n<parameter=undeclared>\n42\n</parameter>\n</function>\n</tool_call><|im_end|>";
    let canonical = |reason| Some((reason, baseline.to_owned()));
    match name {
        "generated_numeric_forms" => Some(("number forms", NUMERIC.to_owned())),
        "history_multiline_values" => {
            Some(("number forms", original.replace("\n  7  \n", "\n7\n")))
        }
        "generated_reasoning_then_content" => Some((
            "outer trim",
            "<think>I think so.</think>Answer.<|im_end|>".to_owned(),
        )),
        "mutation:control/whitespace_after_call" => canonical("outer trim"),
        "mutation:control/body_without_think" => {
            Some(("off-mode think block", format!("<think></think>{original}")))
        }
        "mutation:markup/duplicate_key" => Some((
            "duplicate keys",
            baseline
                .replace("Paris", "Oslo")
                .replace("<parameter=days>\n3\n</parameter>\n", ""),
        )),
        "mutation:markup/crlf_throughout" | "mutation:markup/value_trailing_cr" => {
            canonical("markup canonicalization")
        }
        // A padded integer is re-rendered as the number it parsed to.
        "mutation:newline/double_5" | "mutation:newline/double_6" => canonical("number forms"),
        // Other newline mutations that still parse are exact: the extra or
        // missing newline became part of a value (`\nParis`, `Paris\n`, or
        // `Paris</parameter>\n<parameter=days>\n3`, a value that swallowed
        // the next parameter, which the format cannot tell from a real
        // value), and values are written back verbatim.
        _ if name.starts_with("mutation:newline/crlf_")
            || ["double_1", "double_4", "double_7", "drop_7"]
                .iter()
                .any(|n| name == format!("mutation:newline/{n}")) =>
        {
            canonical("markup canonicalization")
        }
        _ => None,
    }
}

#[test]
fn round_trip_through_the_encoder_is_exact_except_for_the_documented_differences() {
    let f = fixture();
    let pieces = fixture_pieces(&f);
    let cases = round_trip_cases(&f, &pieces);
    assert!(cases.len() >= 50, "{} cases", cases.len());
    let render_case = |case: &RoundTrip| {
        let parsed = parse_ids(
            &pieces,
            case.start,
            &case.tools,
            ParserLimits::unbounded(),
            &case.ids,
        )
        .unwrap();
        (
            render_text(&assistant_body(&message_of(&parsed))),
            original_text(case, &pieces),
            parsed,
        )
    };
    let baseline = cases
        .iter()
        .find(|c| c.name == "mutation:baseline/one_call")
        .map(|c| render_case(c).1)
        .unwrap();
    let (mut exact, mut documented) = (0, HashMap::<&str, usize>::new());
    let mut problems = String::new();
    for case in &cases {
        let (body, original, parsed) = render_case(case);
        match documented_rendering(&case.name, &baseline, &original) {
            None if body == original => exact += 1,
            None => problems.push_str(&format!(
                "{}: undocumented difference\n  generated: {original:?}\n  rendered:  {body:?}\n",
                case.name
            )),
            Some((reason, want)) => {
                *documented.entry(reason).or_default() += 1;
                if body != want {
                    problems.push_str(&format!(
                        "{}: documented as {reason} but rendered differently\n  want: {want:?}\n  got:  {body:?}\n",
                        case.name
                    ));
                }
            }
        }
        // Whatever differs, the re-rendered turn parses back to the same
        // structure: reasoning and content trimmed, values equal as JSON.
        let again = {
            let segments = assistant_body(&message_of(&parsed));
            let mut ids = assemble_ids(&segments, &Bytes::new()).unwrap();
            // `<think>` opens the body: a Body parse reads it back.
            ids.push(IM_END_ID);
            let _ = &mut ids;
            parse_ids(
                &Bytes::new(),
                ResponseStart::Body,
                &case.tools,
                ParserLimits::unbounded(),
                &ids,
            )
            .unwrap()
        };
        assert!(again.is_clean(), "{}", case.name);
        assert_eq!(
            again.reasoning.as_deref().unwrap_or(""),
            parsed.reasoning.as_deref().unwrap_or("").trim(),
            "{}",
            case.name
        );
        assert_eq!(
            again.content.as_deref().unwrap_or(""),
            parsed.content.as_deref().unwrap_or("").trim(),
            "{}",
            case.name
        );
        // (A duplicate key's flag does not survive: it was collapsed.)
        let calls = |p: &Parsed| {
            p.tool_calls
                .iter()
                .map(|c| {
                    (
                        c.name.clone(),
                        canonical(&Value::Object(c.arguments.clone())),
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(calls(&again), calls(&parsed), "{}", case.name);
    }
    assert!(problems.is_empty(), "{problems}");
    // Every documented reason really occurs.
    for reason in [
        "outer trim",
        "number forms",
        "markup canonicalization",
        "duplicate keys",
        "off-mode think block",
    ] {
        assert!(documented.contains_key(reason), "no case for {reason}");
    }
    eprintln!("round trip: {exact} exact, documented {documented:?}");
}

// ---- model witness ------------------------------------------------------------------

/// Id equality against the reference, through the real tokenizer. Run with
/// the Qwen4 GGUF reachable through `QWEN_MODEL_SEARCH_PATH`:
/// `cargo test -p qwen-llm --lib qwen4_chat::tests::witness -- --ignored`.
#[test]
#[ignore = "model witness: needs the Qwen4 GGUF"]
fn witness_chat_case_ids_equal_the_reference() {
    const GGUF: crate::test_fixtures::Fixture = crate::test_fixtures::Fixture {
        id: "qwen4-35b-a3b-ud-q4_k_xl",
        env: &[],
        filename: "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
    };
    let path = GGUF.required();
    let source = crate::gguf::GgufFile::open(path).unwrap();
    let tokenizer = crate::tokenizer::NativeTokenizer::from_gguf(&source).unwrap();
    let f = fixture();
    for case in f["chat_cases"].as_array().unwrap() {
        let ids = assemble_ids(&render_case(case), &tokenizer).unwrap();
        assert_eq!(json!(ids), case["ids"], "{}", case["name"]);
    }
}

/// The real tokenizer against the recorded pieces, and the round trip in ids.
///
/// Ids of a parse case (generated through the encoder's own segmentation) must
/// equal the re-rendered turn's ids wherever the text round-trips exactly.
/// Mutation cases whose text round-trips must match too, except where the
/// model wrote a control id inside reasoning, content or a value: the encoder
/// renders that as ordinary text (it never emits a control id from data), so
/// those ids differ by design. The text is generated and parsed from ids; the
/// re-rendered text is tokenized by segment.
#[test]
#[ignore = "model witness: needs the Qwen4 GGUF"]
fn witness_pieces_and_round_trip_ids() {
    const GGUF: crate::test_fixtures::Fixture = crate::test_fixtures::Fixture {
        id: "qwen4-35b-a3b-ud-q4_k_xl",
        env: &[],
        filename: "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
    };
    let source = crate::gguf::GgufFile::open(GGUF.required()).unwrap();
    let tokenizer = crate::tokenizer::NativeTokenizer::from_gguf(&source).unwrap();
    let f = fixture();
    let pieces = fixture_pieces(&f);
    for (id, bytes) in &pieces.0 {
        assert_eq!(&tokenizer.token_bytes(*id).unwrap(), bytes, "piece {id}");
    }
    let (mut same, mut boundary) = (0, 0);
    for case in round_trip_cases(&f, &pieces) {
        let parsed = parse_ids(
            &pieces,
            case.start,
            &case.tools,
            ParserLimits::unbounded(),
            &case.ids,
        )
        .unwrap();
        // The real tokenizer frames and decodes identically.
        let real = parse_ids(
            &tokenizer,
            case.start,
            &case.tools,
            ParserLimits::unbounded(),
            &case.ids,
        )
        .unwrap();
        assert_eq!(real, parsed, "{}", case.name);
        let original = original_text(&case, &pieces);
        let body = assistant_body(&message_of(&parsed));
        if render_text(&body) != original {
            continue;
        }
        let stop = case
            .ids
            .iter()
            .position(|id| STOP_IDS.contains(id))
            .unwrap();
        let mut want = match case.start {
            ResponseStart::Reasoning => vec![THINK_OPEN_ID],
            ResponseStart::Content => vec![THINK_OPEN_ID, THINK_CLOSE_ID],
            ResponseStart::Body => vec![],
        };
        want.extend(&case.ids[..=stop]);
        let got = assemble_ids(&body, &tokenizer).unwrap();
        if case.name.starts_with("mutation:") {
            if got == want {
                same += 1;
            } else {
                // The one licensed cause: a control id inside reasoning,
                // content or a value (the model sampled `</think>` or
                // `<tool_call>` where they mean nothing). Re-rendering writes
                // it as ordinary text, because data never produces control
                // ids, so the re-rendered ids hold fewer control ids.
                let controls = |ids: &[i32]| ids.iter().filter(|&&id| id >= ENDOFTEXT_ID).count();
                assert!(
                    case.name.starts_with("mutation:control/") && controls(&got) < controls(&want),
                    "{}: ids differ for another reason",
                    case.name
                );
                boundary += 1;
            }
        } else {
            assert_eq!(got, want, "{}", case.name);
        }
    }
    eprintln!(
        "mutation ids: {same} identical, {boundary} differ because data cannot hold control ids"
    );
}
