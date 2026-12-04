//! The response parser: ids in, events out.
//!
//! Framing follows control ids, never their text. Reasoning is closed by the
//! `</think>` id, a tool call is opened by the `<tool_call>` id and closed by
//! the `</tool_call>` id, and the response ends at a stop id. Ordinary tokens
//! that merely spell those tags are text wherever they occur. A framing id
//! that means nothing in the current state is text too, as in the official
//! id parser (`parse_assistant_response_ids`), which only reads the first id
//! as `<think>`, takes the first `</think>` after it, and delimits calls by
//! the first `<tool_call>` and the next `</tool_call>`:
//!
//! * a `<think>` id is a block opener only as the very first id of a
//!   [`ResponseStart::Body`] parse, and text everywhere else;
//! * `</think>` closes reasoning only while reasoning is open;
//! * `<tool_call>` opens a call from content or between calls, not inside
//!   reasoning or inside a call;
//! * `</tool_call>` closes only an open call.
//!
//! A call's body is the text between its ids: `\n<function=NAME>\n`,
//! `<parameter=K>\nV\n</parameter>\n` per parameter, `</function>\n`. It is
//! matched exactly as the official regexes do (`_TOOLCALL_RE`,
//! `_PARAMETER_RE`), including their `\r\n` tolerance. A value ends at the
//! first `\n</parameter>`; text that spells that is not representable in
//! this format, whatever the parser.
//!
//! Values are coerced by the request's tool schema, the detector's rules
//! (`qwen4_detector.py`) with one difference: a parameter with no schema
//! stays a string, where the detector (and the official id parser) would
//! `json.loads` it. A `string`-typed parameter stays a string even when it
//! looks like `75001`; other declared types parse as JSON and keep the raw
//! text when the value is not of that type.
//!
//! Text after the first call is not content (the official parser discards
//! it): non-whitespace text between or after calls is reported as
//! [`Event::AfterCall`] and in [`Parsed::after_call_text`], never in
//! `content`.

use super::input::{Tools, python_dumps};
use super::{STOP_IDS, THINK_CLOSE_ID, THINK_OPEN_ID, TOOL_CALL_CLOSE_ID, TOOL_CALL_OPEN_ID};
use crate::tokenizer::{TokError, Tokenize};
use crate::tool_schema::decode_json;
use serde_json::{Map, Number, Value};
use std::collections::HashMap;

/// Exact token bytes, which need not be valid UTF-8 on their own (a
/// character can span tokens). Control ids that are not framing here are
/// asked for their bytes too, as the official `decode` renders them as text.
pub trait TokenBytes {
    fn token_bytes(&self, id: i32) -> Result<Vec<u8>, TokError>;
}

impl<T: Tokenize + ?Sized> TokenBytes for T {
    fn token_bytes(&self, id: i32) -> Result<Vec<u8>, TokError> {
        self.try_decode_piece_bytes(id)
    }
}

/// Where the first generated id sits relative to the prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResponseStart {
    /// The prompt ended in `<think>` (efforts `xhigh`, `high`, `low`): output
    /// starts as reasoning, and may close at once.
    Reasoning,
    /// The prompt already closed the think block (effort `off`): output
    /// starts as content.
    Content,
    /// A whole assistant body as the encoder renders history: reasoning when
    /// the first id is `<think>`, else content. Mirrors the official id parser.
    Body,
}

/// A call as generated: values already coerced by the request's schema.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCallOut {
    pub name: String,
    pub arguments: Map<String, Value>,
}

impl ToolCallOut {
    /// The OpenAI `arguments` string: Python `json.dumps(ensure_ascii=False)`.
    pub fn arguments_json(&self) -> Result<String, super::ChatError> {
        python_dumps(&Value::Object(self.arguments.clone()))
    }
}

/// One incremental result. Text events are deltas in generation order;
/// concatenated per channel they equal [`Parsed`]'s fields, verbatim (no
/// trimming: whitespace policy belongs to the caller, and the encoder trims on
/// re-render).
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Reasoning(String),
    Content(String),
    /// A complete call, at its `</tool_call>`.
    ToolCall(ToolCallOut),
    /// Non-whitespace text after the first call, released when the next call
    /// opens or the response ends.
    AfterCall(String),
}

/// The whole response, shaped like the official parser's result.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Parsed {
    /// `Some` once a think block was open (possibly empty), else `None`.
    pub reasoning: Option<String>,
    /// Text before the first call; `None` when empty.
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCallOut>,
    pub after_call_text: String,
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ParseError {
    #[error("incomplete assistant block: missing </think> control ID")]
    IncompleteThink,
    #[error("incomplete assistant block: missing </tool_call> control ID")]
    IncompleteToolCall { partial: String },
    #[error("invalid tool-call function/parameter markup: {reason}")]
    MalformedToolCall { reason: String, raw: String },
    #[error("token bytes unavailable: {0}")]
    Token(String),
}

/// What [`ResponseParser::finish`] produces: the last text events, and the
/// parse (strict like the official parser: an unclosed think block or call is
/// an error).
#[derive(Debug)]
pub struct Finish {
    pub events: Vec<Event>,
    pub result: Result<Parsed, ParseError>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// A `Body` parse before its first id.
    Start,
    Reasoning,
    Content,
    InCall,
    AfterCall,
}

pub struct ResponseParser<'a, T: TokenBytes + ?Sized> {
    tokens: &'a T,
    schemas: Schemas,
    state: State,
    ended: bool,
    failed: Option<ParseError>,
    /// Bytes of the current text channel that may end mid-character.
    pending: Vec<u8>,
    call_bytes: Vec<u8>,
    reasoning: Option<String>,
    content: String,
    calls: Vec<ToolCallOut>,
    after_call: String,
    after_call_total: String,
}

impl<'a, T: TokenBytes + ?Sized> ResponseParser<'a, T> {
    pub fn new(tokens: &'a T, start: ResponseStart, tools: &Tools) -> Self {
        let (state, reasoning) = match start {
            ResponseStart::Reasoning => (State::Reasoning, Some(String::new())),
            ResponseStart::Content => (State::Content, None),
            ResponseStart::Body => (State::Start, None),
        };
        Self {
            tokens,
            schemas: Schemas::new(tools),
            state,
            ended: false,
            failed: None,
            pending: Vec::new(),
            call_bytes: Vec::new(),
            reasoning,
            content: String::new(),
            calls: Vec::new(),
            after_call: String::new(),
            after_call_total: String::new(),
        }
    }

    /// True once a stop id was seen; later ids are ignored, as the official
    /// parser truncates at the first `<|im_end|>`.
    pub fn ended(&self) -> bool {
        self.ended
    }

    /// Feed one generated id. A malformed call fails the parser for good.
    pub fn push(&mut self, id: i32) -> Result<Vec<Event>, ParseError> {
        if let Some(error) = &self.failed {
            return Err(error.clone());
        }
        let mut events = Vec::new();
        if self.ended {
            return Ok(events);
        }
        if self.state == State::Start {
            if id == THINK_OPEN_ID {
                self.state = State::Reasoning;
                self.reasoning = Some(String::new());
                return Ok(events);
            }
            self.state = State::Content;
        }
        if STOP_IDS.contains(&id) {
            self.flush(&mut events);
            self.ended = true;
            return Ok(events);
        }
        match (self.state, id) {
            (State::Reasoning, THINK_CLOSE_ID) => {
                self.flush(&mut events);
                self.state = State::Content;
            }
            (State::Content | State::AfterCall, TOOL_CALL_OPEN_ID) => {
                self.flush(&mut events);
                self.state = State::InCall;
                self.call_bytes.clear();
            }
            (State::InCall, TOOL_CALL_CLOSE_ID) => {
                let raw = String::from_utf8_lossy(&self.call_bytes).into_owned();
                self.call_bytes.clear();
                match parse_call(&raw, &self.schemas) {
                    Ok(call) => {
                        self.calls.push(call.clone());
                        events.push(Event::ToolCall(call));
                        self.state = State::AfterCall;
                    }
                    Err(reason) => {
                        let error = ParseError::MalformedToolCall { reason, raw };
                        self.failed = Some(error.clone());
                        return Err(error);
                    }
                }
            }
            _ => {
                let bytes = self
                    .tokens
                    .token_bytes(id)
                    .map_err(|e| ParseError::Token(e.to_string()))?;
                if self.state == State::InCall {
                    self.call_bytes.extend_from_slice(&bytes);
                } else {
                    self.pending.extend_from_slice(&bytes);
                    self.drain(&mut events, false);
                }
            }
        }
        Ok(events)
    }

    /// End the response (a stop id, the token budget, or the stream's end).
    pub fn finish(mut self) -> Finish {
        let mut events = Vec::new();
        if self.state != State::InCall {
            self.flush(&mut events);
        }
        let result = match (&self.failed, self.state) {
            (Some(error), _) => Err(error.clone()),
            (None, State::Reasoning) => Err(ParseError::IncompleteThink),
            (None, State::InCall) => Err(ParseError::IncompleteToolCall {
                partial: String::from_utf8_lossy(&self.call_bytes).into_owned(),
            }),
            (None, _) => Ok(Parsed {
                reasoning: self.reasoning.take(),
                content: (!self.content.is_empty()).then(|| std::mem::take(&mut self.content)),
                tool_calls: std::mem::take(&mut self.calls),
                after_call_text: std::mem::take(&mut self.after_call_total),
            }),
        };
        Finish { events, result }
    }

    /// Release held bytes (a character cut short becomes U+FFFD, as lossy
    /// decoding of the same segment would) and any held after-call text.
    fn flush(&mut self, events: &mut Vec<Event>) {
        self.drain(events, true);
        if self.state == State::AfterCall && !self.after_call.trim().is_empty() {
            let text = std::mem::take(&mut self.after_call);
            self.after_call_total.push_str(&text);
            events.push(Event::AfterCall(text));
        }
        self.after_call.clear();
    }

    /// Move decodable text from `pending` to the current channel.
    fn drain(&mut self, events: &mut Vec<Event>, last: bool) {
        let mut text = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    text.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(error) => {
                    let valid = error.valid_up_to();
                    text.push_str(
                        std::str::from_utf8(&self.pending[..valid]).expect("validated prefix"),
                    );
                    match error.error_len() {
                        Some(bad) => {
                            text.push('\u{FFFD}');
                            self.pending.drain(..valid + bad);
                        }
                        None => {
                            self.pending.drain(..valid);
                            if last {
                                text.push('\u{FFFD}');
                                self.pending.clear();
                            }
                            break;
                        }
                    }
                }
            }
        }
        if text.is_empty() {
            return;
        }
        match self.state {
            State::Reasoning => {
                self.reasoning
                    .get_or_insert_with(String::new)
                    .push_str(&text);
                events.push(Event::Reasoning(text));
            }
            State::Content | State::Start => {
                self.content.push_str(&text);
                events.push(Event::Content(text));
            }
            State::AfterCall => self.after_call.push_str(&text),
            State::InCall => unreachable!("call bytes never pass through the text channel"),
        }
    }
}

/// Parse every id of a finished response in one call.
pub fn parse_ids<T: TokenBytes + ?Sized>(
    tokens: &T,
    start: ResponseStart,
    tools: &Tools,
    ids: &[i32],
) -> Result<Parsed, ParseError> {
    let mut parser = ResponseParser::new(tokens, start, tools);
    for &id in ids {
        parser.push(id)?;
        if parser.ended() {
            break;
        }
    }
    parser.finish().result
}

// ---- call markup ---------------------------------------------------------

/// `_TOOLCALL_RE.fullmatch("<tool_call>" + text + "</tool_call>")`, then
/// `_parse_parameters`. `text` is the decoded text between the two ids.
fn parse_call(text: &str, schemas: &Schemas) -> Result<ToolCallOut, String> {
    let rest = text
        .strip_prefix("\r\n")
        .or_else(|| text.strip_prefix('\n'))
        .ok_or("the call does not start with a newline")?;
    let rest = rest
        .strip_prefix("<function=")
        .ok_or("the call has no <function=NAME> line")?;
    // The name is lazy: it ends at the first `>` that ends the line.
    let (name, after) = rest
        .match_indices('>')
        .find_map(|(at, _)| {
            let tail = &rest[at + 1..];
            tail.strip_prefix("\r\n")
                .or_else(|| tail.strip_prefix('\n'))
                .map(|after| (&rest[..at], after))
        })
        .ok_or("the function line is not terminated")?;
    let body = after
        .strip_suffix("</function>\r\n")
        .or_else(|| after.strip_suffix("</function>\n"))
        .ok_or("the call does not end with </function>")?;
    if name.is_empty() {
        return Err("the function name is empty".into());
    }
    let properties = schemas.0.get(name);
    let mut arguments = Map::new();
    for (key, raw) in parameters(body) {
        let schema = properties.and_then(|properties| properties.get(key));
        arguments.insert(key.to_owned(), coerce(raw, schema));
    }
    Ok(ToolCallOut {
        name: name.to_owned(),
        arguments,
    })
}

/// `_PARAMETER_RE.finditer`: `(?:^|\r?\n)<parameter=KEY>\r?\nVALUE\r?\n</parameter>`
/// with lazy KEY and VALUE, matches non-overlapping from the left. A parameter
/// directly after the previous one's `</parameter>` needs the newline the
/// format puts between them, which is why the format ends each parameter with
/// `\n` and each match may begin with one.
fn parameters(body: &str) -> Vec<(&str, &str)> {
    const OPEN: &str = "<parameter=";
    const CLOSE: &str = "</parameter>";
    let mut found = Vec::new();
    let mut search = 0;
    while search <= body.len() {
        // Leftmost start at or after `search`: a newline before an opener, or
        // an opener at the very start of the body.
        let Some(key_start) = body[search..].match_indices(OPEN).find_map(|(at, _)| {
            let at = search + at;
            // The newline must not belong to the previous match.
            let starts = at == 0 || (at > search && body[..at].ends_with('\n'));
            starts.then_some(at + OPEN.len())
        }) else {
            break;
        };
        let Some((key_end, value_start)) =
            body[key_start..].match_indices('>').find_map(|(at, _)| {
                let at = key_start + at;
                let tail = &body[at + 1..];
                if tail.starts_with("\r\n") {
                    Some((at, at + 3))
                } else if tail.starts_with('\n') {
                    Some((at, at + 2))
                } else {
                    None
                }
            })
        else {
            break;
        };
        let close = body[value_start..]
            .match_indices(CLOSE)
            .find_map(|(at, _)| {
                let at = value_start + at;
                let before = &body[value_start..at];
                if before.ends_with("\r\n") {
                    Some((at - 2, at + CLOSE.len()))
                } else if before.ends_with('\n') {
                    Some((at - 1, at + CLOSE.len()))
                } else {
                    None
                }
            });
        let Some((value_end, end)) = close else {
            break;
        };
        found.push((&body[key_start..key_end], &body[value_start..value_end]));
        search = end;
    }
    found
}

// ---- schema coercion ---------------------------------------------------

/// Function name to its declared `properties`; the first declaration wins.
struct Schemas(HashMap<String, Map<String, Value>>);

impl Schemas {
    fn new(tools: &Tools) -> Self {
        let mut map = HashMap::new();
        for tool in tools.iter() {
            let function = tool.get("function").and_then(Value::as_object);
            let Some(name) = function.and_then(|f| f.get("name")).and_then(Value::as_str) else {
                continue;
            };
            let properties = function
                .and_then(|f| f.get("parameters"))
                .and_then(|p| p.get("properties"))
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            map.entry(name.to_owned()).or_insert(properties);
        }
        Self(map)
    }
}

fn is_integer_text(number: &Number) -> bool {
    !number.to_string().contains(['.', 'e', 'E'])
}

fn is_python_int(value: &Value) -> bool {
    matches!(value, Value::Number(n) if is_integer_text(n))
}

/// The detector's `_schema_type`.
fn schema_type(schema: &Value) -> Option<String> {
    let object = schema.as_object()?;
    match object.get("type") {
        Some(Value::String(name)) => return Some(name.to_lowercase()),
        Some(Value::Array(items)) => {
            return Some(
                items
                    .iter()
                    .find(|item| item.as_str() != Some("null"))
                    .map_or_else(
                        || "null".to_owned(),
                        |item| match item {
                            Value::String(name) => name.to_lowercase(),
                            other => other.to_string().to_lowercase(),
                        },
                    ),
            );
        }
        _ => {}
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(choices)) = object.get(key) {
            return choices
                .iter()
                .filter_map(schema_type)
                .find(|name| !name.is_empty() && name != "null");
        }
    }
    if object.contains_key("properties") {
        return Some("object".into());
    }
    if object.contains_key("items") {
        return Some("array".into());
    }
    if let Some(Value::Array(values)) = object.get("enum") {
        let values: Vec<&Value> = values.iter().filter(|v| !v.is_null()).collect();
        if values.is_empty() {
            return Some("null".into());
        }
        if values.iter().all(|v| v.is_string()) {
            return Some("string".into());
        }
        if values.iter().all(|v| v.is_boolean()) {
            return Some("boolean".into());
        }
        if values.iter().all(|v| is_python_int(v)) {
            return Some("integer".into());
        }
        if values.iter().all(|v| v.is_number()) {
            return Some("number".into());
        }
    }
    None
}

/// The value of a parameter given its declared schema. No schema: the raw
/// string. Otherwise the detector's `_decode_value`.
fn coerce(raw: &str, schema: Option<&Value>) -> Value {
    let string = || Value::String(raw.to_owned());
    let Some(schema) = schema else {
        return string();
    };
    let kind = schema_type(schema);
    if kind.as_deref() == Some("string") {
        return string();
    }
    let Ok(value) = decode_json(raw) else {
        return string();
    };
    match kind.as_deref() {
        Some("integer") => match &value {
            Value::Number(n) if is_integer_text(n) => value,
            Value::Number(n) => match n.as_f64() {
                Some(f) if f.is_finite() && f.fract() == 0.0 => {
                    // Python `int(float)`: the exact integer the double names.
                    match format!("{f:.0}").parse::<Number>() {
                        Ok(number) => Value::Number(number),
                        Err(_) => string(),
                    }
                }
                _ => string(),
            },
            _ => string(),
        },
        Some("number") => match &value {
            Value::Number(n) if is_integer_text(n) || n.as_f64().is_some_and(f64::is_finite) => {
                value
            }
            _ => string(),
        },
        Some("boolean") if value.is_boolean() => value,
        Some("object") if value.is_object() => value,
        Some("array") if value.is_array() => value,
        Some("null") if value.is_null() => value,
        Some("boolean" | "object" | "array" | "null") => string(),
        _ => value,
    }
}
