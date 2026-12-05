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
//! A call is committed only at its `</tool_call>` id; a call still open when
//! the response ends is reported in [`Parsed::open_block`], never emitted.
//!
//! # Call markup
//!
//! A call's body is the text between its ids: `\n<function=NAME>\n`,
//! `<parameter=K>\nV\n</parameter>\n` per parameter, `</function>\n`. It is
//! matched as the official regexes do (`_TOOLCALL_RE`, `_PARAMETER_RE`),
//! including their `\r\n` tolerance, and then held to one more rule the
//! official parser does not have: **the body must be fully accounted for**.
//! Whatever lies between, before or after the parameter matches must be
//! whitespace. The official `finditer` skips such text silently, so a value
//! containing `\n</parameter>` (which ends the value there) would leave its
//! tail behind and still run as a shorter argument; here the call is
//! malformed. A value still cannot contain `\n</parameter>`, whatever the
//! parser: that is a limit of the format, and text that forges a whole
//! `</parameter>\n<parameter=x>` sequence inside a value is indistinguishable
//! from real parameters.
//!
//! # Malformed calls do not end the parse
//!
//! A closed call whose markup is wrong, whose body has leftover text, or
//! that exceeds [`ParserLimits::max_call_bytes`] is reported as
//! [`Event::MalformedCall`] (raw text and reason) and the parser continues in
//! the after-call state, so later valid calls survive; policy is the caller's.
//! The official parser raises on the first such call and returns nothing.
//!
//! # Partial results
//!
//! [`ResponseParser::finish`] always returns what was parsed
//! ([`Parsed`]): reasoning, content, calls, malformed calls, the
//! [`Termination`] (which stop id, or none because the ids ran out) and the
//! block still open when it ended ([`OpenBlock`]). [`Parsed::error`] gives
//! the official parser's strict view of the same response.
//!
//! # Values
//!
//! Values are coerced by the request's tool schema, the detector's rules
//! (`qwen4_detector.py`) with one difference: a parameter with no schema
//! stays a string, where the detector (and the official id parser) would
//! `json.loads` it. A `string`-typed parameter stays a string even when it
//! looks like `75001`; other declared types parse as JSON and keep the raw
//! text when the value is not of that type. A call carries `declared` (its
//! function is among the request's tools; unknown names pass through) and
//! `duplicate_keys` (a key written more than once: the official parser keeps
//! the last value at the first position, and so do `arguments`, but the call
//! is flagged and the caller decides).
//!
//! # Text after a call
//!
//! Text after the first call is not content. The official parser discards
//! it; here non-whitespace text between or after calls is a diagnostic,
//! [`Event::AfterCall`] and [`Parsed::after_call_text`], and never reaches
//! `content` (whitespace is dropped). Existing serve takes the other
//! side of the same trade: `open_responses/tool_parse.rs` keeps "no salvage",
//! so any deviation after the first `<tool_call>` yields zero calls and the
//! whole emission stays visible text. A caller that wants that behavior
//! can treat a non-empty `after_call_text` or any malformed call as failure.

use super::input::{Tools, python_dumps};
use super::{
    STOP_IDS, THINK_CLOSE_ID, THINK_OPEN_ID, TOOL_CALL_CLOSE_ID, TOOL_CALL_OPEN_ID, python_space,
};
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

/// Bounds the parser enforces itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParserLimits {
    /// The most bytes one call may hold between its ids. A larger call is
    /// not buffered past the limit and ends as a malformed call
    /// ([`MalformedKind::TooLarge`]). Serve sizes its tool block ceiling from
    /// the request (`OutputByteCeiling::from_tokens_and_piece`, the
    /// request's token budget times its largest piece); a call can never
    /// exceed that, so passing the same number makes this a backstop and a
    /// smaller number a per-call policy.
    pub max_call_bytes: usize,
}

impl ParserLimits {
    pub const fn max_call_bytes(max_call_bytes: usize) -> Self {
        Self { max_call_bytes }
    }

    /// No call limit: for tests and offline parsing of trusted ids.
    pub const fn unbounded() -> Self {
        Self {
            max_call_bytes: usize::MAX,
        }
    }
}

/// A call as generated: values already coerced by the request's schema.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCallOut {
    pub name: String,
    pub arguments: Map<String, Value>,
    /// The function is declared in the request's tools. Unknown names pass
    /// through: refusing them is the caller's policy.
    pub declared: bool,
    /// Keys written more than once, in first-seen order. `arguments` keeps
    /// the last value at the first position, as the official parser does.
    pub duplicate_keys: Vec<String>,
}

impl ToolCallOut {
    /// The OpenAI `arguments` string: Python `json.dumps(ensure_ascii=False)`.
    pub fn arguments_json(&self) -> Result<String, super::ChatError> {
        python_dumps(&Value::Object(self.arguments.clone()))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MalformedKind {
    /// The call is not `\n<function=NAME>\n ... </function>\n`.
    Markup,
    /// Text that is not whitespace lies outside the parameters.
    LeftoverText,
    /// A function name or parameter key that cannot be an identifier: empty
    /// (a name), or containing `<`, `>` or a line break. Such text is what a
    /// dropped newline turns the next tag into (`<parameter=a>Paris\n</parameter>\n<parameter=b>`
    /// reads as one parameter whose key is everything up to the second `>`).
    BadIdentifier,
    /// The call exceeded [`ParserLimits::max_call_bytes`].
    TooLarge,
}

/// A closed call that could not be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MalformedCall {
    pub kind: MalformedKind,
    pub detail: String,
    /// The decoded text between the call's ids; empty for [`MalformedKind::TooLarge`],
    /// which is not retained.
    pub raw: String,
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
    /// A closed call that could not be read; parsing continues after it.
    MalformedCall(MalformedCall),
    /// Non-whitespace text after the first call (a diagnostic, never
    /// content), released when the next call opens or the response ends.
    AfterCall(String),
}

/// Why the ids ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Termination {
    /// A stop id: `<|im_end|>` or `<|endoftext|>`.
    Stop(i32),
    /// No stop id: the token budget ran out, or the stream was cut.
    Exhausted,
}

/// A block that was still open when the response ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpenBlock {
    /// `</think>` never came. Reasoning so far is in [`Parsed::reasoning`].
    Think,
    /// `</tool_call>` never came. The call is not emitted; its text so far is
    /// kept for diagnostics (empty if it exceeded the call limit).
    ToolCall { partial: String },
}

/// The whole response, shaped like the official parser's result plus what
/// the official parser would have thrown away.
#[derive(Clone, Debug, PartialEq)]
pub struct Parsed {
    /// `Some` once a think block was open (possibly empty), else `None`.
    pub reasoning: Option<String>,
    /// Text before the first call; `None` when empty.
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCallOut>,
    /// Closed calls that could not be read, in order.
    pub malformed_calls: Vec<MalformedCall>,
    /// Non-whitespace text after the first call (a diagnostic).
    pub after_call_text: String,
    pub termination: Termination,
    pub open_block: Option<OpenBlock>,
}

impl Parsed {
    /// The official parser's view: its first error, if it would have raised.
    /// An open think block or call comes before malformed calls only when
    /// nothing malformed precedes it; calls are in generation order and an
    /// open block is always last.
    pub fn error(&self) -> Option<ParseError> {
        if let Some(bad) = self.malformed_calls.first() {
            return Some(ParseError::MalformedToolCall {
                reason: bad.detail.clone(),
                raw: bad.raw.clone(),
            });
        }
        match &self.open_block {
            Some(OpenBlock::Think) => Some(ParseError::IncompleteThink),
            Some(OpenBlock::ToolCall { partial }) => Some(ParseError::IncompleteToolCall {
                partial: partial.clone(),
            }),
            None => None,
        }
    }

    /// Nothing is open, nothing is malformed, and nothing followed a call.
    pub fn is_clean(&self) -> bool {
        self.error().is_none() && self.after_call_text.is_empty()
    }
}

/// The strict (official) classification of a response, and the one failure
/// of the token source, which is not a statement about the model's output.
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

/// What [`ResponseParser::finish`] produces: the last text events and
/// everything parsed so far.
#[derive(Debug)]
pub struct Finish {
    pub events: Vec<Event>,
    pub parsed: Parsed,
}

/// The token-byte source, borrowed for a parse that lives in one scope or
/// shared (`Arc`) for a parser a stream owns across calls.
enum Tokens<'a, T: TokenBytes + ?Sized> {
    Borrowed(&'a T),
    Shared(std::sync::Arc<T>),
}

impl<T: TokenBytes + ?Sized> std::ops::Deref for Tokens<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        match self {
            Self::Borrowed(tokens) => tokens,
            Self::Shared(tokens) => tokens,
        }
    }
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
    tokens: Tokens<'a, T>,
    schemas: Schemas,
    limits: ParserLimits,
    state: State,
    stop: Option<i32>,
    /// Bytes of the current text channel that may end mid-character.
    pending: Vec<u8>,
    call_bytes: Vec<u8>,
    call_len: usize,
    call_oversize: bool,
    reasoning: Option<String>,
    content: String,
    calls: Vec<ToolCallOut>,
    malformed: Vec<MalformedCall>,
    after_call: String,
    after_call_total: String,
}

impl<'a, T: TokenBytes + ?Sized> ResponseParser<'a, T> {
    pub fn new(tokens: &'a T, start: ResponseStart, tools: &Tools, limits: ParserLimits) -> Self {
        Self::with_tokens(Tokens::Borrowed(tokens), start, tools, limits)
    }

    fn with_tokens(
        tokens: Tokens<'a, T>,
        start: ResponseStart,
        tools: &Tools,
        limits: ParserLimits,
    ) -> Self {
        let (state, reasoning) = match start {
            ResponseStart::Reasoning => (State::Reasoning, Some(String::new())),
            ResponseStart::Content => (State::Content, None),
            ResponseStart::Body => (State::Start, None),
        };
        Self {
            tokens,
            schemas: Schemas::new(tools),
            limits,
            state,
            stop: None,
            pending: Vec::new(),
            call_bytes: Vec::new(),
            call_len: 0,
            call_oversize: false,
            reasoning,
            content: String::new(),
            calls: Vec::new(),
            malformed: Vec::new(),
            after_call: String::new(),
            after_call_total: String::new(),
        }
    }

    /// A parser that owns a share of its token source, for a stream whose
    /// parser outlives the call that created it.
    pub fn shared(
        tokens: std::sync::Arc<T>,
        start: ResponseStart,
        tools: &Tools,
        limits: ParserLimits,
    ) -> ResponseParser<'static, T>
    where
        T: 'static,
    {
        ResponseParser::with_tokens(Tokens::Shared(tokens), start, tools, limits)
    }

    /// True once a stop id was seen; later ids are ignored, as the official
    /// parser truncates at the first `<|im_end|>`.
    pub fn ended(&self) -> bool {
        self.stop.is_some()
    }

    /// Bytes of the open call currently buffered.
    #[cfg(test)]
    pub(super) fn buffered_call_bytes(&self) -> usize {
        self.call_bytes.len()
    }

    /// Feed one generated id. Only the token source can fail; anything the
    /// model wrote is reported through events and [`Parsed`].
    pub fn push(&mut self, id: i32) -> Result<Vec<Event>, ParseError> {
        let mut events = Vec::new();
        if self.ended() {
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
            if self.state != State::InCall {
                self.flush(&mut events);
            }
            self.stop = Some(id);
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
                self.call_len = 0;
                self.call_oversize = false;
            }
            (State::InCall, TOOL_CALL_CLOSE_ID) => {
                let outcome = if self.call_oversize {
                    Err(MalformedCall {
                        kind: MalformedKind::TooLarge,
                        detail: format!(
                            "the call holds {} bytes, over the limit of {}",
                            self.call_len, self.limits.max_call_bytes
                        ),
                        raw: String::new(),
                    })
                } else {
                    let raw = String::from_utf8_lossy(&self.call_bytes).into_owned();
                    parse_call(&raw, &self.schemas).map_err(|(kind, detail)| MalformedCall {
                        kind,
                        detail,
                        raw,
                    })
                };
                self.call_bytes.clear();
                self.call_len = 0;
                self.call_oversize = false;
                match outcome {
                    Ok(call) => {
                        self.calls.push(call.clone());
                        events.push(Event::ToolCall(call));
                    }
                    Err(bad) => {
                        self.malformed.push(bad.clone());
                        events.push(Event::MalformedCall(bad));
                    }
                }
                self.state = State::AfterCall;
            }
            _ => {
                let bytes = self
                    .tokens
                    .token_bytes(id)
                    .map_err(|e| ParseError::Token(e.to_string()))?;
                if self.state == State::InCall {
                    self.call_len = self.call_len.saturating_add(bytes.len());
                    if !self.call_oversize {
                        if self.call_len > self.limits.max_call_bytes {
                            self.call_oversize = true;
                            self.call_bytes = Vec::new();
                        } else {
                            self.call_bytes.extend_from_slice(&bytes);
                        }
                    }
                } else {
                    self.pending.extend_from_slice(&bytes);
                    self.drain(&mut events, false);
                }
            }
        }
        Ok(events)
    }

    /// End the response (a stop id, the token budget, or the stream's end).
    /// Nothing parsed so far is lost; a call still open is not emitted.
    pub fn finish(mut self) -> Finish {
        let mut events = Vec::new();
        if self.state != State::InCall {
            self.flush(&mut events);
        }
        let open_block = match self.state {
            State::Reasoning => Some(OpenBlock::Think),
            State::InCall => Some(OpenBlock::ToolCall {
                partial: String::from_utf8_lossy(&self.call_bytes).into_owned(),
            }),
            _ => None,
        };
        let parsed = Parsed {
            reasoning: self.reasoning.take(),
            content: (!self.content.is_empty()).then(|| std::mem::take(&mut self.content)),
            tool_calls: std::mem::take(&mut self.calls),
            malformed_calls: std::mem::take(&mut self.malformed),
            after_call_text: std::mem::take(&mut self.after_call_total),
            termination: self.stop.map_or(Termination::Exhausted, Termination::Stop),
            open_block,
        };
        Finish { events, parsed }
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
    limits: ParserLimits,
    ids: &[i32],
) -> Result<Parsed, ParseError> {
    let mut parser = ResponseParser::new(tokens, start, tools, limits);
    for &id in ids {
        parser.push(id)?;
        if parser.ended() {
            break;
        }
    }
    Ok(parser.finish().parsed)
}

// ---- call markup ---------------------------------------------------------

type Fault = (MalformedKind, String);

fn markup(detail: &str) -> Fault {
    (MalformedKind::Markup, detail.to_owned())
}

/// `_TOOLCALL_RE.fullmatch("<tool_call>" + text + "</tool_call>")`, then
/// `_parse_parameters` with the body fully accounted for. `text` is the
/// decoded text between the two ids.
fn parse_call(text: &str, schemas: &Schemas) -> Result<ToolCallOut, Fault> {
    let rest = text
        .strip_prefix("\r\n")
        .or_else(|| text.strip_prefix('\n'))
        .ok_or_else(|| markup("the call does not start with a newline"))?;
    let rest = rest
        .strip_prefix("<function=")
        .ok_or_else(|| markup("the call has no <function=NAME> line"))?;
    // The name is lazy: it ends at the first `>` that ends the line.
    let (name, after) = rest
        .match_indices('>')
        .find_map(|(at, _)| {
            let tail = &rest[at + 1..];
            tail.strip_prefix("\r\n")
                .or_else(|| tail.strip_prefix('\n'))
                .map(|after| (&rest[..at], after))
        })
        .ok_or_else(|| markup("the function line is not terminated"))?;
    let body = after
        .strip_suffix("</function>\r\n")
        .or_else(|| after.strip_suffix("</function>\n"))
        .ok_or_else(|| markup("the call does not end with </function>"))?;
    if name.is_empty() {
        return Err((
            MalformedKind::BadIdentifier,
            "the function name is empty".into(),
        ));
    }
    if !identifier_like(name) {
        return Err((
            MalformedKind::BadIdentifier,
            format!("the function name is not an identifier: {name:?}"),
        ));
    }
    let properties = schemas.0.get(name);
    let mut arguments = Map::new();
    let mut duplicate_keys: Vec<String> = Vec::new();
    let found = parameters(body)?;
    if let Some((key, _)) = found.iter().find(|(key, _)| !identifier_like(key)) {
        return Err((
            MalformedKind::BadIdentifier,
            format!("a parameter key is not an identifier: {key:?}"),
        ));
    }
    for (key, raw) in found {
        let schema = properties.and_then(|properties| properties.get(key));
        if arguments
            .insert(key.to_owned(), coerce(raw, schema))
            .is_some()
            && !duplicate_keys.iter().any(|seen| seen == key)
        {
            duplicate_keys.push(key.to_owned());
        }
    }
    Ok(ToolCallOut {
        name: name.to_owned(),
        arguments,
        declared: properties.is_some(),
        duplicate_keys,
    })
}

/// Names and keys are read to the first `>` that ends a line, so a damaged
/// call can yield one that holds markup or line breaks. Anything else, even
/// odd, passes through: whether it names a real function is the caller's check.
fn identifier_like(text: &str) -> bool {
    !text.is_empty() && !text.contains(['<', '>', '\n', '\r'])
}

/// `_PARAMETER_RE.finditer`: `(?:^|\r?\n)<parameter=KEY>\r?\nVALUE\r?\n</parameter>`
/// with lazy KEY and VALUE, matches non-overlapping from the left. A parameter
/// directly after the previous one's `</parameter>` needs the newline the
/// format puts between them, which is why the format ends each parameter with
/// `\n` and each match may begin with one.
///
/// Unlike `finditer`, text outside the matches (before the first, between
/// them, after the last) must be whitespace; anything else is an error.
fn parameters(body: &str) -> Result<Vec<(&str, &str)>, Fault> {
    const OPEN: &str = "<parameter=";
    const CLOSE: &str = "</parameter>";
    let leftover = |gap: &str| {
        if gap.trim_matches(python_space).is_empty() {
            Ok(())
        } else {
            Err((
                MalformedKind::LeftoverText,
                format!("text outside the parameters: {gap:?}"),
            ))
        }
    };
    let mut found = Vec::new();
    let mut search = 0;
    let mut accounted = 0;
    while search <= body.len() {
        // Leftmost start at or after `search`: a newline before an opener, or
        // an opener at the very start of the body.
        let Some((start, key_start)) = body[search..].match_indices(OPEN).find_map(|(at, _)| {
            let at = search + at;
            // The newline must not belong to the previous match.
            let starts = at == 0 || (at > search && body[..at].ends_with('\n'));
            if !starts {
                return None;
            }
            let start = if at == 0 {
                0
            } else if body[..at].ends_with("\r\n") && at - 2 >= search {
                at - 2
            } else {
                at - 1
            };
            Some((start, at + OPEN.len()))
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
        leftover(&body[accounted..start])?;
        found.push((&body[key_start..key_end], &body[value_start..value_end]));
        search = end;
        accounted = end;
    }
    leftover(&body[accounted..])?;
    Ok(found)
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
