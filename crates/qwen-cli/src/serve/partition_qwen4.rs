//! Qwen4 output: generated token ids in, Open Responses partition events out.
//!
//! This replaces the text-level partition for Qwen4 instead of layering on
//! it. Framing comes from control ids through `qwen4_chat::ResponseParser`
//! (reasoning closes at the `</think>` id, a call opens at `<tool_call>` and is
//! committed only at `</tool_call>`), never from text the model or a tool
//! result happens to spell. Ids travel with the streamed pieces; nothing is
//! re-tokenized.
//!
//! Item rules applied on top of the parser's events:
//! * whitespace held at a channel's tail is released only when more text of
//!   that channel follows; it is dropped at a boundary (a call, the end of
//!   reasoning, the end of output), and a whitespace-only channel never opens
//!   an item (the encoder strips outer whitespace on re-render anyway);
//! * a function call is emitted at its `</tool_call>` only;
//! * the four policies below decide what a malformed call, text after a call,
//!   duplicate keys and an undeclared function do.

use super::items::ServeError;
use super::output_memory::OutputByteCeiling;
use super::output_partition::GenerationEnd;
use super::partition::PartitionEvent;
use super::tool_parse::ParsedCall;
use qwen_llm::qwen4_chat::{
    Event, MalformedCall, MalformedKind, OpenBlock, ParserLimits, ResponseParser, ResponseStart,
    THINK_CLOSE_ID, Termination, TokenBytes, ToolCallOut, Tools,
};
use std::sync::Arc;

/// What a closed call whose markup is wrong does: `incomplete` (default) ends
/// the response `incomplete` with an error item and keeps earlier items;
/// `skip` drops that call, logs it and goes on.
const MALFORMED_CALL_ENV: &str = "QWEN_QWEN4_MALFORMED_CALL";
/// What non-whitespace text after a call does: `diagnostic` (default) logs it
/// and never delivers it as content; `incomplete` also ends the response
/// `incomplete` with an error item.
const AFTER_CALL_TEXT_ENV: &str = "QWEN_QWEN4_AFTER_CALL_TEXT";
/// What a call with a parameter key written twice does: `malformed` (default)
/// treats the call as malformed (see the malformed-call switch); `last` accepts
/// it with the last value at the first position, as the official parser does.
const DUPLICATE_KEYS_ENV: &str = "QWEN_QWEN4_DUPLICATE_KEYS";
/// What a call to a function the request did not declare does: `pass`
/// (default) delivers it with `declared=false` in the logs; `refuse` treats it
/// as a malformed call.
const UNDECLARED_FUNCTION_ENV: &str = "QWEN_QWEN4_UNDECLARED_FUNCTION";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MalformedCallPolicy {
    Incomplete,
    Skip,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum AfterCallPolicy {
    Diagnostic,
    Incomplete,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DuplicateKeyPolicy {
    Malformed,
    Last,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum UndeclaredPolicy {
    Pass,
    Refuse,
}

/// The four switches, each defaulting to the conservative choice.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Qwen4Policy {
    pub(crate) malformed_call: MalformedCallPolicy,
    pub(crate) after_call_text: AfterCallPolicy,
    pub(crate) duplicate_keys: DuplicateKeyPolicy,
    pub(crate) undeclared_function: UndeclaredPolicy,
}

impl Default for Qwen4Policy {
    fn default() -> Self {
        Self {
            malformed_call: MalformedCallPolicy::Incomplete,
            after_call_text: AfterCallPolicy::Diagnostic,
            duplicate_keys: DuplicateKeyPolicy::Malformed,
            undeclared_function: UndeclaredPolicy::Pass,
        }
    }
}

impl Qwen4Policy {
    /// Read the switches; an unknown value is a startup error, not a default.
    pub(crate) fn from_env() -> anyhow::Result<Self> {
        let vars = [
            (MALFORMED_CALL_ENV, std::env::var(MALFORMED_CALL_ENV).ok()),
            (AFTER_CALL_TEXT_ENV, std::env::var(AFTER_CALL_TEXT_ENV).ok()),
            (DUPLICATE_KEYS_ENV, std::env::var(DUPLICATE_KEYS_ENV).ok()),
            (
                UNDECLARED_FUNCTION_ENV,
                std::env::var(UNDECLARED_FUNCTION_ENV).ok(),
            ),
        ];
        Self::from_lookup(|key| {
            vars.iter()
                .find(|(name, _)| *name == key)
                .and_then(|(_, value)| value.clone())
        })
    }

    pub(crate) fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> anyhow::Result<Self> {
        fn pick<T: Copy>(
            lookup: &impl Fn(&str) -> Option<String>,
            key: &str,
            choices: &[(&str, T)],
            default: T,
        ) -> anyhow::Result<T> {
            match lookup(key) {
                None => Ok(default),
                Some(value) => choices
                    .iter()
                    .find(|(name, _)| *name == value)
                    .map(|(_, choice)| *choice)
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "{key}={value:?} is not one of {}",
                            choices
                                .iter()
                                .map(|(name, _)| *name)
                                .collect::<Vec<_>>()
                                .join(", ")
                        )
                    }),
            }
        }
        let default = Self::default();
        Ok(Self {
            malformed_call: pick(
                &lookup,
                MALFORMED_CALL_ENV,
                &[
                    ("incomplete", MalformedCallPolicy::Incomplete),
                    ("skip", MalformedCallPolicy::Skip),
                ],
                default.malformed_call,
            )?,
            after_call_text: pick(
                &lookup,
                AFTER_CALL_TEXT_ENV,
                &[
                    ("diagnostic", AfterCallPolicy::Diagnostic),
                    ("incomplete", AfterCallPolicy::Incomplete),
                ],
                default.after_call_text,
            )?,
            duplicate_keys: pick(
                &lookup,
                DUPLICATE_KEYS_ENV,
                &[
                    ("malformed", DuplicateKeyPolicy::Malformed),
                    ("last", DuplicateKeyPolicy::Last),
                ],
                default.duplicate_keys,
            )?,
            undeclared_function: pick(
                &lookup,
                UNDECLARED_FUNCTION_ENV,
                &[
                    ("pass", UndeclaredPolicy::Pass),
                    ("refuse", UndeclaredPolicy::Refuse),
                ],
                default.undeclared_function,
            )?,
        })
    }
}

/// Everything one request's output partition needs, shared immutably.
pub(crate) struct Qwen4OutputConfig {
    pub(crate) tokens: Arc<dyn TokenBytes + Send + Sync>,
    pub(crate) start: ResponseStart,
    pub(crate) tools: Tools,
    /// The request-derived ceiling on one call's bytes (token budget times
    /// the longest piece times three): no call can exceed it.
    pub(crate) call_ceiling: OutputByteCeiling,
    pub(crate) policy: Qwen4Policy,
    /// Declared function names, for the undeclared-name decision downstream.
    pub(crate) declared: Vec<String>,
}

/// An output protocol value: cheap to clone, compared by identity.
#[derive(Clone)]
pub(crate) struct Qwen4Output(pub(crate) Arc<Qwen4OutputConfig>);

impl PartialEq for Qwen4Output {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}
impl Eq for Qwen4Output {}
impl std::fmt::Debug for Qwen4Output {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4Output")
            .field("start", &self.0.start)
            .field("call_ceiling", &self.0.call_ceiling)
            .field("policy", &self.0.policy)
            .finish_non_exhaustive()
    }
}

/// Why a response that reached a stop id (or the budget) is `incomplete`,
/// and the error item that says so.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Incomplete {
    /// `incomplete_details.reason`.
    pub(crate) reason: &'static str,
    /// Stable code and message of the error item appended to the output.
    pub(crate) error_code: &'static str,
    pub(crate) error_message: String,
    /// A think block was left open: its item closes `incomplete`.
    pub(crate) open_think: bool,
}

fn python_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Text of one channel with its trailing whitespace held back.
#[derive(Default)]
struct Held(String);

impl Held {
    /// Add `text`; the part that is safe to emit now: everything up to the
    /// last non-whitespace character, with any held leading whitespace
    /// (verbatim) in front of it.
    fn push(&mut self, text: &str) -> Option<String> {
        self.0.push_str(text);
        let keep = self.0.trim_end_matches(python_space).len();
        if keep == 0 {
            return None;
        }
        let tail = self.0.split_off(keep);
        Some(std::mem::replace(&mut self.0, tail))
    }

    /// A channel boundary: held whitespace is dropped.
    fn drop_tail(&mut self) {
        self.0.clear();
    }
}

type Parser = ResponseParser<'static, dyn TokenBytes + Send + Sync>;

pub(crate) struct Qwen4Partition {
    parser: Option<Parser>,
    config: Arc<Qwen4OutputConfig>,
    reasoning_open: bool,
    reasoning: Held,
    content: Held,
    incomplete: Option<Incomplete>,
    failure: Option<ServeError>,
}

impl Qwen4Partition {
    pub(crate) fn new(output: &Qwen4Output) -> Self {
        let config = Arc::clone(&output.0);
        let parser = ResponseParser::shared(
            Arc::clone(&config.tokens),
            config.start,
            &config.tools,
            ParserLimits::max_call_bytes(config.call_ceiling.get()),
        );
        Self {
            parser: Some(parser),
            reasoning_open: config.start == ResponseStart::Reasoning,
            config,
            reasoning: Held::default(),
            content: Held::default(),
            incomplete: None,
            failure: None,
        }
    }

    pub(crate) fn failure(&self) -> Option<&ServeError> {
        self.failure.as_ref()
    }

    /// Text without ids cannot be framed: a Qwen4 stream must be fed ids.
    pub(crate) fn push_text_only(&mut self) {
        self.failure.get_or_insert_with(|| {
            ServeError::server_error("Qwen4 output was delivered without its token ids")
        });
    }

    /// One generated (non-stop) token. `halted` after a policy ended the
    /// response: later tokens are read and ignored.
    pub(crate) fn push_token(&mut self, id: i32, events: &mut Vec<PartitionEvent>) {
        if self.failure.is_some() || self.incomplete.is_some() {
            return;
        }
        let Some(parser) = self.parser.as_mut() else {
            return;
        };
        let closes_think = self.reasoning_open && id == THINK_CLOSE_ID;
        let parsed = match parser.push(id) {
            Ok(parsed) => parsed,
            Err(error) => {
                self.failure = Some(ServeError::server_error(error.to_string()));
                return;
            }
        };
        self.translate(parsed, events);
        if closes_think && self.incomplete.is_none() {
            self.reasoning_open = false;
            self.reasoning.drop_tail();
            events.push(PartitionEvent::ReasoningClosed);
        }
    }

    fn translate(&mut self, parsed: Vec<Event>, events: &mut Vec<PartitionEvent>) {
        for event in parsed {
            if self.incomplete.is_some() {
                return;
            }
            match event {
                Event::Reasoning(text) => {
                    if let Some(text) = self.reasoning.push(&text) {
                        events.push(PartitionEvent::Reasoning(text));
                    }
                }
                Event::Content(text) => {
                    if let Some(text) = self.content.push(&text) {
                        events.push(PartitionEvent::Visible(text));
                    }
                }
                Event::ToolCall(call) => {
                    self.content.drop_tail();
                    self.accept_call(call, events);
                }
                Event::MalformedCall(bad) => {
                    self.content.drop_tail();
                    self.malformed(&bad);
                }
                Event::AfterCall(text) => {
                    tracing::info!(
                        target: "qwen_diag",
                        "serve: qwen4 text after a tool call, not delivered as content: {text:?}"
                    );
                    if self.config.policy.after_call_text == AfterCallPolicy::Incomplete {
                        self.incomplete = Some(Incomplete {
                            reason: "text_after_tool_call",
                            error_code: "qwen4_text_after_tool_call",
                            error_message: format!(
                                "the model wrote text after a tool call ({} bytes)",
                                text.len()
                            ),
                            open_think: false,
                        });
                    }
                }
            }
        }
    }

    fn accept_call(&mut self, call: ToolCallOut, events: &mut Vec<PartitionEvent>) {
        if !call.declared {
            tracing::info!(
                target: "qwen_diag",
                "serve: qwen4 tool call {:?} declared=false",
                call.name
            );
            if self.config.policy.undeclared_function == UndeclaredPolicy::Refuse {
                self.malformed(&MalformedCall {
                    kind: MalformedKind::Markup,
                    detail: format!("the function {:?} is not declared", call.name),
                    raw: String::new(),
                });
                return;
            }
        }
        if !call.duplicate_keys.is_empty() {
            tracing::info!(
                target: "qwen_diag",
                "serve: qwen4 tool call {:?} repeats parameter keys {:?}",
                call.name,
                call.duplicate_keys
            );
            if self.config.policy.duplicate_keys == DuplicateKeyPolicy::Malformed {
                self.malformed(&MalformedCall {
                    kind: MalformedKind::Markup,
                    detail: format!("duplicate parameter keys: {:?}", call.duplicate_keys),
                    raw: String::new(),
                });
                return;
            }
        }
        events.push(PartitionEvent::FunctionCall(ParsedCall {
            name: call.name,
            arguments: call.arguments,
        }));
    }

    fn malformed(&mut self, bad: &MalformedCall) {
        tracing::info!(
            target: "qwen_diag",
            "serve: qwen4 malformed tool call ({:?}): {}",
            bad.kind,
            bad.detail
        );
        if self.config.policy.malformed_call == MalformedCallPolicy::Incomplete {
            self.incomplete = Some(Incomplete {
                reason: "malformed_tool_call",
                error_code: "qwen4_malformed_tool_call",
                error_message: format!("the model wrote a malformed tool call: {}", bad.detail),
                open_think: false,
            });
        }
    }

    /// The end: a stop id (when one ended generation), then everything the
    /// parser held. Returns why the response is `incomplete`, if it is for a
    /// reason beyond the token budget.
    pub(crate) fn finish(
        mut self,
        end: GenerationEnd,
        events: &mut Vec<PartitionEvent>,
    ) -> Result<Option<Incomplete>, ServeError> {
        if let Some(failure) = self.failure.take() {
            return Err(failure);
        }
        let mut parser = self.parser.take().expect("a partition finishes once");
        if self.incomplete.is_none()
            && let GenerationEnd::StopToken(id) = end
        {
            match parser.push(id) {
                Ok(parsed) => self.translate(parsed, events),
                Err(error) => return Err(ServeError::server_error(error.to_string())),
            }
        }
        let finish = parser.finish();
        if self.incomplete.is_none() {
            self.translate(finish.events, events);
        }
        let parsed = finish.parsed;
        self.content.drop_tail();
        self.reasoning.drop_tail();
        if let Some(incomplete) = self.incomplete.take() {
            return Ok(Some(incomplete));
        }
        match (&parsed.open_block, parsed.termination, end) {
            (Some(OpenBlock::ToolCall { partial }), termination, _) => {
                tracing::info!(
                    target: "qwen_diag",
                    "serve: qwen4 tool call left open ({termination:?}), not emitted: {} bytes",
                    partial.len()
                );
                // A budget cut is an ordinary `incomplete`; a stop id inside a
                // call is a model error and says so.
                Ok(
                    matches!(termination, Termination::Stop(_)).then(|| Incomplete {
                        reason: "incomplete_tool_call",
                        error_code: "qwen4_incomplete_tool_call",
                        error_message:
                            "generation stopped inside a tool call; the call was dropped".into(),
                        open_think: false,
                    }),
                )
            }
            (Some(OpenBlock::Think), Termination::Stop(_), _) => Ok(Some(Incomplete {
                reason: "incomplete_reasoning",
                error_code: "qwen4_incomplete_reasoning",
                error_message: "generation stopped before the reasoning block closed".into(),
                open_think: true,
            })),
            _ => Ok(None),
        }
    }

    /// The stream is cut (client gone, server failure): release what is held.
    pub(crate) fn abort(mut self, events: &mut Vec<PartitionEvent>) {
        if let Some(parser) = self.parser.take() {
            let finish = parser.finish();
            if self.failure.is_none() && self.incomplete.is_none() {
                self.translate(finish.events, events);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qwen_llm::qwen4_chat::{
        IM_END_ID, THINK_CLOSE_ID, THINK_OPEN_ID, TOOL_CALL_CLOSE_ID, TOOL_CALL_OPEN_ID,
    };
    use qwen_llm::tokenizer::TokError;
    use serde_json::json;

    /// Ids 0..=255 are bytes; the framing ids spell their tags.
    struct Bytes;
    impl TokenBytes for Bytes {
        fn token_bytes(&self, id: i32) -> Result<Vec<u8>, TokError> {
            Ok(match id {
                THINK_OPEN_ID => b"<think>".to_vec(),
                THINK_CLOSE_ID => b"</think>".to_vec(),
                TOOL_CALL_OPEN_ID => b"<tool_call>".to_vec(),
                TOOL_CALL_CLOSE_ID => b"</tool_call>".to_vec(),
                0..=255 => vec![id as u8],
                other => return Err(TokError::InvalidToken(other)),
            })
        }
    }

    fn ids(text: &str) -> Vec<i32> {
        text.bytes().map(i32::from).collect()
    }

    fn tools() -> Tools {
        Tools::from_json(Some(&json!([
            {"type":"function","function":{"name":"get_weather","parameters":{"type":"object",
                "properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}}
        ])))
        .unwrap()
    }

    fn output(start: ResponseStart, policy: Qwen4Policy) -> Qwen4Output {
        Qwen4Output(Arc::new(Qwen4OutputConfig {
            tokens: Arc::new(Bytes),
            start,
            tools: tools(),
            call_ceiling: OutputByteCeiling::from_bytes(4096).unwrap(),
            policy,
            declared: vec!["get_weather".into()],
        }))
    }

    fn call(name: &str, params: &[(&str, &str)]) -> Vec<i32> {
        let mut out = vec![TOOL_CALL_OPEN_ID];
        out.extend(ids(&format!("\n<function={name}>\n")));
        for (key, value) in params {
            out.extend(ids(&format!("<parameter={key}>\n{value}\n</parameter>\n")));
        }
        out.extend(ids("</function>\n"));
        out.push(TOOL_CALL_CLOSE_ID);
        out
    }

    fn run(
        start: ResponseStart,
        policy: Qwen4Policy,
        generated: &[i32],
        end: GenerationEnd,
    ) -> (Vec<PartitionEvent>, Option<Incomplete>) {
        let output = output(start, policy);
        let mut partition = Qwen4Partition::new(&output);
        let mut events = Vec::new();
        for &id in generated {
            partition.push_token(id, &mut events);
        }
        let incomplete = partition.finish(end, &mut events).unwrap();
        (events, incomplete)
    }

    fn text_of(events: &[PartitionEvent], reasoning: bool) -> String {
        events
            .iter()
            .filter_map(|event| match (event, reasoning) {
                (PartitionEvent::Reasoning(text), true) => Some(text.as_str()),
                (PartitionEvent::Visible(text), false) => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn reasoning_content_and_a_call_are_separated_by_ids() {
        let mut generated = ids("\nplan it\n");
        generated.push(THINK_CLOSE_ID);
        generated.extend(ids("\n\nLooking up.\n\n"));
        generated.extend(call("get_weather", &[("city", "Paris"), ("days", "2")]));
        let (events, incomplete) = run(
            ResponseStart::Reasoning,
            Qwen4Policy::default(),
            &generated,
            GenerationEnd::StopToken(IM_END_ID),
        );
        assert_eq!(incomplete, None);
        // Leading whitespace verbatim, trailing whitespace dropped at the boundary.
        assert_eq!(text_of(&events, true), "\nplan it");
        assert_eq!(text_of(&events, false), "\n\nLooking up.");
        assert!(events.contains(&PartitionEvent::ReasoningClosed));
        let calls: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                PartitionEvent::FunctionCall(call) => Some(call),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(
            serde_json::Value::Object(calls[0].arguments.clone()),
            json!({"city": "Paris", "days": 2})
        );
    }

    #[test]
    fn whitespace_only_channels_open_no_item_and_a_closed_think_stays_empty() {
        let mut generated = ids("\n");
        generated.push(THINK_CLOSE_ID);
        generated.extend(ids("\n\n"));
        let (events, _) = run(
            ResponseStart::Reasoning,
            Qwen4Policy::default(),
            &generated,
            GenerationEnd::StopToken(IM_END_ID),
        );
        assert_eq!(events, vec![PartitionEvent::ReasoningClosed]);
        // Closed prompt (`off`): whitespace-only content is nothing at all.
        let (events, _) = run(
            ResponseStart::Content,
            Qwen4Policy::default(),
            &ids(" \n"),
            GenerationEnd::StopToken(IM_END_ID),
        );
        assert!(events.is_empty());
    }

    #[test]
    fn held_whitespace_inside_a_channel_is_released_when_text_follows() {
        let (events, _) = run(
            ResponseStart::Content,
            Qwen4Policy::default(),
            &ids("a \n b "),
            GenerationEnd::StopToken(IM_END_ID),
        );
        assert_eq!(text_of(&events, false), "a \n b");
    }

    #[test]
    fn tag_text_in_content_is_text_not_framing() {
        let (events, incomplete) = run(
            ResponseStart::Content,
            Qwen4Policy::default(),
            &ids("use </think> and <tool_call> literally"),
            GenerationEnd::StopToken(IM_END_ID),
        );
        assert_eq!(incomplete, None);
        assert_eq!(
            text_of(&events, false),
            "use </think> and <tool_call> literally"
        );
        assert!(
            events
                .iter()
                .all(|e| !matches!(e, PartitionEvent::FunctionCall(_)))
        );
    }

    #[test]
    fn a_call_is_committed_only_at_its_close_id() {
        let mut generated = ids("go ");
        let mut open = call("get_weather", &[("city", "Paris")]);
        let close = open.pop();
        assert_eq!(close, Some(TOOL_CALL_CLOSE_ID));
        generated.extend(open);
        // Budget ran out inside the call: the call is dropped, content kept,
        // and the response is the ordinary budget `incomplete`.
        let (events, incomplete) = run(
            ResponseStart::Content,
            Qwen4Policy::default(),
            &generated,
            GenerationEnd::TokenLimit,
        );
        assert_eq!(incomplete, None);
        assert_eq!(text_of(&events, false), "go");
        assert!(
            events
                .iter()
                .all(|e| !matches!(e, PartitionEvent::FunctionCall(_)))
        );
        // A stop id inside the call is a model error: incomplete, with a reason.
        let (events, incomplete) = run(
            ResponseStart::Content,
            Qwen4Policy::default(),
            &generated,
            GenerationEnd::StopToken(IM_END_ID),
        );
        assert_eq!(text_of(&events, false), "go");
        assert_eq!(incomplete.unwrap().reason, "incomplete_tool_call");
    }

    #[test]
    fn a_malformed_call_ends_the_response_incomplete_and_keeps_earlier_items() {
        let mut generated = ids("first");
        generated.extend(call("get_weather", &[("city", "Paris")]));
        let mut bad = vec![TOOL_CALL_OPEN_ID];
        bad.extend(ids("\nnot markup\n"));
        bad.push(TOOL_CALL_CLOSE_ID);
        generated.extend(bad);
        generated.extend(call("get_weather", &[("city", "Rome")]));
        let (events, incomplete) = run(
            ResponseStart::Content,
            Qwen4Policy::default(),
            &generated,
            GenerationEnd::StopToken(IM_END_ID),
        );
        assert_eq!(incomplete.unwrap().reason, "malformed_tool_call");
        let names: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                PartitionEvent::FunctionCall(call) => Some(call.arguments["city"].clone()),
                _ => None,
            })
            .collect();
        assert_eq!(
            names,
            vec![json!("Paris")],
            "the later call is not delivered"
        );
        // With `skip` the later call survives.
        let policy = Qwen4Policy {
            malformed_call: MalformedCallPolicy::Skip,
            ..Qwen4Policy::default()
        };
        let (events, incomplete) = run(
            ResponseStart::Content,
            policy,
            &generated,
            GenerationEnd::StopToken(IM_END_ID),
        );
        assert_eq!(incomplete, None);
        let count = events
            .iter()
            .filter(|e| matches!(e, PartitionEvent::FunctionCall(_)))
            .count();
        assert_eq!(count, 2);
    }

    #[test]
    fn duplicate_keys_and_undeclared_functions_follow_their_switches() {
        let dup = call("get_weather", &[("city", "Paris"), ("city", "Rome")]);
        let (_, incomplete) = run(
            ResponseStart::Content,
            Qwen4Policy::default(),
            &dup,
            GenerationEnd::StopToken(IM_END_ID),
        );
        assert_eq!(incomplete.unwrap().reason, "malformed_tool_call");
        let (events, incomplete) = run(
            ResponseStart::Content,
            Qwen4Policy {
                duplicate_keys: DuplicateKeyPolicy::Last,
                ..Qwen4Policy::default()
            },
            &dup,
            GenerationEnd::StopToken(IM_END_ID),
        );
        assert_eq!(incomplete, None);
        let PartitionEvent::FunctionCall(kept) = &events[0] else {
            panic!("{events:?}")
        };
        assert_eq!(kept.arguments["city"], json!("Rome"));

        let unknown = call("delete_everything", &[("path", "/")]);
        let (events, incomplete) = run(
            ResponseStart::Content,
            Qwen4Policy::default(),
            &unknown,
            GenerationEnd::StopToken(IM_END_ID),
        );
        assert_eq!(incomplete, None);
        assert!(
            matches!(&events[0], PartitionEvent::FunctionCall(c) if c.name == "delete_everything")
        );
        let (_, incomplete) = run(
            ResponseStart::Content,
            Qwen4Policy {
                undeclared_function: UndeclaredPolicy::Refuse,
                ..Qwen4Policy::default()
            },
            &unknown,
            GenerationEnd::StopToken(IM_END_ID),
        );
        assert_eq!(incomplete.unwrap().reason, "malformed_tool_call");
    }

    #[test]
    fn text_after_a_call_is_a_diagnostic_unless_the_switch_says_otherwise() {
        let mut generated = call("get_weather", &[("city", "Paris")]);
        generated.extend(ids("Done!"));
        let (events, incomplete) = run(
            ResponseStart::Content,
            Qwen4Policy::default(),
            &generated,
            GenerationEnd::StopToken(IM_END_ID),
        );
        assert_eq!(incomplete, None);
        assert_eq!(text_of(&events, false), "");
        let (_, incomplete) = run(
            ResponseStart::Content,
            Qwen4Policy {
                after_call_text: AfterCallPolicy::Incomplete,
                ..Qwen4Policy::default()
            },
            &generated,
            GenerationEnd::StopToken(IM_END_ID),
        );
        assert_eq!(incomplete.unwrap().reason, "text_after_tool_call");
    }

    #[test]
    fn a_stop_inside_reasoning_is_incomplete_but_the_budget_is_not_flagged_here() {
        let generated = ids("thinking");
        let (events, incomplete) = run(
            ResponseStart::Reasoning,
            Qwen4Policy::default(),
            &generated,
            GenerationEnd::StopToken(IM_END_ID),
        );
        assert_eq!(text_of(&events, true), "thinking");
        assert!(incomplete.unwrap().open_think);
        let (_, incomplete) = run(
            ResponseStart::Reasoning,
            Qwen4Policy::default(),
            &generated,
            GenerationEnd::TokenLimit,
        );
        assert_eq!(incomplete, None);
    }

    #[test]
    fn policy_switches_parse_and_refuse_unknown_values() {
        let none = |_: &str| None;
        assert_eq!(
            Qwen4Policy::from_lookup(none).unwrap(),
            Qwen4Policy::default()
        );
        let set = |key: &'static str, value: &'static str| {
            move |name: &str| (name == key).then(|| value.to_owned())
        };
        assert_eq!(
            Qwen4Policy::from_lookup(set(MALFORMED_CALL_ENV, "skip"))
                .unwrap()
                .malformed_call,
            MalformedCallPolicy::Skip
        );
        assert!(Qwen4Policy::from_lookup(set(MALFORMED_CALL_ENV, "bogus")).is_err());
        assert!(Qwen4Policy::from_lookup(set(UNDECLARED_FUNCTION_ENV, "")).is_err());
    }

    #[test]
    fn text_without_ids_is_a_server_error_not_a_guess() {
        let output = output(ResponseStart::Content, Qwen4Policy::default());
        let mut partition = Qwen4Partition::new(&output);
        partition.push_text_only();
        assert!(partition.failure().is_some());
    }
}
