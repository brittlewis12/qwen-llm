//! Qwen4 output: generated token ids in, Open Responses partition events out.
//!
//! This replaces the text-level partition for Qwen4 instead of layering on
//! it. Framing comes from control ids through `qwen4_chat::ResponseParser`
//! (reasoning closes at the `</think>` id, a call opens at `<tool_call>` and is
//! closed by `</tool_call>`), never from text the model or a tool result
//! happens to spell. Ids travel with the streamed pieces; nothing is
//! re-tokenized.
//!
//! Tool calls follow the Qwen3.x convention of `open_responses::tool_parse`:
//! the span from the first `<tool_call>` to the end of the output is held and
//! judged whole, calls appear when the output ends, any deviation yields zero
//! calls and the entire span stays visible text (no salvage), and calls
//! outside the request's tools are suppressed by the response stream like
//! every family's. A budget or stop cut inside a call is the same deviation:
//! the partial span is visible text and the response status follows the
//! stop reason. Where the id-framed parser is stricter or looser than the
//! text parser:
//!
//! * a repeated parameter key keeps the last value at the first position (the
//!   Qwen3.x map insert), the call stays valid;
//! * calls may follow each other directly (`</tool_call><tool_call>`, the
//!   Qwen4 encoder's own form) or with whitespace between; non-whitespace text
//!   between or after calls is a deviation;
//! * values are coerced by the request's tool schema, not by `json.loads` alone.
//!
//! Item rules shared with the other families' streams: whitespace held at a
//! channel's tail is released only when more text of that channel follows and
//! is dropped at a boundary, and a whitespace-only channel never opens an item.

use super::items::ServeError;
use super::output_memory::OutputByteCeiling;
use super::output_partition::GenerationEnd;
use super::partition::PartitionEvent;
use super::tool_parse::ParsedCall;
use qwen_llm::qwen4_chat::{
    Event, OpenBlock, ParserLimits, ResponseParser, ResponseStart, THINK_CLOSE_ID,
    TOOL_CALL_OPEN_ID, TokenBytes, Tools,
};
use std::sync::Arc;

/// Everything one request's output partition needs, shared immutably.
pub(crate) struct Qwen4OutputConfig {
    pub(crate) tokens: Arc<dyn TokenBytes + Send + Sync>,
    pub(crate) start: ResponseStart,
    pub(crate) tools: Tools,
    /// The request-derived ceiling on the tool span's bytes (token budget times
    /// the longest piece times three): the span can never exceed it.
    pub(crate) call_ceiling: OutputByteCeiling,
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
            .finish_non_exhaustive()
    }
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

    fn take(&mut self) -> String {
        std::mem::take(&mut self.0)
    }
}

type Parser = ResponseParser<'static, dyn TokenBytes + Send + Sync>;

pub(crate) struct Qwen4Partition {
    parser: Option<Parser>,
    config: Arc<Qwen4OutputConfig>,
    reasoning_open: bool,
    reasoning: Held,
    content: Held,
    /// Bytes from the first `<tool_call>` id to the end of the output.
    span: Option<Vec<u8>>,
    calls: Vec<ParsedCall>,
    /// Why the span is not a clean run of calls, once it is not.
    deviation: Option<String>,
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
            span: None,
            calls: Vec::new(),
            deviation: None,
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

    /// One generated (non-stop) token.
    pub(crate) fn push_token(&mut self, id: i32, events: &mut Vec<PartitionEvent>) {
        if self.failure.is_some() {
            return;
        }
        if self.parser.is_none() {
            return;
        }
        let closes_think = self.reasoning_open && id == THINK_CLOSE_ID;
        // The span starts at the first call-open id the parser reads as one
        // (never inside reasoning); everything after it is held.
        if self.span.is_none() && !self.reasoning_open && id == TOOL_CALL_OPEN_ID {
            self.span = Some(Vec::new());
        }
        if self.span.is_some() {
            match self.config.tokens.token_bytes(id) {
                Ok(bytes) => self.append_span(&bytes),
                Err(error) => {
                    self.failure = Some(ServeError::server_error(error.to_string()));
                    return;
                }
            }
            if self.failure.is_some() {
                return;
            }
        }
        let parser = self.parser.as_mut().expect("checked above");
        let parsed = match parser.push(id) {
            Ok(parsed) => parsed,
            Err(error) => {
                self.failure = Some(ServeError::server_error(error.to_string()));
                return;
            }
        };
        self.translate(parsed, events);
        if closes_think {
            self.reasoning_open = false;
            self.reasoning.drop_tail();
            events.push(PartitionEvent::ReasoningClosed);
        }
    }

    fn append_span(&mut self, bytes: &[u8]) {
        let ceiling = self.config.call_ceiling.get();
        let span = self.span.as_mut().expect("span is open");
        if span.len().saturating_add(bytes.len()) > ceiling {
            self.failure = Some(super::output_memory::ceiling_exceeded(
                "tool block",
                ceiling,
            ));
            return;
        }
        span.extend_from_slice(bytes);
    }

    fn translate(&mut self, parsed: Vec<Event>, events: &mut Vec<PartitionEvent>) {
        for event in parsed {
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
                    if !call.declared {
                        tracing::info!(
                            target: "qwen_diag",
                            "serve: qwen4 tool call {:?} declared=false",
                            call.name
                        );
                    }
                    self.calls.push(ParsedCall {
                        name: call.name,
                        arguments: call.arguments,
                    });
                }
                Event::MalformedCall(bad) => {
                    self.deviation
                        .get_or_insert(format!("malformed call ({:?}): {}", bad.kind, bad.detail));
                }
                Event::AfterCall(text) => {
                    self.deviation.get_or_insert(format!(
                        "text between or after calls ({} bytes)",
                        text.len()
                    ));
                }
            }
        }
    }

    /// The end: a stop id (when one ended generation), then everything the
    /// parser held. Calls are judged now, as a whole.
    pub(crate) fn finish(
        mut self,
        end: GenerationEnd,
        events: &mut Vec<PartitionEvent>,
    ) -> Result<(), ServeError> {
        if let Some(failure) = self.failure.take() {
            return Err(failure);
        }
        let mut parser = self.parser.take().expect("a partition finishes once");
        if let GenerationEnd::StopToken(id) = end {
            match parser.push(id) {
                Ok(parsed) => self.translate(parsed, events),
                Err(error) => return Err(ServeError::server_error(error.to_string())),
            }
        }
        let finish = parser.finish();
        self.translate(finish.events, events);
        self.reasoning.drop_tail();
        if let Some(OpenBlock::ToolCall { .. }) = finish.parsed.open_block {
            self.deviation
                .get_or_insert("the output ended inside a call".to_owned());
        }
        self.settle_span(events);
        Ok(())
    }

    /// A clean run of calls becomes call events; anything else leaves the whole
    /// span, from its first `<tool_call>`, as visible text.
    fn settle_span(&mut self, events: &mut Vec<PartitionEvent>) {
        let Some(span) = self.span.take() else {
            self.content.drop_tail();
            return;
        };
        if self.deviation.is_none() && !self.calls.is_empty() {
            self.content.drop_tail();
            events.extend(self.calls.drain(..).map(PartitionEvent::FunctionCall));
            return;
        }
        tracing::info!(
            target: "qwen_diag",
            "serve: qwen4 tool span left as visible text: {}",
            self.deviation.as_deref().unwrap_or("no complete call")
        );
        let text = format!("{}{}", self.content.take(), String::from_utf8_lossy(&span));
        events.push(PartitionEvent::Visible(text));
    }

    /// The stream is cut (client gone, server failure): release what is held.
    pub(crate) fn abort(mut self, events: &mut Vec<PartitionEvent>) {
        if let Some(parser) = self.parser.take() {
            let finish = parser.finish();
            if self.failure.is_none() {
                self.translate(finish.events, events);
                self.deviation
                    .get_or_insert("the stream was cut".to_owned());
                self.settle_span(events);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qwen_llm::qwen4_chat::{IM_END_ID, THINK_OPEN_ID, TOOL_CALL_CLOSE_ID};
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

    fn output(start: ResponseStart) -> Qwen4Output {
        Qwen4Output(Arc::new(Qwen4OutputConfig {
            tokens: Arc::new(Bytes),
            start,
            tools: tools(),
            call_ceiling: OutputByteCeiling::from_bytes(4096).unwrap(),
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

    fn run(start: ResponseStart, generated: &[i32], end: GenerationEnd) -> Vec<PartitionEvent> {
        let output = output(start);
        let mut partition = Qwen4Partition::new(&output);
        let mut events = Vec::new();
        for &id in generated {
            partition.push_token(id, &mut events);
        }
        partition.finish(end, &mut events).unwrap();
        events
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

    fn calls_of(events: &[PartitionEvent]) -> Vec<&ParsedCall> {
        events
            .iter()
            .filter_map(|event| match event {
                PartitionEvent::FunctionCall(call) => Some(call),
                _ => None,
            })
            .collect()
    }

    const STOP: GenerationEnd = GenerationEnd::StopToken(IM_END_ID);

    #[test]
    fn reasoning_content_and_a_call_are_separated_by_ids() {
        let mut generated = ids("\nplan it\n");
        generated.push(THINK_CLOSE_ID);
        generated.extend(ids("\n\nLooking up.\n\n"));
        generated.extend(call("get_weather", &[("city", "Paris"), ("days", "2")]));
        let events = run(ResponseStart::Reasoning, &generated, STOP);
        // Leading whitespace verbatim, trailing whitespace dropped at the boundary.
        assert_eq!(text_of(&events, true), "\nplan it");
        assert_eq!(text_of(&events, false), "\n\nLooking up.");
        assert!(events.contains(&PartitionEvent::ReasoningClosed));
        let calls = calls_of(&events);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(
            serde_json::Value::Object(calls[0].arguments.clone()),
            json!({"city": "Paris", "days": 2})
        );
    }

    #[test]
    fn calls_appear_when_the_output_ends_not_as_each_closes() {
        let output = output(ResponseStart::Content);
        let mut partition = Qwen4Partition::new(&output);
        let mut events = Vec::new();
        for id in call("get_weather", &[("city", "Paris")]) {
            partition.push_token(id, &mut events);
        }
        assert!(calls_of(&events).is_empty());
        partition.finish(STOP, &mut events).unwrap();
        assert_eq!(calls_of(&events).len(), 1);
    }

    #[test]
    fn adjacent_and_whitespace_separated_calls_are_all_delivered() {
        let mut generated = call("get_weather", &[("city", "Paris")]);
        generated.extend(call("get_weather", &[("city", "Rome")]));
        generated.extend(ids("\n"));
        generated.extend(call("get_weather", &[("city", "Oslo")]));
        let events = run(ResponseStart::Content, &generated, STOP);
        assert_eq!(calls_of(&events).len(), 3);
        assert_eq!(text_of(&events, false), "");
    }

    #[test]
    fn whitespace_only_channels_open_no_item_and_a_closed_think_stays_empty() {
        let mut generated = ids("\n");
        generated.push(THINK_CLOSE_ID);
        generated.extend(ids("\n\n"));
        let events = run(ResponseStart::Reasoning, &generated, STOP);
        assert_eq!(events, vec![PartitionEvent::ReasoningClosed]);
        // Closed prompt (`off`): whitespace-only content is nothing at all.
        let events = run(ResponseStart::Content, &ids(" \n"), STOP);
        assert!(events.is_empty());
    }

    #[test]
    fn held_whitespace_inside_a_channel_is_released_when_text_follows() {
        let events = run(ResponseStart::Content, &ids("a \n b "), STOP);
        assert_eq!(text_of(&events, false), "a \n b");
    }

    #[test]
    fn tag_text_in_content_is_text_not_framing() {
        let events = run(
            ResponseStart::Content,
            &ids("use </think> and <tool_call> literally"),
            STOP,
        );
        assert_eq!(
            text_of(&events, false),
            "use </think> and <tool_call> literally"
        );
        assert!(calls_of(&events).is_empty());
    }

    /// No salvage: one malformed block makes the whole span visible text, the
    /// valid call before it included, exactly as the Qwen3.x text parser does.
    #[test]
    fn one_malformed_call_leaves_the_whole_span_as_visible_text() {
        let mut generated = ids("first ");
        generated.extend(call("get_weather", &[("city", "Paris")]));
        generated.push(TOOL_CALL_OPEN_ID);
        generated.extend(ids("\nnot markup\n"));
        generated.push(TOOL_CALL_CLOSE_ID);
        generated.extend(call("get_weather", &[("city", "Rome")]));
        let events = run(ResponseStart::Content, &generated, STOP);
        assert!(calls_of(&events).is_empty());
        let visible = text_of(&events, false);
        assert!(
            visible.starts_with("first <tool_call>\n<function=get_weather>"),
            "{visible}"
        );
        assert!(visible.contains("<tool_call>\nnot markup\n</tool_call>"));
        assert!(visible.ends_with("</function>\n</tool_call>"));
        assert_eq!(visible.matches("<tool_call>").count(), 3);
    }

    #[test]
    fn text_after_a_call_is_a_deviation_and_the_span_stays_visible() {
        let mut generated = call("get_weather", &[("city", "Paris")]);
        generated.extend(ids("Done!"));
        let events = run(ResponseStart::Content, &generated, STOP);
        assert!(calls_of(&events).is_empty());
        assert!(text_of(&events, false).ends_with("</tool_call>Done!"));
    }

    #[test]
    fn a_repeated_key_keeps_the_last_value_and_the_call_stays_valid() {
        let events = run(
            ResponseStart::Content,
            &call("get_weather", &[("city", "Paris"), ("city", "Rome")]),
            STOP,
        );
        let calls = calls_of(&events);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments["city"], json!("Rome"));
    }

    #[test]
    fn an_undeclared_function_reaches_the_response_stream_to_be_suppressed_there() {
        let events = run(
            ResponseStart::Content,
            &call("delete_everything", &[("path", "/")]),
            STOP,
        );
        // Suppression is the response stream's (`allowed_tools`), as for every family.
        assert_eq!(calls_of(&events)[0].name, "delete_everything");
    }

    #[test]
    fn a_cut_inside_a_call_leaves_the_partial_span_as_visible_text() {
        let mut generated = ids("go ");
        let mut open = call("get_weather", &[("city", "Paris")]);
        open.pop();
        generated.extend(open);
        for end in [GenerationEnd::TokenLimit, STOP] {
            let events = run(ResponseStart::Content, &generated, end);
            assert!(calls_of(&events).is_empty());
            let visible = text_of(&events, false);
            assert!(
                visible.starts_with("go <tool_call>\n<function=get_weather>"),
                "{visible}"
            );
            assert!(!visible.contains("</tool_call>"));
        }
    }

    #[test]
    fn a_tool_call_id_inside_reasoning_is_reasoning_text() {
        let mut generated = vec![TOOL_CALL_OPEN_ID];
        generated.extend(ids("x"));
        generated.push(THINK_CLOSE_ID);
        let events = run(ResponseStart::Reasoning, &generated, STOP);
        assert_eq!(text_of(&events, true), "<tool_call>x");
        assert!(calls_of(&events).is_empty());
    }

    #[test]
    fn the_span_is_bounded_by_the_request_ceiling() {
        let output = Qwen4Output(Arc::new(Qwen4OutputConfig {
            tokens: Arc::new(Bytes),
            start: ResponseStart::Content,
            tools: tools(),
            call_ceiling: OutputByteCeiling::from_bytes(32).unwrap(),
        }));
        let mut partition = Qwen4Partition::new(&output);
        let mut events = Vec::new();
        for id in call("get_weather", &[("city", "Paris")]) {
            partition.push_token(id, &mut events);
        }
        assert!(partition.failure().is_some());
    }

    #[test]
    fn text_without_ids_is_a_server_error_not_a_guess() {
        let output = output(ResponseStart::Content);
        let mut partition = Qwen4Partition::new(&output);
        partition.push_text_only();
        assert!(partition.failure().is_some());
    }
}
