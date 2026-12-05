//! Qwen4 output through the response object: ids in, items and status out.

use super::events::{CollectEvents, ResponseStream, StopReason, Usage};
use super::items::{ServeRequest, parse_request};
use super::output_memory::OutputByteCeiling;
use super::output_partition::{GenerationEnd, OutputPartition, OutputProtocol};
use super::partition_qwen4::{Qwen4Output, Qwen4OutputConfig, Qwen4Policy};
use qwen_llm::qwen4_chat::{
    IM_END_ID, ResponseStart, THINK_CLOSE_ID, TOOL_CALL_CLOSE_ID, TOOL_CALL_OPEN_ID, TokenBytes,
    Tools,
};
use qwen_llm::tokenizer::TokError;
use serde_json::{Value, json};
use std::sync::Arc;

struct Bytes;
impl TokenBytes for Bytes {
    fn token_bytes(&self, id: i32) -> Result<Vec<u8>, TokError> {
        Ok(match id {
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

fn request() -> ServeRequest {
    parse_request(&json!({
        "model": "m", "input": "go",
        "tools": [{"type": "function", "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}]
    }))
    .unwrap()
}

fn protocol(start: ResponseStart, request: &ServeRequest) -> OutputProtocol {
    OutputProtocol::Qwen4(Qwen4Output(Arc::new(Qwen4OutputConfig {
        tokens: Arc::new(Bytes),
        start,
        tools: Tools::from_json(Some(&json!([{"type": "function", "function": {"name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}}])))
        .unwrap(),
        call_ceiling: OutputByteCeiling::from_bytes(4096).unwrap(),
        policy: Qwen4Policy::default(),
        declared: request.model_request.tools.iter().map(|t| t.name.clone()).collect(),
    })))
}

/// Run `generated` through the partition into a response, as the HTTP layer
/// does. Returns the events and the terminal envelope.
fn respond(
    start: ResponseStart,
    generated: &[i32],
    end: GenerationEnd,
) -> (Vec<(String, Value)>, Value) {
    let request = request();
    let protocol = protocol(start, &request);
    let mut writer = CollectEvents::default();
    let mut response = ResponseStream::begin(
        &mut writer,
        "resp_t".into(),
        "m".into(),
        0,
        super::events::envelope_echo(&request),
    )
    .unwrap();
    response.set_allowed_tools(request.allowed_tools.clone());
    if protocol.passes_undeclared() {
        response.set_pass_undeclared(vec!["get_weather".into()]);
    }
    let mut partition = OutputPartition::new(protocol);
    let mut events = Vec::new();
    for &id in generated {
        partition.push_token(Some(id), &[], &mut events);
        for event in events.drain(..) {
            response.on_partition(&event).unwrap();
        }
    }
    let incomplete = partition.finish_with_status(end, &mut events).unwrap();
    for event in events.drain(..) {
        response.on_partition(&event).unwrap();
    }
    let reason = match end {
        GenerationEnd::StopToken(_) => StopReason::Eos,
        GenerationEnd::TokenLimit => StopReason::TokenLimit,
    };
    let envelope = response
        .finish_with(reason, Usage::default(), None, incomplete.as_ref())
        .unwrap();
    (writer.0, envelope)
}

fn kinds(envelope: &Value) -> Vec<(String, String)> {
    envelope["output"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| {
            (
                item["type"].as_str().unwrap().to_owned(),
                item["status"].as_str().unwrap().to_owned(),
            )
        })
        .collect()
}

#[test]
fn reasoning_message_and_call_complete_in_order() {
    let mut generated = ids("\nplan\n");
    generated.push(THINK_CLOSE_ID);
    generated.extend(ids("\n\nChecking.\n\n"));
    generated.extend(call("get_weather", &[("city", "Paris"), ("days", "2")]));
    let (events, envelope) = respond(
        ResponseStart::Reasoning,
        &generated,
        GenerationEnd::StopToken(IM_END_ID),
    );
    assert_eq!(envelope["status"], "completed");
    assert_eq!(
        kinds(&envelope),
        vec![
            ("reasoning".into(), "completed".into()),
            ("message".into(), "completed".into()),
            ("function_call".into(), "completed".into())
        ]
    );
    let call_item = &envelope["output"][2];
    assert_eq!(call_item["name"], "get_weather");
    assert_eq!(
        serde_json::from_str::<Value>(call_item["arguments"].as_str().unwrap()).unwrap(),
        json!({"city": "Paris", "days": 2})
    );
    assert_eq!(envelope["output"][1]["content"][0]["text"], "\n\nChecking.");
    // The call item exists only once the call closed.
    let names: Vec<_> = events.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(
        names
            .iter()
            .filter(|n| **n == "response.function_call_arguments.done")
            .count(),
        1
    );
}

#[test]
fn a_whitespace_only_message_is_never_opened() {
    let (events, envelope) = respond(
        ResponseStart::Content,
        &ids(" \n\n"),
        GenerationEnd::StopToken(IM_END_ID),
    );
    assert_eq!(envelope["status"], "completed");
    assert!(kinds(&envelope).is_empty());
    assert!(
        !events
            .iter()
            .any(|(name, _)| name == "response.output_item.added")
    );
}

#[test]
fn a_stop_inside_a_call_is_incomplete_with_an_error_item_and_earlier_items_kept() {
    let mut generated = ids("Looking up. ");
    let mut open = call("get_weather", &[("city", "Paris")]);
    open.pop();
    generated.extend(open);
    let (events, envelope) = respond(
        ResponseStart::Content,
        &generated,
        GenerationEnd::StopToken(IM_END_ID),
    );
    assert_eq!(envelope["status"], "incomplete");
    assert_eq!(
        envelope["incomplete_details"]["reason"],
        "incomplete_tool_call"
    );
    assert_eq!(
        kinds(&envelope),
        vec![
            ("message".into(), "completed".into()),
            ("error".into(), "incomplete".into())
        ]
    );
    assert_eq!(envelope["output"][0]["content"][0]["text"], "Looking up.");
    assert_eq!(envelope["output"][1]["code"], "qwen4_incomplete_tool_call");
    assert_eq!(events.last().unwrap().0, "response.incomplete");
}

#[test]
fn a_token_budget_inside_a_call_keeps_the_text_and_drops_the_call() {
    let mut generated = ids("Looking up.");
    let mut open = call("get_weather", &[("city", "Paris")]);
    open.truncate(open.len() / 2);
    generated.extend(open);
    let (_, envelope) = respond(
        ResponseStart::Content,
        &generated,
        GenerationEnd::TokenLimit,
    );
    assert_eq!(envelope["status"], "incomplete");
    assert_eq!(
        envelope["incomplete_details"]["reason"],
        "max_output_tokens"
    );
    // The message ended where the call began; no call item, no error item.
    assert_eq!(
        kinds(&envelope),
        vec![("message".into(), "incomplete".into())]
    );
}

#[test]
fn a_malformed_call_ends_the_response_incomplete_and_a_later_call_is_not_delivered() {
    let mut generated = call("get_weather", &[("city", "Paris")]);
    generated.push(TOOL_CALL_OPEN_ID);
    generated.extend(ids("\nbroken\n"));
    generated.push(TOOL_CALL_CLOSE_ID);
    generated.extend(call("get_weather", &[("city", "Rome")]));
    let (_, envelope) = respond(
        ResponseStart::Content,
        &generated,
        GenerationEnd::StopToken(IM_END_ID),
    );
    assert_eq!(envelope["status"], "incomplete");
    assert_eq!(
        envelope["incomplete_details"]["reason"],
        "malformed_tool_call"
    );
    assert_eq!(
        kinds(&envelope),
        vec![
            ("function_call".into(), "completed".into()),
            ("error".into(), "incomplete".into())
        ]
    );
}

#[test]
fn an_undeclared_function_passes_through_and_a_declared_one_outside_allowed_tools_does_not() {
    let (_, envelope) = respond(
        ResponseStart::Content,
        &call("delete_everything", &[("path", "/")]),
        GenerationEnd::StopToken(IM_END_ID),
    );
    assert_eq!(envelope["output"][0]["name"], "delete_everything");
    // A declared tool the request's allowed_tools excludes is still suppressed.
    let mut request = request();
    request.allowed_tools.clear();
    let protocol = protocol(ResponseStart::Content, &request);
    let mut writer = CollectEvents::default();
    let mut response = ResponseStream::begin(
        &mut writer,
        "resp_t".into(),
        "m".into(),
        0,
        super::events::envelope_echo(&request),
    )
    .unwrap();
    response.set_allowed_tools(request.allowed_tools.clone());
    response.set_pass_undeclared(vec!["get_weather".into()]);
    let mut partition = OutputPartition::new(protocol);
    let mut events = Vec::new();
    for id in call("get_weather", &[("city", "Paris")]) {
        partition.push_token(Some(id), &[], &mut events);
    }
    partition
        .finish(GenerationEnd::StopToken(IM_END_ID), &mut events)
        .unwrap();
    for event in &events {
        response.on_partition(event).unwrap();
    }
    let envelope = response
        .finish(StopReason::Eos, Usage::default(), None)
        .unwrap();
    assert!(kinds(&envelope).is_empty());
}

#[test]
fn text_delivered_without_ids_is_a_server_error() {
    let request = request();
    let mut partition = OutputPartition::new(protocol(ResponseStart::Content, &request));
    let mut events = Vec::new();
    partition.push(b"hello", &mut events);
    assert!(partition.failure().is_some());
    assert!(
        partition
            .finish(GenerationEnd::StopToken(IM_END_ID), &mut events)
            .is_err()
    );
}
