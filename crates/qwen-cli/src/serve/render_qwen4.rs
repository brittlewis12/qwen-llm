//! Qwen4 serve requests: Open Responses items to the chat encoder's input
//! model, rendered as segments and tokenized per segment mode.
//!
//! The Qwen3.8 renderer (`render::render_qwen_serve_prompt`) is not used: it
//! renders one string, so message data spelling `<think>` or `<|im_end|>`
//! would become control ids. Here scaffolding is tokenized with special
//! tokens recognized and every piece of message data without.

use super::items::{ServeError, ServeRequest};
use crate::model_request::{ToolCall as WireCall, Turn};
use qwen_llm::qwen4_chat::{
    ChatError, Effort, Message, RenderOptions, Segment, ToolCall, Tools, assemble_ids, render,
    render_text, resolve_effort,
};
use qwen_llm::tokenizer::Tokenizer;
use serde_json::{Value, json};

fn client_error(param: &str, error: ChatError) -> ServeError {
    ServeError::invalid_request(Some(param), error.to_string())
}

/// Bind the request's reasoning controls once, to Qwen4's levels: `reasoning.effort`
/// (`xhigh`, `high`, `low`, `off`), `x_qwen.no_thinking` (is `off`) and
/// `x_qwen.thinking`. Conflicting settings are refused. The request then
/// carries the resolved level as its `reasoning_effort` and echoes it.
pub(crate) fn bind_effort(request: &mut ServeRequest) -> Result<Effort, ServeError> {
    let effort = request
        .reasoning_effort
        .as_deref()
        .map(Effort::parse)
        .transpose()
        .map_err(|error| client_error("reasoning.effort", error))?;
    let enable_thinking = match (request.no_thinking, request.thinking_requested) {
        (true, true) => {
            return Err(ServeError::invalid_request(
                Some("x_qwen.thinking"),
                "x_qwen.thinking and x_qwen.no_thinking conflict",
            ));
        }
        (true, false) => Some(false),
        (false, true) => Some(true),
        (false, false) => None,
    };
    let resolved = resolve_effort(enable_thinking, effort)
        .map_err(|error| client_error("reasoning.effort", error))?;
    request.reasoning_effort = Some(resolved.as_str().to_owned());
    request.no_thinking = false;
    request.thinking_requested = false;
    request.reasoning = Some(json!({"effort": resolved.as_str()}));
    Ok(resolved)
}

/// The resolved effort of a bound request (`high` before binding).
pub(crate) fn effort_of(request: &ServeRequest) -> Effort {
    request
        .reasoning_effort
        .as_deref()
        .and_then(|label| Effort::parse(label).ok())
        .unwrap_or_default()
}

fn call_from_wire(call: &WireCall) -> Result<ToolCall, ServeError> {
    ToolCall::from_json(&json!({
        "id": call.call_id,
        "type": "function",
        "function": {"name": call.name, "arguments": call.arguments},
    }))
    .map_err(|error| client_error("input", error))
}

/// The conversation as the encoder reads it. The leading `instructions` or
/// system/developer item is a system turn; the effort turn and the tools
/// block are the encoder's own.
pub(crate) fn messages(request: &ServeRequest) -> Result<Vec<Message>, ServeError> {
    let model = &request.model_request;
    let mut out = Vec::new();
    if let Some(system) = &model.system {
        out.push(Message::system(system));
    }
    for turn in &model.turns {
        match turn {
            Turn::User(text) => out.push(Message::user(text)),
            Turn::Assistant {
                reasoning,
                visible,
                calls,
            } => out.push(Message::assistant(
                visible,
                reasoning.as_deref().unwrap_or(""),
                calls
                    .iter()
                    .map(call_from_wire)
                    .collect::<Result<Vec<_>, _>>()?,
            )),
            Turn::ToolResults(results) => {
                for result in results {
                    out.push(Message::tool(Some(&result.call_id), &result.output));
                }
            }
        }
    }
    Ok(out)
}

/// The declared tools in the encoder's `{"type":"function","function":{...}}` form.
pub(crate) fn tools(request: &ServeRequest) -> Result<Tools, ServeError> {
    let declared: Vec<Value> = request
        .model_request
        .tools
        .iter()
        .map(|tool| {
            let mut function = serde_json::Map::new();
            function.insert("name".into(), json!(tool.name));
            if let Some(description) = &tool.description {
                function.insert("description".into(), json!(description));
            }
            if !tool.parameters.is_null() {
                function.insert("parameters".into(), tool.parameters.clone());
            }
            json!({"type": "function", "function": Value::Object(function)})
        })
        .collect();
    if declared.is_empty() {
        return Ok(Tools::none());
    }
    Tools::from_json(Some(&Value::Array(declared))).map_err(|error| client_error("tools", error))
}

/// Segments of the whole prompt, ending in the generation prompt.
pub(crate) fn segments(request: &ServeRequest) -> Result<Vec<Segment>, ServeError> {
    render(
        &messages(request)?,
        &tools(request)?,
        RenderOptions {
            enable_thinking: None,
            reasoning_effort: Some(effort_of(request)),
            preserve_thinking: !request.strip_history_thinking,
            add_generation_prompt: true,
        },
    )
    .map_err(|error| client_error("input", error))
}

/// Rendered text (for display and logs) and the prompt ids: each segment
/// tokenized in its own mode, never the text encoded as a whole.
pub(crate) fn render_ids(
    tokenizer: &Tokenizer,
    vocab_size: u32,
    request: &ServeRequest,
) -> Result<(String, Vec<u32>), ServeError> {
    let segments = segments(request)?;
    let ids = assemble_ids(&segments, tokenizer).map_err(|error| match error {
        qwen_llm::tokenizer::TokError::NativeInputTooLong { .. } => {
            ServeError::invalid_request(Some("input"), format!("Qwen4 prompt: {error}"))
        }
        error => ServeError::server_error(format!("tokenize Qwen4 prompt: {error}")),
    })?;
    if ids.is_empty() {
        return Err(ServeError::invalid_request(
            Some("input"),
            "Qwen4 prompt tokenized to zero tokens",
        ));
    }
    let ids = ids
        .into_iter()
        .enumerate()
        .map(|(index, id)| {
            crate::checked_token_id(id, vocab_size, &format!("prompt[{index}]"))
                .map_err(|error| ServeError::server_error(error.to_string()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((render_text(&segments), ids))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::items::parse_request;
    use qwen_llm::qwen4_chat::{Message, Segment};

    fn request(body: serde_json::Value) -> ServeRequest {
        let mut request = parse_request(&body).unwrap();
        bind_effort(&mut request).unwrap();
        request
    }

    fn weather_tool() -> serde_json::Value {
        json!({"type": "function", "name": "get_weather", "description": "Get the weather.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"},
            "days": {"type": "integer"}}, "required": ["city"]}})
    }

    #[test]
    fn effort_binds_to_qwen4_levels_and_conflicts_are_refused() {
        let bound = |body: serde_json::Value| {
            let mut request = parse_request(&body).unwrap();
            bind_effort(&mut request).map(|effort| (effort, request))
        };
        let base = |extra: serde_json::Value| {
            let mut body = json!({"model": "m", "input": "hi"});
            for (key, value) in extra.as_object().unwrap() {
                body[key] = value.clone();
            }
            body
        };
        assert_eq!(bound(base(json!({}))).unwrap().0, Effort::High);
        for level in Effort::LEVELS {
            let (effort, request) = bound(base(json!({"reasoning": {"effort": level}}))).unwrap();
            assert_eq!(effort.as_str(), level);
            assert_eq!(request.reasoning_effort.as_deref(), Some(level));
            assert_eq!(request.reasoning, Some(json!({"effort": level})));
        }
        let off = bound(base(json!({"x_qwen": {"no_thinking": true}})))
            .unwrap()
            .0;
        assert_eq!(off, Effort::Off);
        assert_eq!(
            bound(base(
                json!({"reasoning": {"effort": "off"}, "x_qwen": {"no_thinking": true}})
            ))
            .unwrap()
            .0,
            Effort::Off
        );
        assert_eq!(
            bound(base(
                json!({"reasoning": {"effort": "low"}, "x_qwen": {"thinking": true}})
            ))
            .unwrap()
            .0,
            Effort::Low
        );
        for conflict in [
            json!({"reasoning": {"effort": "high"}, "x_qwen": {"no_thinking": true}}),
            json!({"reasoning": {"effort": "off"}, "x_qwen": {"thinking": true}}),
            json!({"x_qwen": {"thinking": true, "no_thinking": true}}),
            json!({"reasoning": {"effort": "medium"}}),
            json!({"reasoning": {"effort": "none"}}),
        ] {
            let error = bound(base(conflict.clone())).unwrap_err();
            assert_eq!(error.status, 400, "{conflict}");
        }
    }

    fn text_of(segments: &[Segment]) -> String {
        qwen_llm::qwen4_chat::render_text(segments)
    }

    #[test]
    fn a_tool_loop_renders_as_the_encoder_would() {
        let request = request(json!({
            "model": "m",
            "instructions": "Be terse.",
            "tools": [weather_tool()],
            "reasoning": {"effort": "low"},
            "input": [
                {"role": "user", "content": "Weather in Paris and Rome?"},
                {"type": "reasoning", "content": "\nTwo calls.\n"},
                {"type": "function_call", "call_id": "a", "name": "get_weather", "arguments": "{\"city\": \"Paris\", \"days\": 2}"},
                {"type": "function_call", "call_id": "b", "name": "get_weather", "arguments": "{\"city\": \"Rome\"}"},
                {"type": "function_call_output", "call_id": "b", "output": "Rome: sunny"},
                {"type": "function_call_output", "call_id": "a", "output": "Paris: rain"}
            ]
        }));
        let segments = segments(&request).unwrap();
        // The same conversation built directly on the encoder's input model.
        let call = |id: &str, args: serde_json::Value| {
            ToolCall::from_json(&json!({"id": id, "type": "function",
                "function": {"name": "get_weather", "arguments": args}}))
            .unwrap()
        };
        let messages = vec![
            Message::system("Be terse."),
            Message::user("Weather in Paris and Rome?"),
            Message::assistant(
                "",
                "\nTwo calls.\n",
                vec![
                    call("a", json!({"city": "Paris", "days": 2})),
                    call("b", json!({"city": "Rome"})),
                ],
            ),
            Message::tool(Some("b"), "Rome: sunny"),
            Message::tool(Some("a"), "Paris: rain"),
        ];
        let tools = Tools::from_json(Some(&json!([{"type": "function", "function": {
            "name": "get_weather", "description": "Get the weather.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"},
            "days": {"type": "integer"}}, "required": ["city"]}}}])))
        .unwrap();
        let expected = render(
            &messages,
            &tools,
            RenderOptions {
                enable_thinking: None,
                reasoning_effort: Some(Effort::Low),
                preserve_thinking: true,
                add_generation_prompt: true,
            },
        )
        .unwrap();
        assert_eq!(segments, expected);
        let text = text_of(&segments);
        assert!(text.starts_with("<|im_start|>system\nReasoning effort is set to low.\n\n# Tools"));
        assert!(text.contains("<|im_start|>system\nBe terse.<|im_end|>"));
        // Results come back in call order (a before b) whatever order they arrived in.
        assert!(text.find("Paris: rain").unwrap() < text.find("Rome: sunny").unwrap());
        assert!(text.ends_with("<|im_start|>assistant\n<think>"));
    }

    #[test]
    fn data_that_spells_control_text_stays_data_and_off_closes_the_think_block() {
        let request = request(json!({
            "model": "m",
            "reasoning": {"effort": "off"},
            "input": "say <think> and <|im_end|> literally"
        }));
        let segments = segments(&request).unwrap();
        let user = segments
            .iter()
            .find(|s| s.text.contains("literally"))
            .unwrap();
        assert!(!user.special, "message data is never a special segment");
        assert!(text_of(&segments).ends_with("<think></think>"));
    }

    #[test]
    fn history_thinking_strip_drops_older_reasoning() {
        let body = |strip: bool| {
            let mut body = json!({"model": "m", "input": [
                {"role": "user", "content": "q1"},
                {"type": "reasoning", "content": "old plan"},
                {"type": "message", "role": "assistant", "content": "a1"},
                {"role": "user", "content": "q2"}]});
            if strip {
                body["x_qwen"] = json!({"history_thinking": "strip"});
            }
            body
        };
        assert!(text_of(&segments(&request(body(false))).unwrap()).contains("old plan"));
        assert!(!text_of(&segments(&request(body(true))).unwrap()).contains("old plan"));
    }

    #[test]
    fn replayed_arguments_that_are_not_lossless_json_are_a_client_error() {
        let mut request = request(json!({
            "model": "m",
            "input": [
                {"role": "user", "content": "q"},
                {"type": "function_call", "call_id": "a", "name": "f", "arguments": "{\"x\": 1}"},
                {"type": "function_call_output", "call_id": "a", "output": "ok"}
            ]
        }));
        // Duplicate keys survive serde's check but not the encoder's lossless decode.
        if let Some(crate::model_request::Turn::Assistant { calls, .. }) =
            request.model_request.turns.get_mut(1)
        {
            calls[0].arguments = "{\"x\": 1, \"x\": 2}".into();
        }
        let error = segments(&request).unwrap_err();
        assert_eq!(error.status, 400);
    }
}
