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
