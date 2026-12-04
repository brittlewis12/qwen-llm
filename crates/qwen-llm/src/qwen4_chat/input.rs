//! Messages and tools, normalized as the official encoder does
//! (`Qwen4ChatEncoder.normalize_messages`, `_normalize_tools`,
//! `_normalize_arguments`, `_render_content`).
//!
//! A [`Message`] holds only what rendering reads. `developer` is already a
//! system turn, `reasoning` is already `reasoning_content`, every content
//! shape is flattened into the ordered data parts the encoder would render as
//! separate data segments, and tool-call arguments are an ordered list of
//! `(key, value)` pairs (duplicate keys are kept, as the encoder keeps them for
//! the list-of-objects form).
//!
//! Divergences from the Python encoder, all refusals rather than guesses:
//! JSON text is decoded losslessly with duplicate object keys refused
//! (Python keeps the last), nesting beyond 128 levels is refused, and `NaN`
//! and `Infinity` are not JSON here.

use super::{Result, error, input_error, python_space};
use crate::tool_schema::{decode_json, python_json};
use serde_json::{Map, Value};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// `system`, and `developer`, which the encoder renders as a system turn.
    System,
    User,
    Assistant,
    Tool,
}

/// One call in an assistant turn.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    /// The opaque call id tool results refer to. A call without one still
    /// occupies its position (the reorder counts positions, not ids).
    pub id: Option<String>,
    pub name: String,
    /// Ordered `(key, value)`; strings render verbatim, other values as
    /// Python `json.dumps(v, ensure_ascii=False)`.
    pub arguments: Vec<(String, Value)>,
}

impl ToolCall {
    pub fn new(
        id: impl Into<Option<String>>,
        name: impl Into<String>,
        arguments: Vec<(String, Value)>,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            arguments,
        }
    }

    /// `{"id", "type": "function", "function": {"name", "arguments"}}` with
    /// arguments as an object or a JSON string, or the flat
    /// `{"name", "arguments"}` form.
    pub fn from_json(value: &Value) -> Result<Self> {
        let Value::Object(call) = value else {
            return Err(error("qwen4_chat_tools", "a tool call must be an object"));
        };
        let id = match call.get("id") {
            None | Some(Value::Null) => None,
            Some(id) => Some(python_str(id)?),
        };
        // `_tc_fields`: a `function` object wins, anything else reads the
        // call itself.
        let source = match call.get("function") {
            Some(Value::Object(function)) => function,
            _ => call,
        };
        let name = match source.get("name") {
            None => String::new(),
            Some(Value::String(name)) => name.clone(),
            Some(_) => {
                return Err(error(
                    "qwen4_chat_tools",
                    "a tool call name must be a string",
                ));
            }
        };
        let arguments = normalize_arguments(source.get("arguments"))?;
        Ok(Self {
            id,
            name,
            arguments,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub role: Role,
    /// The data parts of `content`, in order, empty parts dropped.
    pub content: Vec<String>,
    /// Assistant reasoning, collapsed to text but not trimmed (`""` is an
    /// empty think block).
    pub reasoning: String,
    /// Assistant calls, in rendered order.
    pub tool_calls: Vec<ToolCall>,
    /// A tool result's association: `tool_call_id`, else `id`.
    pub tool_call_id: Option<String>,
}

impl Message {
    fn new(role: Role, content: &str) -> Self {
        Self {
            role,
            content: if content.is_empty() {
                Vec::new()
            } else {
                vec![content.to_owned()]
            },
            reasoning: String::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    pub fn system(content: &str) -> Self {
        Self::new(Role::System, content)
    }

    pub fn user(content: &str) -> Self {
        Self::new(Role::User, content)
    }

    pub fn assistant(content: &str, reasoning: &str, tool_calls: Vec<ToolCall>) -> Self {
        Self {
            reasoning: reasoning.to_owned(),
            tool_calls,
            ..Self::new(Role::Assistant, content)
        }
    }

    pub fn tool(call_id: Option<&str>, content: &str) -> Self {
        Self {
            tool_call_id: call_id.map(str::to_owned),
            ..Self::new(Role::Tool, content)
        }
    }

    /// One OpenAI-style message object.
    pub fn from_json(value: &Value) -> Result<Self> {
        let Value::Object(message) = value else {
            return Err(input_error("a message must be an object"));
        };
        let role = match message.get("role") {
            Some(Value::String(role)) => match role.as_str() {
                "system" | "developer" => Role::System,
                "user" => Role::User,
                "assistant" => Role::Assistant,
                "tool" => Role::Tool,
                other => {
                    return Err(input_error(format!(
                        "unsupported message role: {other:?}, expected system, developer, user, assistant or tool"
                    )));
                }
            },
            Some(other) => {
                return Err(input_error(format!("unsupported message role: {other}")));
            }
            None => return Err(input_error("a message has no role")),
        };
        let mut content = Vec::new();
        render_content(message.get("content"), &mut content)?;
        let mut out = Self {
            role,
            content,
            reasoning: String::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
        };
        match role {
            Role::Assistant => {
                // The alias applies only when the key itself is absent: an
                // explicit null `reasoning_content` wins over `reasoning`.
                let reasoning = if message.contains_key("reasoning_content") {
                    message.get("reasoning_content")
                } else {
                    message.get("reasoning")
                };
                out.reasoning = reasoning_to_text(reasoning)?;
                out.tool_calls = match message.get("tool_calls") {
                    None | Some(Value::Null) => Vec::new(),
                    Some(Value::Array(calls)) => calls
                        .iter()
                        .map(ToolCall::from_json)
                        .collect::<Result<_>>()?,
                    Some(_) => {
                        return Err(error("qwen4_chat_tools", "tool_calls must be an array"));
                    }
                };
            }
            Role::Tool => {
                let id = if message.contains_key("tool_call_id") {
                    message.get("tool_call_id")
                } else {
                    message.get("id")
                };
                out.tool_call_id = match id {
                    None | Some(Value::Null) => None,
                    Some(id) => Some(python_str(id)?),
                };
            }
            Role::System | Role::User => {}
        }
        Ok(out)
    }
}

/// A message array, from lossless JSON text.
pub fn parse_messages(text: &str) -> Result<Vec<Message>> {
    match decode_json(text).map_err(|why| input_error(format!("invalid messages JSON: {why}")))? {
        Value::Array(messages) => messages.iter().map(Message::from_json).collect(),
        _ => Err(input_error("messages must be a JSON array")),
    }
}

/// Declared tools in the form the encoder renders: each entry is
/// `{"type": "function", "function": {...}}` (`_normalize_tools`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tools(Vec<Value>);

impl Tools {
    pub fn none() -> Self {
        Self::default()
    }

    /// `null`/absent is no tools; an array is normalized entry by entry.
    pub fn from_json(value: Option<&Value>) -> Result<Self> {
        let entries = match value {
            None | Some(Value::Null) => return Ok(Self::none()),
            Some(Value::Array(entries)) => entries,
            Some(_) => {
                return Err(error("qwen4_chat_tools", "tools must be an array"));
            }
        };
        let mut out = Vec::with_capacity(entries.len());
        for tool in entries {
            let Value::Object(object) = tool else {
                return Err(error(
                    "qwen4_chat_tools",
                    format!("unsupported tool spec: {tool}"),
                ));
            };
            out.push(match object.get("function") {
                Some(_) if object.get("type") == Some(&Value::String("function".into())) => {
                    tool.clone()
                }
                Some(function) => wrap(function.clone()),
                None => wrap(tool.clone()),
            });
        }
        Ok(Self(out))
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn iter(&self) -> impl Iterator<Item = &Value> {
        self.0.iter()
    }
}

fn wrap(function: Value) -> Value {
    let mut map = Map::new();
    map.insert("type".into(), Value::String("function".into()));
    map.insert("function".into(), function);
    Value::Object(map)
}

/// Python `str(x)` for the scalar values an id can plausibly be. Containers
/// are refused rather than given a Python `repr`.
fn python_str(value: &Value) -> Result<String> {
    match value {
        Value::String(text) => Ok(text.clone()),
        Value::Bool(true) => Ok("True".into()),
        Value::Bool(false) => Ok("False".into()),
        Value::Number(_) => python_dumps(value).map_err(|_| input_error("unusable id")),
        other => Err(input_error(format!(
            "a tool call id must be a string or a scalar, got {other}"
        ))),
    }
}

/// Python `json.dumps(value, ensure_ascii=False)`: `", "` and `": "`
/// separators, Python float repr, `-0` as `0`. Non-finite floats cannot
/// be written.
pub(super) fn python_dumps(value: &Value) -> Result<String> {
    if has_negative_zero(value) {
        python_json(&fix_negative_zero(value))
    } else {
        python_json(value)
    }
    .map_err(|why| error("qwen4_chat_arguments", why))
}

fn is_negative_zero(number: &serde_json::Number) -> bool {
    number.to_string() == "-0"
}

fn has_negative_zero(value: &Value) -> bool {
    match value {
        Value::Number(number) => is_negative_zero(number),
        Value::Array(items) => items.iter().any(has_negative_zero),
        Value::Object(map) => map.values().any(has_negative_zero),
        _ => false,
    }
}

/// Python parses the integer `-0` as `0`.
fn fix_negative_zero(value: &Value) -> Value {
    match value {
        Value::Number(number) if is_negative_zero(number) => Value::from(0),
        Value::Array(items) => Value::Array(items.iter().map(fix_negative_zero).collect()),
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, value)| (key.clone(), fix_negative_zero(value)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// `_as_text`: a string verbatim, anything else as `json.dumps`.
pub(super) fn as_text(value: &Value) -> Result<String> {
    match value {
        Value::String(text) => Ok(text.clone()),
        other => python_dumps(other),
    }
}

/// `_normalize_arguments` (strict).
fn normalize_arguments(arguments: Option<&Value>) -> Result<Vec<(String, Value)>> {
    let bad = |message: String| error("qwen4_chat_arguments", message);
    let parsed;
    let arguments = match arguments {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::String(text)) => {
            let text = text.trim_matches(python_space);
            if text.is_empty() {
                return Ok(Vec::new());
            }
            parsed = decode_json(text)
                .map_err(|why| bad(format!("tool arguments not valid JSON: {why}")))?;
            &parsed
        }
        Some(other) => other,
    };
    match arguments {
        Value::Object(map) => Ok(map.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
        Value::Array(items) => {
            let mut pairs = Vec::new();
            for item in items {
                match item {
                    Value::Object(map) => {
                        pairs.extend(map.iter().map(|(k, v)| (k.clone(), v.clone())));
                    }
                    other => {
                        return Err(bad(format!(
                            "list argument element must be an object, got {other}"
                        )));
                    }
                }
            }
            Ok(pairs)
        }
        other => Err(bad(format!("unsupported arguments type: {other}"))),
    }
}

/// `_render_content` for the text-only engine: the data parts of a content
/// field. Media parts are refused by name.
fn render_content(content: Option<&Value>, parts: &mut Vec<String>) -> Result<()> {
    let mut push = |text: String| {
        if !text.is_empty() {
            parts.push(text);
        }
    };
    match content {
        None | Some(Value::Null) => {}
        Some(Value::String(text)) => push(text.clone()),
        Some(Value::Array(items)) => {
            for part in items {
                match part {
                    Value::String(text) => push(text.clone()),
                    Value::Object(object) => match object.get("type").and_then(Value::as_str) {
                        Some("text") => match object.get("text") {
                            None | Some(Value::Null) => {}
                            Some(Value::String(text)) => push(text.clone()),
                            Some(other) => {
                                return Err(input_error(format!(
                                    "a text part's text must be a string, got {other}"
                                )));
                            }
                        },
                        Some(
                            kind @ ("image" | "image_url" | "video" | "video_url" | "audio"
                            | "audio_url"),
                        ) => {
                            return Err(error(
                                "qwen4_chat_media",
                                format!(
                                    "content part of type {kind:?} is refused: the engine is text-only"
                                ),
                            ));
                        }
                        other => {
                            return Err(input_error(format!(
                                "unsupported content part type: {other:?}"
                            )));
                        }
                    },
                    other => {
                        return Err(input_error(format!(
                            "a content part must be a string or an object, got {other}"
                        )));
                    }
                }
            }
        }
        // The encoder stringifies any other content defensively.
        Some(other) => push(as_text(other)?),
    }
    Ok(())
}

/// `_reasoning_to_text`: a string verbatim, a list of parts concatenated.
fn reasoning_to_text(reasoning: Option<&Value>) -> Result<String> {
    match reasoning {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                match part {
                    Value::String(text) => out.push_str(text),
                    Value::Object(object)
                        if object
                            .get("type")
                            .is_none_or(|t| t.is_null() || t.as_str() == Some("text")) =>
                    {
                        match object.get("text") {
                            None | Some(Value::Null) => {}
                            Some(Value::String(text)) => out.push_str(text),
                            Some(other) => {
                                return Err(input_error(format!(
                                    "a reasoning part's text must be a string, got {other}"
                                )));
                            }
                        }
                    }
                    other => out.push_str(&as_text(other)?),
                }
            }
            Ok(out)
        }
        Some(other) => as_text(other),
    }
}
