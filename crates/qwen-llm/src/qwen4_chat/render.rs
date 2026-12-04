//! The segment encoder, a port of `Qwen4ChatEncoder.encode` and the helpers
//! it calls. Segment granularity is deliberate and matches the encoder:
//! `<|im_end|>` and its trailing newline are two segments, every content
//! part is its own data segment, a tool call is an open segment, one body
//! segment and a close segment.

use super::input::{Message, Role, ToolCall, Tools, as_text, python_dumps};
use super::{
    IM_END, IM_START, Result, THINK_CLOSE, THINK_OPEN, TOOL_CALL_CLOSE, TOOL_CALL_OPEN, error,
    python_space,
};
use std::collections::HashMap;

/// A chunk of the rendered conversation. `special` text is protocol
/// scaffolding, tokenized with special tokens recognized; everything else is
/// data, tokenized as ordinary text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    pub special: bool,
}

/// The reasoning effort stated in the leading system turn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Effort {
    XHigh,
    #[default]
    High,
    Low,
    /// The prompt closes the think block itself.
    Off,
}

impl Effort {
    pub const LEVELS: [&'static str; 4] = ["xhigh", "high", "low", "off"];

    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "xhigh" => Ok(Self::XHigh),
            "high" => Ok(Self::High),
            "low" => Ok(Self::Low),
            "off" => Ok(Self::Off),
            other => Err(error(
                "qwen4_chat_effort",
                format!(
                    "unsupported reasoning_effort value: {other:?}, expected one of xhigh, high, low, off"
                ),
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::XHigh => "xhigh",
            Self::High => "high",
            Self::Low => "low",
            Self::Off => "off",
        }
    }
}

/// `THINKING_MAPPING`: the effective effort for the pair, or an error for a
/// conflicting pair. `(None, None)` is `high`.
pub fn resolve_effort(enable_thinking: Option<bool>, effort: Option<Effort>) -> Result<Effort> {
    use Effort::*;
    match (enable_thinking, effort) {
        (None | Some(true), None) => Ok(High),
        (Some(false), None) => Ok(Off),
        (None, Some(effort)) => Ok(effort),
        (Some(false), Some(Off)) => Ok(Off),
        (Some(true), Some(effort)) if effort != Off => Ok(effort),
        (enable, Some(effort)) => Err(error(
            "qwen4_chat_effort",
            format!(
                "conflict thinking settings: enable_thinking={enable:?} reasoning_effort={:?}",
                effort.as_str()
            ),
        )),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderOptions {
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<Effort>,
    /// Default true. False drops assistant reasoning before the last user
    /// turn, and keeps all of it when there is no user turn.
    pub preserve_thinking: bool,
    /// End with `<|im_start|>assistant\n<think>`, plus `</think>` for `off`.
    pub add_generation_prompt: bool,
}

impl Default for RenderOptions {
    /// The encoder's defaults: no generation prompt.
    fn default() -> Self {
        Self {
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: true,
            add_generation_prompt: false,
        }
    }
}

impl RenderOptions {
    /// The defaults with a generation prompt.
    pub fn generate() -> Self {
        Self {
            add_generation_prompt: true,
            ..Self::default()
        }
    }
}

/// Concatenated segment text: the rendered string.
pub fn render_text(segments: &[Segment]) -> String {
    segments.iter().map(|s| s.text.as_str()).collect()
}

#[derive(Default)]
struct Out(Vec<Segment>);

impl Out {
    /// Scaffolding.
    fn sp(&mut self, text: &str) {
        self.push(text, true);
    }

    /// Data.
    fn dt(&mut self, text: &str) {
        self.push(text, false);
    }

    fn push(&mut self, text: &str, special: bool) {
        if !text.is_empty() {
            self.0.push(Segment {
                text: text.to_owned(),
                special,
            });
        }
    }
}

/// `_tool_call_id_index`: call id to 1-based position; the first
/// occurrence of an id wins and id-less calls still advance the position.
fn call_positions(calls: &[ToolCall]) -> HashMap<&str, usize> {
    let mut index = HashMap::new();
    for (position, call) in calls.iter().enumerate() {
        if let Some(id) = &call.id {
            index.entry(id.as_str()).or_insert(position + 1);
        }
    }
    index
}

/// `_reorder_tool_results`: each run of consecutive tool messages is sorted
/// into the order of the latest assistant turn's calls when every message in
/// the run names a known call; otherwise the run keeps its order. The
/// returned indices are into `messages`.
fn reordered(messages: &[Message]) -> Vec<usize> {
    let mut order = Vec::with_capacity(messages.len());
    let mut positions: HashMap<&str, usize> = HashMap::new();
    let mut i = 0;
    while i < messages.len() {
        match messages[i].role {
            Role::Assistant => {
                positions = call_positions(&messages[i].tool_calls);
                order.push(i);
                i += 1;
            }
            Role::Tool => {
                let start = i;
                while i < messages.len() && messages[i].role == Role::Tool {
                    i += 1;
                }
                let resolved: Option<Vec<usize>> = (start..i)
                    .map(|k| {
                        messages[k]
                            .tool_call_id
                            .as_deref()
                            .and_then(|id| positions.get(id).copied())
                    })
                    .collect();
                match resolved {
                    Some(keys) => {
                        let mut run: Vec<(usize, usize)> = keys.into_iter().zip(start..i).collect();
                        // Stable on (position, offset in the run).
                        run.sort();
                        order.extend(run.into_iter().map(|(_, k)| k));
                    }
                    None => order.extend(start..i),
                }
            }
            _ => {
                order.push(i);
                i += 1;
            }
        }
    }
    order
}

fn render_tools_block(out: &mut Out, tools: &Tools) -> Result<()> {
    out.sp("# Tools\n\n\
         You may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>\n");
    for tool in tools.iter() {
        out.dt(&python_dumps(tool)?);
        out.sp("\n");
    }
    out.sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    out.sp(&format!("{TOOL_CALL_OPEN}\n"));
    out.dt("<function={function-name}>\n\
         <parameter={parameter-name}>\n\
         {parameter-value}\n\
         </parameter>\n\
         </function>\n");
    out.sp(TOOL_CALL_CLOSE);
    Ok(())
}

/// One call: the open tag and its newline, the whole body as one data
/// segment (so its ids are those of continuous tokenization), the close tag.
fn render_call(out: &mut Out, call: &ToolCall) -> Result<()> {
    let mut body = format!("<function={}>\n", call.name);
    for (key, value) in &call.arguments {
        body.push_str("<parameter=");
        body.push_str(key);
        body.push_str(">\n");
        body.push_str(&as_text(value)?);
        body.push_str("\n</parameter>\n");
    }
    body.push_str("</function>\n");
    out.sp(&format!("{TOOL_CALL_OPEN}\n"));
    out.dt(&body);
    out.sp(TOOL_CALL_CLOSE);
    Ok(())
}

/// An assistant turn's content with the encoder's outer-whitespace
/// canonicalization: leading whitespace is stripped from the first part that
/// survives it, trailing whitespace from the last. Inner whitespace and
/// the boundaries between parts are untouched.
fn trimmed_parts(parts: &[String]) -> Vec<&str> {
    let mut parts: Vec<&str> = parts.iter().map(String::as_str).collect();
    for part in parts.iter_mut() {
        if part.is_empty() {
            continue;
        }
        *part = part.trim_start_matches(python_space);
        if !part.is_empty() {
            break;
        }
    }
    for part in parts.iter_mut().rev() {
        if part.is_empty() {
            continue;
        }
        *part = part.trim_end_matches(python_space);
        if !part.is_empty() {
            break;
        }
    }
    parts
}

/// Render a conversation, text only, as segments.
///
/// Every prompt opens with a system turn `Reasoning effort is set to
/// {effort}.`; the tools block, when there are tools, is appended to that turn
/// after `\n\n`. Caller system and developer turns follow as separate system
/// turns where they occur.
pub fn render(messages: &[Message], tools: &Tools, options: RenderOptions) -> Result<Vec<Segment>> {
    let effort = resolve_effort(options.enable_thinking, options.reasoning_effort)?;
    let last_user = messages.iter().rposition(|m| m.role == Role::User);
    // Reasoning before the last user turn is dropped when asked; with no user
    // turn all of it stays.
    let keeps_reasoning =
        |index: usize| options.preserve_thinking || last_user.is_none_or(|last| index >= last);

    let mut out = Out::default();
    out.sp(&format!("{IM_START}system\n"));
    out.dt(&format!("Reasoning effort is set to {}.", effort.as_str()));
    if !tools.is_empty() {
        out.sp("\n\n");
        render_tools_block(&mut out, tools)?;
    }
    out.sp(&format!("{IM_END}\n"));

    for index in reordered(messages) {
        let message = &messages[index];
        match message.role {
            Role::System => {
                out.sp(&format!("{IM_START}system\n"));
                message.content.iter().for_each(|part| out.dt(part));
                out.sp(&format!("{IM_END}\n"));
            }
            Role::User => {
                out.sp(&format!("{IM_START}user\n"));
                message.content.iter().for_each(|part| out.dt(part));
                out.sp(&format!("{IM_END}\n"));
            }
            Role::Tool => {
                out.sp(&format!("{IM_START}tool\n"));
                message.content.iter().for_each(|part| out.dt(part));
                out.sp(&format!("\n{IM_END}\n"));
            }
            Role::Assistant => {
                out.sp(&format!("{IM_START}assistant\n"));
                // Every historical turn has exactly one tight think block.
                let reasoning = if keeps_reasoning(index) {
                    message.reasoning.trim_matches(python_space)
                } else {
                    ""
                };
                out.sp(THINK_OPEN);
                out.dt(reasoning);
                out.sp(THINK_CLOSE);
                for part in trimmed_parts(&message.content) {
                    out.dt(part);
                }
                for call in &message.tool_calls {
                    render_call(&mut out, call)?;
                }
                out.sp(IM_END);
                out.sp("\n");
            }
        }
    }

    if options.add_generation_prompt {
        out.sp(&format!("{IM_START}assistant\n"));
        // No padding newline: the next token may close the block at once.
        out.sp(THINK_OPEN);
        if effort == Effort::Off {
            out.sp(THINK_CLOSE);
        }
    }
    Ok(out.0)
}
