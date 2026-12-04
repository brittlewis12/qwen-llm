//! Qwen4 chat protocol: encoder and response parser, CPU only.
//!
//! The authority is the model repository's official chat encoder
//! (`encoding_qwen4.py`), not its Jinja template: the template renders the
//! same text but does not reproduce token ids, because the encoder
//! tokenizes protocol scaffolding with special tokens recognized and all
//! message data (content, reasoning, tool schemas, call bodies) without.
//! [`render`] therefore returns [`Segment`]s, text with a `special` flag, and
//! [`assemble_ids`] tokenizes each segment in its own mode. Segment
//! boundaries are part of the contract: a BPE merge never crosses one.
//!
//! * [`input`]: messages and tools as the encoder normalizes them (`developer`
//!   is a system turn, `reasoning` aliases `reasoning_content`, arguments as a
//!   string, a JSON string or an object, tool-call and tool-result ids).
//! * [`render`]: the effort system turn, the tools block, assistant history
//!   as `<think>{reasoning}</think>{content}{calls}`, tool results reordered
//!   to call order, and the generation prompt (`<think>`, plus `</think>`
//!   for effort `off`).
//! * [`parse`]: an id-driven, incremental response parser. Framing follows
//!   control ids (`<think>`, `</think>`, `<tool_call>`, `</tool_call>`), never
//!   their text, so data that spells the same tags cannot forge structure.
//!
//! Text only: media parts are refused with a named error. This module is not
//! wired into `qwen run`, `qwen serve`, message parsing or any gate; Qwen4
//! chat entry points still refuse.

use crate::tokenizer::TokError;

mod input;
mod parse;
mod render;

pub use input::{Message, Role, ToolCall, Tools, parse_messages};
pub use parse::{
    Event, Finish, MalformedCall, MalformedKind, OpenBlock, ParseError, Parsed, ParserLimits,
    ResponseParser, ResponseStart, Termination, TokenBytes, ToolCallOut, parse_ids,
};
pub use render::{Effort, RenderOptions, Segment, render, render_text, resolve_effort};

/// `<|endoftext|>`: the second generation stop.
pub const ENDOFTEXT_ID: i32 = 248_044;
pub const IM_START_ID: i32 = 248_045;
/// `<|im_end|>`: the first generation stop.
pub const IM_END_ID: i32 = 248_046;
pub const TOOL_CALL_OPEN_ID: i32 = 248_058;
pub const TOOL_CALL_CLOSE_ID: i32 = 248_059;
pub const THINK_OPEN_ID: i32 = 248_068;
pub const THINK_CLOSE_ID: i32 = 248_069;
/// Generation stops: `<|im_end|>` and `<|endoftext|>`.
pub const STOP_IDS: [i32; 2] = [IM_END_ID, ENDOFTEXT_ID];

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";
pub const TOOL_CALL_OPEN: &str = "<tool_call>";
pub const TOOL_CALL_CLOSE: &str = "</tool_call>";

/// A refusal while reading messages or tools, or while rendering them.
#[derive(Debug, thiserror::Error)]
#[error("Qwen4 chat {code}: {message}")]
pub struct ChatError {
    code: &'static str,
    message: String,
}

impl ChatError {
    /// Stable code: `qwen4_chat_effort`, `qwen4_chat_input`,
    /// `qwen4_chat_media`, `qwen4_chat_tools` or `qwen4_chat_arguments`.
    pub fn code(&self) -> &'static str {
        self.code
    }
}

type Result<T> = std::result::Result<T, ChatError>;

fn error(code: &'static str, message: impl Into<String>) -> ChatError {
    ChatError {
        code,
        message: message.into(),
    }
}

fn input_error(message: impl Into<String>) -> ChatError {
    error("qwen4_chat_input", message)
}

/// Python's `str.isspace`, which `str.strip()` uses: Unicode `White_Space`
/// plus U+001C..U+001F.
fn python_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// The tokenizer operations the encoder needs, one per segment mode.
///
/// `encode_special` recognizes special-token text (scaffolding);
/// `encode_ordinary` never does (message data), and neither adds BOS or EOS.
/// A tokenizer front end implements this once its ordinary-text encode
/// exists; the module itself does not depend on a particular tokenizer.
pub trait SegmentEncoder {
    type Error;
    fn encode_special(&self, text: &str) -> std::result::Result<Vec<i32>, Self::Error>;
    fn encode_ordinary(&self, text: &str) -> std::result::Result<Vec<i32>, Self::Error>;
}

impl SegmentEncoder for crate::tokenizer::NativeTokenizer {
    type Error = TokError;

    /// Special-token text becomes control ids; no BOS or EOS is added.
    fn encode_special(&self, text: &str) -> std::result::Result<Vec<i32>, TokError> {
        self.encode(text, false)
    }

    fn encode_ordinary(&self, text: &str) -> std::result::Result<Vec<i32>, TokError> {
        crate::tokenizer::NativeTokenizer::encode_ordinary(self, text)
    }
}

/// Token ids for rendered segments: each segment is encoded on its own, in
/// its own mode, and the results are concatenated. Never encode the
/// concatenated text instead: data such as `<think>` would become a control id.
pub fn assemble_ids<E: SegmentEncoder + ?Sized>(
    segments: &[Segment],
    encoder: &E,
) -> std::result::Result<Vec<i32>, E::Error> {
    let mut ids = Vec::new();
    for segment in segments {
        let part = if segment.special {
            encoder.encode_special(&segment.text)?
        } else {
            encoder.encode_ordinary(&segment.text)?
        };
        ids.extend(part);
    }
    Ok(ids)
}

/// [`assemble_ids`] with the two modes as closures, for callers that hold a
/// tokenizer without implementing [`SegmentEncoder`] for it.
pub fn assemble_ids_with<E>(
    segments: &[Segment],
    mut special: impl FnMut(&str) -> std::result::Result<Vec<i32>, E>,
    mut ordinary: impl FnMut(&str) -> std::result::Result<Vec<i32>, E>,
) -> std::result::Result<Vec<i32>, E> {
    let mut ids = Vec::new();
    for segment in segments {
        ids.extend(if segment.special {
            special(&segment.text)?
        } else {
            ordinary(&segment.text)?
        });
    }
    Ok(ids)
}

impl From<TokError> for ParseError {
    fn from(error: TokError) -> Self {
        ParseError::Token(error.to_string())
    }
}

#[cfg(test)]
mod tests;
