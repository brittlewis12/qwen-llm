//! `qwen run` for the qualified Qwen4-35B-A3B release.
//!
//! Input renders through `qwen_llm::qwen4_chat` (segments: scaffolding is
//! tokenized with special tokens recognized, message data without), never
//! through the Qwen3.8 protocol. Output is read by the id-framed
//! `ResponseParser`: framing follows control ids, so reasoning, content and
//! calls are separated even when message data spells the tags.

use crate::cli::{AcquiredRunInput, RunInput, RunInvocation};
use anyhow::{Context, Result, bail, ensure};
use qwen_llm::gguf::GgufFile;
use qwen_llm::qwen4_chat::{
    Effort, Event, Message, OpenBlock, Parsed, ParserLimits, RenderOptions, ResponseParser,
    ResponseStart, Role, Segment, Termination, Tools, render, render_text, resolve_effort,
};
use qwen_llm::tokenizer::Tokenizer;
use serde_json::Value;
use std::io::Write;

/// A Qwen4 chat prompt, rendered but not yet tokenized (the run owns the
/// tokenizer; segments keep each piece's tokenization mode).
#[derive(Clone, Debug)]
pub(crate) struct Prepared {
    pub(crate) segments: Vec<Segment>,
    pub(crate) tools: Tools,
    pub(crate) effort: Effort,
}

impl Prepared {
    pub(crate) fn start(&self) -> ResponseStart {
        start_for(self.effort)
    }

    pub(crate) fn text(&self) -> String {
        render_text(&self.segments)
    }
}

/// Where the generation begins: `<think>` is already in the prompt (and
/// `</think>` too for `off`).
pub(crate) fn start_for(effort: Effort) -> ResponseStart {
    if effort == Effort::Off {
        ResponseStart::Content
    } else {
        ResponseStart::Reasoning
    }
}

/// Bind `--reasoning-effort` / `--no-thinking`; conflicts are errors.
pub(crate) fn bind_effort(no_thinking: bool, effort: Option<&str>) -> Result<Effort> {
    let effort = effort.map(Effort::parse).transpose()?;
    Ok(resolve_effort(no_thinking.then_some(false), effort)?)
}

/// Render `--user/--system` or `--messages` (a message array, or an object
/// with `messages` and optional `tools`).
pub(crate) fn prepare(run: RunInvocation) -> Result<Prepared> {
    ensure!(
        !matches!(run.input, RunInput::RawPrompt(_)),
        "raw input is not rendered through the Qwen4 chat protocol"
    );
    let effort = bind_effort(run.no_thinking, run.reasoning_effort.as_deref())?;
    let (messages, tools) = match run.acquire_input()? {
        AcquiredRunInput::User { system, user } => {
            let mut messages = Vec::new();
            if let Some(system) = system.filter(|system| !system.is_empty()) {
                messages.push(Message::system(&system));
            }
            messages.push(Message::user(&user));
            (messages, Tools::none())
        }
        AcquiredRunInput::Messages { document, source } => parse_document(&document, &source)?,
        AcquiredRunInput::RawPrompt(_) => unreachable!("raw input was refused above"),
    };
    prepare_messages(&messages, tools, effort)
}

pub(crate) fn prepare_messages(
    messages: &[Message],
    tools: Tools,
    effort: Effort,
) -> Result<Prepared> {
    ensure!(
        messages
            .last()
            .is_some_and(|last| matches!(last.role, Role::User | Role::Tool)),
        "Qwen4 chat input must end with a user or tool message to generate the next assistant turn"
    );
    let segments = render(
        messages,
        &tools,
        RenderOptions {
            enable_thinking: None,
            reasoning_effort: Some(effort),
            preserve_thinking: true,
            add_generation_prompt: true,
        },
    )?;
    Ok(Prepared {
        segments,
        tools,
        effort,
    })
}

fn parse_document(document: &str, source: &str) -> Result<(Vec<Message>, Tools)> {
    let value = qwen_llm::tool_schema::decode_json(document)
        .map_err(|why| anyhow::anyhow!("parse messages input {source}: {why}"))?;
    let (messages, tools) = match &value {
        Value::Array(messages) => (messages.as_slice(), None),
        Value::Object(map) => {
            if let Some(key) = map.keys().find(|key| *key != "messages" && *key != "tools") {
                bail!("messages input {source} has unsupported key {key:?}");
            }
            let Some(Value::Array(messages)) = map.get("messages") else {
                bail!("messages input {source} needs a \"messages\" array");
            };
            (messages.as_slice(), map.get("tools"))
        }
        other => bail!(
            "messages input {source} must be a message array or {{\"messages\":[...]}}, got {other}"
        ),
    };
    let messages = messages
        .iter()
        .map(Message::from_json)
        .collect::<Result<Vec<_>, _>>()
        .with_context(|| format!("read messages from {source}"))?;
    let tools = Tools::from_json(tools).with_context(|| format!("read tools from {source}"))?;
    Ok((messages, tools))
}

/// Prompt ids from the rendered segments: scaffolding and data each in their
/// own tokenizer mode.
pub(crate) fn prompt_ids(prepared: &Prepared, tokenizer: &Tokenizer) -> Result<Vec<i32>> {
    let ids = qwen_llm::qwen4_chat::assemble_ids(&prepared.segments, tokenizer)
        .context("tokenize Qwen4 prompt segments")?;
    ensure!(!ids.is_empty(), "Qwen4 prompt tokenized to zero tokens");
    Ok(ids)
}

/// Streams parsed output to stdout while generation runs.
pub(crate) struct RunOutput<'a> {
    parser: Option<ResponseParser<'a, Tokenizer>>,
    in_think: bool,
    pub(crate) printed_content: bool,
    pub(crate) tool_calls: usize,
    pub(crate) malformed: usize,
}

impl<'a> RunOutput<'a> {
    pub(crate) fn new(
        tokenizer: &'a Tokenizer,
        prepared: &Prepared,
        max_call_bytes: usize,
    ) -> Self {
        Self {
            parser: Some(ResponseParser::new(
                tokenizer,
                prepared.start(),
                &prepared.tools,
                ParserLimits::max_call_bytes(max_call_bytes),
            )),
            in_think: false,
            printed_content: false,
            tool_calls: 0,
            malformed: 0,
        }
    }

    fn emit(&mut self, events: Vec<Event>, out: &mut impl Write) -> Result<()> {
        for event in events {
            match event {
                Event::Reasoning(text) => {
                    if !self.in_think {
                        write!(out, "<think>")?;
                        self.in_think = true;
                    }
                    out.write_all(text.as_bytes())?;
                }
                other => {
                    self.close_think(out)?;
                    match other {
                        Event::Content(text) => {
                            self.printed_content = true;
                            out.write_all(text.as_bytes())?;
                        }
                        Event::ToolCall(call) => {
                            self.tool_calls += 1;
                            writeln!(
                                out,
                                "\n[tool_call] {} {}{}",
                                call.name,
                                call.arguments_json()?,
                                if call.declared { "" } else { " (undeclared)" }
                            )?;
                        }
                        Event::MalformedCall(bad) => {
                            self.malformed += 1;
                            eprintln!(
                                "qwen4: malformed tool call ({:?}): {}",
                                bad.kind, bad.detail
                            );
                        }
                        Event::AfterCall(text) => {
                            eprintln!("qwen4: text after a tool call (not content): {text:?}");
                        }
                        Event::Reasoning(_) => unreachable!(),
                    }
                }
            }
        }
        out.flush()?;
        Ok(())
    }

    fn close_think(&mut self, out: &mut impl Write) -> Result<()> {
        if self.in_think {
            writeln!(out, "</think>")?;
            self.in_think = false;
        }
        Ok(())
    }

    /// One generated (non-stop) id.
    pub(crate) fn token(&mut self, id: i32, out: &mut impl Write) -> Result<()> {
        let parser = self.parser.as_mut().expect("parser is live until finish");
        let events = parser.push(id).map_err(anyhow::Error::new)?;
        self.emit(events, out)
    }

    /// End of generation: a stop id when one ended it, none for the budget.
    pub(crate) fn finish(&mut self, stop: Option<i32>, out: &mut impl Write) -> Result<Summary> {
        let mut parser = self.parser.take().expect("parser is live until finish");
        if let Some(stop) = stop {
            let events = parser.push(stop).map_err(anyhow::Error::new)?;
            self.emit(events, out)?;
        }
        let finish = parser.finish();
        self.emit(finish.events, out)?;
        self.close_think(out)?;
        let parsed = finish.parsed;
        Ok(Summary {
            reasoning_bytes: parsed.reasoning.as_ref().map_or(0, String::len),
            content_bytes: parsed.content.as_ref().map_or(0, String::len),
            tool_calls: parsed.tool_calls.len(),
            malformed_calls: parsed.malformed_calls.len(),
            after_call_bytes: parsed.after_call_text.len(),
            termination: parsed.termination,
            open_block: parsed.open_block.clone(),
            parsed,
        })
    }
}

/// Append one JSON line per generation (effort, prompt digest, the generated
/// ids with their stop, and the native parse) to this file, for checking the
/// native parser against the official id parser offline. Off when unset.
pub(crate) const RECORD_ENV: &str = "QWEN_RUN_QWEN4_RECORD_JSONL";

#[derive(Debug)]
pub(crate) struct Summary {
    pub(crate) parsed: Parsed,
    pub(crate) termination: Termination,
    pub(crate) open_block: Option<OpenBlock>,
    pub(crate) reasoning_bytes: usize,
    pub(crate) content_bytes: usize,
    pub(crate) tool_calls: usize,
    pub(crate) malformed_calls: usize,
    pub(crate) after_call_bytes: usize,
}

impl Summary {
    /// The native parse as the record file states it.
    pub(crate) fn parse_json(&self) -> Value {
        let parsed = &self.parsed;
        serde_json::json!({
            "reasoning": parsed.reasoning,
            "content": parsed.content,
            "tool_calls": parsed.tool_calls.iter().map(|call| serde_json::json!({
                "name": call.name,
                "arguments": call.arguments,
                "declared": call.declared,
                "duplicate_keys": call.duplicate_keys,
            })).collect::<Vec<_>>(),
            "malformed_calls": parsed.malformed_calls.iter().map(|bad| serde_json::json!({
                "kind": format!("{:?}", bad.kind),
                "detail": bad.detail,
                "raw": bad.raw,
            })).collect::<Vec<_>>(),
            "after_call_text": parsed.after_call_text,
            "termination": match parsed.termination {
                Termination::Stop(id) => serde_json::json!({"stop": id}),
                Termination::Exhausted => Value::String("exhausted".into()),
            },
            "open_block": match &parsed.open_block {
                None => Value::Null,
                Some(OpenBlock::Think) => Value::String("think".into()),
                Some(OpenBlock::ToolCall { .. }) => Value::String("tool_call".into()),
            },
        })
    }

    pub(crate) fn line(&self) -> String {
        let open = match &self.open_block {
            None => "none",
            Some(OpenBlock::Think) => "think",
            Some(OpenBlock::ToolCall { .. }) => "tool_call",
        };
        format!(
            "qwen4 parse: termination={:?} open_block={open} reasoning_bytes={} content_bytes={} tool_calls={} malformed_calls={} after_call_bytes={}",
            self.termination,
            self.reasoning_bytes,
            self.content_bytes,
            self.tool_calls,
            self.malformed_calls,
            self.after_call_bytes,
        )
    }
}

/// The identity this lane runs under, for a one-line banner.
pub(crate) fn banner(gguf: &GgufFile, effort: Effort) -> String {
    format!(
        "qwen4: release=qwen4_35b_a3b effort={} shards={}",
        effort.as_str(),
        gguf.shard_count()
    )
}
