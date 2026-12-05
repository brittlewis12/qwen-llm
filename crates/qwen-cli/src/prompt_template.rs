use crate::messages::{CapabilityError, Qwen38GenerationMode, QwenGenerationMode};
use crate::open_responses::items::QwenTemplate;
use anyhow::{Context, Result, bail};
use qwen_llm::gguf::GgufFile;
use qwen_llm::model_family::ModelFamily;
#[path = "qwen_template_grammar.rs"]
mod grammar;
use qwen_llm::muse_glimmer::{
    ARCHITECTURE_NAME as MUSE_GLIMMER_ARCHITECTURE, MuseGlimmerChatTemplateProfile,
    MuseGlimmerConfig,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QwenPromptTemplate {
    Qwen35,
    Qwen36,
    Qwen38,
    Qwen4Next,
    /// Recognized XML tools and canonical, always-preserved reasoning.
    QwenXmlPreserve,
    /// No identified release; the legacy ChatML contract.
    UnknownChatMl,
}

impl QwenPromptTemplate {
    pub const fn renderer_name(self) -> &'static str {
        match self {
            Self::Qwen35 => "qwen3.5_messages_v1",
            Self::Qwen36 => "qwen3.6_messages_v1",
            Self::Qwen38 => "qwen3.8_messages_v1",
            Self::Qwen4Next => "qwen4next_messages_v1",
            Self::QwenXmlPreserve => "qwen_xml_preserve_messages_v1",
            Self::UnknownChatMl => "qwen_chatml_messages_v1",
        }
    }

    pub fn serve_template(self) -> QwenTemplate {
        match self {
            Self::Qwen35 => QwenTemplate::Qwen35,
            Self::Qwen36 => QwenTemplate::Qwen36,
            Self::QwenXmlPreserve => QwenTemplate::QwenXmlPreserve,
            Self::Qwen38 | Self::Qwen4Next => QwenTemplate::Qwen38,
            Self::UnknownChatMl => QwenTemplate::Generic,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModelPromptTemplate {
    Qwen(QwenPromptTemplate),
    MuseGlimmer(MuseGlimmerChatTemplateProfile),
    DeepSeekV4_0731,
}

pub fn resolve_model_prompt_template(gguf: &GgufFile) -> Result<ModelPromptTemplate> {
    let architecture = gguf
        .architecture()
        .context("model is missing general.architecture")?;
    match architecture.as_str() {
        "qwen35" | "qwen35moe" | "qwen4exp" | "qwen4_exp" | "qwen4" | "qwen4moe" | "qwen4dense" => {
            Ok(ModelPromptTemplate::Qwen(
                resolve_qwen_contract_for_gguf(gguf)?.template,
            ))
        }
        MUSE_GLIMMER_ARCHITECTURE => {
            let config =
                MuseGlimmerConfig::from_gguf(gguf).context("bind Muse Glimmer prompt template")?;
            Ok(ModelPromptTemplate::MuseGlimmer(
                config.chat_template_profile,
            ))
        }
        // The renderer is pinned to the vLLM/SGLang 0731 encoders, not to
        // any GGUF template; repacks embed three different templates.
        "deepseek4" => Ok(ModelPromptTemplate::DeepSeekV4_0731),
        other => bail!("unsupported prompt-template architecture {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Qwen release identity remains name-based. Rendering separately prefers a
// completely recognized template program, with release-name fallback for
// official conversion variants. A template never establishes release identity.
// ---------------------------------------------------------------------------

/// The tokenizer every supported Qwen3.x release ships; a deviation means
/// the eos/special-token assumptions the renderer relies on do not hold.
const QWEN3_TOKENIZER_MODEL: &str = "gpt2";
const QWEN3_TOKENIZER_PRE: &str = "qwen35";
const QWEN3_TOKEN_COUNT: usize = 248_320;

pub(crate) const QWEN_NAME_FIELDS: [&str; 5] = [
    "general.name",
    "general.basename",
    "general.base_model.0.name",
    "general.base_model.0.repo_url",
    "general.license.link",
];

/// Header facts consulted for release identity, in the order they are
/// reported.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QwenHeaderFacts<'a> {
    pub architecture: &'a str,
    pub tokenizer_model: Option<&'a str>,
    pub tokenizer_pre: Option<&'a str>,
    pub token_count: Option<usize>,
    /// Parallel to `QWEN_NAME_FIELDS`.
    pub names: [Option<&'a str>; 5],
}

impl<'a> QwenHeaderFacts<'a> {
    pub fn from_gguf(architecture: &'a str, gguf: &'a GgufFile) -> Result<Self> {
        Ok(Self {
            architecture,
            tokenizer_model: gguf.get_str("tokenizer.ggml.model"),
            tokenizer_pre: gguf.get_str("tokenizer.ggml.pre"),
            token_count: gguf
                .get_array_len("tokenizer.ggml.tokens")
                .context("read tokenizer.ggml.tokens")?,
            names: QWEN_NAME_FIELDS.map(|key| gguf.get_str(key)),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum QwenReleaseStatus {
    Identified {
        version: &'static str,
        source: &'static str,
    },
    Unknown {
        reason: String,
        fields_consulted: Vec<&'static str>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QwenReleaseIdentity {
    /// Selected rendering contract; not evidence of a release version.
    pub template: QwenPromptTemplate,
    /// Qualified header identity, independent of template recognition.
    pub status: QwenReleaseStatus,
}

impl QwenReleaseIdentity {
    pub fn warning(&self) -> Option<String> {
        match &self.status {
            QwenReleaseStatus::Identified { .. } => None,
            QwenReleaseStatus::Unknown { reason, .. }
                if self.template.serve_template().verified() =>
            {
                Some(format!(
                    "Qwen release not identified ({reason}); rendering the recognized {} contract (not a release identity)",
                    self.template.serve_template().label()
                ))
            }
            QwenReleaseStatus::Unknown { reason, .. } => Some(format!(
                "Qwen release not identified ({reason}); rendering the {} contract, which matches no released template; thinking controls and tools are unavailable (`qwen info -m MODEL --json` reports capabilities.template)",
                self.template.serve_template().label()
            )),
        }
    }
}

/// A tokenizer that is not the Qwen3.x release tokenizer, by header key.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QwenTokenizerMismatch {
    Model,
    Pretokenizer,
    TokenCount,
}

impl QwenTokenizerMismatch {
    pub fn header_key(self) -> &'static str {
        match self {
            Self::Model => "tokenizer.ggml.model",
            Self::Pretokenizer => "tokenizer.ggml.pre",
            Self::TokenCount => "tokenizer.ggml.tokens",
        }
    }
}

pub fn qwen_tokenizer_gate(facts: &QwenHeaderFacts<'_>) -> Result<(), QwenTokenizerMismatch> {
    if facts.tokenizer_model != Some(QWEN3_TOKENIZER_MODEL) {
        return Err(QwenTokenizerMismatch::Model);
    }
    if facts.tokenizer_pre != Some(QWEN3_TOKENIZER_PRE) {
        return Err(QwenTokenizerMismatch::Pretokenizer);
    }
    if facts.token_count != Some(QWEN3_TOKEN_COUNT) {
        return Err(QwenTokenizerMismatch::TokenCount);
    }
    Ok(())
}

/// `qwen`, optionally one of ` -_`, then `3.` and exactly one of 5/6/8 not
/// followed by another digit. Case-insensitive.
fn qwen_versions_in(text: &str) -> Vec<&'static str> {
    let lower = text.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut found = Vec::new();
    let mut at = 0;
    while let Some(offset) = lower[at..].find("qwen") {
        let mut i = at + offset + 4;
        if matches!(bytes.get(i), Some(b' ' | b'-' | b'_')) {
            i += 1;
        }
        if bytes.get(i..i + 2) == Some(b"3.") {
            let minor = bytes.get(i + 2).copied();
            let next_is_digit = bytes.get(i + 3).is_some_and(u8::is_ascii_digit);
            let version = match (minor, next_is_digit) {
                (Some(b'5'), false) => Some("qwen3.5"),
                (Some(b'6'), false) => Some("qwen3.6"),
                (Some(b'8'), false) => Some("qwen3.8"),
                _ => None,
            };
            if let Some(version) = version
                && !found.contains(&version)
            {
                found.push(version);
            }
        }
        at = at + offset + 4;
    }
    found
}

pub fn identify_qwen_release(facts: &QwenHeaderFacts<'_>) -> QwenReleaseIdentity {
    let consulted = || {
        let mut fields = vec![
            "general.architecture",
            "tokenizer.ggml.model",
            "tokenizer.ggml.pre",
            "tokenizer.ggml.tokens",
        ];
        fields.extend(QWEN_NAME_FIELDS);
        fields
    };
    let unknown = |reason: String| QwenReleaseIdentity {
        template: QwenPromptTemplate::UnknownChatMl,
        status: QwenReleaseStatus::Unknown {
            reason,
            fields_consulted: consulted(),
        },
    };
    if let Err(mismatch) = qwen_tokenizer_gate(facts) {
        return unknown(format!(
            "{} is not the Qwen3.x release tokenizer",
            mismatch.header_key()
        ));
    }
    // Qwen4 owns a renderer, not a release identity. Only a name field that
    // names the qualified Qwen3.8 product may claim the Qwen3.8 identity; the
    // canonical architecture name alone no longer does.
    if qwen_llm::qwen4exp::is_qwen4_architecture(facts.architecture) {
        let mut versions: Vec<(&'static str, &'static str)> = Vec::new();
        for (field, value) in QWEN_NAME_FIELDS.iter().zip(facts.names) {
            for version in value.map(qwen_versions_in).unwrap_or_default() {
                if !versions.iter().any(|(_, seen)| *seen == version) {
                    versions.push((field, version));
                }
            }
        }
        let status = match versions.as_slice() {
            [] => QwenReleaseStatus::Unknown {
                reason: "Qwen4 architecture establishes only the renderer, not a release identity"
                    .into(),
                fields_consulted: consulted(),
            },
            [(source, version)]
                if *version == "qwen3.8"
                    && facts.names.iter().flatten().any(|name| {
                        let name = name.to_ascii_lowercase().replace(['-', '_', ' '], "");
                        name.starts_with("qwen3.8flashnext")
                    }) =>
            {
                QwenReleaseStatus::Identified { version, source }
            }
            [_] => QwenReleaseStatus::Unknown {
                reason: "Qwen4 architecture has no qualified Flash-Next product name".into(),
                fields_consulted: consulted(),
            },
            many => QwenReleaseStatus::Unknown {
                reason: format!(
                    "conflicting Qwen release versions: {}",
                    many.iter()
                        .map(|(source, version)| format!("{source}={version}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                fields_consulted: consulted(),
            },
        };
        let status = if facts.architecture != "qwen4exp" {
            QwenReleaseStatus::Unknown {
                reason: "Qwen4 architecture alias does not establish a release identity".into(),
                fields_consulted: vec!["general.architecture"],
            }
        } else {
            status
        };
        return QwenReleaseIdentity {
            template: QwenPromptTemplate::Qwen4Next,
            status,
        };
    }
    let mut versions: Vec<(&'static str, &'static str)> = Vec::new();
    for (field, value) in QWEN_NAME_FIELDS.iter().zip(facts.names) {
        for version in value.map(qwen_versions_in).unwrap_or_default() {
            if !versions.iter().any(|(_, seen)| *seen == version) {
                versions.push((field, version));
            }
        }
    }
    match versions.as_slice() {
        [] => unknown("no Qwen release version in any name field".into()),
        [(source, version)] => QwenReleaseIdentity {
            template: match *version {
                "qwen3.5" => QwenPromptTemplate::Qwen35,
                "qwen3.6" => QwenPromptTemplate::Qwen36,
                _ => QwenPromptTemplate::Qwen38,
            },
            status: QwenReleaseStatus::Identified { version, source },
        },
        many => unknown(format!(
            "conflicting Qwen release versions: {}",
            many.iter()
                .map(|(field, version)| format!("{field}={version}"))
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

pub fn identify_qwen_release_for_gguf(gguf: &GgufFile) -> Result<QwenReleaseIdentity> {
    let architecture = gguf
        .architecture()
        .context("model is missing general.architecture")?;
    let mut identity = identify_qwen_release(&QwenHeaderFacts::from_gguf(&architecture, gguf)?);
    qualify_qwen_release_for_gguf(&mut identity, &architecture, gguf);
    Ok(identity)
}

/// Bind rendering independently of release identity and engine admission.
pub fn resolve_qwen_contract_for_gguf(gguf: &GgufFile) -> Result<QwenReleaseIdentity> {
    let architecture = gguf
        .architecture()
        .context("model is missing general.architecture")?;
    let facts = QwenHeaderFacts::from_gguf(&architecture, gguf)?;
    let mut identity = resolve_qwen_contract(&facts, gguf.get_str("tokenizer.chat_template"));
    qualify_qwen_release_for_gguf(&mut identity, &architecture, gguf);

    if qwen_llm::qwen4exp::is_qwen4_architecture(&architecture)
        && architecture != "qwen4exp"
        && identity.template == QwenPromptTemplate::Qwen4Next
    {
        if let Err(reason) = qwen4_alias_template_qualified(gguf) {
            identity.template = QwenPromptTemplate::UnknownChatMl;
            identity.status = QwenReleaseStatus::Unknown {
                reason: reason.into(),
                fields_consulted: vec![
                    "general.architecture",
                    "tokenizer.chat_template",
                    "tokenizer.ggml.tokens",
                    "tokenizer.ggml.eos_token_id",
                ],
            };
        }
    }
    Ok(identity)
}

// Both public identity and prompt-contract entry points apply exactly the same
// profile qualification after their header-name candidate detection.
fn qualify_qwen_release_for_gguf(
    identity: &mut QwenReleaseIdentity,
    architecture: &str,
    gguf: &GgufFile,
) {
    if architecture == "qwen4exp" {
        let config = qwen_llm::qwen4exp::Qwen4ExpConfig::from_gguf(gguf).ok();
        qualify_flash_next_identity(identity, config.as_ref());
    }
}

// A product name is necessary but insufficient: copied names on another
// geometry must not establish the reference release identity.
fn qualify_flash_next_identity(
    identity: &mut QwenReleaseIdentity,
    config: Option<&qwen_llm::qwen4exp::Qwen4ExpConfig>,
) {
    if !matches!(
        identity.status,
        QwenReleaseStatus::Identified {
            version: "qwen3.8",
            ..
        }
    ) {
        return;
    }
    if config == Some(&qwen_llm::qwen4exp::Qwen4ExpConfig::flash_next_reference()) {
        // Preserve the captured main identity for the qualified reference.
        identity.status = QwenReleaseStatus::Identified {
            version: "qwen3.8",
            source: "general.architecture",
        };
    } else {
        identity.status = QwenReleaseStatus::Unknown {
            reason: "Flash-Next product name lacks the qualified reference configuration".into(),
            fields_consulted: vec![
                "general.architecture",
                "general.name",
                "qwen4exp.block_count",
                "qwen4exp.embedding_length",
            ],
        };
    }
}

/// Shared admission gate for run, serve and Lens structured Qwen4 input.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen4PromptCapabilityFailure {
    Architecture,
    Tokenizer(QwenTokenizerMismatch),
    Template(&'static str),
}
impl Qwen4PromptCapabilityFailure {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Architecture => "general.architecture",
            Self::Tokenizer(mismatch) => mismatch.header_key(),
            Self::Template(reason) => reason,
        }
    }
}
impl std::fmt::Display for Qwen4PromptCapabilityFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Qwen4 structured prompting is unsupported: {}",
            self.as_str()
        )
    }
}
impl std::error::Error for Qwen4PromptCapabilityFailure {}

pub fn qwen4_prompt_capability_failure(
    family: ModelFamily,
    gguf: &GgufFile,
) -> Option<Qwen4PromptCapabilityFailure> {
    if family != ModelFamily::Qwen4Exp {
        return Some(Qwen4PromptCapabilityFailure::Architecture);
    }
    let architecture = gguf.architecture().unwrap_or_default();
    let facts = match QwenHeaderFacts::from_gguf(&architecture, gguf) {
        Ok(facts) => facts,
        Err(_) => {
            return Some(Qwen4PromptCapabilityFailure::Tokenizer(
                QwenTokenizerMismatch::TokenCount,
            ));
        }
    };
    qwen_tokenizer_gate(&facts)
        .err()
        .map(Qwen4PromptCapabilityFailure::Tokenizer)
        .or_else(|| {
            qwen4_alias_template_qualified(gguf)
                .err()
                .map(Qwen4PromptCapabilityFailure::Template)
        })
}

/// An architecture alias may use the Flash-Next renderer only when the GGUF
/// itself declares the Qwen ChatML template and maps the control tokens the
/// renderer emits. Canonical `qwen4exp` artifacts keep their existing contract.
pub fn qwen4_alias_template_qualified(gguf: &GgufFile) -> Result<(), &'static str> {
    let Some(architecture) = gguf.architecture() else {
        return Err("general.architecture is missing");
    };
    if architecture == "qwen4exp" {
        return Ok(());
    }
    if !qwen_llm::qwen4exp::is_qwen4_architecture(&architecture) {
        return Ok(());
    }
    let template = gguf
        .get_str("tokenizer.chat_template")
        .ok_or("tokenizer.chat_template is missing")?;
    if !grammar::is_qwen38(template) {
        return Err("tokenizer.chat_template is not a qualified Qwen3.8 program");
    }
    let tokens = gguf
        .get_string_array_full("tokenizer.ggml.tokens")
        .map_err(|_| "tokenizer.ggml.tokens cannot be read")?
        .ok_or("tokenizer.ggml.tokens is missing")?;
    tokens
        .iter()
        .position(|token| *token == "<|im_start|>")
        .ok_or("tokenizer is missing <|im_start|>")?;
    let im_end = tokens
        .iter()
        .position(|token| *token == "<|im_end|>")
        .ok_or("tokenizer is missing <|im_end|>")?;
    if tokens
        .iter()
        .filter(|token| **token == "<|im_end|>")
        .count()
        != 1
        || tokens
            .iter()
            .filter(|token| **token == "<|im_start|>")
            .count()
            != 1
    {
        return Err("tokenizer <|im_end|> mapping is ambiguous");
    }
    let stops = gguf
        .stop_token_ids()
        .map_err(|_| "tokenizer stop-token declaration is invalid")?;
    if !stops.contains(&(im_end as i32)) {
        return Err("tokenizer does not stop at <|im_end|>");
    }
    for stop in stops {
        if !matches!(
            tokens.get(stop as usize),
            Some(&"<|im_end|>" | &"<|endoftext|>")
        ) {
            return Err("tokenizer stop token has an unsupported control mapping");
        }
    }
    Ok(())
}

/// SHA-256 of the `tokenizer.chat_template` the released Qwen4-35B-A3B GGUFs
/// carry (UD-Q4_K_XL and UD-Q8_K_XL agree). That Jinja program is published
/// "for compatibility only": it does not reproduce token ids and never renders
/// anything here. It is identity evidence: a file carrying a different
/// template, or none, is a different artifact and is not this release.
pub const QWEN4_CHAT_TEMPLATE_SHA256: [&str; 1] =
    ["50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78"];

const QWEN4_TOKENIZER_PRE: &str = "qwen4";

/// Control tokens the Qwen4 protocol's framing ids stand for.
const QWEN4_CONTROL_IDS: [(usize, &str); 8] = [
    (248_044, "<|endoftext|>"),
    (248_045, "<|im_start|>"),
    (248_046, "<|im_end|>"),
    (248_058, "<tool_call>"),
    (248_059, "</tool_call>"),
    (248_068, "<think>"),
    (248_069, "</think>"),
    (248_056, "<|image_pad|>"),
];

/// Why a `qwen4exp` file is not the qualified Qwen4-35B-A3B release; `None`
/// when it is. The evidence is in the file: the canonical architecture, the
/// `qwen4` pre-tokenizer on the Qwen vocabulary, the control tokens the
/// framing ids name, the published chat-template digest, and the reference
/// geometry. A name is not evidence. Files that are `qwen4exp` but fail any
/// of it keep refusing chat.
pub fn qwen4_release_mismatch(gguf: &GgufFile) -> Option<&'static str> {
    use sha2::{Digest, Sha256};
    if gguf.architecture().as_deref() != Some("qwen4exp") {
        return Some("general.architecture is not qwen4exp");
    }
    if gguf.get_str("tokenizer.ggml.model") != Some(QWEN3_TOKENIZER_MODEL) {
        return Some("tokenizer.ggml.model is not gpt2");
    }
    if gguf.get_str("tokenizer.ggml.pre") != Some(QWEN4_TOKENIZER_PRE) {
        return Some("tokenizer.ggml.pre is not qwen4");
    }
    let Some(template) = gguf.get_str("tokenizer.chat_template") else {
        return Some("tokenizer.chat_template is missing");
    };
    let digest = format!("{:x}", Sha256::digest(template.as_bytes()));
    if !QWEN4_CHAT_TEMPLATE_SHA256.contains(&digest.as_str()) {
        return Some("tokenizer.chat_template is not the published Qwen4 template");
    }
    let Ok(Some(tokens)) = gguf.get_string_array_full("tokenizer.ggml.tokens") else {
        return Some("tokenizer.ggml.tokens cannot be read");
    };
    if tokens.len() != QWEN3_TOKEN_COUNT {
        return Some("tokenizer.ggml.tokens is not the Qwen4 vocabulary size");
    }
    if QWEN4_CONTROL_IDS
        .iter()
        .any(|(id, text)| tokens.get(*id) != Some(text))
    {
        return Some("tokenizer control tokens do not match the Qwen4 protocol ids");
    }
    match gguf.stop_token_ids() {
        Ok(stops) if stops.contains(&248_046) => {}
        _ => return Some("tokenizer does not stop at <|im_end|>"),
    }
    match qwen_llm::qwen4exp::Qwen4ExpConfig::from_gguf(gguf) {
        Ok(config) if config == qwen_llm::qwen4exp::Qwen4ExpConfig::qwen4_35b_a3b_reference() => {
            None
        }
        Ok(_) => Some("model configuration is not Qwen4-35B-A3B"),
        Err(_) => Some("model configuration cannot be read"),
    }
}

/// Whether the file is the qualified Qwen4-35B-A3B release, the only `qwen4exp`
/// identity that may render the Qwen4 chat protocol.
pub fn is_qwen4_release(gguf: &GgufFile) -> bool {
    qwen4_release_mismatch(gguf).is_none()
}

/// The chat-admission failure for `run`, `serve` and `qwen info`: none for the
/// qualified Qwen4 release (which owns its renderer), otherwise exactly
/// [`qwen4_prompt_capability_failure`]. Lens structured input keeps using the
/// latter, so it still refuses Qwen4.
pub fn qwen4_chat_admission_failure(
    family: ModelFamily,
    gguf: &GgufFile,
) -> Option<Qwen4PromptCapabilityFailure> {
    if family == ModelFamily::Qwen4Exp && is_qwen4_release(gguf) {
        return None;
    }
    qwen4_prompt_capability_failure(family, gguf)
}

fn resolve_qwen_contract(facts: &QwenHeaderFacts<'_>, source: Option<&str>) -> QwenReleaseIdentity {
    let mut identity = identify_qwen_release(facts);
    if matches!(facts.architecture, "qwen35" | "qwen35moe")
        && qwen_tokenizer_gate(facts).is_ok()
        && source.is_some_and(grammar::is_xml_preserve)
    {
        identity.template = QwenPromptTemplate::QwenXmlPreserve;
    }
    identity
}

/// Serve/run rendering template plus identity status for a Qwen-family GGUF.
pub(crate) fn resolve_serve_qwen_template(
    _family: qwen_llm::model_family::ModelFamily,
    gguf: &GgufFile,
) -> Result<QwenReleaseIdentity> {
    resolve_qwen_contract_for_gguf(gguf)
}

pub fn serve_qwen_template(
    family: qwen_llm::model_family::ModelFamily,
    gguf: &GgufFile,
) -> Result<QwenTemplate> {
    if family == ModelFamily::K2Horizon {
        bail!("K2 Horizon has no Qwen prompt or output protocol");
    }
    if family == ModelFamily::Glm5Next {
        bail!("GLM-5.3-Flash has no Qwen prompt or output protocol");
    }
    Ok(resolve_serve_qwen_template(family, gguf)?
        .template
        .serve_template())
}

/// Template for any loaded GGUF; non-Qwen families get `Generic`.
pub fn qwen_template_for_gguf(gguf: &GgufFile) -> Result<QwenTemplate> {
    match qwen_llm::model_family::ModelFamily::detect(gguf) {
        Some(
            family @ (qwen_llm::model_family::ModelFamily::Qwen35
            | qwen_llm::model_family::ModelFamily::Qwen35Moe
            | qwen_llm::model_family::ModelFamily::Qwen4Exp),
        ) => serve_qwen_template(family, gguf),
        Some(ModelFamily::K2Horizon) => bail!("K2 Horizon has no Qwen prompt or output protocol"),
        Some(ModelFamily::Glm5Next) => bail!("GLM-5.3-Flash has no Qwen prompt or output protocol"),
        Some(ModelFamily::DeepSeekV41) => {
            bail!("DeepSeek V4.1 has no Qwen prompt or output protocol")
        }
        _ => Ok(QwenTemplate::Generic),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn facts<'a>(architecture: &'a str, names: [Option<&'a str>; 5]) -> QwenHeaderFacts<'a> {
        QwenHeaderFacts {
            architecture,
            tokenizer_model: Some("gpt2"),
            tokenizer_pre: Some("qwen35"),
            token_count: Some(248_320),
            names,
        }
    }

    fn template(architecture: &str, names: [Option<&str>; 5]) -> QwenPromptTemplate {
        identify_qwen_release(&facts(architecture, names)).template
    }

    #[test]
    fn qwen4exp_aliases_require_a_qualified_template_and_never_claim_qwen38() {
        use crate::qwen_contract_fixture::{self as fixture, Value};
        for architecture in ["qwen4", "qwen4moe", "qwen4dense", "qwen4_exp"] {
            let template =
                include_str!("../tests/fixtures/templates/qwen38_27b_chat_template.jinja");
            let gguf = fixture::qwen4_gguf(architecture, "future Qwen", template, true);
            let family = ModelFamily::detect(&gguf);
            assert_eq!(family, Some(ModelFamily::Qwen4Exp));
            let template = resolve_model_prompt_template(&gguf).unwrap();
            assert!(matches!(
                template,
                ModelPromptTemplate::Qwen(QwenPromptTemplate::Qwen4Next)
            ));
            let identity = resolve_qwen_contract_for_gguf(&gguf).unwrap();
            assert!(
                matches!(identity.status, QwenReleaseStatus::Unknown { .. }),
                "an alias must not claim a release identity"
            );
            assert_eq!(
                serve_qwen_template(family.unwrap(), &gguf).unwrap(),
                QwenPromptTemplate::Qwen4Next.serve_template()
            );
            let projection = crate::capabilities::template_for(family, &gguf, |_| unreachable!());
            assert_eq!(projection["rendered_as"], "qwen4next_messages_v1");
            let input = crate::capabilities::input_for(family, &gguf, |_| None, |_| unreachable!());
            assert_eq!(input, InputCapability::all_supported());
        }

        let template = include_str!("../tests/fixtures/templates/qwen38_27b_chat_template.jinja");
        let eos_and_eot = fixture::qwen4_gguf_with_stops(
            "qwen4",
            "future Qwen",
            template,
            true,
            248_044,
            Some(248_046),
        );
        assert!(qwen4_alias_template_qualified(&eos_and_eot).is_ok());
        let wrong_eos = fixture::qwen4_gguf_with_stops(
            "qwen4",
            "future Qwen",
            template,
            true,
            248_045,
            Some(248_046),
        );
        assert!(qwen4_alias_template_qualified(&wrong_eos).is_err());

        // No declared template, wrong control tokens, or a marker-free
        // template must refuse structured prompting but keep raw input.
        let marker = include_str!("../tests/fixtures/templates/qwen38_27b_chat_template.jinja");
        for gguf in [
            fixture::gguf(
                "future Qwen",
                "",
                &[("general.architecture", Value::Text("qwen4"))],
            ),
            fixture::qwen4_gguf("qwen4", "future Qwen", marker, false),
            fixture::qwen4_gguf("qwen4", "future Qwen", "plain chatml", true),
            fixture::qwen4_gguf(
                "qwen4",
                "future Qwen",
                "<|im_start|><|im_end|>add_generation_prompt",
                true,
            ),
        ] {
            let family = ModelFamily::detect(&gguf);
            assert_eq!(family, Some(ModelFamily::Qwen4Exp));
            assert!(matches!(
                resolve_model_prompt_template(&gguf).unwrap(),
                ModelPromptTemplate::Qwen(QwenPromptTemplate::UnknownChatMl)
            ));
            assert_eq!(
                serve_qwen_template(family.unwrap(), &gguf).unwrap(),
                QwenTemplate::Generic
            );
            let failure =
                qwen4_alias_template_qualified(&gguf).expect_err("unqualified alias must refuse");
            assert!(!failure.is_empty());
            let input = crate::capabilities::input_for(
                family,
                &gguf,
                |gguf| {
                    qwen4_alias_template_qualified(gguf)
                        .err()
                        .map(str::to_string)
                },
                |_| unreachable!(),
            );
            assert_eq!(input.raw, crate::prompt_template::Support::Supported);
            assert!(matches!(
                input.user,
                crate::prompt_template::Support::Unsupported { .. }
            ));
            assert!(matches!(
                input.messages,
                crate::prompt_template::Support::Unsupported { .. }
            ));
        }

        // The canonical architecture keeps the renderer and a name-qualified
        // Qwen3.8 identity; a non-3.8 qwen4exp product reports unknown.
        let released = fixture::gguf(
            "Qwen3.8 Flash Next",
            "",
            &[("general.architecture", Value::Text("qwen4exp"))],
        );
        let identity = resolve_qwen_contract_for_gguf(&released).unwrap();
        assert!(
            matches!(identity.status, QwenReleaseStatus::Unknown { .. }),
            "a name-only header cannot establish the reference profile"
        );
        assert_eq!(identity.template, QwenPromptTemplate::Qwen4Next);
        let other = fixture::gguf(
            "Qwen4-Flash",
            "",
            &[("general.architecture", Value::Text("qwen4exp"))],
        );
        let identity = resolve_qwen_contract_for_gguf(&other).unwrap();
        assert!(matches!(identity.status, QwenReleaseStatus::Unknown { .. }));
        assert_eq!(identity.template, QwenPromptTemplate::Qwen4Next);
    }

    #[test]
    fn captured_reference_main_identity_and_rendered_bytes_are_unchanged() {
        use crate::messages::{
            ChatMessage, Qwen38GenerationMode, Qwen38ReasoningEffort, QwenGenerationMode,
            render_qwen_chat_for_template,
        };
        let expected: serde_json::Value = serde_json::from_str(include_str!(
            "../../qwen-llm/tests/fixtures/qwen4exp_reference_main_cc3e1029.json"
        ))
        .unwrap();
        assert_eq!(
            expected["capture"]["checkout_revision"],
            "cc3e1029249867241cbc74b66e15c9bccb164b57"
        );
        let header = &expected["header_facts"];
        let facts = QwenHeaderFacts {
            architecture: header["general.architecture"].as_str().unwrap(),
            tokenizer_model: header["tokenizer.ggml.model"].as_str(),
            tokenizer_pre: header["tokenizer.ggml.pre"].as_str(),
            token_count: Some(header["tokenizer.ggml.tokens"].as_u64().unwrap() as usize),
            names: QWEN_NAME_FIELDS.map(|key| header[key].as_str()),
        };
        let mut identity = identify_qwen_release(&facts);
        qualify_flash_next_identity(
            &mut identity,
            Some(&qwen_llm::qwen4exp::Qwen4ExpConfig::flash_next_reference()),
        );
        assert_eq!(
            crate::capabilities::qwen4exp_template_projection(&identity),
            expected["identity"]
        );
        let messages: Vec<ChatMessage> =
            serde_json::from_value(expected["messages"].clone()).unwrap();
        for baseline in expected["renders"].as_array().unwrap() {
            let mode = match baseline["mode"].as_str().unwrap() {
                "thinking_xhigh" => Qwen38GenerationMode::Thinking(Qwen38ReasoningEffort::Xhigh),
                "no_thinking" => Qwen38GenerationMode::NoThinking,
                _ => unreachable!(),
            };
            let actual = render_qwen_chat_for_template(
                &messages,
                &[],
                identity.template.serve_template(),
                true,
                true,
                QwenGenerationMode::Thinking,
                Some(mode),
            )
            .unwrap();
            assert_eq!(
                actual.text.as_bytes(),
                baseline["text"].as_str().unwrap().as_bytes()
            );
        }
    }

    #[test]
    fn flash_next_identity_requires_product_evidence_and_exact_profile() {
        let reference = qwen_llm::qwen4exp::Qwen4ExpConfig::flash_next_reference();
        let names = [Some("Qwen3.8-Flash-Next"), None, None, None, None];
        for (profile, identified) in [
            (Some(reference.clone()), true),
            (None, false),
            (
                Some({
                    let mut c = reference.clone();
                    c.context_length = 1_048_576;
                    c
                }),
                false,
            ),
            (
                Some({
                    let mut c = reference.clone();
                    c.hidden_size = 4096;
                    c
                }),
                false,
            ),
        ] {
            let mut identity = identify_qwen_release(&facts("qwen4exp", names));
            qualify_flash_next_identity(&mut identity, profile.as_ref());
            assert_eq!(
                matches!(
                    identity.status,
                    QwenReleaseStatus::Identified {
                        version: "qwen3.8",
                        ..
                    }
                ),
                identified
            );
        }
        for name in [
            "Distilled Qwen3.8 Flash Next",
            "my Qwen3.8 flashnext derivative",
            "renamed model",
        ] {
            let mut identity =
                identify_qwen_release(&facts("qwen4exp", [Some(name), None, None, None, None]));
            qualify_flash_next_identity(&mut identity, Some(&reference));
            assert!(matches!(identity.status, QwenReleaseStatus::Unknown { .. }));
        }
    }

    #[test]
    fn xml_preserve_contract_is_not_release_identity_or_effort_qualification() {
        use crate::qwen_contract_fixture::{TEMPLATE, Value, gguf};
        for name in [
            "Ornith 1.5 122B",
            "arbitrary renamed posttrain",
            "Qwen3.5 derivative",
            "Qwen3.8 derivative",
        ] {
            let gguf = gguf(
                name,
                TEMPLATE,
                &[
                    ("general.sampling.temp", Value::Float(0.6)),
                    ("general.sampling.top_k", Value::Signed(20)),
                ],
            );
            let identity = identify_qwen_release_for_gguf(&gguf).unwrap();
            let contract = resolve_qwen_contract_for_gguf(&gguf).unwrap();
            assert_eq!(identity.status, contract.status);
            assert_eq!(contract.template, QwenPromptTemplate::QwenXmlPreserve);
            assert_eq!(
                resolve_model_prompt_template(&gguf).unwrap(),
                ModelPromptTemplate::Qwen(contract.template)
            );
            assert_eq!(
                serve_qwen_template(ModelFamily::Qwen35Moe, &gguf).unwrap(),
                QwenTemplate::QwenXmlPreserve
            );
            let protocol = QwenUserPromptProtocol::resolve(ModelFamily::Qwen35Moe, &gguf)
                .unwrap()
                .unwrap();
            assert!(protocol.reasoning_capability().levels.is_empty());
            assert_eq!(
                protocol.reasoning_capability().no_thinking,
                Support::Supported
            );
            assert_eq!(protocol.input_capability().tools, Support::Supported);
            assert!(
                protocol
                    .bind(QwenReasoningControls {
                        effort: Some("xhigh"),
                        no_thinking: false
                    })
                    .is_err()
            );
            assert!(
                protocol
                    .render("Hi", None, QwenReasoningControls::default())
                    .unwrap()
                    .ends_with("assistant\n<think>\n")
            );
            assert!(
                protocol
                    .render(
                        "Hi",
                        None,
                        QwenReasoningControls {
                            no_thinking: true,
                            effort: None
                        }
                    )
                    .unwrap()
                    .ends_with("assistant\n<think>\n\n</think>\n\n")
            );
            let projection = crate::capabilities::template_for(
                Some(ModelFamily::Qwen35Moe),
                &gguf,
                |_| unreachable!(),
            );
            assert_eq!(projection["rendering_contract"]["status"], "recognized");
            let lines = crate::info::capability_lines(
                &serde_json::json!({"capabilities": {"template": projection.clone()}}),
            );
            assert!(
                lines
                    .iter()
                    .any(|line| line == "rendering contract: recognized (qwen_xml_preserve)")
            );
            assert_eq!(
                projection["rendering_contract"]["source"],
                "tokenizer.chat_template"
            );
            if !name.contains("Qwen") {
                assert!(matches!(contract.status, QwenReleaseStatus::Unknown { .. }));
                assert_eq!(projection["status"], "unknown");
                assert!(contract.warning().unwrap().contains("recognized"));
            }
        }
        let unknown = facts("qwen35moe", [Some("arbitrary"), None, None, None, None]);
        for source in [
            None,
            Some("{{ arbitrary }}"),
            Some(include_str!(
                "../tests/fixtures/templates/qwen35_chat_template.jinja"
            )),
        ] {
            assert_eq!(
                resolve_qwen_contract(&unknown, source).template,
                QwenPromptTemplate::UnknownChatMl
            );
        }
        let mut wrong = unknown.clone();
        wrong.tokenizer_pre = Some("other");
        assert_eq!(
            resolve_qwen_contract(&wrong, Some(TEMPLATE)).template,
            QwenPromptTemplate::UnknownChatMl
        );
        let official = facts("qwen35", [Some("Qwen3.6"), None, None, None, None]);
        assert_eq!(
            resolve_qwen_contract(&official, Some("conversion variant")).template,
            QwenPromptTemplate::Qwen36
        );
    }

    /// Rows from the local header inventory (2026-09-17): same shapes across
    /// releases, version only in names.
    #[test]
    fn release_identity_follows_name_fields_not_shape_or_template() {
        let released = [
            (
                "qwen35",
                ["Qwen3.5-27B", "Qwen3.5-27B", "Qwen3.5 27B"],
                QwenPromptTemplate::Qwen35,
            ),
            (
                "qwen35",
                ["Qwen3.6-27B", "Qwen3.6-27B", "Qwen3.6 27B"],
                QwenPromptTemplate::Qwen36,
            ),
            (
                "qwen35",
                ["Qwen3.8-27B", "Qwen3.8-27B", "Qwen3.8 27B"],
                QwenPromptTemplate::Qwen38,
            ),
            (
                "qwen35moe",
                ["Qwen3.5-35B-A3B", "Qwen3.5-35B-A3B", "Qwen3.5 35B A3B"],
                QwenPromptTemplate::Qwen35,
            ),
            (
                "qwen35moe",
                ["Qwen3.6-35B-A3B", "Qwen3.6-35B-A3B", "Qwen3.6 35B A3B"],
                QwenPromptTemplate::Qwen36,
            ),
            (
                "qwen35",
                ["Qwen3.5 0.8B", "Qwen3.5", "Qwen3.5 0.8B Base"],
                QwenPromptTemplate::Qwen35,
            ),
        ];
        for (architecture, [name, basename, base], expected) in released {
            assert_eq!(
                template(
                    architecture,
                    [Some(name), Some(basename), Some(base), None, None]
                ),
                expected,
                "{name}"
            );
        }
        // Derivatives and repacks that the digest gate refused or misfiled.
        assert_eq!(
            template(
                "qwen35",
                [Some("Qwen3.8 27B Bf16"), Some("Qwen3.8"), None, None, None]
            ),
            QwenPromptTemplate::Qwen38,
            "ridge"
        );
        assert_eq!(
            template(
                "qwen35",
                [
                    Some("Qwen3.8 27B Abliterated"),
                    Some("Qwen3.8"),
                    None,
                    None,
                    None
                ]
            ),
            QwenPromptTemplate::Qwen38,
            "uncensored"
        );
        assert_eq!(
            template(
                "qwen35",
                [
                    Some("Qwen3.6 27B"),
                    Some("Qwen3.6"),
                    None,
                    None,
                    Some("https://huggingface.co/Qwen/Qwen3.6-27B/blob/main/LICENSE")
                ]
            ),
            QwenPromptTemplate::Qwen36,
            "3.6-27B-MTP shares the 3.8-27B shape"
        );
        assert_eq!(
            template(
                "qwen4exp",
                [Some("Qwen3.8 Flash Next"), None, None, None, None]
            ),
            QwenPromptTemplate::Qwen4Next
        );
        assert_eq!(
            template("qwen4exp", [Some("renamed"), None, None, None, None]),
            QwenPromptTemplate::Qwen4Next,
            "qwen4exp architecture implies the release"
        );
    }

    #[test]
    fn release_identity_is_unknown_on_absence_conflict_or_foreign_tokenizer() {
        let identity = identify_qwen_release(&facts(
            "qwen35",
            [Some("MyModel-27B"), None, None, None, None],
        ));
        assert_eq!(identity.template, QwenPromptTemplate::UnknownChatMl);
        let QwenReleaseStatus::Unknown {
            reason,
            fields_consulted,
        } = &identity.status
        else {
            panic!("{:?}", identity.status);
        };
        assert!(reason.contains("no Qwen release version"), "{reason}");
        assert!(fields_consulted.contains(&"general.base_model.0.name"));
        assert!(identity.warning().unwrap().contains("generic"));

        let conflict = identify_qwen_release(&facts(
            "qwen35",
            [Some("Qwen3.6-27B"), None, Some("Qwen3.8 27B"), None, None],
        ));
        assert!(
            matches!(&conflict.status, QwenReleaseStatus::Unknown { reason, .. } if reason.contains("general.name=qwen3.6") && reason.contains("general.base_model.0.name=qwen3.8"))
        );
        let two_in_one = identify_qwen_release(&facts(
            "qwen35",
            [
                Some("Qwen3.6 distilled from Qwen3.8"),
                None,
                None,
                None,
                None,
            ],
        ));
        assert!(matches!(
            two_in_one.status,
            QwenReleaseStatus::Unknown { .. }
        ));

        for (model, pre, count, key) in [
            (
                Some("llama"),
                Some("qwen35"),
                Some(248_320),
                "tokenizer.ggml.model",
            ),
            (
                Some("gpt2"),
                Some("qwen2"),
                Some(248_320),
                "tokenizer.ggml.pre",
            ),
            (
                Some("gpt2"),
                Some("qwen35"),
                Some(248_400),
                "tokenizer.ggml.tokens",
            ),
        ] {
            let mut facts = facts("qwen35", [Some("Qwen3.8-27B"), None, None, None, None]);
            facts.tokenizer_model = model;
            facts.tokenizer_pre = pre;
            facts.token_count = count;
            let identity = identify_qwen_release(&facts);
            assert_eq!(
                identity.template,
                QwenPromptTemplate::UnknownChatMl,
                "{key}"
            );
            assert!(
                matches!(&identity.status, QwenReleaseStatus::Unknown { reason, .. } if reason.contains(key))
            );
        }
        let mut flash = facts(
            "qwen4exp",
            [Some("Qwen3.8 Flash Next"), None, None, None, None],
        );
        flash.tokenizer_pre = Some("qwen2");
        assert_eq!(
            identify_qwen_release(&flash).template,
            QwenPromptTemplate::UnknownChatMl
        );
    }

    #[test]
    fn version_scan_boundaries() {
        assert_eq!(qwen_versions_in("Qwen3.85-9B"), Vec::<&str>::new());
        assert_eq!(qwen_versions_in("Qwen-3.8"), vec!["qwen3.8"]);
        assert_eq!(qwen_versions_in("qwen_3.6"), vec!["qwen3.6"]);
        assert_eq!(qwen_versions_in("Qwen 3.5"), vec!["qwen3.5"]);
        assert_eq!(qwen_versions_in("Qwen3.7-27B"), Vec::<&str>::new());
        assert_eq!(
            qwen_versions_in("https://huggingface.co/Qwen/Qwen3.6-27B"),
            vec!["qwen3.6"]
        );
        assert_eq!(
            qwen_versions_in("Qwen3.6 distilled from Qwen3.8"),
            vec!["qwen3.6", "qwen3.8"]
        );
        assert_eq!(qwen_versions_in("Qwen3.6 and qwen3.6"), vec!["qwen3.6"]);
    }

    #[test]
    fn identified_status_serializes_with_source() {
        let identity =
            identify_qwen_release(&facts("qwen35", [None, Some("Qwen3.8"), None, None, None]));
        assert_eq!(
            serde_json::to_value(&identity.status).unwrap(),
            serde_json::json!({"status": "identified", "version": "qwen3.8", "source": "general.basename"})
        );
    }

    /// Oracle fixture provenance. Not consulted for identity. The DS4 file
    /// is Unsloth's patched 0731 template (the one in the local UD repack);
    /// the DS4 renderer itself is pinned to the vLLM/SGLang encoders.
    #[test]
    fn tracked_template_oracles_keep_their_released_digests() {
        assert_eq!(
            format!(
                "{:x}",
                Sha256::digest(crate::qwen_contract_fixture::TEMPLATE.as_bytes())
            ),
            "9dd2fbd270feaa1fbef2d4f634d7887c9c506e3bde140f8e7351c8944e8fd235"
        );
        const DS4_FLASH_0731_UNSLOTH: [u8; 32] = [
            0xe6, 0x43, 0xc3, 0x1f, 0xce, 0xc1, 0x7f, 0x34, 0x2f, 0x72, 0x29, 0x6e, 0x02, 0xc4,
            0x6d, 0x35, 0x84, 0x6b, 0xf4, 0xc7, 0x0f, 0x6a, 0x02, 0x71, 0xf2, 0x3b, 0xad, 0x73,
            0xfd, 0x4e, 0xb6, 0x45,
        ];
        const QWEN36_A3B: [u8; 32] = [
            0x55, 0xd4, 0x93, 0x14, 0x33, 0xfe, 0x50, 0x2b, 0x79, 0x42, 0x26, 0xee, 0x7f, 0x4d,
            0x20, 0x6a, 0x6b, 0xdd, 0x43, 0x6a, 0xc9, 0xf8, 0x0e, 0xb7, 0xd8, 0xeb, 0xb4, 0xc6,
            0x39, 0xf9, 0xea, 0x0c,
        ];
        const QWEN38_27B: [u8; 32] = [
            0x70, 0x1b, 0xa1, 0x3a, 0x08, 0x5c, 0x0c, 0x1b, 0x5e, 0x05, 0x41, 0x4d, 0xec, 0x1a,
            0xa3, 0x06, 0x99, 0x04, 0xf9, 0x62, 0xbe, 0xee, 0x36, 0xf0, 0x89, 0x9e, 0x44, 0x17,
            0x20, 0xb8, 0x39, 0x74,
        ];
        for (template, expected) in [
            (
                include_str!("../tests/fixtures/templates/qwen36_a3b_chat_template.jinja"),
                QWEN36_A3B,
            ),
            (
                include_str!("../tests/fixtures/templates/qwen38_27b_chat_template.jinja"),
                QWEN38_27B,
            ),
            (
                include_str!("../tests/fixtures/templates/ds4_flash_chat_template.jinja"),
                DS4_FLASH_0731_UNSLOTH,
            ),
        ] {
            assert_eq!(
                <[u8; 32]>::from(Sha256::digest(template.as_bytes())),
                expected
            );
        }
    }

    /// Same-shape releases differ only in name-bearing and converter-artefact
    /// keys (Qwen3.5-27B vs Qwen3.6-27B; whole-header diff, 2026-09-17).
    #[test]
    #[ignore = "requires QWEN_IDENTITY_GGUF_A and QWEN_IDENTITY_GGUF_B"]
    fn same_shape_releases_differ_only_in_names() {
        let open = |var: &str| GgufFile::open(std::env::var(var).expect(var)).expect("open GGUF");
        let (a, b) = (open("QWEN_IDENTITY_GGUF_A"), open("QWEN_IDENTITY_GGUF_B"));
        let arch = a.architecture().unwrap();
        assert_eq!(arch, b.architecture().unwrap());
        for key in ["tokenizer.ggml.tokens", "tokenizer.ggml.merges"] {
            assert_eq!(
                a.get_array_len(key).unwrap(),
                b.get_array_len(key).unwrap(),
                "{key}"
            );
        }
        let ia = identify_qwen_release_for_gguf(&a).unwrap();
        let ib = identify_qwen_release_for_gguf(&b).unwrap();
        assert_ne!(ia.template, ib.template, "{ia:?} vs {ib:?}");
    }
}

// ---------------------------------------------------------------------------
// Ordinary-Qwen user-prompt protocol: the family-owned binding of a `user`
// (+ `system`) request and its reasoning controls to released template
// bytes. Transport-neutral (no clap, no HTTP): `qwen run --user`, batch
// `user` rows, and any future lane hand it plain strings and bools.
// ---------------------------------------------------------------------------

/// The rendering protocol for ordinary-Qwen `user`(+`system`) requests,
/// resolved once per model from the GGUF header, so there is exactly one
/// implementation of the released template bytes across lanes.
#[derive(Clone, Debug)]
pub struct QwenUserPromptProtocol {
    identity: QwenReleaseIdentity,
}

/// Transport-neutral reasoning controls for one request.
#[derive(Clone, Copy, Debug, Default)]
pub struct QwenReasoningControls<'a> {
    /// `reasoning_effort` spelling as supplied; `None` when omitted.
    pub effort: Option<&'a str>,
    /// The released non-thinking transition was requested.
    pub no_thinking: bool,
}

impl QwenUserPromptProtocol {
    #[cfg(test)]
    pub(crate) fn for_test(qwen38: bool, template: QwenTemplate) -> Self {
        let release = match (qwen38, template) {
            (true, _) => QwenPromptTemplate::Qwen38,
            (false, QwenTemplate::Qwen35) => QwenPromptTemplate::Qwen35,
            (false, QwenTemplate::Qwen36) => QwenPromptTemplate::Qwen36,
            (false, QwenTemplate::QwenXmlPreserve) => QwenPromptTemplate::QwenXmlPreserve,
            (false, QwenTemplate::Qwen38) => QwenPromptTemplate::Qwen38,
            (false, QwenTemplate::Generic) => QwenPromptTemplate::UnknownChatMl,
        };
        Self {
            identity: QwenReleaseIdentity {
                template: release,
                status: QwenReleaseStatus::Identified {
                    version: "test",
                    source: "test",
                },
            },
        }
    }

    /// `None` for families that do not render ordinary-Qwen chat.
    pub fn resolve(family: ModelFamily, gguf: &GgufFile) -> Result<Option<Self>> {
        if !matches!(family, ModelFamily::Qwen35 | ModelFamily::Qwen35Moe) {
            return Ok(None);
        }
        Ok(Some(Self {
            identity: resolve_qwen_contract_for_gguf(gguf)?,
        }))
    }

    pub(crate) fn is_qwen38(&self) -> bool {
        matches!(
            self.identity.template,
            QwenPromptTemplate::Qwen38 | QwenPromptTemplate::Qwen4Next
        )
    }

    pub fn warning(&self) -> Option<String> {
        self.identity.warning()
    }

    pub fn template(&self) -> QwenTemplate {
        self.identity.template.serve_template()
    }

    /// Stable protocol label for records.
    pub fn label(&self) -> &'static str {
        self.template().label()
    }

    /// What this model accepts as reasoning controls: the effort levels (in
    /// release order, empty when the model has no effort control), the
    /// fallback when omitted, and whether no-thinking exists. Derived from
    /// the same tables `bind` parses with, so the advertisement cannot drift
    /// from the parser.
    pub fn reasoning_capability(&self) -> ReasoningCapability {
        if self.is_qwen38() {
            ReasoningCapability {
                levels: Qwen38GenerationMode::level_names(),
                fallback: Some("xhigh"),
                no_thinking: Support::Supported,
                thinking: Support::Supported,
            }
        } else {
            let identified = self.template().verified();
            let unsupported = || Support::Unsupported {
                code: "release_unknown",
                message: RELEASE_UNKNOWN_MESSAGE.into(),
            };
            ReasoningCapability {
                levels: Vec::new(),
                fallback: None,
                no_thinking: if identified {
                    Support::Supported
                } else {
                    unsupported()
                },
                thinking: if identified {
                    Support::Supported
                } else {
                    unsupported()
                },
            }
        }
    }

    /// Tools require a known rendering contract, not necessarily a release.
    pub fn input_capability(&self) -> InputCapability {
        InputCapability {
            raw: Support::Supported,
            user: Support::Supported,
            messages: Support::Supported,
            tools: qwen_tools_support(self.template()),
        }
    }

    /// Bind the controls to this model's generation mode. Qwen3.8 identities
    /// bind effort levels (including `none`); every other ordinary Qwen has
    /// no effort control and binds only the no-thinking transition.
    pub fn bind(
        &self,
        controls: QwenReasoningControls<'_>,
    ) -> Result<QwenBoundGeneration, CapabilityError> {
        if self.is_qwen38() {
            return Ok(QwenBoundGeneration::Qwen38(Qwen38GenerationMode::parse(
                controls.effort,
                controls.no_thinking,
            )?));
        }
        if let Some(effort) = controls.effort {
            return Err(CapabilityError {
                code: "reasoning_effort_unsupported",
                message: format!(
                    "reasoning effort {effort:?} applies to Qwen3.8 (low/medium/xhigh), DeepSeek V4 (none/low/high/max), and Muse Glimmer; this model has no reasoning-effort control"
                ),
            });
        }
        if controls.no_thinking && !self.template().verified() {
            return Err(CapabilityError {
                code: "no_thinking_unsupported",
                message: format!(
                    "no-thinking {RELEASE_UNKNOWN_MESSAGE}; omit it to use the default generation behavior"
                ),
            });
        }
        Ok(QwenBoundGeneration::Template(if controls.no_thinking {
            QwenGenerationMode::NoThinking
        } else {
            QwenGenerationMode::Auto
        }))
    }

    /// Render one user turn with optional system text under bound controls.
    pub fn render(
        &self,
        user: &str,
        system: Option<&str>,
        controls: QwenReasoningControls<'_>,
    ) -> Result<String> {
        match self.bind(controls)? {
            QwenBoundGeneration::Qwen38(mode) => Ok(
                crate::messages::render_qwen38_single_turn_prompt(user, system, mode),
            ),
            QwenBoundGeneration::Template(mode) => Ok(
                crate::messages::render_qwen_single_turn_prompt_for_template(
                    user,
                    system,
                    self.template(),
                    mode,
                ),
            ),
        }
    }
}

/// The bound generation decision for an ordinary-Qwen request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QwenBoundGeneration {
    Qwen38(Qwen38GenerationMode),
    Template(QwenGenerationMode),
}

/// Whether a control exists for this model. `Unsupported` carries a stable
/// code and the message a lane would refuse with.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Support {
    Supported,
    Unsupported { code: &'static str, message: String },
}

impl Support {
    /// The refusal a lane raises when a request uses an unsupported control:
    /// the same code and message the capability advertises.
    pub fn require(&self) -> Result<(), CapabilityError> {
        match self {
            Self::Supported => Ok(()),
            Self::Unsupported { code, message } => Err(CapabilityError {
                code,
                message: message.clone(),
            }),
        }
    }
}

pub(crate) const RELEASE_UNKNOWN_MESSAGE: &str = "requires a recognized Qwen rendering contract or identified Qwen release; this model has neither";

/// The tool block requires a known contract; one rule for `run --messages`
/// and serve.
pub(crate) fn qwen_tools_support(template: QwenTemplate) -> Support {
    if template.verified() {
        Support::Supported
    } else {
        Support::Unsupported {
            code: "tools_require_known_release",
            message: format!("tools and tool history {RELEASE_UNKNOWN_MESSAGE}"),
        }
    }
}

/// Projection of a family's input contract: which request forms its
/// template renders. A family-level fact from the header alone; a lane that
/// has not implemented a form reports that gap itself.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct InputCapability {
    /// Untemplated text (`--raw-prompt`, batch `prompt`/`prompt_file`).
    pub raw: Support,
    /// One user turn with optional system text (`--user`, batch `user`).
    pub user: Support,
    /// A chat document (`--messages`, serve items).
    pub messages: Support,
    /// Function-tool definitions and tool-call history inside a document.
    pub tools: Support,
}

impl InputCapability {
    /// A claim, not a default: a family may declare this only when every
    /// form has an oracle-backed renderer (DeepSeek V4: dual-source chat
    /// fixtures incl. tools; Muse Glimmer: released ATEM prompt tests).
    pub fn all_supported() -> Self {
        Self {
            raw: Support::Supported,
            user: Support::Supported,
            messages: Support::Supported,
            tools: Support::Supported,
        }
    }

    /// Raw text always renders; every templated form shares one refusal.
    pub fn raw_only(code: &'static str, message: String) -> Self {
        let unsupported = Support::Unsupported { code, message };
        Self {
            raw: Support::Supported,
            user: unsupported.clone(),
            messages: unsupported.clone(),
            tools: unsupported,
        }
    }

    /// Nothing renders (no recognised architecture).
    pub fn none(code: &'static str, message: String) -> Self {
        let unsupported = Support::Unsupported { code, message };
        Self {
            raw: unsupported.clone(),
            user: unsupported.clone(),
            messages: unsupported.clone(),
            tools: unsupported,
        }
    }
}

/// Projection of a family's reasoning contract: what `reasoning_effort`
/// accepts, what applies when omitted, and whether the explicit thinking
/// controls exist. Built from the same tables the binders parse with.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct ReasoningCapability {
    pub levels: Vec<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fallback: Option<&'static str>,
    pub no_thinking: Support,
    pub thinking: Support,
}

#[cfg(test)]
mod protocol_binding_tests {
    use super::*;
    use crate::messages::DeepSeekV4Reasoning;

    #[test]

    fn reasoning_controls_bind_through_each_family_table() {
        use crate::messages::Qwen38ReasoningEffort;

        use crate::open_responses::items::QwenTemplate;

        use crate::prompt_template::{
            QwenBoundGeneration, QwenReasoningControls, QwenUserPromptProtocol,
        };

        // Qwen3.8: every advertised level binds; `none` is the no-thinking mode;

        // omission is upstream xhigh; a foreign level fails with the level list.

        assert_eq!(
            Qwen38GenerationMode::parse(None, false).unwrap(),
            Qwen38GenerationMode::Thinking(Qwen38ReasoningEffort::Xhigh)
        );

        for (name, expected) in Qwen38GenerationMode::LEVELS {
            assert_eq!(
                Qwen38GenerationMode::parse(Some(name), false).unwrap(),
                *expected
            );
        }

        assert_eq!(
            Qwen38GenerationMode::parse(Some("none"), false).unwrap(),
            Qwen38GenerationMode::NoThinking
        );

        assert_eq!(
            Qwen38GenerationMode::parse(None, true).unwrap(),
            Qwen38GenerationMode::NoThinking
        );

        let err = Qwen38GenerationMode::parse(Some("high"), false).unwrap_err();

        assert_eq!(err.code, "reasoning_effort_invalid");

        assert!(err.message.contains("none|low|medium|xhigh"), "{err}");

        assert_eq!(
            Qwen38GenerationMode::parse(Some("low"), true)
                .unwrap_err()
                .code,
            "reasoning_conflict"
        );

        // DeepSeek: none/low/high/max; omission is chat; `xhigh` is foreign.

        assert_eq!(
            DeepSeekV4Reasoning::parse(None).unwrap(),
            DeepSeekV4Reasoning::None
        );

        assert_eq!(
            DeepSeekV4Reasoning::parse(Some("max")).unwrap(),
            DeepSeekV4Reasoning::Max
        );

        assert!(
            DeepSeekV4Reasoning::parse(Some("xhigh"))
                .unwrap_err()
                .message
                .contains("none|low|high|max")
        );

        // Ordinary non-3.8 Qwen has no effort control and binds only the

        // no-thinking transition, which needs a pinned template.

        let pinned = QwenUserPromptProtocol::for_test(false, QwenTemplate::Qwen36);

        assert_eq!(
            pinned
                .bind(QwenReasoningControls {
                    effort: None,

                    no_thinking: true
                })
                .unwrap(),
            QwenBoundGeneration::Template(QwenGenerationMode::NoThinking)
        );

        assert_eq!(
            pinned
                .bind(QwenReasoningControls {
                    effort: Some("low"),

                    no_thinking: false
                })
                .unwrap_err()
                .code,
            "reasoning_effort_unsupported"
        );

        let generic = QwenUserPromptProtocol::for_test(false, QwenTemplate::Generic);

        assert_eq!(
            generic
                .bind(QwenReasoningControls {
                    effort: None,

                    no_thinking: true
                })
                .unwrap_err()
                .code,
            "no_thinking_unsupported"
        );

        // The advertised capability is derived from the same tables.

        let q38 = QwenUserPromptProtocol::for_test(true, QwenTemplate::Qwen38);

        assert_eq!(
            q38.reasoning_capability().levels,
            Qwen38GenerationMode::level_names()
        );

        assert!(pinned.reasoning_capability().levels.is_empty());

        assert!(matches!(
            generic.reasoning_capability().no_thinking,
            crate::prompt_template::Support::Unsupported { .. }
        ));
    }

    #[test]

    fn input_forms_bind_through_one_family_table() {
        use crate::open_responses::items::QwenTemplate;

        use crate::prompt_template::{
            InputCapability, QwenUserPromptProtocol, Support, qwen_tools_support,
        };

        // Ordinary Qwen: plain chat is ChatML everywhere; tools need the

        // released tool block, so only a pinned template advertises them, and

        // the refusal a lane raises is the advertised one.

        for template in [
            QwenTemplate::Qwen35,
            QwenTemplate::Qwen36,
            QwenTemplate::Qwen38,
        ] {
            let protocol =
                QwenUserPromptProtocol::for_test(template == QwenTemplate::Qwen38, template);

            assert_eq!(
                protocol.input_capability(),
                InputCapability::all_supported(),
                "{template:?}"
            );

            assert!(qwen_tools_support(template).require().is_ok());
        }

        let generic =
            QwenUserPromptProtocol::for_test(false, QwenTemplate::Generic).input_capability();

        assert_eq!(generic.raw, Support::Supported);

        assert_eq!(generic.user, Support::Supported);

        assert_eq!(generic.messages, Support::Supported);

        let refusal = generic.tools.require().unwrap_err();

        assert_eq!(refusal.code, "tools_require_known_release");

        assert_eq!(
            qwen_tools_support(QwenTemplate::Generic)
                .require()
                .unwrap_err(),
            refusal
        );

        // Every templated form shares one refusal when the protocol is absent;

        // raw text still renders.

        let raw_only = InputCapability::raw_only("prompt_protocol_unsupported", "x".into());

        assert_eq!(raw_only.raw, Support::Supported);

        for form in [&raw_only.user, &raw_only.messages, &raw_only.tools] {
            assert_eq!(
                form.require().unwrap_err().code,
                "prompt_protocol_unsupported"
            );
        }

        assert_eq!(
            InputCapability::none("unknown_family", "x".into())
                .raw
                .require()
                .unwrap_err()
                .code,
            "unknown_family"
        );

        // The projection carries the same status/code vocabulary as reasoning.

        let json = serde_json::to_value(&generic).unwrap();

        assert_eq!(json["user"], serde_json::json!({"status": "supported"}));

        assert_eq!(json["tools"]["status"], "unsupported");

        assert_eq!(json["tools"]["code"], "tools_require_known_release");
    }
}
