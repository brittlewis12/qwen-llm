use super::Args;
use anyhow::{Context, Result, ensure};
use clap::{ArgGroup, Args as ClapArgs, Subcommand};
use qwen_llm::snapshot_policy::SnapshotPolicyConfig;
use std::io::Read;
use std::path::PathBuf;
use std::time::Duration;

#[derive(Debug, Subcommand)]
pub(crate) enum Command {
    /// Run one model-templated or explicitly raw request.
    #[command(
        after_help = "Examples:\n  qwen run -m MODEL --user 'Explain this'\n  qwen run -m MODEL --system 'Be concise' --user 'Explain this'\n  qwen run -m Qwen3.8-27B.gguf --reasoning-effort low --user 'Explain this'\n  qwen run -m MODEL --user -\n  qwen run -m MODEL --messages -\n  qwen run -m MODEL --raw-prompt '<exact model input>'\n  qwen run -m Qwen3.6-35B-A3B.gguf --user 'Explain this' --no-thinking"
    )]
    Run(RunArgs),
    /// Serve the Open Responses subset over loopback HTTP (docs/SERVE.md).
    #[command(
        after_help = "Examples:\n  qwen serve -m MODEL\n  qwen serve -m MODEL --addr 127.0.0.1:8737 --max-tokens 65536\n  qwen serve -m Muse-Glimmer.gguf --max-context-tokens 7168 --max-tokens 2048\n  qwen serve -m MODEL --trace-sse /tmp/qwen.sse.jsonl\n\nEndpoints: POST /v1/responses (stream and non-stream), GET /v1/models.\nSerial: one request in flight; stateless (store:false only)."
    )]
    Serve(ServeArgs),
    /// Inspect a model's metadata and capabilities, or without -m the Metal device, without running GPU work.
    #[command(
        after_help = "Examples:\n  qwen info -m MODEL\n  qwen info -m MODEL --json\n  qwen info\n  qwen info --json\n\nWithout -m, info reports the Metal device and host facts the engine reads (GPU families, limits, memory, OS) and the macOS version the Metal libraries were built for.\n\nWith -m, --json reports the detected family and whether --drafter would be admitted per lane (run, serve), with a stable reason code when refused. Eligible K2 JSON inspection also hashes retained checkpoint bytes on the CPU to verify chat identity; it checks cancellation between bounded reads. Text inspection does not perform that chat verification."
    )]
    Info(InfoArgs),
}

#[derive(Debug, ClapArgs)]
pub(crate) struct InfoArgs {
    /// Path to a GGUF file; omit it to report the Metal device instead.
    #[arg(short = 'm', long)]
    model: Option<PathBuf>,

    /// Emit a machine-readable projection instead of the text summary.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, ClapArgs)]
#[command(group(clap::ArgGroup::new("workbench").args(["lens_data_dir", "web_root"]).multiple(true)))]
pub(crate) struct ServeArgs {
    /// Path to a GGUF model; `qwen info -m MODEL` reports its capabilities.
    #[arg(short = 'm', long)]
    model: PathBuf,

    /// Loopback listen address (required; there is no auth).
    #[arg(long, default_value = "127.0.0.1:8737")]
    addr: String,

    /// Default max_output_tokens; required for fixed-capacity families including K2.
    #[arg(long = "max-tokens", value_parser = parse_positive_usize)]
    max_tokens: Option<usize>,

    /// Context limit for families with fixed serve capacity; request-shaped families set it per request.
    #[arg(long, value_parser = parse_positive_usize)]
    max_context_tokens: Option<usize>,

    /// RAM snapshot-cache MiB for families with snapshot warmth, or `auto`: min(25% of RAM,
    /// 50% of the Metal working set left after load), at least 1 GiB. Live-session families
    /// keep no snapshots and accept only `auto` or 0.
    #[arg(long, value_name = "MIB|auto", default_value = "auto", value_parser = parse_snapshot_cache_mib)]
    snapshot_cache_mib: SnapshotCacheMib,

    /// Expire snapshots unused for this long; 0 disables. Snapshot families only.
    #[arg(long, value_name = "SECS", default_value_t = 3600)]
    snapshot_idle_ttl_secs: u64,

    /// Expire snapshots this long after capture regardless of use; 0 disables. Snapshot
    /// families only.
    #[arg(long, value_name = "SECS", default_value_t = 86_400)]
    snapshot_max_age_secs: u64,

    /// Frecency half-life for eviction ranking; 0 evicts pure LRU. Snapshot families only.
    #[arg(long, value_name = "SECS", default_value_t = 600)]
    snapshot_half_life_secs: u64,

    /// Qwen/DS4 durable snapshot directory for warm prefixes across restarts,
    /// or `off`. Default ~/.cache/qwen-llm/serve-checkpoints; each family
    /// uses its own subdirectory and budget.
    #[arg(long, value_name = "PATH|off", value_parser = crate::serve::durable::parse_durable_dir)]
    durable_snapshot_dir: Option<crate::serve::durable::DurableDir>,

    /// Durable snapshot disk budget in MiB, or `auto`: min(64 GiB, 10% of
    /// the volume's free space). Least recently used records are evicted.
    #[arg(long, value_name = "MIB|auto", default_value = "auto", value_parser = parse_durable_max_mib)]
    durable_snapshot_max_mib: DurableMaxMib,

    /// Never persist (or look up on disk) prefixes shorter than this.
    #[arg(long, value_name = "TOKENS", default_value_t = crate::serve::durable::DEFAULT_MIN_TOKENS)]
    durable_snapshot_min_tokens: usize,

    /// Qwen only (DS4 refuses other values; 0 disables): once no request has arrived for this long, write the latest
    /// request's continuation snapshot to disk so a restart or crash keeps
    /// it (one write per idle period, GBs for long dense sessions); 0 = off.
    #[arg(long, value_name = "SECS", default_value_t = crate::serve::durable::DEFAULT_IDLE_PUBLISH_SECS)]
    durable_idle_publish_secs: u64,

    /// Graceful-shutdown budget for writing snapshots not yet on disk.
    #[arg(long, value_name = "SECS", default_value_t = crate::serve::durable::DEFAULT_SHUTDOWN_SECS)]
    durable_shutdown_secs: u64,

    /// Opt-in DFlash drafter GGUF for ordinary Qwen dense/MoE,
    /// Qwen3.8-Flash-Next, or GLM-5.3-Flash speculative decode.
    ///
    /// Greedy and sampled proposals are verified by the target model. Native
    /// Flash-Next/GLM-Flash sampled decoding requires a DFlash2 selector.
    /// Packed verification's arithmetic can differ from serial decoding.
    /// Ordinary Qwen restored requests speculate with a compatible capture
    /// tail; otherwise they decode serially while refreshing that tail.
    /// Native Flash-Next/GLM-Flash drafter requests always cold-prefill:
    /// matched_tokens=0, no snapshot restore or publication. Without a drafter,
    /// serial/cache paths are unchanged. No speedup is promised.
    #[arg(long, value_name = "GGUF")]
    drafter: Option<PathBuf>,

    /// Append request and streamed SSE events as JSONL for wire debugging.
    #[arg(long, value_name = "PATH")]
    trace_sse: Option<PathBuf>,

    /// Keep retained mapped GGUF weights wired for this long after the
    /// warm-up (or first request) and after each request, through ordinary
    /// keep-alive commands, so a request after a pause does not re-wire them
    /// (about 1 s for GLM-5.3-Flash). Suspended under host memory pressure;
    /// 0 disables. Accepted when the model load retains mapped GGUF weight
    /// buffers; copied storage is always wired and refuses a nonzero value. Default:
    /// QWEN_SERVE_IDLE_RESIDENCY_SECS, else 60.
    #[arg(long, value_name = "SECS")]
    idle_residency_secs: Option<u64>,

    /// Private durable Lens job history; native execution currently supports ordinary Qwen.
    #[arg(long)]
    lens_data_dir: Option<PathBuf>,

    /// Explicit fitted Lens assets, verified against the resident model before loading.
    #[arg(long, requires = "lens_data_dir")]
    lens_config: Option<PathBuf>,

    /// Prebuilt Bun client directory, served independently of optional Lens history.
    #[arg(long)]
    web_root: Option<PathBuf>,

    /// Additional exact browser origin for a trusted reverse proxy (repeatable).
    #[arg(long, value_name = "ORIGIN", requires = "workbench", value_parser = crate::serve::lens_http::access::BrowserOrigin::parse)]
    lens_allowed_origin: Vec<crate::serve::lens_http::access::BrowserOrigin>,

    /// Whose conventions prompts follow where serve deliberately departs from
    /// a release chat template for families that support upstream formatting. `house`: past turns
    /// render as they were generated whatever the current thinking mode, and
    /// reasoning history is kept. `upstream`: the release template's own
    /// rules. Requests may override with `x_qwen.template_style`.
    #[arg(long, value_name = "house|upstream", default_value = "house", value_parser = parse_template_style)]
    template_style: crate::open_responses::items::TemplateStyle,
}

fn parse_template_style(
    value: &str,
) -> std::result::Result<crate::open_responses::items::TemplateStyle, String> {
    crate::open_responses::items::TemplateStyle::parse(value)
        .ok_or_else(|| format!("expected `house` or `upstream`, got {value:?}"))
}

/// `None` is `auto`.
#[derive(Clone, Copy, Debug)]
struct SnapshotCacheMib(Option<u64>);

/// `None` is `auto`.
#[derive(Clone, Copy, Debug)]
struct DurableMaxMib(Option<u64>);

fn parse_durable_max_mib(value: &str) -> std::result::Result<DurableMaxMib, String> {
    crate::serve::durable::parse_durable_max_mib(value).map(DurableMaxMib)
}

fn parse_snapshot_cache_mib(value: &str) -> std::result::Result<SnapshotCacheMib, String> {
    if value == "auto" {
        return Ok(SnapshotCacheMib(None));
    }
    value
        .parse::<u64>()
        .map(|mib| SnapshotCacheMib(Some(mib)))
        .map_err(|error| format!("expected `auto` or a MiB count, got {value:?}: {error}"))
}

fn parse_positive_usize(value: &str) -> std::result::Result<usize, String> {
    let parsed = value
        .parse::<usize>()
        .map_err(|error| format!("invalid positive integer {value:?}: {error}"))?;
    if parsed == 0 {
        return Err("value must be at least 1".into());
    }
    Ok(parsed)
}

#[derive(Debug)]
pub(crate) enum Invocation {
    Legacy,
    Run(RunInvocation),
    Serve(ServeInvocation),
    Info(InfoInvocation),
}

#[derive(Debug)]
pub(crate) struct InfoInvocation {
    pub(crate) model: Option<PathBuf>,
    pub(crate) json: bool,
}

#[derive(Debug)]
pub(crate) struct ServeInvocation {
    pub(crate) model: PathBuf,
    pub(crate) addr: String,
    pub(crate) max_tokens: Option<usize>,
    pub(crate) max_context_tokens: Option<usize>,
    /// `None` sizes the cache automatically after load.
    pub(crate) snapshot_cache_mib: Option<u64>,
    pub(crate) snapshot_policy: SnapshotPolicyConfig,
    pub(crate) durable: crate::serve::durable::DurableSnapshotConfig,
    pub(crate) drafter: Option<PathBuf>,
    pub(crate) trace_sse: Option<PathBuf>,
    pub(crate) lens_data_dir: Option<PathBuf>,
    pub(crate) lens_config: Option<PathBuf>,
    pub(crate) web_root: Option<PathBuf>,
    pub(crate) lens_allowed_origin: Vec<crate::serve::lens_http::access::BrowserOrigin>,
    pub(crate) template_style: crate::open_responses::items::TemplateStyle,
    /// `None`: the environment default (see `serve::idle_residency`).
    pub(crate) idle_residency_secs: Option<u64>,
}

#[derive(Debug)]
pub(crate) struct RunInvocation {
    pub(crate) model: PathBuf,
    pub(crate) input: RunInput,
    pub(crate) no_thinking: bool,
    /// Effort spelling as supplied; each family binds it against its own
    /// levels after the model is detected (`qwen info -m MODEL --json` lists them).
    pub(crate) reasoning_effort: Option<String>,
    pub(crate) format: crate::chat_output::RunFormat,
    generation: GenerationOverrides,
}

#[derive(Debug)]
pub(crate) enum RunInput {
    User {
        system: Option<String>,
        user: TextSource,
    },
    Messages(DocumentSource),
    RawPrompt(String),
}

#[derive(Debug)]
pub(crate) enum AcquiredRunInput {
    User {
        system: Option<String>,
        user: String,
    },
    Messages {
        document: String,
        source: String,
    },
    RawPrompt(String),
}

#[derive(Debug)]
pub(crate) enum TextSource {
    Inline(String),
    Stdin,
}

#[derive(Debug)]
pub(crate) enum DocumentSource {
    File(PathBuf),
    Stdin,
}

#[derive(Debug, ClapArgs)]
#[command(group(
    ArgGroup::new("run_input")
        .required(true)
        .multiple(false)
        .args(["user", "messages", "raw_prompt"])
))]
pub(crate) struct RunArgs {
    /// Path to a GGUF model; `qwen info -m MODEL` reports its capabilities.
    #[arg(short = 'm', long)]
    model: PathBuf,

    /// One user message rendered with the model-family chat template; '-' reads stdin.
    #[arg(long, value_name = "TEXT|-")]
    user: Option<String>,

    /// Add one system message before --user.
    #[arg(
        long,
        requires = "user",
        conflicts_with_all = ["messages", "raw_prompt"]
    )]
    system: Option<String>,

    /// Render family-validated messages JSON (strict chat, Muse ATEM, or GLM text chat); '-' reads stdin.
    #[arg(long, value_name = "FILE|-")]
    messages: Option<PathBuf>,

    /// Exact untemplated input; supported model families retain legacy -p semantics.
    #[arg(long, value_name = "TEXT")]
    raw_prompt: Option<String>,

    /// Render the model's released non-thinking prompt transition; does not suppress CLI diagnostics.
    ///
    /// Supported on recognized Qwen chat contracts and identified Qwen3.5,
    /// Qwen3.6, Qwen3.8, or Flash-Next releases. DeepSeek
    /// ordinary chat is already non-thinking, so this is an idempotent
    /// guarantee there. This is not an output filter.
    #[arg(long, conflicts_with = "raw_prompt")]
    no_thinking: bool,

    /// Reasoning depth, bound against the detected model's own levels (see
    /// `qwen info -m MODEL --json` capabilities.reasoning). Qwen3.8: none/low/medium/xhigh,
    /// default xhigh; Qwen4: xhigh/high/low/off, default high (`off` is `--no-thinking`); DeepSeek V4: none/low/high/max, default none (ordinary
    /// chat); Muse: low/medium/high/xhigh, default high; verified K2 chat:
    /// high/medium/low, default high (no non-thinking transition); verified
    /// GLM-5.3-Flash chat: low/high/max, default max (no non-thinking mode).
    #[arg(
        long,
        value_name = "LEVEL",
        conflicts_with_all = ["raw_prompt", "no_thinking"]
    )]
    reasoning_effort: Option<String>,

    /// Output: `text` prints the decoded generated bytes, reasoning and tool
    /// markers included, as every family does; `responses` prints one Open
    /// Responses object (reasoning, message and function_call items), for
    /// verified K2 Horizon and GLM-5.3-Flash chat.
    #[arg(long, value_enum, default_value_t)]
    format: crate::chat_output::RunFormat,

    #[command(flatten)]
    generation: GenerationOverrides,
}

#[derive(Debug, Default, ClapArgs)]
struct GenerationOverrides {
    /// Do not insert tokenizer BOS for raw input; retain any explicitly supplied special tokens.
    #[arg(long, requires = "raw_prompt")]
    no_special_tokens: bool,
    /// Maximum generated tokens (default: 64); prompt plus generation must fit sequence capacity.
    #[arg(short = 'n', long = "max-tokens", visible_alias = "tokens")]
    tokens: Option<usize>,

    /// Sampling temperature (0 = greedy); omitted uses the identified release's preset (`qwen info -m MODEL --json` reports `sampling`).
    #[arg(long = "temp", visible_alias = "temperature")]
    temperature: Option<f32>,

    /// Top-k cutoff (0 = off); omitted uses the identified release's preset.
    #[arg(long)]
    top_k: Option<usize>,

    /// Nucleus cutoff (1 = off); omitted uses the identified release's preset.
    #[arg(long)]
    top_p: Option<f32>,

    /// Min-p cutoff (0 = off); omitted uses the identified release's preset.
    #[arg(long)]
    min_p: Option<f32>,

    /// Sampling seed; omitted, each request draws a fresh one and reports it on stderr.
    #[arg(long)]
    seed: Option<u64>,

    /// Override family-specific sequence capacity (bounded by model context and memory).
    #[arg(long)]
    max_context_tokens: Option<usize>,

    /// Experimental Qwen prompt lookup for copying/editing; defaults to greedy. Packed arithmetic may change tokens relative to ordinary decoding.
    #[arg(long, conflicts_with = "drafter")]
    prompt_lookup: bool,

    /// Opt-in DFlash drafter GGUF for ordinary Qwen dense/MoE,
    /// Qwen3.8-Flash-Next, or GLM-5.3-Flash speculative decode.
    ///
    /// DFlash2 sampled proposals use sparse rejection against the packed target
    /// verifier. Native Flash-Next/GLM-Flash sampled decoding requires a selector.
    /// Packed verification can differ from serial decoding; no speedup is promised.
    #[arg(long, value_name = "GGUF")]
    drafter: Option<PathBuf>,

    /// Append one `qwen-llm.request-stats` v2 record for this request as
    /// JSONL: status, usage, finish reason, timing, throughput, output
    /// fingerprint. Raw stdout is unchanged.
    #[arg(long, value_name = "PATH")]
    request_stats_jsonl: Option<PathBuf>,
}

impl Invocation {
    pub(crate) fn is_run(&self) -> bool {
        matches!(self, Self::Run(_))
    }

    pub(crate) fn apply_option_overrides(&self, args: &mut Args) {
        let Self::Run(run) = self else {
            return;
        };
        args.model = Some(run.model.clone());
        run.generation.apply(args);
    }
}

impl RunInvocation {
    pub(crate) fn acquire_input(self) -> Result<AcquiredRunInput> {
        match self.input {
            RunInput::User { system, user } => {
                let user = user.read("--user -")?;
                ensure!(!user.is_empty(), "--user input is empty");
                Ok(AcquiredRunInput::User { system, user })
            }
            RunInput::Messages(document) => {
                let (document, source) = document.read()?;
                Ok(AcquiredRunInput::Messages { document, source })
            }
            RunInput::RawPrompt(prompt) => Ok(AcquiredRunInput::RawPrompt(prompt)),
        }
    }
}

impl GenerationOverrides {
    fn apply(&self, args: &mut Args) {
        if self.no_special_tokens {
            args.no_special_tokens = true;
        }
        if let Some(value) = self.tokens {
            args.tokens = value;
        }
        if let Some(value) = self.temperature {
            args.temperature = value;
        }
        if let Some(value) = self.top_k {
            args.top_k = value;
        }
        if let Some(value) = self.top_p {
            args.top_p = value;
        }
        if let Some(value) = self.min_p {
            args.min_p = value;
        }
        if let Some(value) = self.seed {
            args.seed = value;
        }
        if let Some(value) = self.max_context_tokens {
            args.max_context_tokens = Some(value);
        }
        if self.prompt_lookup {
            args.prompt_lookup = true;
        }
        if let Some(value) = self.drafter.as_ref() {
            args.drafter = Some(value.clone());
        }
        if let Some(value) = self.request_stats_jsonl.as_ref() {
            args.request_stats_jsonl = Some(value.clone());
        }
    }
}

impl TextSource {
    fn read(self, stdin_label: &str) -> Result<String> {
        match self {
            Self::Inline(value) => Ok(value),
            Self::Stdin => read_stdin_string(stdin_label),
        }
    }
}

impl DocumentSource {
    fn read(self) -> Result<(String, String)> {
        match self {
            Self::File(path) => {
                let document = std::fs::read_to_string(&path)
                    .with_context(|| format!("read messages input {}", path.display()))?;
                Ok((document, path.display().to_string()))
            }
            Self::Stdin => Ok((
                read_stdin_string("--messages -")?,
                "stdin (--messages -)".into(),
            )),
        }
    }
}

pub(crate) fn normalize(args: &mut Args) -> Invocation {
    let Some(command) = args.command.take() else {
        return Invocation::Legacy;
    };

    match command {
        Command::Info(info) => Invocation::Info(InfoInvocation {
            model: info.model,
            json: info.json,
        }),
        Command::Serve(serve) => Invocation::Serve(ServeInvocation {
            model: serve.model,
            addr: serve.addr,
            max_tokens: serve.max_tokens,
            max_context_tokens: serve.max_context_tokens,
            snapshot_cache_mib: serve.snapshot_cache_mib.0,
            snapshot_policy: SnapshotPolicyConfig {
                half_life: Duration::from_secs(serve.snapshot_half_life_secs),
                idle_ttl: Duration::from_secs(serve.snapshot_idle_ttl_secs),
                max_age: Duration::from_secs(serve.snapshot_max_age_secs),
            },
            durable: crate::serve::durable::DurableSnapshotConfig {
                dir: serve
                    .durable_snapshot_dir
                    .unwrap_or(crate::serve::durable::DurableDir::Default),
                max_mib: serve.durable_snapshot_max_mib.0,
                min_tokens: serve.durable_snapshot_min_tokens,
                shutdown_secs: serve.durable_shutdown_secs,
                idle_publish_secs: serve.durable_idle_publish_secs,
            },
            drafter: serve.drafter,
            trace_sse: serve.trace_sse,
            lens_data_dir: serve.lens_data_dir,
            lens_config: serve.lens_config,
            web_root: serve.web_root,
            lens_allowed_origin: serve.lens_allowed_origin,
            template_style: serve.template_style,
            idle_residency_secs: serve.idle_residency_secs,
        }),
        Command::Run(run) => {
            let input = match (run.user, run.messages, run.raw_prompt) {
                (Some(user), None, None) => RunInput::User {
                    system: run.system,
                    user: if user == "-" {
                        TextSource::Stdin
                    } else {
                        TextSource::Inline(user)
                    },
                },
                (None, Some(messages), None) => {
                    RunInput::Messages(if messages.as_os_str() == "-" {
                        DocumentSource::Stdin
                    } else {
                        DocumentSource::File(messages)
                    })
                }
                (None, None, Some(raw_prompt)) => RunInput::RawPrompt(raw_prompt),
                _ => unreachable!("clap run_input group enforces exactly one input"),
            };
            Invocation::Run(RunInvocation {
                model: run.model,
                input,
                no_thinking: run.no_thinking,
                reasoning_effort: run.reasoning_effort,
                format: run.format,
                generation: run.generation,
            })
        }
    }
}

fn read_stdin_string(label: &str) -> Result<String> {
    crate::shutdown::checkpoint()?;
    let mut input = String::new();
    std::io::stdin()
        .lock()
        .read_to_string(&mut input)
        .with_context(|| format!("read {label}"))?;
    crate::shutdown::checkpoint()?;
    ensure!(!input.is_empty(), "{label} read empty stdin");
    Ok(input)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::{CommandFactory, Parser};
    use std::path::Path;

    fn parse(argv: &[&str]) -> (Args, Invocation) {
        let mut args = Args::try_parse_from(argv).expect("parse test invocation");
        let invocation = normalize(&mut args);
        invocation.apply_option_overrides(&mut args);
        (args, invocation)
    }

    #[test]
    fn serve_help_uses_profile_contract_terms() {
        use crate::family_profile::{ServeCapacity, ServeWarmth, profile};
        use qwen_llm::model_family::ModelFamily;

        let mut command = Args::command();
        let help = command
            .find_subcommand_mut("serve")
            .expect("serve subcommand")
            .render_long_help()
            .to_string();
        assert!(help.contains("families with fixed serve capacity"));
        assert!(help.contains("families with snapshot warmth"));
        assert!(help.contains("mapped GGUF weight buffers"));
        assert!(help.contains("families that support upstream formatting"));

        let fixed = ModelFamily::ALL
            .iter()
            .filter(|family| profile(**family).serve_capacity != ServeCapacity::RequestShaped)
            .count();
        let snapshots = ModelFamily::ALL
            .iter()
            .filter(|family| profile(**family).serve_warmth != ServeWarmth::LiveSession)
            .count();
        let upstream = ModelFamily::ALL
            .iter()
            .filter(|family| profile(**family).upstream_template_style)
            .count();
        assert_eq!(fixed, 6);
        assert_eq!(snapshots, 6);
        assert_eq!(upstream, 4);
    }

    #[test]
    fn serve_web_assets_are_independent_of_durable_history_configuration() {
        assert!(
            Args::try_parse_from([
                "qwen",
                "serve",
                "-m",
                "model.gguf",
                "--web-root",
                "web/dist"
            ])
            .is_ok()
        );
        let (_, invocation) = parse(&[
            "qwen",
            "serve",
            "-m",
            "model.gguf",
            "--web-root",
            "web/dist",
            "--lens-data-dir",
            "jobs",
        ]);
        let Invocation::Serve(serve) = invocation else {
            panic!("expected serve")
        };
        assert_eq!(serve.web_root.as_deref(), Some(Path::new("web/dist")));
        assert_eq!(serve.lens_data_dir.as_deref(), Some(Path::new("jobs")));
    }

    #[test]
    fn proxy_origins_require_a_workbench_and_validate_before_loading() {
        for origin in ["https://host/path", "https://*.ts.net", "null"] {
            assert!(
                Args::try_parse_from([
                    "qwen",
                    "serve",
                    "-m",
                    "missing.gguf",
                    "--web-root",
                    "web/dist",
                    "--lens-allowed-origin",
                    origin
                ])
                .is_err()
            );
        }
        assert!(
            Args::try_parse_from([
                "qwen",
                "serve",
                "-m",
                "missing.gguf",
                "--lens-allowed-origin",
                "https://host.ts.net"
            ])
            .is_err()
        );
        for flag in ["--web-root", "--lens-data-dir"] {
            let (_, invocation) = parse(&[
                "qwen",
                "serve",
                "-m",
                "missing.gguf",
                flag,
                "directory",
                "--lens-allowed-origin",
                "https://host.ts.net",
                "--lens-allowed-origin",
                "https://host.ts.net:8443",
            ]);
            let Invocation::Serve(serve) = invocation else {
                panic!("expected serve")
            };
            assert_eq!(serve.lens_allowed_origin.len(), 2);
        }
    }

    #[test]
    fn fitted_registry_requires_history_and_preserves_explicit_configuration() {
        assert!(
            Args::try_parse_from([
                "qwen",
                "serve",
                "-m",
                "model.gguf",
                "--lens-config",
                "lenses.json"
            ])
            .is_err()
        );
        let (_, invocation) = parse(&[
            "qwen",
            "serve",
            "-m",
            "model.gguf",
            "--lens-data-dir",
            "jobs",
            "--lens-config",
            "lenses.json",
        ]);
        let Invocation::Serve(serve) = invocation else {
            panic!("expected serve")
        };
        assert_eq!(serve.lens_config.as_deref(), Some(Path::new("lenses.json")));
    }

    #[test]
    fn serve_rejects_zero_generation_and_context_limits() {
        for option in ["--max-tokens", "--max-context-tokens"] {
            assert!(
                Args::try_parse_from(["qwen", "serve", "-m", "model.gguf", option, "0"]).is_err()
            );
        }
    }

    #[test]
    fn serve_preserves_whether_max_tokens_was_explicit() {
        let (_, invocation) = parse(&["qwen", "serve", "-m", "model.gguf"]);
        let Invocation::Serve(defaults) = invocation else {
            panic!("expected serve invocation")
        };
        assert_eq!(defaults.max_tokens, None);

        let (_, invocation) = parse(&["qwen", "serve", "-m", "model.gguf", "--max-tokens", "2048"]);
        let Invocation::Serve(explicit) = invocation else {
            panic!("expected serve invocation")
        };
        assert_eq!(explicit.max_tokens, Some(2048));
    }

    #[test]
    fn serve_snapshot_cache_defaults_to_auto_with_service_policy() {
        let serve = |extra: &[&str]| {
            let mut argv = vec!["qwen", "serve", "-m", "model.gguf"];
            argv.extend_from_slice(extra);
            let Invocation::Serve(serve) = parse(&argv).1 else {
                panic!("expected serve invocation")
            };
            serve
        };
        let defaults = serve(&[]);
        assert_eq!(defaults.snapshot_cache_mib, None);
        assert_eq!(defaults.snapshot_policy, SnapshotPolicyConfig::default());
        use crate::open_responses::items::TemplateStyle;
        assert_eq!(defaults.template_style, TemplateStyle::House);
        assert_eq!(
            serve(&["--template-style", "upstream"]).template_style,
            TemplateStyle::Upstream
        );
        assert!(parse_template_style("vendor").is_err());
        assert_eq!(
            serve(&["--snapshot-cache-mib", "auto"]).snapshot_cache_mib,
            None
        );
        assert_eq!(
            serve(&["--snapshot-cache-mib", "0"]).snapshot_cache_mib,
            Some(0)
        );
        let tuned = serve(&[
            "--snapshot-cache-mib",
            "2048",
            "--snapshot-idle-ttl-secs",
            "0",
            "--snapshot-max-age-secs",
            "60",
            "--snapshot-half-life-secs",
            "0",
        ]);
        assert_eq!(tuned.snapshot_cache_mib, Some(2048));
        assert_eq!(
            tuned.snapshot_policy,
            SnapshotPolicyConfig {
                half_life: Duration::ZERO,
                idle_ttl: Duration::ZERO,
                max_age: Duration::from_secs(60),
            }
        );
        assert!(
            Args::try_parse_from([
                "qwen",
                "serve",
                "-m",
                "m.gguf",
                "--snapshot-cache-mib",
                "big"
            ])
            .is_err()
        );
        assert!(parse_snapshot_cache_mib("Auto").is_err());
        assert!(parse_snapshot_cache_mib("-1").is_err());
    }

    #[test]
    fn serve_durable_snapshots_default_on_with_auto_budget() {
        use crate::serve::durable::{DEFAULT_MIN_TOKENS, DurableDir, DurableSnapshotConfig};
        let serve = |extra: &[&str]| {
            let mut argv = vec!["qwen", "serve", "-m", "model.gguf"];
            argv.extend_from_slice(extra);
            let Invocation::Serve(serve) = parse(&argv).1 else {
                panic!("expected serve invocation")
            };
            serve.durable
        };
        assert_eq!(
            serve(&[]),
            DurableSnapshotConfig {
                dir: DurableDir::Default,
                max_mib: None,
                min_tokens: DEFAULT_MIN_TOKENS,
                shutdown_secs: 30,
                idle_publish_secs: 30,
            }
        );
        assert_eq!(DEFAULT_MIN_TOKENS, 1024);
        assert_eq!(
            serve(&["--durable-snapshot-dir", "off"]).dir,
            DurableDir::Off
        );
        let tuned = serve(&[
            "--durable-snapshot-dir",
            "/tmp/warm",
            "--durable-snapshot-max-mib",
            "4096",
            "--durable-snapshot-min-tokens",
            "0",
            "--durable-idle-publish-secs",
            "0",
            "--durable-shutdown-secs",
            "90",
        ]);
        assert_eq!(tuned.dir, DurableDir::Path("/tmp/warm".into()));
        assert_eq!(tuned.max_mib, Some(4096));
        assert_eq!(tuned.min_tokens, 0);
        assert_eq!((tuned.idle_publish_secs, tuned.shutdown_secs), (0, 90));
        assert_eq!(serve(&["--durable-snapshot-max-mib", "auto"]).max_mib, None);
        for bad in [
            &["--durable-snapshot-max-mib", "lots"][..],
            &["--durable-snapshot-dir", ""],
            &["--durable-snapshot-min-tokens", "-1"],
        ] {
            let mut argv = vec!["qwen", "serve", "-m", "m.gguf"];
            argv.extend_from_slice(bad);
            assert!(Args::try_parse_from(argv).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn run_user_is_closed_and_does_not_mutate_legacy_inputs() {
        let (args, invocation) = parse(&[
            "qwen",
            "run",
            "-m",
            "model.gguf",
            "--system",
            "Be exact",
            "--user",
            "Hello",
        ]);
        assert_eq!(args.model.as_deref(), Some(Path::new("model.gguf")));
        assert!(args.prompt.is_none());
        assert!(args.prompt_file.is_none());
        assert!(args.messages.is_none());
        assert!(args.requests_jsonl.is_none());
        let Invocation::Run(run) = invocation else {
            panic!("expected run invocation");
        };
        assert!(matches!(
            run.input,
            RunInput::User {
                system: Some(ref system),
                user: TextSource::Inline(ref user),
            } if system == "Be exact" && user == "Hello"
        ));
        assert_eq!(run.reasoning_effort, None);
    }

    #[test]
    fn run_passes_reasoning_levels_through_for_family_binding() {
        for value in ["low", "medium", "high", "xhigh", "max", "none"] {
            let (_, invocation) = parse(&[
                "qwen",
                "run",
                "-m",
                "model.gguf",
                "--user",
                "hi",
                "--reasoning-effort",
                value,
            ]);
            let Invocation::Run(run) = invocation else {
                panic!("expected run");
            };
            assert_eq!(run.reasoning_effort.as_deref(), Some(value));
        }
    }

    #[test]
    fn run_overlays_only_explicit_generation_values() {
        let (defaults, _) = parse(&["qwen", "run", "-m", "model.gguf", "--user", "Hello"]);
        assert_eq!(defaults.tokens, 64);
        assert_eq!(defaults.temperature, 0.0);
        assert_eq!(defaults.seed, 42);

        let (overridden, _) = parse(&[
            "qwen",
            "run",
            "-m",
            "model.gguf",
            "--user",
            "Hello",
            "--max-tokens",
            "512",
            "--temp",
            "0.7",
            "--seed",
            "7",
        ]);
        assert_eq!(overridden.tokens, 512);
        assert_eq!(overridden.temperature, 0.7);
        assert_eq!(overridden.seed, 7);
    }

    #[test]
    fn run_prompt_lookup_reaches_existing_policy_without_overriding_sampling() {
        for input in ["--user", "--raw-prompt", "--messages"] {
            let (args, _) = parse(&[
                "qwen",
                "run",
                "-m",
                "model.gguf",
                input,
                "input",
                "--prompt-lookup",
            ]);
            assert!(args.prompt_lookup);
        }
        let (args, _) = parse(&[
            "qwen",
            "run",
            "-m",
            "model.gguf",
            "--user",
            "hi",
            "--prompt-lookup",
            "--temp",
            "0.7",
        ]);
        assert_eq!(args.temperature, 0.7);
        assert!(
            crate::validate_sampling_decode_policy(
                crate::cli_sampling_config(&args).unwrap(),
                args.prompt_lookup,
            )
            .is_err()
        );
        assert!(
            Args::try_parse_from([
                "qwen",
                "run",
                "-m",
                "model.gguf",
                "--user",
                "hi",
                "--prompt-lookup",
                "--drafter",
                "draft.gguf",
            ])
            .is_err()
        );
        assert!(
            !parse(&["qwen", "run", "-m", "model.gguf", "--user", "hi"])
                .0
                .prompt_lookup
        );
    }

    #[test]
    fn run_nested_matches_do_not_invent_legacy_explicit_options() {
        let matches = Args::command()
            .try_get_matches_from([
                "qwen",
                "run",
                "-m",
                "model.gguf",
                "--user",
                "Hello",
                "--max-tokens",
                "512",
            ])
            .unwrap();
        let (_, run_matches) = matches.subcommand().expect("run subcommand matches");
        let explicit = super::super::ExplicitCliOptions::from_matches(run_matches);
        assert_eq!(
            explicit,
            super::super::Args::parse_with_explicit([
                "qwen",
                "-m",
                "model.gguf",
                "--prompt",
                "x",
                "-n",
                "512"
            ])
            .1
        );
    }

    #[test]
    fn run_rejects_ambiguous_or_unsupported_input_shapes() {
        for argv in [
            vec!["qwen", "run", "-m", "model.gguf"],
            vec!["qwen", "run", "-m", "model.gguf", "Hello"],
            vec![
                "qwen",
                "run",
                "-m",
                "model.gguf",
                "--user",
                "Hello",
                "--messages",
                "messages.json",
            ],
            vec![
                "qwen",
                "run",
                "-m",
                "model.gguf",
                "--raw-prompt",
                "raw",
                "--no-thinking",
            ],
            vec![
                "qwen",
                "run",
                "-m",
                "model.gguf",
                "--raw-prompt",
                "raw",
                "--reasoning-effort",
                "low",
            ],
            vec![
                "qwen",
                "run",
                "-m",
                "model.gguf",
                "--user",
                "Hello",
                "--no-thinking",
                "--reasoning-effort",
                "medium",
            ],
            vec![
                "qwen",
                "run",
                "-m",
                "model.gguf",
                "--messages",
                "messages.json",
                "--system",
                "system",
            ],
        ] {
            assert!(
                Args::try_parse_from(&argv).is_err(),
                "unexpectedly accepted {argv:?}"
            );
        }
    }

    #[test]
    fn legacy_messages_dash_remains_legacy_and_unacquired() {
        let (args, invocation) = parse(&["qwen", "-m", "model.gguf", "--messages", "-"]);
        assert!(matches!(invocation, Invocation::Legacy));
        assert_eq!(args.messages.as_deref(), Some(Path::new("-")));
        assert!(args.prepared_prompt.is_none());
    }

    #[test]
    fn modern_raw_prompt_remains_distinct_from_legacy_state() {
        let (args, invocation) =
            parse(&["qwen", "run", "-m", "model.gguf", "--raw-prompt", "<raw>"]);
        assert!(args.prompt.is_none());
        assert!(matches!(
            invocation,
            Invocation::Run(RunInvocation {
                input: RunInput::RawPrompt(ref prompt),
                ..
            }) if prompt == "<raw>"
        ));
    }

    #[test]
    fn short_help_is_progressive_and_long_help_retains_legacy_flags() {
        let mut short = Vec::new();
        Args::command().write_help(&mut short).unwrap();
        let short = String::from_utf8(short).unwrap();
        assert!(short.contains("run"));
        assert!(short.contains("qwen run -m MODEL --user"));
        assert!(short.contains("--no-thinking controls model prompt rendering"));
        assert!(short.contains("CLI diagnostic suppression is not currently available"));
        assert!(short.contains("For resident JSONL batching and expanded legacy/research help"));
        assert!(short.contains("cannot be combined with qwen run"));
        assert!(!short.contains("--requests-jsonl"));
        assert!(!short.contains("--sampling-attribution"));

        let mut long = Vec::new();
        Args::command().write_long_help(&mut long).unwrap();
        let long = String::from_utf8(long).unwrap();
        assert!(long.contains("--requests-jsonl"));
        assert!(long.contains("--sampling-attribution"));
        assert!(long.contains("Legacy/research examples (flat"));
        assert!(long.contains("qwen -m MODEL --prompt '<raw model input>'"));
        assert!(long.contains("qwen -m MODEL --requests-jsonl requests.jsonl"));
        assert!(long.contains("CLI diagnostic suppression is not currently available"));
    }
}
