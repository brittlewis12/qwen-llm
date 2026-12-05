//! Qwen3.8 Flash-Next single-turn path and profiles.

use super::*;

#[path = "qwen4exp/dflash.rs"]
mod dflash;

/// Keep the serial token lifecycle (publish, stop, then consume) while the GPU
/// owns feedback. A setup decline is eligible for CPU fallback before any draw
/// or model transition. Failures after submission are surfaced, never replayed.
pub(crate) fn try_generate_qwen4exp_gpu(
    runner: &mut qwen_llm::qwen4exp_runtime::Qwen4ExpTextRunner<'_, '_, '_>,
    max_tokens: usize,
    stop_tokens: &[i32],
    sampler: &mut Sampler,
    mut on_token: impl FnMut(i32) -> Result<()>,
) -> Result<
    Option<(
        GenerationResult,
        qwen_llm::qwen4exp_text_session::Qwen4ExpGpuDecodeStats,
    )>,
> {
    // Measured first-use import/registration costs about 0.23 s, versus about
    // 2 ms saved per token. Keep short cold requests on the host; warm owners
    // amortize setup across every subsequent request, including short tails.
    if !runner.gpu_token_loop_enabled() || (!runner.gpu_token_loop_warm() && max_tokens < 128) {
        return Ok(None);
    }
    ensure!(max_tokens > 0, "max_tokens must be >= 1");
    shutdown::checkpoint()?;
    let draws = sampler.draws();
    let mut tokens = Vec::with_capacity(max_tokens);
    let mut callback_error = None;
    let result = runner.generate_gpu_tokens(sampler, max_tokens, stop_tokens, |token| {
        tokens.push(token);
        let result = (|| {
            shutdown::checkpoint()?;
            on_token(token)?;
            shutdown::checkpoint()
        })();
        match result {
            Ok(()) => true,
            Err(error) => {
                callback_error = Some(error);
                false
            }
        }
    });
    if let Some(error) = callback_error {
        return Err(error);
    }
    let stats = match result {
        Ok(stats) => stats,
        Err(error) if !runner.is_poisoned() && tokens.is_empty() && sampler.draws() == draws => {
            tracing::info!(target:"qwen_diag","Flash-Next GPU loop declined before generation: {error}");
            return Ok(None);
        }
        Err(error) => return Err(error.into()),
    };
    if stats.stopped_on_eos {
        tokens.push(
            stats
                .terminal_token
                .context("GPU EOS result omitted token")?,
        );
    }
    ensure!(
        tokens.len() == stats.sampled_tokens,
        "GPU token accounting disagrees"
    );
    tracing::debug!(target:"qwen_diag","Flash-Next GPU loop: sampler_version={} stats={stats:?}",sampler.algorithm_version());
    Ok(Some((
        GenerationResult {
            tokens,
            wall_ms: stats.wall_ms,
            first_token_selection_ms: stats.first_token_selection_ms,
            first_token_ready_ms: stats.first_token_ready_ms,
            first_token_callback_ms: stats.first_token_callback_ms,
            transitions: stats.forwarded_tokens,
            transition_ms: stats.transition_ms,
            first_transition_ms: stats.first_transition_ms,
            stop_reason: if stats.stopped_on_eos {
                StopReason::Eos
            } else {
                StopReason::TokenLimit
            },
        },
        stats,
    )))
}

fn request_stats_preparation_ms(initial_ms: f64, packed_capacity_validation_ms: f64) -> f64 {
    initial_ms + packed_capacity_validation_ms
}

fn request_stats_total_ms(
    encoding_ms: f64,
    preparation_ms: f64,
    prefill_start: Instant,
    generator_return: Instant,
    reported_pass: Option<(f64, Instant)>,
) -> f64 {
    encoding_ms
        + preparation_ms
        + flash_resident_execution_ms(prefill_start, generator_return, reported_pass)
}

fn flash_resident_execution_ms(
    prefill_start: Instant,
    generator_return: Instant,
    reported_pass: Option<(f64, Instant)>,
) -> f64 {
    match reported_pass {
        Some((reported_prefill_ms, generation_start)) => {
            reported_prefill_ms
                + generator_return
                    .duration_since(generation_start)
                    .as_secs_f64()
                    * 1e3
        }
        None => generator_return.duration_since(prefill_start).as_secs_f64() * 1e3,
    }
}

pub(crate) const QWEN4EXP_LAYER_PROFILE_ENV: &str = "QWEN4EXP_LAYER_PROFILE";

pub(crate) const QWEN4EXP_PACKED_PREFILL_PROFILE_ENV: &str = "QWEN4EXP_PACKED_PREFILL_PROFILE";

pub(crate) const QWEN4EXP_PACKED_SELECTED_QSA_ENV: &str = "QWEN4EXP_PACKED_SELECTED_QSA";

pub(crate) const QWEN4EXP_FULL_SHARD_PREFETCH_ENV: &str = "QWEN4EXP_FULL_SHARD_PREFETCH";
// Decode options (`QWEN4EXP_GUARDED_TOPK` / `QWEN4EXP_HC_UP_MIX`) live in
// `family_options`, shared with serve and qwen-bench.

pub(crate) const QWEN4EXP_MAX_STOP_TOKENS: usize = 256;

pub(crate) use prompt_template::Qwen4PromptCapabilityFailure as Qwen4ExpPromptCapabilityFailure;

pub(crate) fn qwen4exp_prompt_capability_failure(
    family: ModelFamily,
    gguf: &GgufFile,
) -> Option<Qwen4ExpPromptCapabilityFailure> {
    prompt_template::qwen4_prompt_capability_failure(family, gguf)
}

/// The engine refuses packed prefill (and batched decode) for files whose
/// token embedding is IQ4_NL (`qwen4exp_packed_prefill`); such a file
/// prefills on the serial path, token by token. The decision reads the header
/// the same way the refusal does, and never tries packed first.
pub(crate) fn qwen4exp_packed_prefill_refused(gguf: &GgufFile) -> bool {
    gguf.tensors
        .iter()
        .find(|tensor| tensor.name == "token_embd.weight")
        .is_some_and(|tensor| tensor.dtype == qwen_llm::tensor::GgmlType::IQ4_NL)
}

/// Admission for `run`, `serve` and `qwen info` chat: open for the qualified
/// Qwen4 release only. Lens keeps [`qwen4exp_prompt_capability_failure`].
pub(crate) fn qwen4exp_chat_admission_failure(
    family: ModelFamily,
    gguf: &GgufFile,
) -> Option<Qwen4ExpPromptCapabilityFailure> {
    prompt_template::qwen4_chat_admission_failure(family, gguf)
}

pub(crate) fn classify_qwen4exp_prompt_capability(
    family: ModelFamily,
    facts: &prompt_template::QwenHeaderFacts<'_>,
) -> Option<Qwen4ExpPromptCapabilityFailure> {
    if family != ModelFamily::Qwen4Exp {
        return Some(Qwen4ExpPromptCapabilityFailure::Architecture);
    }
    prompt_template::qwen_tokenizer_gate(facts)
        .err()
        .map(Qwen4ExpPromptCapabilityFailure::Tokenizer)
}

pub(crate) fn validate_qwen4exp_generation_mode(
    args: &Args,
    explicit: ExplicitCliOptions,
) -> Result<()> {
    admission::FLASH_NEXT_SINGLE_TURN.admit(&admission::supplied(args, explicit))?;
    ensure!(
        has_single_turn_input(args),
        "Qwen3.8-Flash-Next generation requires --prompt, --prompt-file, --messages, or `qwen run --user`"
    );
    ensure!(
        args.prepared_prompt.is_some() || args.messages.is_none(),
        "Qwen3.8-Flash-Next legacy --messages rendering is not supported; use `qwen run --messages`"
    );
    Ok(())
}

const QWEN4_ENDOFTEXT_TOKEN_ID: usize = 248_044;
const QWEN4_CONTROL_TOKEN_TYPE: i64 = 3;

/// Load the stop-token set for a `qwen4exp` GGUF at the family boundary.
///
/// Qwen4 (`tokenizer.ggml.pre = "qwen4"`) stops on both `<|im_end|>` (declared
/// in `eos_token_id`) and `<|endoftext|>` (token 248044 when present as a
/// control token), matching its generation config. Flash-Next (`pre = "qwen35"`)
/// keeps the producer-declared `stop_token_ids()` set unchanged.
pub(crate) fn qwen4exp_stop_token_ids(gguf: &GgufFile) -> Result<Vec<i32>> {
    let mut stop_tokens = gguf
        .stop_token_ids()
        .context("load producer-declared Qwen3.8-Flash-Next stop tokens")?;
    if gguf.get_str("tokenizer.ggml.pre") == Some("qwen4") {
        let tokens = gguf
            .get_string_array_full("tokenizer.ggml.tokens")
            .context("read tokenizer.ggml.tokens for Qwen4 stop tokens")?;
        let token_types = gguf
            .get_i64_array("tokenizer.ggml.token_type")
            .context("read tokenizer.ggml.token_type for Qwen4 stop tokens")?;
        if let (Some(tokens), Some(token_types)) = (tokens, token_types)
            && tokens.get(QWEN4_ENDOFTEXT_TOKEN_ID) == Some(&"<|endoftext|>")
            && token_types.get(QWEN4_ENDOFTEXT_TOKEN_ID) == Some(&QWEN4_CONTROL_TOKEN_TYPE)
        {
            let eot = QWEN4_ENDOFTEXT_TOKEN_ID as i32;
            if !stop_tokens.contains(&eot) {
                stop_tokens.push(eot);
            }
        }
    }
    Ok(stop_tokens)
}

pub(crate) fn validate_qwen4exp_stop_tokens(stop_tokens: &[i32], vocab_size: u32) -> Result<()> {
    ensure!(
        !stop_tokens.is_empty(),
        "Qwen3.8-Flash-Next producer must declare at least one stop token"
    );
    ensure!(
        stop_tokens.len() <= QWEN4EXP_MAX_STOP_TOKENS,
        "Qwen3.8-Flash-Next producer declares {} stop tokens, above the supported maximum {QWEN4EXP_MAX_STOP_TOKENS}",
        stop_tokens.len()
    );
    for &token in stop_tokens {
        checked_token_id(token, vocab_size, "stop")?;
    }
    Ok(())
}

#[derive(Default)]
pub(crate) struct Qwen4ExpTimingTotals {
    pub(crate) forwards: usize,
    pub(crate) encode_cpu_ms: f64,
    pub(crate) completion_wait_ms: f64,
    pub(crate) gpu_ms: f64,
    pub(crate) gpu_samples: usize,
    pub(crate) total_wall_ms: f64,
}

impl Qwen4ExpTimingTotals {
    pub(crate) fn record_gpu_loop(
        &mut self,
        stats: qwen_llm::qwen4exp_text_session::Qwen4ExpGpuDecodeStats,
    ) {
        // This counter represents command coverage (packed prefill already uses
        // that convention), including the initial sampling-only command.
        self.forwards += stats.sampled_tokens;
        self.gpu_samples += stats.sampled_tokens;
        self.encode_cpu_ms += stats.encode_cpu_ms;
        self.completion_wait_ms += stats.completion_wait_ms;
        self.gpu_ms += stats.gpu_ms;
        self.total_wall_ms += stats.wall_ms;
    }
    pub(crate) fn record(&mut self, timing: Qwen4ExpTokenTiming) {
        self.forwards += 1;
        self.encode_cpu_ms += timing.encode_cpu_ms;
        self.completion_wait_ms += timing.completion_wait_ms;
        self.total_wall_ms += timing.total_wall_ms;
        if let Some(gpu_ms) = timing.gpu_ms {
            self.gpu_ms += gpu_ms;
            self.gpu_samples += 1;
        }
    }

    pub(crate) fn record_prefill(&mut self, timing: Qwen4ExpPrefillTiming) {
        self.forwards += timing.command_count;
        self.encode_cpu_ms += timing.encode_cpu_ms;
        self.completion_wait_ms += timing.completion_wait_ms;
        self.total_wall_ms += timing.total_wall_ms;
        self.gpu_ms += timing.gpu_ms;
        self.gpu_samples += timing.gpu_samples;
    }

    pub(crate) fn outside_gpu_ms(&self) -> Option<f64> {
        self.complete_gpu_ms()
            .map(|gpu_ms| (self.total_wall_ms - gpu_ms).max(0.0))
    }

    pub(crate) fn complete_gpu_ms(&self) -> Option<f64> {
        (self.gpu_samples == self.forwards).then_some(self.gpu_ms)
    }
}

pub(crate) fn emit_qwen4exp_layer_profile(profile: &Qwen4ExpLayerProfile) {
    let mut gdn_ms = 0.0;
    let mut gdn_layers = 0;
    let mut qsa_ms = 0.0;
    let mut qsa_layers = 0;
    for stage in &profile.stages {
        let (name, layer, mixer) = match stage.stage {
            Qwen4ExpLayerStage::LayersZeroOne => ("layers_zero_one", None, "bootstrap"),
            Qwen4ExpLayerStage::PostPle { layer, mixer } => match mixer {
                qwen_llm::qwen4exp::MixerKind::GatedDeltaNet => {
                    gdn_ms += stage.gpu_ms;
                    gdn_layers += 1;
                    ("post_ple", Some(layer), "gdn")
                }
                qwen_llm::qwen4exp::MixerKind::QwenSparseAttention => {
                    qsa_ms += stage.gpu_ms;
                    qsa_layers += 1;
                    ("post_ple", Some(layer), "qsa")
                }
            },
            Qwen4ExpLayerStage::Tail => ("tail", None, "final_hc_logits"),
        };
        eprintln!(
            "qwen4exp layer_profile_stage: position={} stage={} layer={layer:?} mixer={} gpu_ms={:.3} fraction={:.6} ticks={}",
            profile.token.position,
            name,
            mixer,
            stage.gpu_ms,
            stage.fraction_of_gpu,
            stage.duration_ticks,
        );
    }
    eprintln!(
        "qwen4exp layer_profile: position={} command_gpu_ms={:.3} sampled_span_ticks={} encoder_boundary_ms={:.3} gdn_layers={} gdn_ms={:.3} qsa_layers={} qsa_ms={:.3}",
        profile.token.position,
        profile.token.gpu_ms.unwrap_or(0.0),
        profile.sampled_span_ticks,
        profile.encoder_boundary_ms,
        gdn_layers,
        gdn_ms,
        qsa_layers,
        qsa_ms,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_qwen4exp_packed_profile(
    outcome: &Qwen4ExpPackedProfileOutcome,
    first: Qwen4ExpPrefillTiming,
    warm: Qwen4ExpPrefillTiming,
    first_copy_ms: f64,
    warm_copy_ms: f64,
    profiled_copy_ms: f64,
    first_reset_ms: f64,
    warm_reset_ms: f64,
    packet_ms: f64,
) {
    for (pass, timing, copy_ms, reset_ms) in [
        ("first", first, first_copy_ms, Some(first_reset_ms)),
        ("warm", warm, warm_copy_ms, Some(warm_reset_ms)),
    ] {
        eprintln!(
            "qwen4exp packed_profile_pass: pass={pass} tokens={} commands={} encode_cpu_ms={:.3} completion_wait_ms={:.3} gpu_ms={:?} gpu_samples={}/{} outside_gpu_ms={:?} runtime_wall_ms={:.3} logits_copy_ms={copy_ms:.3} reset_ms={reset_ms:?}",
            timing.token_count,
            timing.command_count,
            timing.encode_cpu_ms,
            timing.completion_wait_ms,
            timing.complete_gpu_ms(),
            timing.gpu_samples,
            timing.command_count,
            timing.outside_gpu_ms(),
            timing.total_wall_ms,
        );
    }
    let observer_gpu_ratio = warm
        .complete_gpu_ms()
        .zip(outcome.token.gpu_ms)
        .map(|(baseline, profiled)| profiled / baseline);
    let observer_wall_ratio = outcome.token.total_wall_ms / warm.total_wall_ms;
    let observer_gpu_accepted =
        observer_gpu_ratio.is_some_and(|ratio| (0.985..=1.015).contains(&ratio));
    let observer_wall_accepted = (0.98..=1.02).contains(&observer_wall_ratio);
    let observer_accepted = observer_gpu_accepted && observer_wall_accepted;
    eprintln!(
        "qwen4exp packed_profile: sampling={} sampling_fallback={:?} position={} command_gpu_ms={:?} runtime_wall_ms={:.3} encode_cpu_ms={:.3} preflight_ms={:.3} stage_inputs_ms={:.3} graph_encode_ms={:.3} encode_unattributed_ms={:.3} commit_return_ms={:.3} root_wait_ms={:.3} child_publication_ms={:.3} root_publish_ms={:.3} release_total_ms={:.3} observer_gpu_ratio={observer_gpu_ratio:?} observer_wall_ratio={observer_wall_ratio:.6} observer_accepted={observer_accepted} logits_copy_ms={profiled_copy_ms:.3} packet_ms={packet_ms:.3}",
        outcome.sampling.as_str(),
        outcome.sampling_fallback.as_deref(),
        outcome.token.position,
        outcome.token.gpu_ms,
        outcome.token.total_wall_ms,
        outcome.token.encode_cpu_ms,
        outcome.encode.preflight_ms,
        outcome.encode.stage_inputs_ms,
        outcome.encode.graph_encode_ms,
        outcome.encode.unattributed_ms,
        outcome.command.commit_return_ms,
        outcome.command.root_wait_ms,
        outcome.command.child_publication_ms,
        outcome.command.root_publish_ms,
        outcome.command.release_total_ms,
    );
    if !observer_accepted {
        eprintln!(
            "qwen4exp packed_profile_warning: observer acceptance failed; gpu_ratio={observer_gpu_ratio:?} wall_ratio={observer_wall_ratio:.6}"
        );
    }
}

pub(crate) fn emit_qwen4exp_packed_timestamp_profile(profile: &Qwen4ExpPackedPrefillProfile) {
    let coarse_gpu_ms = profile
        .stages
        .iter()
        .filter(|stage| stage.label.scope == Qwen4ExpPackedProfileScope::Coarse)
        .map(|stage| stage.gpu_ms)
        .sum::<f64>();
    let raw_accepted = (0.995..=1.005).contains(&profile.raw_coverage_assuming_ns);
    eprintln!(
        "qwen4exp packed_profile_timestamps: sampling={} sample_count={} sampled_span_ticks={} raw_span_ms_assuming_ns={:.3} raw_coverage_assuming_ns={:.6} raw_accepted={raw_accepted} coarse_gpu_ms={coarse_gpu_ms:.3}",
        profile.sampling.as_str(),
        profile.sample_count,
        profile.sampled_span_ticks,
        profile.raw_span_ms_assuming_ns,
        profile.raw_coverage_assuming_ns,
    );
    if !raw_accepted {
        eprintln!(
            "qwen4exp packed_profile_warning: raw timestamp coverage failed; coverage={:.6}",
            profile.raw_coverage_assuming_ns,
        );
    }
    if profile.sampling == Qwen4ExpPackedProfileSampling::EncoderStage {
        for parent in profile.stages.iter().filter(|stage| {
            (stage.label.scope == Qwen4ExpPackedProfileScope::Coarse
                && stage.label.name == "post_ple_layer")
                || (stage.label.scope == Qwen4ExpPackedProfileScope::Detail
                    && matches!(stage.label.name, "block.moe" | "moe.routing"))
        }) {
            emit_qwen4exp_packed_detail_residual(profile, parent);
        }
    }
    for stage in &profile.stages {
        let scope = stage.label.scope.as_str();
        eprintln!(
            "qwen4exp packed_profile_stage: scope={scope} depth={} name={} layer={:?} mixer={:?} samples={}..{} ticks={} gpu_ms={:.3} fraction={:.6}",
            stage.depth,
            stage.label.name,
            stage.label.layer,
            stage.label.mixer,
            stage.start_sample,
            stage.end_sample,
            stage.duration_ticks,
            stage.gpu_ms,
            stage.fraction_of_gpu,
        );
    }
}

pub(crate) fn emit_qwen4exp_packed_detail_residual(
    profile: &Qwen4ExpPackedPrefillProfile,
    parent: &Qwen4ExpPackedProfileStageTiming,
) {
    let details = profile
        .stages
        .iter()
        .filter(|stage| {
            stage.label.scope == Qwen4ExpPackedProfileScope::Detail
                && stage.depth == parent.depth + 1
                && stage.label.layer == parent.label.layer
                && stage.label.mixer == parent.label.mixer
                && stage.start_sample >= parent.start_sample
                && stage.end_sample <= parent.end_sample
        })
        .try_fold((0_u64, 0.0_f64), |(ticks, gpu_ms), stage| {
            ticks
                .checked_add(stage.duration_ticks)
                .map(|ticks| (ticks, gpu_ms + stage.gpu_ms))
        });
    match details {
        Some((0, _)) => {}
        Some((detail_ticks, detail_gpu_ms)) => {
            match parent.duration_ticks.checked_sub(detail_ticks) {
                Some(residual_ticks) => {
                    let residual_gpu_ms = parent.gpu_ms - detail_gpu_ms;
                    if parent.label.scope == Qwen4ExpPackedProfileScope::Coarse {
                        eprintln!(
                            "qwen4exp packed_profile_detail_residual: layer={:?} mixer={:?} coarse_ticks={} detail_ticks={detail_ticks} residual_ticks={residual_ticks} coarse_gpu_ms={:.3} detail_gpu_ms={detail_gpu_ms:.3} residual_gpu_ms={residual_gpu_ms:.3}",
                            parent.label.layer,
                            parent.label.mixer,
                            parent.duration_ticks,
                            parent.gpu_ms,
                        );
                    } else if parent.label.name == "block.moe" {
                        eprintln!(
                            "qwen4exp packed_profile_moe_residual: layer={:?} mixer={:?} parent_ticks={} detail_ticks={detail_ticks} residual_ticks={residual_ticks} parent_gpu_ms={:.3} detail_gpu_ms={detail_gpu_ms:.3} residual_gpu_ms={residual_gpu_ms:.3}",
                            parent.label.layer,
                            parent.label.mixer,
                            parent.duration_ticks,
                            parent.gpu_ms,
                        );
                    } else if parent.label.name == "moe.routing" {
                        eprintln!(
                            "qwen4exp packed_profile_routing_residual: layer={:?} mixer={:?} parent_ticks={} detail_ticks={detail_ticks} residual_ticks={residual_ticks} parent_gpu_ms={:.3} detail_gpu_ms={detail_gpu_ms:.3} residual_gpu_ms={residual_gpu_ms:.3}",
                            parent.label.layer,
                            parent.label.mixer,
                            parent.duration_ticks,
                            parent.gpu_ms,
                        );
                    } else {
                        eprintln!(
                            "qwen4exp packed_profile_warning: unsupported residual parent={} layer={:?} mixer={:?}",
                            parent.label.name, parent.label.layer, parent.label.mixer,
                        );
                    }
                }
                None => eprintln!(
                    "qwen4exp packed_profile_warning: detail ticks exceed parent ticks for parent={} layer={:?} mixer={:?}",
                    parent.label.name, parent.label.layer, parent.label.mixer,
                ),
            }
        }
        None => eprintln!(
            "qwen4exp packed_profile_warning: detail tick sum overflowed for parent={} layer={:?} mixer={:?}",
            parent.label.name, parent.label.layer, parent.label.mixer,
        ),
    }
}

pub(crate) fn qwen4exp_logits_bitwise_equal(left: &[f32], right: &[f32]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| left.to_bits() == right.to_bits())
}

pub(crate) fn qwen4exp_prefill_execution_mode(
    packed_profile_enabled: bool,
    layer_profile_enabled: bool,
    packed_fallback: bool,
    packed_tokens: usize,
    scalar_tail_commands: usize,
    contains_selection: bool,
) -> &'static str {
    if packed_profile_enabled {
        "packed_profile"
    } else if layer_profile_enabled {
        "scalar_profiled"
    } else if contains_selection {
        "packed_contains_selection"
    } else if packed_tokens != 0 && scalar_tail_commands != 0 {
        "packed_then_scalar"
    } else if packed_tokens != 0 {
        "packed_dense"
    } else if packed_fallback {
        "scalar_fallback"
    } else {
        "scalar"
    }
}

pub(crate) fn validate_qwen4exp_full_shard_prefetch_scope(
    enabled: bool,
    shard_count: usize,
) -> Result<()> {
    if !enabled {
        return Ok(());
    }
    ensure!(
        shard_count == 3,
        "{QWEN4EXP_FULL_SHARD_PREFETCH_ENV} requires the released three-shard asset, got {shard_count} shards"
    );
    Ok(())
}

pub(crate) fn validate_qwen4exp_full_shard_prefetch_report(
    expected_shards: usize,
    reported_shards: usize,
    prefetched_shards: usize,
    skipped_shards: usize,
    mapped_bytes: u64,
    bytes_returned: u64,
) -> Result<()> {
    ensure!(
        reported_shards == expected_shards,
        "Flash-Next full-shard prefetch reported {reported_shards} shards, expected {expected_shards}"
    );
    ensure!(
        prefetched_shards == expected_shards && skipped_shards == 0,
        "Flash-Next full-shard prefetch completed {prefetched_shards} of {expected_shards} shards and skipped {skipped_shards}"
    );
    ensure!(
        bytes_returned == mapped_bytes,
        "Flash-Next full-shard prefetch returned {bytes_returned} bytes for {mapped_bytes} mapped bytes"
    );
    Ok(())
}

pub(crate) fn run_qwen4exp_single_turn(
    model_path: &Path,
    gguf: &GgufFile,
    args: &Args,
    explicit: ExplicitCliOptions,
) -> Result<()> {
    validate_qwen4exp_generation_mode(args, explicit)?;
    let request_t0 = Instant::now();
    let sampling = qwen4exp_run_sampling_config(args)?;
    let (prompt, prompt_source, _) = prompt_text(args)?;
    let tokenizer_t0 = Instant::now();
    let tokenizer = Tokenizer::from_gguf(gguf).context("load Qwen3.8-Flash-Next tokenizer")?;
    let encode_t0 = Instant::now();
    let qwen4 = args
        .prepared_prompt
        .as_ref()
        .and_then(|prepared| prepared.qwen4.as_ref());
    let prompt_ids = match qwen4 {
        Some(qwen4) => crate::qwen4_run::prompt_ids(qwen4, &tokenizer)?,
        None => tokenizer
            .encode(&prompt, prompt_add_special_tokens(args, prompt_source))
            .context("tokenize Qwen3.8-Flash-Next prompt")?,
    };
    if let Some(qwen4) = qwen4 {
        eprintln!(
            "{} prompt_tokens={} prompt_sha256={}",
            crate::qwen4_run::banner(gguf, qwen4.effort),
            prompt_ids.len(),
            crate::token_ids_sha256_i32le(&prompt_ids),
        );
    }
    let encode_ms = encode_t0.elapsed().as_secs_f64() * 1e3;
    let tokenizer_ms = tokenizer_t0.elapsed().as_secs_f64() * 1e3;
    let preparation_t0 = Instant::now();
    let required_forwards =
        required_forwards("Qwen3.8-Flash-Next", prompt_ids.len(), args.tokens, None)?;
    let config =
        Qwen4ExpConfig::from_gguf(gguf).context("bind Qwen3.8-Flash-Next request geometry")?;
    config
        .validate_artifact()
        .context("validate Qwen4 artifact contract")?;
    ensure!(
        tokenizer.n_vocab() == config.vocab_size,
        "Qwen3.8-Flash-Next tokenizer vocabulary {} differs from model vocabulary {}",
        tokenizer.n_vocab(),
        config.vocab_size
    );
    let logical_forward_limit = args.max_context_tokens.unwrap_or(required_forwards);
    ensure!(
        logical_forward_limit >= required_forwards,
        "Qwen3.8-Flash-Next request requires {required_forwards} forwards, beyond --max-context-tokens {logical_forward_limit}"
    );
    let capacity = Qwen4ExpSessionCapacity::for_forward_limit(&config, logical_forward_limit)
        .context("derive Qwen3.8-Flash-Next request-shaped session capacity")?;
    let vocab_size = tokenizer.n_vocab();
    let prompt_tokens = prompt_ids
        .iter()
        .enumerate()
        .map(|(index, &token)| checked_token_id(token, vocab_size, &format!("prompt[{index}]")))
        .collect::<Result<Vec<_>>>()?;
    let stop_tokens = qwen4exp_stop_token_ids(gguf)?;
    validate_qwen4exp_stop_tokens(&stop_tokens, vocab_size)?;
    let decode_options = qwen4exp_decode_options_for(gguf)?;
    let layer_profile_enabled = qwen_llm::env_flag::read_default_off(QWEN4EXP_LAYER_PROFILE_ENV);
    let packed_profile_enabled =
        qwen_llm::env_flag::read_default_off(QWEN4EXP_PACKED_PREFILL_PROFILE_ENV);
    let full_shard_prefetch_enabled =
        qwen_llm::env_flag::read_default_off(QWEN4EXP_FULL_SHARD_PREFETCH_ENV);
    dflash::validate_profiles(
        args.drafter.is_some(),
        layer_profile_enabled,
        packed_profile_enabled,
    )?;
    ensure!(
        !layer_profile_enabled || !packed_profile_enabled,
        "{QWEN4EXP_LAYER_PROFILE_ENV} and {QWEN4EXP_PACKED_PREFILL_PROFILE_ENV} are mutually exclusive"
    );
    ensure!(
        !packed_profile_enabled || prompt_tokens.len() >= 2,
        "{QWEN4EXP_PACKED_PREFILL_PROFILE_ENV} requires at least two prompt tokens"
    );
    validate_qwen4exp_full_shard_prefetch_scope(full_shard_prefetch_enabled, gguf.shard_count())?;
    let drafter = crate::drafter_policy::PreparedDrafter::prepare_for_target(
        args.drafter.as_deref(),
        qwen_llm::loader::DFlashTargetShape {
            hidden_size: config.hidden_size,
            vocab_size: config.vocab_size,
            n_layer: config.layer_count,
        },
        Some(ModelFamily::Qwen4Exp),
        crate::drafter_policy::Lane::CliSingleTurn,
    )?;
    let draft_plan = drafter
        .as_ref()
        .map(|prepared| {
            dflash::RequestPlan::new(
                &prepared.bound_head()?,
                prompt_tokens.len(),
                args.tokens,
                logical_forward_limit,
                sampling.temperature,
                &config,
                capacity,
            )
        })
        .transpose()?;
    let serial_prefill_only = qwen4exp_packed_prefill_refused(gguf);
    let packed_prefill_requested = !layer_profile_enabled
        && !serial_prefill_only
        && (packed_profile_enabled || prompt_tokens.len() > 1);
    let mut preparation_ms = preparation_t0.elapsed().as_secs_f64() * 1e3;
    let prefill_request = if draft_plan.is_some() {
        "dflash_capture"
    } else if packed_profile_enabled {
        "packed_profile"
    } else if packed_prefill_requested {
        "packed"
    } else if layer_profile_enabled {
        "scalar_profiled"
    } else {
        "scalar"
    };

    eprintln!(
        "qwen4exp: loading {} for text generation; prompt_tokens={} max_generated_tokens={} forward_limit={} qsa_physical_capacity={} prefill_request={prefill_request}",
        model_path.display(),
        prompt_tokens.len(),
        args.tokens,
        capacity.forward_limit(),
        capacity.qsa_physical_capacity(),
    );
    if full_shard_prefetch_enabled {
        // This explicit whole-file operation includes the 28.8 GB CPU PLE
        // region; it is neither an automatic policy nor a range-prefetch seam.
        let feature_t0 = Instant::now();
        let process_before = PidSnapshot::now().ok();
        let prefetch_config = LoadedModelConfig {
            prefetch_policy: PrefetchPolicy::Always,
            ..LoadedModelConfig::default()
        };
        let report = prefetch_opened_gguf(gguf, &prefetch_config);
        let process_delta = process_before
            .zip(PidSnapshot::now().ok())
            .map(|(before, after)| PidDelta::between(before, after));
        let mapped_bytes = u64::try_from(gguf.total_mapped_len())
            .context("Flash-Next mapped byte count exceeds u64")?;
        let bytes_returned = report.bytes_returned_total();
        let feature_wall_ms = feature_t0.elapsed().as_secs_f64() * 1e3;
        for (index, shard) in report.shards.iter().enumerate() {
            eprintln!(
                "qwen4exp full_shard_prefetch_shard: schema=1 index={index} path={:?} bytes_returned={} wall_ms={:.3} skipped={} reason={:?}",
                shard.path,
                shard.bytes_returned,
                shard.wall.as_secs_f64() * 1e3,
                shard.skipped,
                shard.skipped_reason.as_deref(),
            );
        }
        eprintln!(
            "qwen4exp full_shard_prefetch: schema=1 policy=always shards_reported={} shards_prefetched={} shards_skipped={} mapped_bytes={mapped_bytes} bytes_returned={bytes_returned} report_wall_ms={:.3} feature_wall_ms={feature_wall_ms:.3} physical_read_bytes={}",
            report.shards.len(),
            report.shards_prefetched(),
            report.shards_skipped(),
            report.total_wall.as_secs_f64() * 1e3,
            process_delta
                .map(|delta| delta.diskio_bytesread.to_string())
                .unwrap_or_else(|| "unavailable".to_string()),
        );
        validate_qwen4exp_full_shard_prefetch_report(
            gguf.shard_count(),
            report.shards.len(),
            report.shards_prefetched(),
            report.shards_skipped(),
            mapped_bytes,
            bytes_returned,
        )?;
    }
    let load_t0 = Instant::now();
    let ctx = MetalContext::new().context("initialize Metal for Qwen3.8-Flash-Next")?;
    let dflash_load = drafter
        .as_ref()
        .zip(draft_plan.as_ref())
        .map(|(prepared, plan)| dflash::load_head(&ctx, gguf, capacity, prepared, plan))
        .transpose()?;
    drop(drafter);
    let mut loaded = if let Some((head_load, plan)) = dflash_load.as_ref().zip(draft_plan.as_ref())
    {
        Qwen4ExpLoadedModel::load_with_adaptive_prefill_plan(
            &ctx,
            gguf,
            capacity,
            head_load.session.clone(),
            decode_options,
            plan.minimum_packed_rows(),
        )
    } else if packed_prefill_requested && !packed_profile_enabled {
        Qwen4ExpLoadedModel::load_with_adaptive_prefill(
            &ctx,
            gguf,
            capacity,
            prompt_tokens.len(),
            decode_options,
        )
    } else {
        Qwen4ExpLoadedModel::load_with_decode_options(
            &ctx,
            gguf,
            capacity,
            packed_prefill_requested.then_some(prompt_tokens.len()),
            decode_options,
        )
    }
    .context("load admitted Qwen3.8-Flash-Next weights and text session")?;
    let dflash_head = dflash_load.map(|loaded| loaded.head);
    let packed_fallback = packed_prefill_requested && loaded.packed_prefill_capacity().is_none();
    let load_ms = load_t0.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "qwen4exp: hc_up_mix={} eligible=Q8_0/4x2560/K320 rollback={QWEN4EXP_HC_UP_MIX_ENV}=0",
        loaded.hc_up_mix_enabled()
    );
    eprintln!(
        "qwen4exp: guarded_topk={} eligible=N512/K10 rollback={QWEN4EXP_GUARDED_TOPK_ENV}=0",
        loaded.guarded_topk_enabled()
    );
    let admission = loaded.admission();
    let packed_prefill_capacity = loaded.packed_prefill_capacity();
    if let Some(plan) = &draft_plan {
        plan.validate_packed_capacity(packed_prefill_capacity)?;
    }
    let packed_selected_requested = loaded.packed_selected_requested();
    let packed_selected_capable = loaded.packed_selected_capable();
    let packed_selected_active = loaded.packed_selected_active();
    if !packed_selected_requested {
        eprintln!(
            "qwen4exp: selected-range packed QSA disabled via {QWEN4EXP_PACKED_SELECTED_QSA_ENV}=0; selected rows past the dense shoulder will scalarize"
        );
    }
    eprintln!(
        "qwen4exp: resident on {} in {:.1} ms; packed_prefill_capacity={packed_prefill_capacity:?} packed_selected_requested={packed_selected_requested} packed_selected_capable={packed_selected_capable} packed_selected_active={packed_selected_active} aggregate_required={:?} weight_observed={} session_observed={} session_required={:?}",
        ctx.describe(),
        load_ms,
        admission.aggregate.required_bytes,
        loaded.observed_weight_bytes(),
        loaded.observed_session_bytes(),
        admission.session.required_bytes,
    );
    let mut runner = loaded
        .create_runner(&ctx)
        .context("bind Qwen3.8-Flash-Next execution graph")?;

    if packed_profile_enabled {
        let capacity_check_t0 = Instant::now();
        let packed_capacity =
            packed_prefill_capacity.expect("packed profile mode has an admitted packed workspace");
        ensure!(
            prompt_tokens.len() <= packed_capacity,
            "{QWEN4EXP_PACKED_PREFILL_PROFILE_ENV} requires the complete prompt to fit packed capacity {packed_capacity}; got {} tokens",
            prompt_tokens.len()
        );
        preparation_ms = request_stats_preparation_ms(
            preparation_ms,
            capacity_check_t0.elapsed().as_secs_f64() * 1e3,
        );
    }

    let stdout_handle = std::io::stdout();
    let mut stdout = stdout_handle.lock();
    let mut qwen4_output = qwen4.map(|qwen4| {
        // The call byte ceiling a request's budget allows: no call can exceed it.
        let ceiling = args
            .tokens
            .saturating_mul(tokenizer.max_decoded_piece_bytes())
            .saturating_mul(3);
        crate::qwen4_run::RunOutput::new(&tokenizer, qwen4, ceiling)
    });
    let mut on_token = |token| {
        if let Some(output) = qwen4_output.as_mut() {
            return output.token(token, &mut stdout);
        }
        let piece = tokenizer
            .try_decode_piece_bytes_exact(token)
            .with_context(|| format!("decode Qwen3.8-Flash-Next token {token}"))?;
        stdout
            .write_all(piece)
            .with_context(|| format!("write Qwen3.8-Flash-Next token {token}"))?;
        stdout.flush().context("flush Qwen3.8-Flash-Next token")?;
        Ok(())
    };
    let prefill_t0 = Instant::now();
    let mut prefill_timing = Qwen4ExpTimingTotals::default();
    let mut prefill_packed_tokens = 0;
    let mut prefill_scalar_tail_commands = prompt_tokens.len();
    let mut prefill_contains_selection = false;
    let mut decode_timing = Qwen4ExpTimingTotals::default();
    let (generation, prefill_ms, prefill_mode, reported_pass, weights_first_use, generator_return) =
        if let Some(head) = &dflash_head {
            let execution = dflash::generate(
                &mut runner,
                head,
                &prompt_tokens,
                Sampler::new(sampling).context("initialize Qwen3.8-Flash-Next sampler")?,
                args.tokens,
                &stop_tokens,
                &mut on_token,
            )?;
            dflash::emit_stats(&execution.stats);
            (
                execution.generation,
                execution.prefill_ms,
                "dflash_capture",
                None,
                true,
                execution.generator_return,
            )
        } else {
            let mut measured_prefill_ms = None;
            let mut layer_profile_report = None;
            let logits = if layer_profile_enabled {
                let mut logits = None;
                for (index, &token) in prompt_tokens.iter().enumerate() {
                    shutdown::checkpoint()?;
                    let (next_logits, timing) = if index + 1 == prompt_tokens.len() {
                        let outcome =
                            runner
                                .forward_token_layer_profiled(token)
                                .with_context(|| {
                                    format!(
                                        "profile Qwen3.8-Flash-Next prompt token {index} by layer"
                                    )
                                })?;
                        let next_logits = runner.logits()?.to_vec();
                        let timing = outcome.token;
                        layer_profile_report = Some(outcome.profile);
                        (next_logits, timing)
                    } else {
                        let next_logits = runner
                            .forward_token(token)
                            .with_context(|| {
                                format!("forward Qwen3.8-Flash-Next prompt token {index}")
                            })?
                            .to_vec();
                        let timing = runner
                            .last_token_timing()
                            .expect("successful Flash-Next forward records timing");
                        (next_logits, timing)
                    };
                    prefill_timing.record(timing);
                    logits = Some(next_logits);
                }
                logits.expect("nonempty prompt produced endpoint logits")
            } else if packed_profile_enabled {
                let packet_t0 = Instant::now();

                shutdown::checkpoint()?;
                let first_completed = runner
                    .prefill(&prompt_tokens)
                    .context("run first unprofiled Flash-Next packed prefill")?;
                let first_copy_t0 = Instant::now();
                let first_logits = first_completed.to_vec();
                let first_copy_ms = first_copy_t0.elapsed().as_secs_f64() * 1e3;
                let first_timing = runner
                    .last_prefill_timing()
                    .expect("successful first packed prefill records timing");
                let reset_t0 = Instant::now();
                runner
                    .reset()
                    .context("reset Flash-Next after first packed profile pass")?;
                let first_reset_ms = reset_t0.elapsed().as_secs_f64() * 1e3;

                shutdown::checkpoint()?;
                let warm_completed = runner
                    .prefill(&prompt_tokens)
                    .context("run warm unprofiled Flash-Next packed prefill")?;
                let warm_copy_t0 = Instant::now();
                let warm_logits = warm_completed.to_vec();
                let warm_copy_ms = warm_copy_t0.elapsed().as_secs_f64() * 1e3;
                let warm_timing = runner
                    .last_prefill_timing()
                    .expect("successful warm packed prefill records timing");
                let reset_t0 = Instant::now();
                runner
                    .reset()
                    .context("reset Flash-Next before profiled packed pass")?;
                let warm_reset_ms = reset_t0.elapsed().as_secs_f64() * 1e3;

                shutdown::checkpoint()?;
                let profiled_t0 = Instant::now();
                let outcome = runner
                    .prefill_packed_profiled(&prompt_tokens)
                    .context("profile Flash-Next packed prefill")?;
                let profiled_copy_t0 = Instant::now();
                let logits = runner.logits()?.to_vec();
                let profiled_copy_ms = profiled_copy_t0.elapsed().as_secs_f64() * 1e3;
                let profiled_ms = profiled_t0.elapsed().as_secs_f64() * 1e3;
                ensure!(
                    qwen4exp_logits_bitwise_equal(&first_logits, &warm_logits)
                        && qwen4exp_logits_bitwise_equal(&warm_logits, &logits),
                    "Flash-Next packed profile passes produced different endpoint logits"
                );
                let timing = runner
                    .last_prefill_timing()
                    .expect("successful profiled packed prefill records timing");
                debug_assert_eq!(timing.token_count, prompt_tokens.len());
                prefill_packed_tokens = timing.packed_token_count;
                prefill_scalar_tail_commands = timing.token_count - timing.packed_token_count;
                prefill_contains_selection = timing.contains_selection;
                prefill_timing.record_prefill(timing);
                let packet_ms = packet_t0.elapsed().as_secs_f64() * 1e3;
                emit_qwen4exp_packed_profile(
                    &outcome,
                    first_timing,
                    warm_timing,
                    first_copy_ms,
                    warm_copy_ms,
                    profiled_copy_ms,
                    first_reset_ms,
                    warm_reset_ms,
                    packet_ms,
                );
                match &outcome.profile {
                    Ok(profile) => emit_qwen4exp_packed_timestamp_profile(profile),
                    Err(error) => eprintln!("qwen4exp packed_profile_warning: {error}"),
                }
                measured_prefill_ms = Some(profiled_ms);
                logits
            } else {
                let logits = runner
                    .prefill_with_command_checkpoint(&prompt_tokens, || {
                        shutdown::checkpoint()
                            .map_err(|error| Qwen4ExpRuntimeError::Checkpoint(error.to_string()))
                    })
                    .context("prefill Qwen3.8-Flash-Next prompt")?
                    .to_vec();
                let timing = runner
                    .last_prefill_timing()
                    .expect("successful Flash-Next prefill records timing");
                debug_assert_eq!(timing.token_count, prompt_tokens.len());
                prefill_packed_tokens = timing.packed_token_count;
                prefill_scalar_tail_commands = timing
                    .token_count
                    .checked_sub(timing.packed_token_count)
                    .expect("packed prefill token count cannot exceed the prompt");
                prefill_contains_selection = timing.contains_selection;
                prefill_timing.record_prefill(timing);
                logits
            };
            let prefill_mode = qwen4exp_prefill_execution_mode(
                packed_profile_enabled,
                layer_profile_enabled,
                packed_fallback,
                prefill_packed_tokens,
                prefill_scalar_tail_commands,
                prefill_contains_selection,
            );
            // The packed profiling path reports its third (warmed) prefill; only
            // the ordinary path measures the process's first use of the weights.
            let weights_first_use = measured_prefill_ms.is_none();
            let prefill_ms =
                measured_prefill_ms.unwrap_or_else(|| prefill_t0.elapsed().as_secs_f64() * 1e3);
            // In packed profile mode `prefill_ms` is only the reported third pass;
            // setup and the two comparison passes are outside the record total.
            let post_prefill_t0 = Instant::now();
            let mut sampler =
                Sampler::new(sampling).context("initialize Qwen3.8-Flash-Next sampler")?;
            let generation = if let Some((generation, stats)) = try_generate_qwen4exp_gpu(
                &mut runner,
                args.tokens,
                &stop_tokens,
                &mut sampler,
                &mut on_token,
            )? {
                decode_timing.record_gpu_loop(stats);
                generation
            } else {
                generate_serial(
                    logits,
                    args.tokens,
                    &stop_tokens,
                    &mut sampler,
                    &mut on_token,
                    |token| {
                        let token = checked_token_id(token, vocab_size, "generated")?;
                        let next_logits = runner
                            .forward_token(token)
                            .context("forward generated Qwen3.8-Flash-Next token")?
                            .to_vec();
                        decode_timing.record(
                            runner
                                .last_token_timing()
                                .expect("successful Flash-Next forward records timing"),
                        );
                        Ok(next_logits)
                    },
                )?
            };
            let generator_return = Instant::now();
            let reported_pass =
                measured_prefill_ms.map(|reported_ms| (reported_ms, post_prefill_t0));
            if let Some(profile) = layer_profile_report {
                match profile {
                    Ok(profile) => emit_qwen4exp_layer_profile(&profile),
                    Err(error) => eprintln!("qwen4exp layer_profile_warning: {error}"),
                }
            }
            (
                generation,
                prefill_ms,
                prefill_mode,
                reported_pass,
                weights_first_use,
                generator_return,
            )
        };
    if let Some(output) = qwen4_output.as_mut() {
        // The stop id, when one ended generation, is the last recorded token.
        let stop = (generation.stop_reason == StopReason::Eos)
            .then(|| generation.tokens.last().copied())
            .flatten();
        let summary = output.finish(stop, &mut stdout)?;
        if output.printed_content || output.tool_calls > 0 {
            writeln!(stdout)?;
        }
        stdout.flush().context("flush Qwen4 output")?;
        eprintln!("{}", summary.line());
        if let Some(path) = std::env::var_os(crate::qwen4_run::RECORD_ENV) {
            let record = serde_json::json!({
                "effort": qwen4.map(|q| q.effort.as_str()),
                "prompt_sha256": crate::token_ids_sha256_i32le(&prompt_ids),
                "prompt_tokens": prompt_ids.len(),
                "max_tokens": args.tokens,
                "seed": args.seed,
                "stop_reason": generation.stop_reason.as_str(),
                "ids": generation.tokens,
                "native": summary.parse_json(),
            });
            let mut file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .with_context(|| format!("open {}", crate::qwen4_run::RECORD_ENV))?;
            writeln!(file, "{record}")?;
        }
    } else if !generation.tokens.is_empty() {
        writeln!(stdout)?;
        stdout
            .flush()
            .context("flush Qwen3.8-Flash-Next final newline")?;
    }
    let prefill_tps = if prefill_ms > 0.0 {
        prompt_tokens.len() as f64 / (prefill_ms / 1e3)
    } else {
        0.0
    };
    let decode_tps = if generation.wall_ms > 0.0 {
        generation.tokens.len() as f64 / (generation.wall_ms / 1e3)
    } else {
        0.0
    };
    if dflash_head.is_some() {
        eprintln!(
            "qwen4exp stats: prompt_tokens={} generated_tokens={} transitions={} stop_reason={} tokenizer_ms={:.1} load_ms={:.1} prefill_mode={} prefill_ms={:.1} prefill_tps={:.2} generation_ms={:.1} decode_tps={:.2} total_ms={:.1} weights_first_use={} target_command_timings=unavailable",
            prompt_tokens.len(),
            generation.tokens.len(),
            generation.transitions,
            generation.stop_reason.as_str(),
            tokenizer_ms,
            load_ms,
            prefill_mode,
            prefill_ms,
            prefill_tps,
            generation.wall_ms,
            decode_tps,
            request_t0.elapsed().as_secs_f64() * 1e3,
            weights_first_use,
        );
    } else {
        eprintln!(
            "qwen4exp stats: prompt_tokens={} generated_tokens={} transitions={} stop_reason={} tokenizer_ms={:.1} load_ms={:.1} prefill_mode={} prefill_ms={:.1} prefill_tps={:.2} prefill_commands={} prefill_packed_tokens={} prefill_scalar_tail_commands={} prefill_encode_cpu_ms={:.1} prefill_completion_wait_ms={:.1} prefill_gpu_ms={:?} prefill_gpu_samples={}/{} prefill_outside_gpu_ms={:?} generation_ms={:.1} decode_tps={:.2} decode_encode_cpu_ms={:.1} decode_completion_wait_ms={:.1} decode_gpu_ms={:?} decode_gpu_samples={}/{} decode_outside_gpu_ms={:?} total_ms={:.1} weights_first_use={}",
            prompt_tokens.len(),
            generation.tokens.len(),
            generation.transitions,
            generation.stop_reason.as_str(),
            tokenizer_ms,
            load_ms,
            prefill_mode,
            prefill_ms,
            prefill_tps,
            prefill_timing.forwards,
            prefill_packed_tokens,
            prefill_scalar_tail_commands,
            prefill_timing.encode_cpu_ms,
            prefill_timing.completion_wait_ms,
            prefill_timing.complete_gpu_ms(),
            prefill_timing.gpu_samples,
            prefill_timing.forwards,
            prefill_timing.outside_gpu_ms(),
            generation.wall_ms,
            decode_tps,
            decode_timing.encode_cpu_ms,
            decode_timing.completion_wait_ms,
            decode_timing.complete_gpu_ms(),
            decode_timing.gpu_samples,
            decode_timing.forwards,
            decode_timing.outside_gpu_ms(),
            request_t0.elapsed().as_secs_f64() * 1e3,
            weights_first_use,
        );
    }
    if let Some(path) = args.request_stats_jsonl.as_ref() {
        let transition_tps = if generation.transition_ms > 0.0 {
            generation.transitions as f64 / (generation.transition_ms / 1e3)
        } else {
            0.0
        };
        let measured = RequestStatsMeasured {
            input_tokens: prompt_tokens.len() as u64,
            output_tokens: generation.tokens.len() as u64,
            transitions: generation.transitions as u64,
            stop_reason: generation.stop_reason,
            // Record semantics: encoding + prompt preparation + reported
            // prefill and generation; profile warm-up passes are omitted.
            tokenizer_ms: encode_ms,
            load_ms,
            prefill_ms,
            prefill_tps,
            decode_ms: generation.wall_ms,
            decode_tps,
            transition_tps,
            total_ms: request_stats_total_ms(
                encode_ms,
                preparation_ms,
                prefill_t0,
                generator_return,
                reported_pass,
            ),
            output_fingerprint: GeneratedTokenSha256Digest::of(&generation.tokens),
        };
        append_single_turn_stats_record(
            path,
            0,
            ModelFamily::Qwen4Exp.record_label(),
            request_stats_input(
                prompt_source,
                Some(if qwen4.is_some() { "qwen4" } else { "qwen38" }),
            ),
            &measured,
            None,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod request_stats_timing_tests {
    use super::{request_stats_preparation_ms, request_stats_total_ms};
    use std::time::{Duration, Instant};

    #[test]
    fn ordinary_total_ends_at_generator_return() {
        let base = Instant::now();
        let load_end = base + Duration::from_millis(80);
        let prefill_start = load_end + Duration::from_millis(20);
        let generator_return = prefill_start + Duration::from_millis(13);
        let output_done = generator_return + Duration::from_millis(9);
        let stats_line = output_done + Duration::from_millis(7);
        // The helper ends at generator return, despite the later output/stats marks.
        assert_eq!(
            request_stats_total_ms(11.0, 7.0, prefill_start, generator_return, None),
            31.0
        );
        assert!(stats_line > output_done && output_done > generator_return);
        let load_output_stats_total = 18.0 + stats_line.duration_since(base).as_secs_f64() * 1e3;
        assert!(31.0 < load_output_stats_total);
    }

    #[test]
    fn packed_profile_total_counts_reported_pass_and_generation_only() {
        let base = Instant::now();
        let load_end = base + Duration::from_millis(80);
        let session_end = load_end + Duration::from_millis(20);
        let first_pass_start = session_end;
        let reported_pass_start = first_pass_start + Duration::from_millis(100);
        let generation_start = reported_pass_start + Duration::from_millis(30);
        let generator_return = generation_start + Duration::from_millis(13);
        let output_done = generator_return + Duration::from_millis(9);
        let stats_line = output_done + Duration::from_millis(7);
        // Neither the initial warm-up region nor the output/stats tail is selected.
        assert_eq!(
            request_stats_total_ms(
                11.0,
                7.0,
                first_pass_start,
                generator_return,
                Some((30.0, generation_start)),
            ),
            61.0
        );
        assert!(reported_pass_start > first_pass_start);
        assert!(stats_line > output_done && output_done > generator_return);
        let warmup_output_stats_total =
            18.0 + stats_line.duration_since(first_pass_start).as_secs_f64() * 1e3;
        assert!(61.0 < warmup_output_stats_total);
    }

    #[test]
    fn packed_profile_capacity_validation_is_preparation() {
        assert_eq!(request_stats_preparation_ms(7.0, 5.0), 12.0);
    }
}
