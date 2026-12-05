//! Production option and chunking decisions for the non-Qwen families, shared
//! by `qwen run`, `qwen serve` and `qwen-bench` so every frontend executes and
//! measures the same ordinary path. Cold-only V4.1 execution selection is not
//! read by serving. Compiled into both binaries: explicit imports only, no CLI types.

use anyhow::{Context, Result, bail, ensure};
use qwen_llm::deepseek_v4_metal::{
    DEEPSEEK_V4_PREFILL_DEFAULT_TOKENS, DEEPSEEK_V4_PREFILL_MAX_TOKENS,
};
use qwen_llm::muse_glimmer_runtime::MuseGlimmerRuntimeOptions;
use qwen_llm::qwen4exp_runtime::Qwen4ExpDecodeOptions;

/// Global engine ceiling, separate from admission-selected runtime geometry.
pub(crate) const V41_PREFILL_ROWS: usize = qwen_llm::deepseek_v41::forward::MAX_PREFILL_CHUNK_ROWS;
pub(crate) const V41_PREFILL_MODE: &str = "layer_major_batched+final_logits_copy";

pub(crate) fn v41_prefill_geometry(
    report: qwen_llm::deepseek_v41::forward::PrefillGeometry,
) -> serde_json::Value {
    serde_json::json!({
        "engine_rows_max": V41_PREFILL_ROWS, "selected_rows": report.selected_rows,
        "actual_chunks": report.chunk_count(),
        "chunk_ranges": report.chunk_ranges().map(|r| [r.start, r.end]).collect::<Vec<_>>(),
        "start": report.start, "logical_tokens": report.tokens,
        "max_chunk_rows": report.max_chunk_rows(),
    })
}

pub(crate) fn v41_execution_geometry(
    report: &qwen_llm::deepseek_v41::forward::PrefillReport,
) -> serde_json::Value {
    let mut value = v41_prefill_geometry(report.geometry);
    if report.execution == qwen_llm::deepseek_v41::forward::PrefillExecution::ShrinkingCed {
        let fields = value.as_object_mut().unwrap();
        let count = fields.remove("actual_chunks").unwrap();
        let ranges = fields.remove("chunk_ranges").unwrap();
        fields.insert("input_encoder_chunks".into(), count);
        fields.insert("input_encoder_chunk_ranges".into(), ranges);
        fields.insert(
            "scope".into(),
            "logical_input_encoder_not_decoder_work".into(),
        );
        fields.insert("schema_version".into(), 2.into());
    }
    value
}

/// Cold run/ordinary bench: unset/shrinking_ced = optional CED with measured 4 GiB soft resident target (P4), retained on Full fallback; full_forward = Full/None rollback. Serving stays Full; paired mapping is independent.
pub(crate) const V41_PREFILL_EXECUTION_ENV: &str = "QWEN_V41_PREFILL_EXECUTION";

/// The default cold CED profile includes the measured P4 resident mapping.
/// Serving and paired controls do not use this cold-only policy.
pub(crate) fn v41_cold_execution_target(
    execution: qwen_llm::deepseek_v41::forward::PrefillExecution,
) -> Option<usize> {
    use qwen_llm::deepseek_v41::forward::PrefillExecution;
    match execution {
        PrefillExecution::FullForward => None,
        PrefillExecution::ShrinkingCed => Some(4_294_967_296),
    }
}

/// Keep the selected cold plan and its resident import together. A supplied
/// paired plan is already selected and must not inherit ordinary cold policy.
pub(crate) fn v41_load_cold<T>(
    execution: qwen_llm::deepseek_v41::forward::PrefillExecution,
    supplied: Option<&qwen_llm::deepseek_v41::forward::ColdPrefillPlan>,
    plan: impl FnOnce(Option<usize>) -> Result<qwen_llm::deepseek_v41::forward::ColdPrefillPlan>,
    signals: impl FnOnce() -> qwen_llm::metal::MetalMemorySignals,
    load: impl FnOnce(&qwen_llm::deepseek_v41::gguf::ResidentStoragePlan) -> Result<T>,
) -> Result<(qwen_llm::deepseek_v41::forward::ColdPrefillPlan, T)> {
    let selected = match supplied {
        Some(cold) => cold.clone(),
        None => {
            plan(v41_cold_execution_target(execution))?
                .select_load(signals())?
                .0
        }
    };
    let loaded = load(&selected.resident_storage)?;
    Ok((selected, loaded))
}

/// Cold run/bench only. Serving deliberately does not read this control.
pub(crate) fn v41_prefill_execution_from_env()
-> Result<qwen_llm::deepseek_v41::forward::PrefillExecution> {
    parse_v41_prefill_execution(std::env::var_os(V41_PREFILL_EXECUTION_ENV).as_deref())
}

pub(crate) fn parse_v41_prefill_execution(
    value: Option<&std::ffi::OsStr>,
) -> Result<qwen_llm::deepseek_v41::forward::PrefillExecution> {
    use qwen_llm::deepseek_v41::forward::PrefillExecution;
    match value {
        None => Ok(PrefillExecution::ShrinkingCed),
        Some(value) if value == "full_forward" => Ok(PrefillExecution::FullForward),
        Some(value) if value == "shrinking_ced" => Ok(PrefillExecution::ShrinkingCed),
        _ => bail!(
            "{V41_PREFILL_EXECUTION_ENV} must be full_forward or shrinking_ced, got {value:?}"
        ),
    }
}

#[derive(Clone, Debug)]
pub(crate) struct V41PrefillDiagnostics {
    pub(crate) requested_execution: qwen_llm::deepseek_v41::forward::PrefillExecution,
    pub(crate) report: qwen_llm::deepseek_v41::forward::PrefillReport,
    pub(crate) capacity: Option<usize>,
}

impl serde::Serialize for V41PrefillDiagnostics {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        #[derive(serde::Serialize)]
        struct Fields<'a> {
            schema_version: u32,
            requested_execution: qwen_llm::deepseek_v41::forward::PrefillExecution,
            prefill_mode: &'static str,
            #[serde(skip_serializing_if = "Option::is_none")]
            capacity: Option<usize>,
            #[serde(flatten)]
            report: &'a qwen_llm::deepseek_v41::forward::PrefillReport,
            prefill_geometry: serde_json::Value,
        }
        Fields {
            schema_version: 2,
            requested_execution: self.requested_execution,
            prefill_mode: v41_prefill_mode(self.report.execution),
            capacity: self.capacity,
            report: &self.report,
            prefill_geometry: v41_execution_geometry(&self.report),
        }
        .serialize(serializer)
    }
}

impl V41PrefillDiagnostics {
    pub(crate) fn new(
        requested_execution: qwen_llm::deepseek_v41::forward::PrefillExecution,
        report: qwen_llm::deepseek_v41::forward::PrefillReport,
    ) -> Option<Self> {
        use qwen_llm::deepseek_v41::forward::PrefillExecution::ShrinkingCed;
        (requested_execution == ShrinkingCed || report.execution == ShrinkingCed).then_some(Self {
            requested_execution,
            report,
            capacity: None,
        })
    }
}

pub(crate) fn v41_prefill_mode(
    execution: qwen_llm::deepseek_v41::forward::PrefillExecution,
) -> &'static str {
    match execution {
        qwen_llm::deepseek_v41::forward::PrefillExecution::FullForward => V41_PREFILL_MODE,
        qwen_llm::deepseek_v41::forward::PrefillExecution::ShrinkingCed => {
            "shrinking_ced+final_logits_copy"
        }
    }
}

/// Enables HC up-mix for eligible Flash-Next singleton Q8 up projections.
/// Defaults on; accepts `0` (off) or `1` (on); any other value, including
/// non-UTF-8, errors with
/// `QWEN4EXP_HC_UP_MIX must be 0 or 1`. Read per `qwen run` request, per
/// `qwen serve` backend construction, and per `qwen-bench` setup.
pub(crate) const QWEN4EXP_HC_UP_MIX_ENV: &str = "QWEN4EXP_HC_UP_MIX";
/// Enables guarded top-k for Flash-Next N512/K10 singleton selection.
/// Defaults on; accepts `0` (off) or `1` (on); any other value, including
/// non-UTF-8, errors with
/// `QWEN4EXP_GUARDED_TOPK must be 0 or 1`. Read per `qwen run` request, per
/// `qwen serve` backend construction, and per `qwen-bench` setup.
pub(crate) const QWEN4EXP_GUARDED_TOPK_ENV: &str = "QWEN4EXP_GUARDED_TOPK";

/// Enable causal dependency waves and the scalar FFN epilogue. Defaults on;
/// accepts only 0/1. Shared by Flash-Next run and serve initialization.
pub(crate) const QWEN4EXP_CAUSAL_EXECUTOR_ENV: &str = "QWEN4EXP_CAUSAL_EXECUTOR";

/// Enable GPU sampling/PLE inputs and one-command-ahead serial generation.
/// Defaults on; accepts only 0/1. Independent from the causal executor rollback.
pub(crate) const QWEN4EXP_GPU_TOKEN_LOOP_ENV: &str = "QWEN4EXP_GPU_TOKEN_LOOP";

/// Enables Muse split decode for `qwen run`. Defaults on; accepts `0` (off)
/// or `1` (on); other UTF-8 values error with
/// `QWEN_MUSE_SPLIT_DECODE must be 0 or 1, got {value:?}`, and non-UTF-8
/// errors while reading with `read QWEN_MUSE_SPLIT_DECODE`. Read per request
/// and per `qwen-bench` setup. Serve reads `QWEN_SERVE_MUSE_SPLIT_DECODE`
/// during backend construction.
pub(crate) const MUSE_SPLIT_DECODE_ENV: &str = "QWEN_MUSE_SPLIT_DECODE";
/// Enables Muse matrix prefill for eligible `qwen run` prompts. Defaults on;
/// accepts `0` (off) or `1` (on); other UTF-8 values error with
/// `QWEN_MUSE_MATRIX_PREFILL must be 0 or 1, got {value:?}`, and non-UTF-8
/// errors while reading with `read QWEN_MUSE_MATRIX_PREFILL`. Read per request
/// and per `qwen-bench` setup. Serve reads `QWEN_SERVE_MUSE_MATRIX_PREFILL`
/// during backend construction.
pub(crate) const MUSE_MATRIX_PREFILL_ENV: &str = "QWEN_MUSE_MATRIX_PREFILL";

/// Sets the DeepSeek V4 prefill chunk size. Defaults to 4096 tokens; accepts
/// an integer in `1..=4096`. A non-integer errors with
/// `QWEN_DSV4_PREFILL_CHUNK_TOKENS={value:?} is not an integer`; an
/// out-of-range integer errors with
/// `QWEN_DSV4_PREFILL_CHUNK_TOKENS must be in 1..=4096, got {chunk_tokens}`;
/// this applies to successfully parsed `usize` values. Negative and larger
/// than-`usize::MAX` values error as not integers. A non-UTF-8 value is
/// treated as unset. Read during single-turn `qwen run` request setup, once
/// before a `qwen run` JSONL request stream, during `qwen serve` backend
/// preparation, and per `qwen-bench` setup.
pub(crate) const DEEPSEEK_V4_PREFILL_CHUNK_ENV: &str = "QWEN_DSV4_PREFILL_CHUNK_TOKENS";

/// `QWEN4EXP_GUARDED_TOPK` / `QWEN4EXP_HC_UP_MIX` rollbacks, shared by the
/// run and serve lanes.
pub(crate) fn qwen4exp_decode_options_from_env() -> Result<Qwen4ExpDecodeOptions> {
    Ok(Qwen4ExpDecodeOptions {
        causal_executor: parse_qwen4exp_decode_flag(
            std::env::var_os(QWEN4EXP_CAUSAL_EXECUTOR_ENV).as_deref(),
            QWEN4EXP_CAUSAL_EXECUTOR_ENV,
        )?,
        gpu_token_loop: parse_qwen4exp_decode_flag(
            std::env::var_os(QWEN4EXP_GPU_TOKEN_LOOP_ENV).as_deref(),
            QWEN4EXP_GPU_TOKEN_LOOP_ENV,
        )?,
        guarded_topk: parse_qwen4exp_decode_flag(
            std::env::var_os(QWEN4EXP_GUARDED_TOPK_ENV).as_deref(),
            QWEN4EXP_GUARDED_TOPK_ENV,
        )?,
        hc_up_mix: parse_qwen4exp_decode_flag(
            std::env::var_os(QWEN4EXP_HC_UP_MIX_ENV).as_deref(),
            QWEN4EXP_HC_UP_MIX_ENV,
        )?,
    })
}

/// The engine refuses packed prefill (and batched decode) for files whose
/// token embedding is IQ4_NL (`qwen4exp_packed_prefill`); such a file
/// prefills on the serial path, token by token. The decision reads the header
/// the same way the refusal does, and never tries packed first.
pub(crate) fn qwen4exp_packed_prefill_refused(gguf: &qwen_llm::gguf::GgufFile) -> bool {
    gguf.tensors
        .iter()
        .find(|tensor| tensor.name == "token_embd.weight")
        .is_some_and(|tensor| tensor.dtype == qwen_llm::tensor::GgmlType::IQ4_NL)
}

/// [`qwen4exp_decode_options_from_env`] for a specific file. The causal
/// executor refuses IQ4_NL token embeddings (like packed prefill and batched
/// decode), so for such a file it defaults off, which selects the engine's
/// serial path; an explicit `QWEN4EXP_CAUSAL_EXECUTOR` still wins.
pub(crate) fn qwen4exp_decode_options_for(
    gguf: &qwen_llm::gguf::GgufFile,
) -> Result<Qwen4ExpDecodeOptions> {
    let mut options = qwen4exp_decode_options_from_env()?;
    if std::env::var_os(QWEN4EXP_CAUSAL_EXECUTOR_ENV).is_none()
        && qwen4exp_packed_prefill_refused(gguf)
    {
        options.causal_executor = false;
    }
    Ok(options)
}

pub(crate) fn parse_qwen4exp_decode_flag(
    value: Option<&std::ffi::OsStr>,
    name: &str,
) -> Result<bool> {
    match value {
        None => Ok(true),
        Some(value) if value == "0" => Ok(false),
        Some(value) if value == "1" => Ok(true),
        _ => bail!("{name} must be 0 or 1"),
    }
}

/// The production Muse math `qwen run` loads (split decode and matrix
/// prefill, both default on).
pub(crate) fn muse_runtime_options_from_env() -> Result<MuseGlimmerRuntimeOptions> {
    Ok(MuseGlimmerRuntimeOptions {
        split_decode: read_math_flag(MUSE_SPLIT_DECODE_ENV)?,
        matrix_prefill: read_math_flag(MUSE_MATRIX_PREFILL_ENV)?,
    })
}

pub(crate) fn read_math_flag(name: &str) -> Result<bool> {
    read_math_flag_result(name, std::env::var(name))
}

fn read_math_flag_result(
    name: &str,
    value: std::result::Result<String, std::env::VarError>,
) -> Result<bool> {
    match value {
        Ok(value) => parse_math_flag(name, Some(&value)),
        Err(std::env::VarError::NotPresent) => parse_math_flag(name, None),
        Err(error) => Err(error).with_context(|| format!("read {name}")),
    }
}

pub(crate) fn parse_math_flag(name: &str, value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("1") => Ok(true),
        Some("0") => Ok(false),
        Some(value) => bail!("{name} must be 0 or 1, got {value:?}"),
    }
}

pub(crate) fn parse_deepseek_v4_prefill_chunk_tokens(value: Option<&str>) -> Result<usize> {
    let Some(value) = value else {
        return Ok(DEEPSEEK_V4_PREFILL_DEFAULT_TOKENS);
    };
    let chunk_tokens = value
        .parse::<usize>()
        .with_context(|| format!("QWEN_DSV4_PREFILL_CHUNK_TOKENS={value:?} is not an integer"))?;
    ensure!(
        (1..=DEEPSEEK_V4_PREFILL_MAX_TOKENS).contains(&chunk_tokens),
        "QWEN_DSV4_PREFILL_CHUNK_TOKENS must be in 1..={DEEPSEEK_V4_PREFILL_MAX_TOKENS}, got {chunk_tokens}"
    );
    Ok(chunk_tokens)
}

pub(crate) fn deepseek_v4_prefill_chunk_tokens() -> Result<usize> {
    deepseek_v4_prefill_chunk_tokens_from_read_result(std::env::var(DEEPSEEK_V4_PREFILL_CHUNK_ENV))
}

fn deepseek_v4_prefill_chunk_tokens_from_read_result(
    value: std::result::Result<String, std::env::VarError>,
) -> Result<usize> {
    let value = value.ok();
    parse_deepseek_v4_prefill_chunk_tokens(value.as_deref())
}

pub(crate) fn deepseek_v4_prefill_chunk_ranges(
    prompt_tokens: usize,
    chunk_tokens: usize,
) -> Vec<std::ops::Range<usize>> {
    let mut ranges = Vec::new();
    let mut start = 0usize;
    while start < prompt_tokens {
        let remaining = prompt_tokens - start;
        let len = if remaining >= chunk_tokens {
            chunk_tokens
        } else if chunk_tokens == DEEPSEEK_V4_PREFILL_MAX_TOKENS && remaining >= 2_048 {
            2_048
        } else {
            remaining
        };
        ranges.push(start..start + len);
        start += len;
    }
    ranges
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn v41_geometry_separates_engine_ceiling_selected_width_and_actual_ranges() {
        let value = v41_prefill_geometry(qwen_llm::deepseek_v41::forward::PrefillGeometry {
            start: 73,
            tokens: 4097,
            selected_rows: 2048,
        });
        assert_eq!(value["engine_rows_max"], 4096);
        assert_eq!(value["selected_rows"], 2048);
        assert_eq!(value["actual_chunks"], 3);
        assert_eq!(
            value["chunk_ranges"],
            serde_json::json!([[73, 2121], [2121, 4169], [4169, 4170]])
        );
    }

    #[test]
    fn v41_ced_geometry_never_labels_logical_encoder_chunks_as_full_decoder_work() {
        use qwen_llm::deepseek_v41::forward::{PrefillExecution, PrefillGeometry, PrefillReport};
        let report = PrefillReport {
            geometry: PrefillGeometry {
                start: 0,
                tokens: 4097,
                selected_rows: 2048,
            },
            admission: None,
            execution: PrefillExecution::ShrinkingCed,
            fallback: None,
            counters: None,
            memory: None,
            observed_incremental_metal_bytes: None,
        };
        let value = serde_json::to_value(V41PrefillDiagnostics {
            requested_execution: PrefillExecution::ShrinkingCed,
            report,
            capacity: Some(4353),
        })
        .unwrap();
        assert_eq!(value["capacity"], 4353);
        assert_eq!(value["prefill_geometry"]["input_encoder_chunks"], 3);
        assert_eq!(
            value["prefill_geometry"]["scope"],
            "logical_input_encoder_not_decoder_work"
        );
        assert!(value["prefill_geometry"].get("actual_chunks").is_none());
        assert!(value["prefill_geometry"].get("chunk_ranges").is_none());
    }

    #[test]
    fn v41_cold_prefill_parser_defaults_and_valid_values() {
        use qwen_llm::deepseek_v41::forward::PrefillExecution;
        for (value, expected, target) in [
            (None, PrefillExecution::ShrinkingCed, Some(4_294_967_296)),
            (Some("full_forward"), PrefillExecution::FullForward, None),
            (
                Some("shrinking_ced"),
                PrefillExecution::ShrinkingCed,
                Some(4_294_967_296),
            ),
        ] {
            let execution = parse_v41_prefill_execution(value.map(OsStr::new)).unwrap();
            assert_eq!(execution, expected);
            assert_eq!(v41_cold_execution_target(execution), target);
        }
    }

    fn cold_signals() -> qwen_llm::metal::MetalMemorySignals {
        qwen_llm::metal::MetalMemorySignals {
            recommended_max_bytes: 1 << 40,
            current_allocated_bytes: 0,
            process_limit_remaining_bytes: Some(0),
            host_budget: Some(qwen_llm::metal::HostMemoryBudget {
                physical_bytes: 1 << 40,
                conservative_available_bytes: 1 << 40,
                external_gap_bytes: 0,
                private_shadow_bytes: 0,
            }),
        }
    }

    fn cold_fixture(
        execution: qwen_llm::deepseek_v41::forward::PrefillExecution,
        target: Option<usize>,
    ) -> qwen_llm::deepseek_v41::forward::ColdPrefillPlan {
        use qwen_llm::deepseek_v41::forward::{
            ColdPrefillPlan, PrefillAdmission, PrefillExecution, PrefillGeometry, PrefillIntent,
            RequestMemoryEstimate,
        };
        let gguf = crate::deepseek_v41_fixture::gguf(3, "deepseek41.context_length");
        let storage = qwen_llm::deepseek_v41::gguf::resident_storage_plan_with_target(
            &gguf,
            16384,
            1 << 36,
            target,
        )
        .unwrap();
        ColdPrefillPlan {
            geometry: PrefillGeometry {
                start: 0,
                tokens: 17,
                selected_rows: 4096,
            },
            capacity: 23,
            executions: vec![execution],
            prefill_admission: PrefillAdmission {
                intent: match execution {
                    PrefillExecution::FullForward => PrefillIntent::Full,
                    PrefillExecution::ShrinkingCed => PrefillIntent::OptionalCed,
                },
                fallback: None,
            },
            alternatives: vec![],
            full_chunk_rows: 4096,
            resident_storage: storage,
            request: RequestMemoryEstimate {
                cpu_persistent_bytes: 0,
                cpu_transient_bytes: 0,
                cpu_bytes: 0,
                metal_bytes: 1024,
                total_bytes: 1024,
            },
            full_incremental_metal_bytes: 1024,
            full_incremental_cpu_bytes: 0,
            ced: None,
            runtime_metal_bytes: 2048,
            runtime_cpu_bytes: 0,
            binding_cpu_bytes: 0,
            loader_control_cpu_bytes: 0,
            loader_controls: Default::default(),
            descriptor_window_cpu_bytes: 0,
            retained_summary_cpu_bytes: 0,
            binding_metal_bytes: 0,
            binding_plan: Default::default(),
            caller_cpu_bytes: 0,
            required_metal_bytes: 1 << 20,
            required_cpu_bytes: 0,
            load_metal_bytes: 1 << 19,
            load_cpu_bytes: 0,
            runtime_gate_cpu_bytes: 0,
        }
    }

    #[test]
    fn v41_cold_run_and_ordinary_bench_load_selected_profile_plan() {
        use qwen_llm::deepseek_v41::forward::PrefillExecution::{FullForward, ShrinkingCed};
        for (value, execution, target) in [
            (None, ShrinkingCed, Some(4_294_967_296)),
            (Some("full_forward"), FullForward, None),
            (Some("shrinking_ced"), ShrinkingCed, Some(4_294_967_296)),
        ] {
            let requested = parse_v41_prefill_execution(value.map(OsStr::new)).unwrap();
            // Run prompt/required forwards and ordinary bench endpoint/extent.
            for (tokens, capacity) in [(17, 23), (41, 53)] {
                let (selected, loaded_storage) = v41_load_cold(
                    requested,
                    None,
                    |chosen_target| {
                        assert_eq!(chosen_target, target);
                        let mut plan = cold_fixture(execution, chosen_target);
                        plan.geometry.tokens = tokens;
                        plan.capacity = capacity;
                        Ok(plan)
                    },
                    cold_signals,
                    |storage| Ok(storage.clone()),
                )
                .unwrap();
                assert_eq!(loaded_storage, selected.resident_storage);
                assert_eq!(loaded_storage.soft_coalescing_target, target);
                assert_eq!(selected.executions, [execution]);
                assert_eq!(selected.geometry.tokens, tokens);
                assert_eq!(selected.capacity, capacity);
                assert_eq!(selected.geometry.selected_rows, 4096);
                assert_eq!(selected.full_chunk_rows, 4096);
            }
        }
    }

    #[test]
    fn v41_cold_selected_full_fallback_retains_p4_and_geometry() {
        use qwen_llm::deepseek_v41::forward::PrefillExecution::{FullForward, ShrinkingCed};
        let (selected, loaded_storage) = v41_load_cold(
            parse_v41_prefill_execution(None).unwrap(),
            None,
            |target| {
                let mut plan = cold_fixture(ShrinkingCed, target);
                let mut full = plan.clone();
                full.executions = vec![FullForward];
                full.geometry.selected_rows = 2048;
                full.full_chunk_rows = 2048;
                full.prefill_admission.fallback = Some("fixture cold CED pressure".into());
                plan.required_metal_bytes = 1 << 50;
                plan.alternatives.push(full);
                Ok(plan)
            },
            cold_signals,
            |storage| Ok(storage.clone()),
        )
        .unwrap();
        assert_eq!(loaded_storage, selected.resident_storage);
        assert_eq!(loaded_storage.soft_coalescing_target, Some(4_294_967_296));
        assert_eq!(selected.executions, [FullForward]);
        assert_eq!(selected.geometry.tokens, 17);
        assert_eq!(selected.capacity, 23);
        assert_eq!(selected.geometry.selected_rows, 2048);
        assert_eq!(selected.full_chunk_rows, 2048);
        assert_eq!(
            selected.prefill_admission.fallback.as_deref(),
            Some("fixture cold CED pressure")
        );
        assert!(selected.alternatives.is_empty());
    }

    #[test]
    fn v41_cold_load_preserves_independent_supplied_pair_mapping() {
        use qwen_llm::deepseek_v41::forward::PrefillExecution::{FullForward, ShrinkingCed};
        for execution in [FullForward, ShrinkingCed] {
            for target in [None, Some(4_294_967_296)] {
                let mut pair = cold_fixture(FullForward, target);
                pair.executions.push(ShrinkingCed);
                let (selected, loaded_storage) = v41_load_cold(
                    execution,
                    Some(&pair),
                    |_| panic!("paired plan must not read ordinary cold policy"),
                    || panic!("paired plan has its own load admission"),
                    |storage| Ok(storage.clone()),
                )
                .unwrap();
                assert_eq!(selected.executions, [FullForward, ShrinkingCed]);
                assert_eq!(loaded_storage, pair.resident_storage);
                assert_eq!(selected.resident_storage, pair.resident_storage);
            }
        }
    }

    #[test]
    fn v41_cold_load_stops_on_planning_admission_or_loader_error_without_retry() {
        use qwen_llm::deepseek_v41::forward::PrefillExecution::ShrinkingCed;
        use std::cell::Cell;
        for fault in ["planning", "admission", "loading"] {
            let loads = Cell::new(0);
            let result = v41_load_cold(
                ShrinkingCed,
                None,
                |target| {
                    ensure!(fault != "planning", "fixture planning error");
                    let mut plan = cold_fixture(ShrinkingCed, target);
                    if fault == "admission" {
                        plan.required_metal_bytes = 1 << 50;
                    }
                    Ok(plan)
                },
                cold_signals,
                |_| -> Result<()> {
                    loads.set(loads.get() + 1);
                    bail!("fixture loading error")
                },
            );
            assert!(result.is_err());
            assert_eq!(loads.get(), usize::from(fault == "loading"));
        }
    }

    #[test]
    fn v41_cold_prefill_parser_rejects_invalid_and_non_utf8_values() {
        for value in [
            "",
            "1",
            "0",
            "true",
            "ced",
            "ShrinkingCed",
            " shrinking_ced",
            "full_forward ",
        ] {
            let error = parse_v41_prefill_execution(Some(OsStr::new(value))).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("QWEN_V41_PREFILL_EXECUTION must be full_forward or shrinking_ced")
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            let value = std::ffi::OsString::from_vec(vec![0xff]);
            assert!(parse_v41_prefill_execution(Some(&value)).is_err());
        }
    }

    #[test]
    fn v41_prefill_diagnostics_preserve_actual_report_and_default_omission() {
        use qwen_llm::deepseek_v41::forward::{
            CedCounters, CedMemoryEstimate, PrefillExecution, PrefillReport,
        };
        let full = PrefillReport {
            geometry: qwen_llm::deepseek_v41::forward::PrefillGeometry {
                start: 0,
                tokens: 3,
                selected_rows: 4096,
            },
            admission: None,
            execution: PrefillExecution::FullForward,
            fallback: None,
            counters: None,
            memory: None,
            observed_incremental_metal_bytes: None,
        };
        assert!(V41PrefillDiagnostics::new(PrefillExecution::FullForward, full.clone()).is_none());
        let fallback = PrefillReport {
            fallback: Some("unsupported structure".into()),
            ..full
        };
        let json = serde_json::to_value(
            V41PrefillDiagnostics::new(PrefillExecution::ShrinkingCed, fallback).unwrap(),
        )
        .unwrap();
        assert_eq!(json["requested_execution"], "shrinking_ced");
        assert_eq!(json["execution"], "full_forward");
        assert_eq!(json["fallback"], "unsupported structure");
        assert!(json["counters"].is_null());
        let ced = PrefillReport {
            geometry: qwen_llm::deepseek_v41::forward::PrefillGeometry {
                start: 0,
                tokens: 3,
                selected_rows: 4096,
            },
            admission: None,
            execution: PrefillExecution::ShrinkingCed,
            fallback: None,
            counters: Some(CedCounters {
                completed_commands: 7,
                ..Default::default()
            }),
            memory: Some(CedMemoryEstimate {
                priced_retained_bytes: 123,
                ..Default::default()
            }),
            observed_incremental_metal_bytes: Some(456),
        };
        let json = serde_json::to_value(
            V41PrefillDiagnostics::new(PrefillExecution::ShrinkingCed, ced).unwrap(),
        )
        .unwrap();
        assert_eq!(json["execution"], "shrinking_ced");
        assert!(json["fallback"].is_null());
        assert_eq!(json["counters"]["completed_commands"], 7);
        assert_eq!(json["memory"]["priced_retained_bytes"], 123);
        assert_eq!(json["observed_incremental_metal_bytes"], 456);
        assert_eq!(
            v41_prefill_mode(PrefillExecution::FullForward),
            V41_PREFILL_MODE
        );
        assert_eq!(
            v41_prefill_mode(PrefillExecution::ShrinkingCed),
            "shrinking_ced+final_logits_copy"
        );
    }

    #[test]
    fn qwen4exp_decode_flags_follow_the_documented_contract() {
        for name in [
            QWEN4EXP_GUARDED_TOPK_ENV,
            QWEN4EXP_HC_UP_MIX_ENV,
            QWEN4EXP_CAUSAL_EXECUTOR_ENV,
            QWEN4EXP_GPU_TOKEN_LOOP_ENV,
        ] {
            for (value, expected) in [
                (None, true),
                (Some(OsStr::new("0")), false),
                (Some(OsStr::new("1")), true),
            ] {
                assert_eq!(parse_qwen4exp_decode_flag(value, name).unwrap(), expected);
            }
            for value in ["", "true", "false", " 1", "1 ", "2"] {
                let error = parse_qwen4exp_decode_flag(Some(OsStr::new(value)), name).unwrap_err();
                assert_eq!(error.to_string(), format!("{name} must be 0 or 1"));
            }
            #[cfg(unix)]
            {
                use std::os::unix::ffi::OsStringExt;
                let invalid = std::ffi::OsString::from_vec(vec![0xff]);
                let error = parse_qwen4exp_decode_flag(Some(&invalid), name).unwrap_err();
                assert_eq!(error.to_string(), format!("{name} must be 0 or 1"));
            }
        }
    }

    #[test]
    fn muse_math_flags_follow_the_documented_contract() {
        for name in [MUSE_SPLIT_DECODE_ENV, MUSE_MATRIX_PREFILL_ENV] {
            for (value, expected) in [(None, true), (Some("0"), false), (Some("1"), true)] {
                assert_eq!(parse_math_flag(name, value).unwrap(), expected);
            }
            for value in ["", "true", "false", " 1", "1 ", "2"] {
                let error = parse_math_flag(name, Some(value)).unwrap_err();
                assert_eq!(
                    error.to_string(),
                    format!("{name} must be 0 or 1, got {value:?}")
                );
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn muse_environment_reader_reports_non_utf8_values() {
        use std::os::unix::ffi::OsStringExt;

        for name in [MUSE_SPLIT_DECODE_ENV, MUSE_MATRIX_PREFILL_ENV] {
            let invalid = std::ffi::OsString::from_vec(vec![0xff]);
            let read_result = Err(std::env::VarError::NotUnicode(invalid));
            let error = read_math_flag_result(name, read_result).unwrap_err();
            assert_eq!(error.to_string(), format!("read {name}"));
        }
    }

    #[test]
    fn deepseek_v4_chunk_parser_and_non_utf8_wrapper_mapping_are_pinned() {
        for (value, expected) in [
            (None, DEEPSEEK_V4_PREFILL_DEFAULT_TOKENS),
            (Some("1"), 1),
            (Some("2048"), 2_048),
            (Some("4096"), DEEPSEEK_V4_PREFILL_MAX_TOKENS),
        ] {
            assert_eq!(
                parse_deepseek_v4_prefill_chunk_tokens(value).unwrap(),
                expected
            );
        }
        for (value, expected_error) in [
            (
                "nope",
                "QWEN_DSV4_PREFILL_CHUNK_TOKENS=\"nope\" is not an integer",
            ),
            (
                "0",
                "QWEN_DSV4_PREFILL_CHUNK_TOKENS must be in 1..=4096, got 0",
            ),
            (
                "4097",
                "QWEN_DSV4_PREFILL_CHUNK_TOKENS must be in 1..=4096, got 4097",
            ),
            (
                "-1",
                "QWEN_DSV4_PREFILL_CHUNK_TOKENS=\"-1\" is not an integer",
            ),
        ] {
            let error = parse_deepseek_v4_prefill_chunk_tokens(Some(value)).unwrap_err();
            assert_eq!(error.to_string(), expected_error);
        }

        let overflow = format!("{}0", usize::MAX);
        let error = parse_deepseek_v4_prefill_chunk_tokens(Some(&overflow)).unwrap_err();
        assert_eq!(
            error.to_string(),
            format!("QWEN_DSV4_PREFILL_CHUNK_TOKENS={overflow:?} is not an integer")
        );

        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            let invalid = std::ffi::OsString::from_vec(vec![0xff]);
            assert_eq!(
                deepseek_v4_prefill_chunk_tokens_from_read_result(Err(
                    std::env::VarError::NotUnicode(invalid),
                ))
                .unwrap(),
                DEEPSEEK_V4_PREFILL_DEFAULT_TOKENS
            );
        }
    }
}
