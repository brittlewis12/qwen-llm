use crate::metal::{
    KernelEncoder, MetalContext, MetalError, MetalTensor, encode_copy_offset_f32, encode_silu_f32,
};
use crate::tensor::GgmlType;
use objc2_metal::{MTLDevice, MTLResource};
use std::{cell::RefCell, rc::Rc};

const REPLAY_LAYERS: [u32; 5] = [0, 1, 3, 19, 39];

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum Qwen4ExpCompositionTracePhase {
    LayerInput,
    AttentionInput,
    MixerOutput,
    AttentionOutput,
    FfnInput,
    MoeOutput,
    LayerOutput,
    PleOutput,
    PleEmbedding,
    PleGate,
    PleGatedValue,
    PleConvOut,
    ResultNorm,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct Qwen4ExpCompositionTraceStage {
    pub layer: u32,
    pub phase: Qwen4ExpCompositionTracePhase,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Qwen4ExpCompositionTraceRecord {
    pub stage: Qwen4ExpCompositionTraceStage,
    pub width: usize,
    pub ordinal: usize,
}

#[derive(Clone)]
pub(crate) struct Qwen4ExpCompositionTraceBanks {
    pub target_position: usize,
    pub maximum_width: usize,
    pub maximum_records: usize,
    pub values: MetalTensor,
    replay_ple: Option<ReplayPleCapture>,
}

#[derive(Clone)]
struct ReplayPleCapture {
    row_ids: Rc<RefCell<Option<Vec<u32>>>>,
    gate: MetalTensor,
}

impl Qwen4ExpCompositionTraceBanks {
    pub(crate) fn new(
        ctx: &MetalContext,
        target_position: usize,
        maximum_width: usize,
        maximum_records: usize,
    ) -> Result<Self, MetalError> {
        assert!(maximum_width > 0);
        assert!(maximum_records > 0);
        let elements = maximum_width
            .checked_mul(maximum_records)
            .expect("composition trace allocation overflow");
        assert!(u32::try_from(elements).is_ok());
        Ok(Self {
            target_position,
            maximum_width,
            maximum_records,
            values: MetalTensor::zeros_f32(
                ctx,
                vec![maximum_width as u64, maximum_records as u64],
            )?,
            replay_ple: None,
        })
    }

    pub(crate) fn record_values(&self, record: Qwen4ExpCompositionTraceRecord) -> MetalTensor {
        assert!(record.ordinal < self.maximum_records);
        assert!(record.width <= self.maximum_width);
        self.values.view_subrange(
            (record.ordinal * self.maximum_width) as u64,
            vec![record.width as u64],
        )
    }
}

#[derive(Clone)]
struct Qwen4ExpCompositionTraceBinding {
    banks: Qwen4ExpCompositionTraceBanks,
    records: std::rc::Rc<std::cell::RefCell<Vec<Qwen4ExpCompositionTraceRecord>>>,
}

thread_local! {
    static QWEN4EXP_DIAGNOSTIC_EXECUTION_RANGE: std::cell::Cell<Option<(usize, usize)>> = const {
        std::cell::Cell::new(None)
    };
    static QWEN4EXP_COMPOSITION_TRACE: std::cell::RefCell<Option<Qwen4ExpCompositionTraceBinding>> = const {
        std::cell::RefCell::new(None)
    };
    static QWEN4EXP_SERIAL_REPLAY_ENCODER: std::cell::Cell<Option<(usize, bool)>> = const {
        std::cell::Cell::new(None)
    };
}

fn with_qwen4exp_serial_replay_encoder<R>(position: usize, forward: impl FnOnce() -> R) -> R {
    struct EndObservation;
    impl Drop for EndObservation {
        fn drop(&mut self) {
            QWEN4EXP_SERIAL_REPLAY_ENCODER.set(None);
        }
    }
    assert!(QWEN4EXP_SERIAL_REPLAY_ENCODER.get().is_none());
    QWEN4EXP_SERIAL_REPLAY_ENCODER.set(Some((position, false)));
    let _end = EndObservation;
    let output = forward();
    assert_eq!(
        QWEN4EXP_SERIAL_REPLAY_ENCODER.get(),
        Some((position, true)),
        "replay must reach a CPU-owned serial encoder at position {position}",
    );
    output
}

pub(crate) fn observe_qwen4exp_serial_replay_encoder(enc: &KernelEncoder, position: usize) {
    if let Some(expected) = QWEN4EXP_SERIAL_REPLAY_ENCODER.get() {
        assert_eq!(expected, (position, false), "unexpected replay forward");
        assert!(!enc.is_concurrent() && !enc.causal_mode && !enc.gpu_owned());
        QWEN4EXP_SERIAL_REPLAY_ENCODER.set(Some((position, true)));
    }
}

pub(crate) fn with_qwen4exp_composition_trace<R>(
    banks: &Qwen4ExpCompositionTraceBanks,
    f: impl FnOnce() -> R,
) -> (R, Vec<Qwen4ExpCompositionTraceRecord>) {
    struct RestoreCapture(Option<Qwen4ExpCompositionTraceBinding>);

    impl Drop for RestoreCapture {
        fn drop(&mut self) {
            QWEN4EXP_COMPOSITION_TRACE.with(|slot| {
                *slot.borrow_mut() = self.0.take();
            });
        }
    }

    QWEN4EXP_DIAGNOSTIC_EXECUTION_RANGE.with(|slot| {
        assert!(
            slot.get().is_none(),
            "composition trace cannot begin inside an execution range"
        );
    });
    QWEN4EXP_COMPOSITION_TRACE.with(|slot| {
        assert!(slot.borrow().is_none(), "composition traces cannot nest");
    });
    let records = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let previous = QWEN4EXP_COMPOSITION_TRACE.with(|slot| {
        slot.borrow_mut().replace(Qwen4ExpCompositionTraceBinding {
            banks: banks.clone(),
            records: records.clone(),
        })
    });
    debug_assert!(previous.is_none());
    let _restore = RestoreCapture(previous);
    let result = f();
    let records = records.borrow().clone();
    (result, records)
}

pub(crate) fn with_qwen4exp_diagnostic_execution_range<R>(
    start_position: usize,
    rows: usize,
    f: impl FnOnce() -> R,
) -> R {
    assert!(rows > 0);
    start_position
        .checked_add(rows)
        .expect("composition trace range overflow");

    struct RestoreRange(Option<(usize, usize)>);

    impl Drop for RestoreRange {
        fn drop(&mut self) {
            QWEN4EXP_DIAGNOSTIC_EXECUTION_RANGE.with(|slot| slot.set(self.0));
        }
    }

    QWEN4EXP_DIAGNOSTIC_EXECUTION_RANGE.with(|slot| {
        assert!(
            slot.get().is_none(),
            "diagnostic execution ranges cannot nest"
        );
    });
    let previous = QWEN4EXP_DIAGNOSTIC_EXECUTION_RANGE.with(|slot| {
        let previous = slot.get();
        slot.set(Some((start_position, rows)));
        previous
    });
    debug_assert!(previous.is_none());
    let _restore = RestoreRange(previous);
    f()
}

pub(crate) fn qwen4exp_diagnostic_execution_range() -> Option<(usize, usize)> {
    QWEN4EXP_DIAGNOSTIC_EXECUTION_RANGE.with(|slot| slot.get())
}

pub(crate) fn qwen4exp_composition_trace_active() -> bool {
    QWEN4EXP_COMPOSITION_TRACE.with(|slot| slot.borrow().is_some())
}

/// Preserve the actual row IDs from scalar CPU staging in PLE head order.
pub(crate) fn capture_qwen4exp_replay_ple_row_ids(position: u64, row_ids: &[u32]) {
    QWEN4EXP_COMPOSITION_TRACE.with(|slot| {
        let binding = slot.borrow();
        if let Some(binding) = binding.as_ref()
            && binding.banks.target_position as u64 == position
            && let Some(replay) = &binding.banks.replay_ple
        {
            assert!(
                replay
                    .row_ids
                    .borrow_mut()
                    .replace(row_ids.to_vec())
                    .is_none()
            );
        }
    });
}

pub(crate) fn encode_qwen4exp_replay_ple(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    embedding: &MetalTensor,
    gated: &MetalTensor,
    conv_raw: &MetalTensor,
) -> Result<(), MetalError> {
    if let Some(gate) = qwen4exp_replay_ple_gate() {
        for (phase, source) in [
            (Qwen4ExpCompositionTracePhase::PleEmbedding, embedding),
            (Qwen4ExpCompositionTracePhase::PleGate, &gate),
            (Qwen4ExpCompositionTracePhase::PleGatedValue, gated),
            (Qwen4ExpCompositionTracePhase::PleConvOut, conv_raw),
        ] {
            encode_qwen4exp_composition_trace(
                ctx,
                enc,
                Qwen4ExpCompositionTraceStage { layer: 1, phase },
                source,
                source.n_elements() as usize,
            )?;
        }
    }
    Ok(())
}

pub(crate) fn qwen4exp_replay_ple_gate() -> Option<MetalTensor> {
    QWEN4EXP_COMPOSITION_TRACE.with(|slot| {
        let binding = slot.borrow();
        let banks = &binding.as_ref()?.banks;
        let (start, rows) = qwen4exp_diagnostic_execution_range()?;
        if rows != 1 || start != banks.target_position {
            return None;
        }
        Some(banks.replay_ple.as_ref()?.gate.clone())
    })
}

pub(crate) fn encode_qwen4exp_replay_result_norm(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    hidden: &MetalTensor,
) -> Result<(), MetalError> {
    if qwen4exp_replay_ple_gate().is_none() {
        return Ok(());
    }
    encode_qwen4exp_composition_trace(
        ctx,
        enc,
        Qwen4ExpCompositionTraceStage {
            layer: u32::MAX,
            phase: Qwen4ExpCompositionTracePhase::ResultNorm,
        },
        hidden,
        hidden.n_elements() as usize,
    )
}

fn trace_error(detail: impl Into<String>) -> MetalError {
    MetalError::BadShape {
        kernel: "qwen4exp_composition_trace",
        detail: detail.into(),
    }
}

pub(crate) fn encode_qwen4exp_composition_trace(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    stage: Qwen4ExpCompositionTraceStage,
    source: &MetalTensor,
    row_width: usize,
) -> Result<(), MetalError> {
    QWEN4EXP_COMPOSITION_TRACE.with(|slot| {
        let binding = slot.borrow();
        let Some(binding) = binding.as_ref() else {
            return Ok(());
        };
        if binding.banks.replay_ple.is_some()
            && !match stage.phase {
                Qwen4ExpCompositionTracePhase::LayerOutput => REPLAY_LAYERS.contains(&stage.layer),
                Qwen4ExpCompositionTracePhase::PleEmbedding
                | Qwen4ExpCompositionTracePhase::PleGate
                | Qwen4ExpCompositionTracePhase::PleGatedValue
                | Qwen4ExpCompositionTracePhase::PleConvOut
                | Qwen4ExpCompositionTracePhase::ResultNorm => true,
                _ => false,
            }
        {
            return Ok(());
        }
        let (start_position, rows) = QWEN4EXP_DIAGNOSTIC_EXECUTION_RANGE
            .with(|slot| slot.get())
            .ok_or_else(|| trace_error("active capture has no execution range"))?;
        let end_position = start_position
            .checked_add(rows)
            .ok_or_else(|| trace_error("execution range overflow"))?;
        if binding.banks.target_position < start_position
            || binding.banks.target_position >= end_position
        {
            return Ok(());
        }
        let expected_elements = row_width
            .checked_mul(rows)
            .ok_or_else(|| trace_error("source element count overflow"))?;
        if source.dtype != GgmlType::F32 || source.n_elements() as usize != expected_elements {
            return Err(trace_error(format!(
                "source must be F32 with {expected_elements} elements, got {:?} {}",
                source.dtype,
                source.n_elements()
            )));
        }
        if source.buffer.device().registryID() != ctx.device.registryID() {
            return Err(trace_error("source belongs to a different Metal device"));
        }
        if row_width > binding.banks.maximum_width {
            return Err(trace_error(format!(
                "row width {row_width} exceeds capture width {}",
                binding.banks.maximum_width
            )));
        }
        let mut records = binding.records.borrow_mut();
        if records.iter().any(|record| record.stage == stage) {
            return Err(trace_error(format!("stage {stage:?} was captured twice")));
        }
        let ordinal = records.len();
        if ordinal >= binding.banks.maximum_records {
            return Err(trace_error(format!(
                "record {ordinal} exceeds capture capacity {}",
                binding.banks.maximum_records
            )));
        }
        let record = Qwen4ExpCompositionTraceRecord {
            stage,
            width: row_width,
            ordinal,
        };
        let destination = binding.banks.record_values(record);
        let source_row = binding.banks.target_position - start_position;
        let _tag = crate::metal::dispatch_census_tag_scope(|| {
            format!(
                "qwen4exp.composition_trace.layer{}.phase{:?}",
                stage.layer, stage.phase
            )
        });
        if stage.phase == Qwen4ExpCompositionTracePhase::PleConvOut {
            // The scalar PLE epilogue stores the convolution before applying
            // SiLU. Capture its activated value into the trace bank.
            if rows != 1 {
                return Err(trace_error(
                    "PLE convolution replay capture requires scalar decode",
                ));
            }
            encode_silu_f32(ctx, enc, source, &destination)?;
        } else {
            encode_copy_offset_f32(
                ctx,
                enc,
                source,
                source_row * row_width,
                &destination,
                row_width,
            )?;
        }
        records.push(record);
        Ok(())
    })
}

mod replay {
    use super::*;
    use crate::gguf::GgufFile;
    use crate::qwen4exp::{MixerKind, Qwen4ExpConfig};
    use crate::qwen4exp_qsa::{
        Qwen4ExpQsaDecisionCaptureBanks, QwenSparseAttentionMetalGeometry,
        with_qwen4exp_qsa_decision_capture,
    };
    use crate::qwen4exp_runtime::{
        Qwen4ExpDecodeBatch, Qwen4ExpDecodeOptions, Qwen4ExpLoadedModel, Qwen4ExpRuntimeError,
        Qwen4ExpSessionCapacity, Qwen4ExpTextRunner,
    };
    use crate::qwen4exp_text_session::Qwen4ExpCompletedLogits;
    use crate::test_fixtures::Fixture;
    use objc2_metal::MTLBuffer;
    use std::collections::BTreeSet;
    use std::fs::{File, read_to_string};
    use std::io::{self, BufReader, BufWriter, Read, Write};
    use std::path::{Path, PathBuf};

    const QWEN4_35B_UD_Q4_K_XL: Fixture = Fixture {
        id: "qwen4-35b-a3b-ud-q4_k_xl",
        env: &[],
        filename: "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
    };
    /// Whitespace-separated forced token IDs for the Qwen4 replay. Defaults
    /// to tests/fixtures/forced-ids-v1.txt.
    const QWEN4_REPLAY_IDS_ENV: &str = "QWEN_QWEN4_REPLAY_IDS";
    /// Comma-separated zero-based capture positions. The replay writes logits
    /// at every position. With the variable unset, it captures every step.
    const QWEN4_REPLAY_STEPS_ENV: &str = "QWEN_QWEN4_REPLAY_STEPS";
    /// Logits file for the ignored Qwen4 forced-ID witness; its sibling ends in
    /// .captures. Defaults to a process-specific file in the system temp dir.
    const QWEN4_REPLAY_OUTPUT_ENV: &str = "QWEN_QWEN4_REPLAY_OUTPUT";

    const HIDDEN: usize = 2048;
    const STREAMS: usize = 4;
    const PLE_HEADS: usize = 16;
    const REPLAY_F32_RECORDS: usize = REPLAY_LAYERS.len() + 5;

    #[test]
    #[ignore = "model witness: qwen4-35b-a3b-ud-q4_k_xl"]
    fn qwen4exp_forced_id_replay() -> Result<(), Box<dyn std::error::Error>> {
        let gguf = GgufFile::open(QWEN4_35B_UD_Q4_K_XL.required())?;
        let vocab = gguf
            .get_string_array_full("tokenizer.ggml.tokens")?
            .expect("GGUF vocabulary is required");
        let config = Qwen4ExpConfig::from_gguf(&gguf)?;
        assert_eq!(config.hidden_size as usize, HIDDEN);
        assert_eq!(config.vocab_size as usize, vocab.len());
        assert_eq!(vocab.len(), 248_320);
        let ids_path = std::env::var_os(QWEN4_REPLAY_IDS_ENV)
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/forced-ids-v1.txt")
            });
        let ids = parse_ids(&read_to_string(&ids_path)?, vocab.len())?;
        let capture_steps = std::env::var_os(QWEN4_REPLAY_STEPS_ENV)
            .map(|steps| parse_capture_steps(&steps.to_string_lossy(), ids.len()))
            .transpose()?;
        let capture_at = |position| {
            capture_steps
                .as_ref()
                .is_none_or(|steps| steps.contains(&position))
        };

        let ctx = MetalContext::new()?;
        let capacity = Qwen4ExpSessionCapacity::for_forward_limit(&config, ids.len())?;
        let qsa_layers: Vec<_> = (0..config.layer_count)
            .filter(|&layer| config.mixer_kind(layer) == Some(MixerKind::QwenSparseAttention))
            .collect();
        let qsa_capacity = capacity.qsa_physical_capacity();
        let qsa =
            QwenSparseAttentionMetalGeometry::from_config(&config, qsa_layers[0], qsa_capacity)?;
        let uses_selector =
            |position: usize| (position + 1) / qsa.compression_ratio() > qsa.block_budget();
        let mut decision = (0..ids.len())
            .find(|&position| capture_at(position) && uses_selector(position))
            .map(|position| {
                Qwen4ExpQsaDecisionCaptureBanks::new(&ctx, &config, qsa_capacity, position, 1)
            })
            .transpose()?;
        let mut loaded = Qwen4ExpLoadedModel::load_with_decode_options(
            &ctx,
            &gguf,
            capacity,
            None,
            Qwen4ExpDecodeOptions {
                causal_executor: false,
                gpu_token_loop: false,
                ..Default::default()
            },
        )?;
        let mut runner = loaded.create_runner(&ctx)?;
        assert_eq!(runner.packed_prefill_capacity(), None);
        assert!(!runner.gpu_token_loop_enabled());
        let Err(error) = Qwen4ExpDecodeBatch::new(&runner, 2) else {
            panic!("batch constructor admitted unqualified dtypes");
        };
        assert!(
            error
                .to_string()
                .contains("batched decode does not support IQ4_NL token embeddings"),
            "{error}"
        );

        let output = replay_output_path()?;
        let mut captures_path = output.as_os_str().to_os_string();
        captures_path.push(".captures");
        let captures_path = PathBuf::from(captures_path);
        let create = |path: &Path| {
            File::options()
                .write(true)
                .create_new(true)
                .open(path)
                .map(BufWriter::new)
        };
        let mut logits_file = create(&output)?;
        let mut captures_file = create(&captures_path)?;
        logits_file.write_all(b"GLMREF01")?;
        logits_file.write_all(&(vocab.len() as u32).to_le_bytes())?;
        logits_file.write_all(&(ids.len() as u32).to_le_bytes())?;
        captures_file.write_all(b"GLMCAP01")?;
        eprintln!("Logits: {}", output.display());
        eprintln!("Captures: {}", captures_path.display());

        let mut banks =
            Qwen4ExpCompositionTraceBanks::new(&ctx, 0, HIDDEN * STREAMS, REPLAY_F32_RECORDS)?;
        let row_ids = Rc::new(RefCell::new(None));
        banks.replay_ple = Some(ReplayPleCapture {
            row_ids: row_ids.clone(),
            gate: MetalTensor::zeros_f32(&ctx, vec![STREAMS as u64])?,
        });
        for (position, &token) in ids.iter().enumerate() {
            let mut selected_capture = decision
                .as_mut()
                .filter(|_| capture_at(position) && uses_selector(position));
            let (logits, records) = if capture_at(position) {
                banks.target_position = position;
                let (logits, records) = if let Some(decision) = selected_capture.as_deref_mut() {
                    decision.start_position = position;
                    let (result, selected) = with_qwen4exp_qsa_decision_capture(decision, || {
                        with_qwen4exp_composition_trace(&banks, || {
                            replay_token(&mut runner, position, token)
                        })
                    });
                    let layers: BTreeSet<_> = selected.iter().map(|record| record.layer).collect();
                    assert_eq!(layers.into_iter().collect::<Vec<_>>(), qsa_layers);
                    assert_eq!(selected.len(), qsa_layers.len());
                    assert!(
                        selected
                            .iter()
                            .all(|r| r.start_position == position && r.query_count == 1)
                    );
                    result
                } else {
                    with_qwen4exp_composition_trace(&banks, || {
                        replay_token(&mut runner, position, token)
                    })
                };
                (logits, Some(records))
            } else {
                (replay_token(&mut runner, position, token), None)
            };
            let logits = logits?;
            assert_eq!(logits.position(), position);
            assert_eq!(logits.as_slice().len(), vocab.len());
            assert!(
                logits.as_slice().iter().all(|value| value.is_finite()),
                "nonfinite logits at position {position}"
            );
            logits_file.write_all(&(position as u32).to_le_bytes())?;
            logits_file.write_all(&token.to_le_bytes())?;
            logits_file.write_all(bytemuck::cast_slice(logits.as_slice()))?;
            if let Some(records) = records {
                write_captures(&mut captures_file, position as u32, &banks, &records)?;
                let rows = row_ids.borrow_mut().take().expect("missing PLE row IDs");
                assert_eq!(rows.len(), PLE_HEADS);
                assert!(rows.iter().all(|&id| i32::try_from(id).is_ok()));
                write_record(
                    &mut captures_file,
                    position as u32,
                    u32::MAX,
                    "ple_rows",
                    GgmlType::I32,
                    [PLE_HEADS as i64, 1, 1, 1],
                    bytemuck::cast_slice(&rows),
                )?;
                write_qsa_captures(
                    &mut captures_file,
                    position,
                    &qsa_layers,
                    qsa,
                    selected_capture.as_deref(),
                )?;
            }
            if position + 1 == ids.len() {
                print_top_ten(logits.as_slice(), &vocab);
            }
        }
        logits_file.flush()?;
        captures_file.flush()?;

        // An uninstrumented replay must return the same logit bits at every position.
        runner.reset()?;
        let mut captured_logits = BufReader::new(File::open(&output)?);
        let mut header = [0u8; 16];
        captured_logits.read_exact(&mut header)?;
        let mut row = vec![0u8; vocab.len() * size_of::<f32>()];
        for (position, &token) in ids.iter().enumerate() {
            let mut step = [0u8; 8];
            captured_logits.read_exact(&mut step)?;
            captured_logits.read_exact(&mut row)?;
            let logits = replay_token(&mut runner, position, token)?;
            assert!(
                row == bytemuck::cast_slice::<f32, u8>(logits.as_slice()),
                "composition tracing changed logits at position {position}"
            );
            if position == 0 && ids.len() > 1 {
                runner.configure_causal_executor(true);
                let Err(error) = runner.forward_token(ids[1]) else {
                    panic!("causal forward admitted unqualified dtypes");
                };
                assert!(
                    error
                        .to_string()
                        .contains("causal forward does not support IQ4_NL token embeddings"),
                    "{error}"
                );
                runner.configure_causal_executor(false);
                assert_eq!(runner.next_position(), 1);
                runner.configure_gpu_token_loop(true);
                let mut sampler = crate::sampling::Sampler::new(Default::default())?;
                let error = runner
                    .generate_gpu_tokens(&mut sampler, 2, &[], |_| {
                        panic!("GPU feedback ran with scalar-only weights")
                    })
                    .unwrap_err();
                assert!(
                    error
                        .to_string()
                        .contains("GPU inputs do not support IQ4_NL token embeddings"),
                    "{error}"
                );
                runner.configure_gpu_token_loop(false);
                assert_eq!(runner.next_position(), 1);
            }
        }
        eprintln!("All {} rows matched with capture disabled", ids.len());
        Ok(())
    }

    fn replay_token<'run>(
        runner: &'run mut Qwen4ExpTextRunner<'_, '_, '_>,
        position: usize,
        token: u32,
    ) -> Result<Qwen4ExpCompletedLogits<'run>, Qwen4ExpRuntimeError> {
        with_qwen4exp_serial_replay_encoder(position, || runner.forward_token(token))
    }

    fn parse_ids(text: &str, vocab: usize) -> io::Result<Vec<u32>> {
        let ids: Vec<_> = text
            .split_ascii_whitespace()
            .enumerate()
            .map(|(position, id)| {
                id.parse::<u32>()
                    .ok()
                    .filter(|&id| (id as usize) < vocab)
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("invalid forced token {id:?} at position {position}"),
                        )
                    })
            })
            .collect::<io::Result<_>>()?;
        if ids.is_empty() || u32::try_from(ids.len()).is_err() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid forced token count",
            ));
        }
        Ok(ids)
    }

    fn parse_capture_steps(text: &str, count: usize) -> io::Result<BTreeSet<usize>> {
        let mut steps = BTreeSet::new();
        for step in text.split(',') {
            let position = step
                .trim()
                .parse::<usize>()
                .ok()
                .filter(|&pos| pos < count)
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("capture position {step:?} outside 0..{count}"),
                    )
                })?;
            if !steps.insert(position) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("duplicate capture position {position}"),
                ));
            }
        }
        Ok(steps)
    }

    fn replay_output_path() -> io::Result<PathBuf> {
        let output = std::env::var_os(QWEN4_REPLAY_OUTPUT_ENV)
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                std::env::temp_dir().join(format!("qwen4-forced-replay-{}.bin", std::process::id()))
            });
        let parent = output.parent().filter(|path| !path.as_os_str().is_empty());
        let parent = parent.unwrap_or_else(|| Path::new(".")).canonicalize()?;
        let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()?;
        if parent.starts_with(workspace) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Qwen4 replay output must be outside the repository",
            ));
        }
        let filename = output.file_name().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "Qwen4 replay output needs a filename",
            )
        })?;
        Ok(parent.join(filename))
    }

    fn write_captures(
        file: &mut impl Write,
        position: u32,
        banks: &Qwen4ExpCompositionTraceBanks,
        records: &[Qwen4ExpCompositionTraceRecord],
    ) -> io::Result<()> {
        use Qwen4ExpCompositionTracePhase::*;
        assert_eq!(records.len(), REPLAY_F32_RECORDS);
        for &record in records {
            let (name, layer, width, streams) = match record.stage.phase {
                LayerOutput => ("l_last", record.stage.layer, HIDDEN, STREAMS),
                PleEmbedding => ("ple_embd", u32::MAX, HIDDEN, 1),
                PleGate => ("ple_gate", 1, 1, STREAMS),
                PleGatedValue => ("ple_gated_value", 1, HIDDEN, STREAMS),
                PleConvOut => ("ple_conv_out", 1, HIDDEN, STREAMS),
                ResultNorm => ("result_norm", u32::MAX, HIDDEN, 1),
                phase => panic!("unexpected replay capture phase {phase:?}"),
            };
            assert_eq!(record.width, width * streams);
            let tensor = banks.record_values(record);
            let values = capture_values::<f32>(&tensor, GgmlType::F32);
            assert!(
                values.iter().all(|value| value.is_finite()),
                "{name} at {position}"
            );
            write_record(
                file,
                position,
                layer,
                name,
                GgmlType::F32,
                [width as i64, streams as i64, 1, 1],
                bytemuck::cast_slice(values),
            )?;
        }
        Ok(())
    }

    fn capture_values<T: bytemuck::Pod>(tensor: &MetalTensor, dtype: GgmlType) -> &[T] {
        assert_eq!(tensor.dtype, dtype);
        assert!(matches!(dtype, GgmlType::I32 | GgmlType::F32));
        assert_eq!(size_of::<T>(), 4);
        // The trace owns the allocation and the scalar forward has released
        // its completed command before serialization.
        unsafe {
            std::slice::from_raw_parts(
                tensor
                    .buffer
                    .contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(tensor.offset as usize)
                    .cast::<T>(),
                tensor.n_elements() as usize,
            )
        }
    }

    fn oracle_qsa_extents(length: usize, ratio: usize, budget: usize) -> (usize, usize) {
        // llama.cpp pads the KV extent in blocks of 256 and the pool count
        // (including a sentinel) in blocks of 64 for serial Metal decoding.
        let padded_pools = (length / ratio + 1).next_multiple_of(64);
        (padded_pools.min(budget), length.next_multiple_of(256))
    }

    fn oracle_qsa_mask(
        length: usize,
        ratio: usize,
        kv_extent: usize,
        selected_pools: Option<&[i32]>,
    ) -> Vec<f32> {
        let mut mask = vec![f32::NEG_INFINITY; kv_extent];
        if let Some(blocks) = selected_pools {
            let visible = length / ratio;
            for &block in blocks {
                assert!(block >= 0 && (block as usize) < visible);
                let start = block as usize * ratio;
                mask[start..start + ratio].fill(0.0);
            }
            mask[visible * ratio..length].fill(0.0);
        } else {
            mask[..length].fill(0.0);
        }
        mask
    }

    fn write_qsa_captures(
        file: &mut impl Write,
        position: usize,
        layers: &[u32],
        geometry: QwenSparseAttentionMetalGeometry,
        capture: Option<&Qwen4ExpQsaDecisionCaptureBanks>,
    ) -> io::Result<()> {
        let length = position + 1;
        let ratio = geometry.compression_ratio();
        let budget = geometry.block_budget();
        let visible = length / ratio;
        let (top_count, kv_extent) = oracle_qsa_extents(length, ratio, budget);
        let dense_pools = (0..top_count as i32).collect::<Vec<_>>();
        for (ordinal, &layer) in layers.iter().enumerate() {
            let pools = if let Some(capture) = capture {
                assert_eq!(top_count, budget);
                assert_eq!(
                    capture_values::<i32>(&capture.visible_blocks, GgmlType::I32)[ordinal],
                    visible as i32
                );
                assert_eq!(
                    capture_values::<i32>(&capture.selected_count, GgmlType::I32)[ordinal],
                    budget as i32
                );
                assert_eq!(
                    capture_values::<i32>(&capture.selector_status, GgmlType::I32)[ordinal],
                    0
                );
                let blocks = capture_values::<i32>(&capture.selected_blocks, GgmlType::I32);
                let blocks = &blocks[ordinal * budget..(ordinal + 1) * budget];
                assert_eq!(blocks.iter().collect::<BTreeSet<_>>().len(), budget);
                blocks
            } else {
                assert!(visible <= budget);
                // All live pools and the tail participate in native dense
                // attention. The oracle includes padded pool IDs to fill top-k.
                &dense_pools
            };
            let mask = oracle_qsa_mask(length, ratio, kv_extent, capture.map(|_| pools));
            for (name, dtype, width, payload) in [
                (
                    "indexer_top_k",
                    GgmlType::I32,
                    pools.len(),
                    bytemuck::cast_slice(pools),
                ),
                (
                    "indexer_sel",
                    GgmlType::F32,
                    mask.len(),
                    bytemuck::cast_slice(&mask),
                ),
            ] {
                write_record(
                    file,
                    position as u32,
                    layer,
                    name,
                    dtype,
                    [width as i64, 1, 1, 1],
                    payload,
                )?;
            }
        }
        Ok(())
    }

    #[test]
    fn replay_inputs_and_qsa_padding_cover_capture_boundaries() {
        assert_eq!(
            parse_ids("0 3\n248044\t1", 248320).unwrap(),
            [0, 3, 248044, 1]
        );
        assert!(parse_ids("", 248320).is_err());
        assert!(parse_ids("1 248320", 248320).is_err());
        assert!(parse_ids("1 -1", 248320).is_err());
        assert_eq!(
            parse_capture_steps("3, 0", 4)
                .unwrap()
                .into_iter()
                .collect::<Vec<_>>(),
            [0, 3]
        );
        for invalid in ["", "4", "2,2", "-1", "0,"] {
            assert!(parse_capture_steps(invalid, 4).is_err(), "{invalid:?}");
        }
        for (length, expected) in [
            (1, (64, 256)),
            (255, (64, 256)),
            (256, (128, 256)),
            (257, (128, 512)),
            (2048, (512, 2048)),
            (2051, (512, 2304)),
            (2052, (512, 2304)),
        ] {
            assert_eq!(oracle_qsa_extents(length, 4, 512), expected);
        }
        let dense = oracle_qsa_mask(5, 4, 256, None);
        assert_eq!(&dense[..6], &[0.0, 0.0, 0.0, 0.0, 0.0, f32::NEG_INFINITY]);
        let sparse = oracle_qsa_mask(11, 4, 256, Some(&[1]));
        assert_eq!(
            sparse
                .iter()
                .enumerate()
                .filter_map(|(cell, &value)| (value == 0.0).then_some(cell))
                .collect::<Vec<_>>(),
            [4, 5, 6, 7, 8, 9, 10]
        );
    }

    // Match the oracle's enum values and base-name + layer representation.
    // Apple Silicon stores the Metal F32 and CPU I32 payloads little-endian.
    fn write_record(
        file: &mut impl Write,
        position: u32,
        layer: u32,
        name: &str,
        dtype: GgmlType,
        shape: [i64; 4],
        payload: &[u8],
    ) -> io::Result<()> {
        for value in [position, layer, 0, name.len() as u32] {
            file.write_all(&value.to_le_bytes())?;
        }
        file.write_all(name.as_bytes())?;
        file.write_all(&(dtype as u32).to_le_bytes())?;
        for extent in shape {
            file.write_all(&extent.to_le_bytes())?;
        }
        file.write_all(&(payload.len() as i64).to_le_bytes())?;
        file.write_all(payload)
    }

    fn print_top_ten(logits: &[f32], vocab: &[&str]) {
        let mut ids: Vec<_> = (0..logits.len()).collect();
        ids.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        eprintln!("Final position top-10 (id, logit, raw GGUF token):");
        for &id in &ids[..10] {
            eprintln!("{id:6} {:10.6} {:?}", logits[id], vocab[id]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::MTLCommandQueue;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    fn context() -> Option<MetalContext> {
        crate::test_fixtures::metal_context_or_skip()
    }

    #[test]
    fn diagnostic_scopes_reject_nesting_without_losing_outer_bindings() {
        assert_eq!(qwen4exp_diagnostic_execution_range(), None);
        with_qwen4exp_diagnostic_execution_range(17, 3, || {
            let nested = catch_unwind(AssertUnwindSafe(|| {
                with_qwen4exp_diagnostic_execution_range(20, 1, || ());
            }));
            assert!(nested.is_err());
            assert_eq!(qwen4exp_diagnostic_execution_range(), Some((17, 3)));
        });
        assert_eq!(qwen4exp_diagnostic_execution_range(), None);

        let Some(ctx) = context() else { return };
        let banks = Qwen4ExpCompositionTraceBanks::new(&ctx, 17, 8, 2).unwrap();
        let outer = catch_unwind(AssertUnwindSafe(|| {
            with_qwen4exp_composition_trace(&banks, || {
                let nested = catch_unwind(AssertUnwindSafe(|| {
                    with_qwen4exp_composition_trace(&banks, || ());
                }));
                assert!(nested.is_err());
                assert!(qwen4exp_composition_trace_active());
                panic!("exercise outer unwind restoration");
            });
        }));
        assert!(outer.is_err());
        assert!(!qwen4exp_composition_trace_active());
    }

    #[test]
    fn inactive_composition_trace_is_a_no_op() {
        let Some(ctx) = context() else { return };
        let source = MetalTensor::zeros_i32(&ctx, vec![1]).unwrap();
        let command = ctx.queue.commandBuffer().unwrap();
        let encoder = KernelEncoder::begin(&command);
        crate::metal::dispatch_census_begin();
        encode_qwen4exp_composition_trace(
            &ctx,
            &encoder,
            Qwen4ExpCompositionTraceStage {
                layer: 0,
                phase: Qwen4ExpCompositionTracePhase::LayerInput,
            },
            &source,
            usize::MAX,
        )
        .unwrap();
        assert!(crate::metal::dispatch_census_take().is_empty());
        encoder.end();
    }
}
