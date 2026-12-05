use super::*;
use crate::gguf::GgufFile;
use crate::metal::{dispatch_census_begin, dispatch_census_take};
use crate::qwen4exp_composition_trace::{
    Qwen4ExpCompositionTraceBanks, Qwen4ExpCompositionTracePhase, Qwen4ExpCompositionTraceRecord,
    with_qwen4exp_composition_trace,
};
use crate::qwen4exp_ple::PleIq4NlTable;
use crate::qwen4exp_residency::Qwen4ExpMetalWeightPlan;
use crate::qwen4exp_runtime::{forward_qwen4exp_text_token_sync, prefill_command_ranges_from};
use crate::qwen4exp_text_session::{
    Qwen4ExpRowLogitsBank, Qwen4ExpRowLogitsPlan, Qwen4ExpTextSessionMetalWeights,
    Qwen4ExpTextSessionMetalWorkspace, Qwen4ExpTextSessionPlan, encode_qwen4exp_text_packed,
    encode_qwen4exp_text_packed_with_row_outputs,
};
use crate::test_fixtures::Fixture;
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandQueue};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufWriter, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::rc::Rc;

#[path = "boundary.rs"]
pub(crate) mod boundary;
#[path = "decisions.rs"]
pub(crate) mod decisions;
#[path = "seam.rs"]
pub(crate) mod seam;

const MODEL: Fixture = Fixture {
    id: "qwen4-35b-a3b-ud-q4_k_xl",
    env: &[],
    filename: "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
};

/// Input forced token IDs for the released Qwen4 packed-precision witness.
const REPLAY_IDS_ENV: &str = "QWEN_QWEN4_REPLAY_IDS";
/// Comma-separated positions at which the packed-precision witness saves logits and HC streams.
const REPLAY_STEPS_ENV: &str = "QWEN_QWEN4_REPLAY_STEPS";
/// File prefix for the serial, perturbed and packed artifacts for one forced-ID corpus.
const REPLAY_OUTPUT_ENV: &str = "QWEN_QWEN4_REPLAY_OUTPUT";

const PACKED_CAPACITY: usize = 2048;
const HC_LAYERS: [u32; 5] = [0, 1, 3, 19, 39];

type TestResult<T> = Result<T, Box<dyn std::error::Error>>;

struct ReplayInput {
    ids: Vec<u32>,
    steps: BTreeSet<usize>,
    path: PathBuf,
}

impl ReplayInput {
    fn load() -> TestResult<Self> {
        let ids = std::fs::read_to_string(
            std::env::var_os(REPLAY_IDS_ENV).expect("set QWEN_QWEN4_REPLAY_IDS"),
        )?
        .split_ascii_whitespace()
        .map(str::parse)
        .collect::<Result<Vec<_>, _>>()?;
        let positions = std::env::var_os(REPLAY_STEPS_ENV)
            .expect("set QWEN_QWEN4_REPLAY_STEPS")
            .to_string_lossy()
            .split(',')
            .map(|s| s.trim().parse())
            .collect::<Result<Vec<usize>, _>>()?;
        let steps = positions.iter().copied().collect::<BTreeSet<_>>();
        assert!(ids.len() >= 2 && !steps.is_empty());
        assert_eq!(steps.len(), positions.len(), "duplicate capture steps");
        assert!(*steps.last().unwrap() < ids.len());
        Ok(Self {
            ids,
            steps,
            path: std::env::var_os(REPLAY_OUTPUT_ENV)
                .expect("set QWEN_QWEN4_REPLAY_OUTPUT")
                .into(),
        })
    }
}

struct Output {
    logits: BufWriter<std::fs::File>,
    hc: BufWriter<std::fs::File>,
    nll: f64,
    count: usize,
}

fn create_arm_artifact(path: &Path, arm: &str, suffix: &str) -> std::io::Result<std::fs::File> {
    let mut file = path.as_os_str().to_os_string();
    file.push(format!(".{arm}.{suffix}"));
    std::fs::File::options()
        .write(true)
        .create_new(true)
        .open(file)
}

impl Output {
    fn new(path: &Path, arm: &str, vocab: usize, captures: usize) -> TestResult<Self> {
        let open = |suffix| create_arm_artifact(path, arm, suffix);
        let mut logits = BufWriter::new(open("bin")?);
        logits.write_all(b"GLMREF01")?;
        logits.write_all(&(vocab as u32).to_le_bytes())?;
        logits.write_all(&(captures as u32).to_le_bytes())?;
        Ok(Self {
            logits,
            hc: BufWriter::new(open("hc.f32")?),
            nll: 0.0,
            count: 0,
        })
    }

    fn row(&mut self, input: &ReplayInput, position: usize, row: &[f32]) -> TestResult<()> {
        assert!(
            row.iter().all(|logit| logit.is_finite()),
            "nonfinite row {position}"
        );
        if let Some(&next) = input.ids.get(position + 1) {
            let peak = f64::from(row.iter().copied().reduce(f32::max).unwrap());
            let denom = row
                .iter()
                .map(|&value| (f64::from(value) - peak).exp())
                .sum::<f64>();
            self.nll += denom.ln() + peak - f64::from(row[next as usize]);
            self.count += 1;
        }
        if input.steps.contains(&position) {
            self.logits.write_all(&(position as u32).to_le_bytes())?;
            self.logits.write_all(&input.ids[position].to_le_bytes())?;
            self.logits.write_all(bytemuck::cast_slice(row))?;
        }
        Ok(())
    }

    fn hc(
        &mut self,
        banks: &Qwen4ExpCompositionTraceBanks,
        records: &[Qwen4ExpCompositionTraceRecord],
    ) -> TestResult<()> {
        for layer in HC_LAYERS {
            let record = records
                .iter()
                .find(|record| {
                    record.stage.phase == Qwen4ExpCompositionTracePhase::LayerOutput
                        && record.stage.layer == layer
                })
                .unwrap_or_else(|| {
                    panic!(
                        "missing layer {layer} HC at position {}",
                        banks.target_position
                    )
                });
            assert_eq!(record.width, banks.maximum_width);
            let view = banks.record_values(*record);
            // The synchronous forward has completed and the capture bank is not reused
            // while its allocation is being read.
            let values = unsafe {
                std::slice::from_raw_parts(
                    view.buffer
                        .contents()
                        .as_ptr()
                        .cast::<u8>()
                        .add(view.offset as usize)
                        .cast::<f32>(),
                    record.width,
                )
            };
            assert!(values.iter().all(|value| value.is_finite()));
            self.hc.write_all(bytemuck::cast_slice(values))?;
        }
        Ok(())
    }

    fn finish(mut self, arm: &str, input: &ReplayInput) -> TestResult<()> {
        assert_eq!(self.count, input.ids.len() - 1);
        self.logits.flush()?;
        self.hc.flush()?;
        let nll = self.nll / self.count as f64;
        let mut nll_file = create_arm_artifact(&input.path, arm, "nll.json")?;
        writeln!(
            nll_file,
            "{{\"count\": {}, \"mean\": {nll:.17}}}",
            self.count
        )?;
        eprintln!(
            "{arm} teacher_forced_mean_nll={:.10} count={}",
            nll, self.count
        );
        Ok(())
    }
}

struct ReplayModel<'a> {
    ctx: &'a MetalContext,
    weights: Qwen4ExpTextSessionMetalWeights<'a>,
    table: PleIq4NlTable<'a>,
    workspace: Qwen4ExpTextSessionMetalWorkspace,
    ple_round: PleBfloat,
    dense_end: usize,
    commands: Vec<Range<usize>>,
}

fn with_model(
    input: &ReplayInput,
    run: impl FnOnce(ReplayModel<'_>) -> TestResult<()>,
) -> TestResult<()> {
    let gguf = GgufFile::open(MODEL.required())?;
    let ctx = MetalContext::new()?;
    assert!(
        !ctx.tensor_ops_status().is_available(),
        "the witness requires the M4 fallback"
    );
    let plan = Qwen4ExpMetalWeightPlan::for_native(&ctx, &gguf)?;
    // The released QSA publishes each four-token pool into aligned storage.
    let capacity = input.ids.len().next_multiple_of(4);
    let session = Qwen4ExpTextSessionPlan::for_config_with_packed_prefill_tokens(
        &ctx,
        plan.config(),
        capacity,
        plan.memory_plan(),
        input.ids.len(),
    )?;
    let realized = crate::qwen4exp_residency::Qwen4ExpMetalWeights::realize(
        &ctx,
        &gguf,
        plan.admit(ctx.memory_signals())?,
    )?;
    let resident = realized.weights();
    let weights = Qwen4ExpTextSessionMetalWeights::bind(resident, capacity)?;
    let table = resident.ple_source().bind(&gguf)?;
    let mut workspace = Qwen4ExpTextSessionMetalWorkspace::from_admitted(
        &ctx,
        session.admit_after_residency(resident, ctx.memory_signals())?,
    )?;
    workspace.causal_executor = false;
    workspace.gpu_token_loop = false;
    assert_eq!(
        workspace.packed_prefill_capacity(),
        Some(PACKED_CAPACITY.min(input.ids.len()))
    );
    let geometry = workspace.geometry();
    assert_eq!(
        (
            geometry.layer_count(),
            geometry.hidden_size(),
            geometry.branch_count()
        ),
        (40, 2048, 4)
    );
    let dense_end = geometry
        .post_ple()
        .iter()
        .filter_map(|block| block.mixer().qsa().map(|g| g.output_width()))
        .min()
        .unwrap();
    assert_eq!(dense_end, 2051);
    let commands = prefill_command_ranges_from(
        0,
        input.ids.len(),
        workspace.packed_prefill_capacity(),
        workspace.packed_selected_capable(),
        dense_end,
    )?;
    eprintln!("planned packed ranges={commands:?}");
    assert!(commands.iter().all(|cmd| cmd.len() > 1));
    let ple_round = PleBfloat {
        weights: [
            resident.require_tensor("blk.1.ple_key.weight")?.clone(),
            resident.require_tensor("blk.1.ple_value.weight")?.clone(),
        ],
        rounded: MetalTensor::zeros_f32(&ctx, vec![geometry.hidden_size() as u64])?,
    };
    run(ReplayModel {
        ctx: &ctx,
        weights,
        table,
        workspace,
        ple_round,
        dense_end,
        commands,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    Serial,
    F16,
    F16AndBfloat,
}

impl Arm {
    fn name(self) -> &'static str {
        match self {
            Self::Serial => "serial",
            Self::F16 => "f16",
            Self::F16AndBfloat => "f16-bfloat",
        }
    }
}

fn census(label: &str, expected: &[(&str, usize)]) {
    let mut kernels = BTreeMap::new();
    for row in dispatch_census_take() {
        assert!(
            !row.encoder_concurrent,
            "unexpected concurrent dispatch in {label}"
        );
        *kernels.entry(row.kernel.to_string()).or_insert(0) += 1;
    }
    eprintln!("{label} kernels={kernels:?}");
    for &(kernel, count) in expected {
        assert_eq!(
            kernels.get(kernel).copied().unwrap_or(0),
            count,
            "{label} {kernel}"
        );
    }
}

fn replay_serial(
    model: &mut ReplayModel<'_>,
    input: &ReplayInput,
    arm: Arm,
    bulk: Option<&Rc<boundary::Probe>>,
) -> TestResult<()> {
    model.workspace.reset()?;
    let mut banks = Qwen4ExpCompositionTraceBanks::new(
        model.ctx,
        0,
        model.workspace.geometry().hyper_width(),
        512,
    )?;
    let mut out = Output::new(
        &input.path,
        arm.name(),
        model.workspace.geometry().vocab_size(),
        input.steps.len(),
    )?;
    for range in &model.commands {
        for position in range.clone() {
            let capture = bulk.is_none() && input.steps.contains(&position);
            let observed = position == range.start;
            if observed {
                dispatch_census_begin();
            }
            banks.target_position = position;
            // The diagnostic capture and arithmetic scopes do not choose a
            // different encoder or change when the serial history is committed.
            let mut forward = || -> TestResult<(Vec<f32>, Vec<Qwen4ExpCompositionTraceRecord>)> {
                let mut token = || {
                    let logits = forward_qwen4exp_text_token_sync(
                        model.ctx,
                        input.ids[position],
                        model.table,
                        &model.weights,
                        &mut model.workspace,
                    )?;
                    assert_eq!(logits.position(), position);
                    Ok::<_, crate::qwen4exp_runtime::Qwen4ExpRuntimeError>(
                        logits.as_slice().to_vec(),
                    )
                };
                let (row, records) = if capture {
                    with_qwen4exp_composition_trace(&banks, token)
                } else {
                    (token(), Vec::new())
                };
                Ok((row?, records))
            };
            let dense = position < model.dense_end;
            let bfloat = arm == Arm::F16AndBfloat && range.len() >= 16;
            let execute = || {
                if arm == Arm::Serial {
                    forward()
                } else {
                    with_f16_staging(dense, || {
                        if bfloat {
                            with_ple_bfloat(&model.ple_round, forward)
                        } else {
                            forward()
                        }
                    })
                }
            };
            let (row, records) = if let Some(probe) = bulk {
                boundary::with_visit(probe, position..position + 1, false, execute)?
            } else {
                execute()?
            };
            out.row(input, position, &row)?;
            if capture {
                out.hc(&banks, &records)?;
            }
            if observed {
                let f16 = arm != Arm::Serial;
                census(
                    &format!("{} position={position}", arm.name()),
                    &[
                        ("kernel_gdn_step_decay_f32", 30),
                        (
                            "kernel_mat_vec_q8_0_f16_operands_probe",
                            if f16 { 330 } else { 0 },
                        ),
                        ("kernel_mat_vec_q8_0_f32_lcpp", if f16 { 2 } else { 332 }),
                        (
                            "kernel_expert_native_q5_K_f16_operands_probe",
                            if f16 { 48 } else { 0 },
                        ),
                        (
                            "kernel_shared_swiglu_q8_0_f16_operands_probe",
                            if f16 { 40 } else { 0 },
                        ),
                        (
                            "kernel_qwen4exp_qsa_logits_f16_operands_probe",
                            if f16 && dense { 10 } else { 0 },
                        ),
                        (
                            "kernel_qwen4exp_qsa_softmax_value_f16_operands_probe",
                            if f16 && dense { 10 } else { 0 },
                        ),
                        (
                            "kernel_qwen4exp_bfloat_operand_probe",
                            if bfloat { 2 } else { 0 },
                        ),
                    ],
                );
            }
        }
        eprintln!("{} committed through {}", arm.name(), range.end);
    }
    if let Some(probe) = bulk {
        probe.write_layer_streams(input, arm.name(), &mut out)?;
    }
    out.finish(arm.name(), input)
}

fn packed_command(
    model: &mut ReplayModel<'_>,
    input: &ReplayInput,
    range: Range<usize>,
    mut logits: Option<&mut Qwen4ExpRowLogitsBank>,
) -> TestResult<()> {
    assert_eq!(model.workspace.committed_length(), range.start);
    let command = model.ctx.queue.commandBuffer().unwrap();
    let encoder = KernelEncoder::begin(&command);
    assert!(!encoder.is_concurrent() && !encoder.causal_mode && !encoder.gpu_owned());
    let row_sink = logits
        .as_mut()
        .map(|bank| bank.sink(range.clone()))
        .transpose()?;
    let pending = crate::qwen4exp_packed_prefill::with_packed_dtype_probe(|| {
        if let Some(sink) = row_sink.as_ref() {
            encode_qwen4exp_text_packed_with_row_outputs(
                model.ctx,
                &encoder,
                &input.ids[range.clone()],
                range.start,
                model.table,
                &model.weights,
                &mut model.workspace,
                None,
                Some(sink),
            )
        } else {
            encode_qwen4exp_text_packed(
                model.ctx,
                &encoder,
                &input.ids[range.clone()],
                range.start,
                model.table,
                &model.weights,
                &mut model.workspace,
            )
        }
    })?;
    drop(pending);
    encoder.end();
    command.commit();
    model.workspace.release_after()?;
    assert_eq!(model.workspace.committed_length(), range.end);
    Ok(())
}

fn replay_packed(mut model: ReplayModel<'_>, input: &ReplayInput) -> TestResult<()> {
    let geometry = model.workspace.geometry();
    let max_rows = model
        .commands
        .iter()
        .map(|range| range.len())
        .max()
        .unwrap();
    let plan = Qwen4ExpRowLogitsPlan::new(geometry, max_rows)?;
    let mut logits = Qwen4ExpRowLogitsBank::allocate(model.ctx, plan)?;
    let mut out = Output::new(
        &input.path,
        "packed",
        geometry.vocab_size(),
        input.steps.len(),
    )?;
    let commands = model.commands.clone();
    let mut packed_tail = Vec::with_capacity(commands.len());
    for range in &commands {
        dispatch_census_begin();
        packed_command(&mut model, input, range.clone(), Some(&mut logits))?;
        census(
            &format!("packed {range:?}"),
            &[
                ("kernel_gdn_step_decay_packed_nsg4_f32", 30),
                ("kernel_moe_route_bucket_slots_f32", 40),
            ],
        );
        let readout = logits.sink(range.clone())?.complete();
        for (row, position) in range.clone().enumerate() {
            out.row(input, position, readout.row(row).unwrap())?;
        }
        packed_tail.push(readout.row(range.len() - 1).unwrap().to_vec());
    }
    drop(logits);
    // The existing composition hook observes one row per command. Replay the
    // same command boundaries to read every requested HC row, and check that
    // stepping with the readout hook does not change the command's tail logits.
    let mut banks = Qwen4ExpCompositionTraceBanks::new(
        model.ctx,
        0,
        model.workspace.geometry().hyper_width(),
        512,
    )?;
    for &position in &input.steps {
        model.workspace.reset()?;
        for (index, range) in commands.iter().enumerate() {
            if range.contains(&position) {
                banks.target_position = position;
                let (result, records) = with_qwen4exp_composition_trace(&banks, || {
                    packed_command(&mut model, input, range.clone(), None)
                });
                result?;
                let tail = model.workspace.logits()?;
                assert_eq!(
                    bytemuck::cast_slice::<f32, u32>(tail.as_slice()),
                    bytemuck::cast_slice::<f32, u32>(&packed_tail[index]),
                    "capture changed packed command tail {range:?} at capture step {position}",
                );
                out.hc(&banks, &records)?;
                break;
            }
            packed_command(&mut model, input, range.clone(), None)?;
        }
    }
    out.finish("packed", input)
}

#[test]
#[ignore = "released Qwen4 forced-ID serial precision calibration on M4"]
fn qwen4_prefill_rounding_calibration() -> TestResult<()> {
    let input = ReplayInput::load()?;
    eprintln!("precision-change class. Capture steps: {:?}", input.steps);
    with_model(&input, |mut model| {
        for arm in [Arm::Serial, Arm::F16, Arm::F16AndBfloat] {
            replay_serial(&mut model, &input, arm, None)?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "released Qwen4 forced-ID CPU-staged serial quality reference"]
fn qwen4_prefill_serial_quality() -> TestResult<()> {
    let input = ReplayInput::load()?;
    with_model(&input, |mut model| {
        replay_serial(&mut model, &input, Arm::Serial, None)
    })
}

#[test]
#[ignore = "released Qwen4 packed requalification after serial precision calibration"]
fn qwen4_prefill_packed_judgment() -> TestResult<()> {
    let input = ReplayInput::load()?;
    with_model(&input, |model| replay_packed(model, &input))
}

#[test]
#[ignore = "released Qwen4 per-corpus mixed-staging calibration before packed judgment"]
fn qwen4_prefill_mixed_gate_control() -> TestResult<()> {
    let input = ReplayInput::load()?;
    with_model(&input, |mut model| {
        for arm in [Arm::Serial, Arm::F16AndBfloat] {
            let probe = boundary::Probe::for_layer_streams(&model, &input)?;
            replay_serial(&mut model, &input, arm, Some(&probe))?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "released Qwen4 packed logit, NLL and HC readouts for the amended gate"]
fn qwen4_prefill_mixed_gate_packed() -> TestResult<()> {
    let input = ReplayInput::load()?;
    with_model(&input, |mut model| {
        let geometry = model.workspace.geometry();
        let capacity = model.commands.iter().map(Range::len).max().unwrap();
        let mut bank = Qwen4ExpRowLogitsBank::allocate(
            model.ctx,
            Qwen4ExpRowLogitsPlan::new(geometry, capacity)?,
        )?;
        let mut out = Output::new(
            &input.path,
            "packed",
            geometry.vocab_size(),
            input.steps.len(),
        )?;
        let probe = boundary::Probe::for_layer_streams(&model, &input)?;
        for range in model.commands.clone() {
            dispatch_census_begin();
            boundary::with_visit(&probe, range.clone(), true, || {
                packed_command(&mut model, &input, range.clone(), Some(&mut bank))
            })?;
            census(
                &format!("packed {range:?}"),
                &[
                    ("kernel_gdn_step_decay_packed_nsg4_f32", 30),
                    ("kernel_moe_route_bucket_slots_f32", 40),
                ],
            );
            let readout = bank.sink(range.clone())?.complete();
            for (row, position) in range.enumerate() {
                out.row(&input, position, readout.row(row).unwrap())?;
            }
        }
        probe.write_layer_streams(&input, "packed", &mut out)?;
        out.finish("packed", &input)
    })
}
