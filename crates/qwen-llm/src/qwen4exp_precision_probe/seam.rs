//! Test-only observation of the three-row dense frontier on the released model.

use super::boundary::{State, rrms, state};
use super::*;
use crate::metal::{encode_copy_offset_f32, encode_copy_offset_i32};
use crate::metal_forward::{encode_mat_vec_dispatch, encode_qwen4exp_prefill_mat_mat};
use crate::qwen4exp::MixerKind;
use crate::qwen4exp_composition_trace::{
    Qwen4ExpCompositionTracePhase as Phase, Qwen4ExpCompositionTraceStage as Stage,
};
use crate::qwen4exp_gdn::GatedDeltaNetMetalWeights;
use crate::qwen4exp_moe::{
    Qwen4ExpMoeMetalWorkspace, Qwen4ExpMoePackedMotorScratch, encode_qwen4exp_moe,
    encode_qwen4exp_moe_packed_motor_for_layer,
};
use crate::qwen4exp_post_ple_block::Qwen4ExpPostPleMixerMetalWeights;
use std::rc::Rc;

const BEGIN: usize = 2048;
const END: usize = 2051;
const ROWS: usize = END - BEGIN;
const LAYER: u32 = 13;
const ROUTERS: usize = LAYER as usize + 1;
const EXPERTS: usize = 256;
const TOP_K: usize = 8;

struct RouterBank {
    row: usize,
    rows: usize,
    scores: MetalTensor,
    ids: MetalTensor,
    weights: MetalTensor,
    next: Cell<usize>,
}

thread_local! {
    static ROUTES: RefCell<Option<Rc<RouterBank>>> = const { RefCell::new(None) };
}

fn with_routes<R>(
    ctx: &MetalContext,
    row: usize,
    rows: usize,
    first_layer: usize,
    forward: impl FnOnce() -> R,
) -> TestResult<(R, Rc<RouterBank>)> {
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            ROUTES.with(|slot| *slot.borrow_mut() = None);
        }
    }
    let bank = Rc::new(RouterBank {
        row,
        rows,
        scores: MetalTensor::zeros_f32(ctx, vec![EXPERTS as u64, ROUTERS as u64])?,
        ids: MetalTensor::zeros_i32(ctx, vec![TOP_K as u64, ROUTERS as u64])?,
        weights: MetalTensor::zeros_f32(ctx, vec![TOP_K as u64, ROUTERS as u64])?,
        next: Cell::new(first_layer),
    });
    ROUTES.with(|slot| {
        assert!(slot.borrow_mut().replace(bank.clone()).is_none());
    });
    let _clear = Clear;
    let result = forward();
    Ok((result, bank))
}

pub(crate) fn serial_route(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    scores: &MetalTensor,
    ids: &MetalTensor,
    weights: &MetalTensor,
) -> Result<(), MetalError> {
    observe_route(ctx, enc, None, 1, scores, ids, weights)
}

pub(crate) fn packed_route(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    layer: u32,
    rows: usize,
    scores: &MetalTensor,
    ids: &MetalTensor,
    weights: &MetalTensor,
) -> Result<(), MetalError> {
    observe_route(ctx, enc, Some(layer as usize), rows, scores, ids, weights)
}

fn observe_route(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    packed_layer: Option<usize>,
    rows: usize,
    scores: &MetalTensor,
    ids: &MetalTensor,
    weights: &MetalTensor,
) -> Result<(), MetalError> {
    ROUTES.with(|slot| {
        let binding = slot.borrow();
        let Some(bank) = binding.as_ref() else {
            return Ok(());
        };
        let layer = bank.next.get();
        if let Some(packed_layer) = packed_layer {
            assert_eq!(packed_layer, layer);
        }
        bank.next.set(layer + 1);
        assert_eq!(rows, bank.rows);
        if layer >= ROUTERS {
            return Ok(());
        }
        let dst = |tensor: &MetalTensor, width| {
            tensor.view_subrange((layer * width) as u64, vec![width as u64])
        };
        encode_copy_offset_f32(
            ctx,
            enc,
            scores,
            bank.row * EXPERTS,
            &dst(&bank.scores, EXPERTS),
            EXPERTS,
        )?;
        encode_copy_offset_i32(
            ctx,
            enc,
            ids,
            bank.row * TOP_K,
            &dst(&bank.ids, TOP_K),
            TOP_K,
        )?;
        encode_copy_offset_f32(
            ctx,
            enc,
            weights,
            bank.row * TOP_K,
            &dst(&bank.weights, TOP_K),
            TOP_K,
        )
    })
}

fn read<T: bytemuck::Pod>(tensor: &MetalTensor) -> &[T] {
    assert_eq!(size_of::<T>(), 4);
    // Views are read after the producer command has completed.
    unsafe {
        std::slice::from_raw_parts(
            tensor
                .buffer
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add(tensor.offset as usize)
                .cast(),
            tensor.n_elements() as usize,
        )
    }
}

struct Row {
    stages: BTreeMap<Stage, Vec<f32>>,
    routes: Rc<RouterBank>,
}

fn collect(
    banks: &Qwen4ExpCompositionTraceBanks,
    records: Vec<Qwen4ExpCompositionTraceRecord>,
    routes: Rc<RouterBank>,
) -> Row {
    assert_eq!(routes.next.get(), 40);
    let stages = records
        .into_iter()
        .filter(|r| r.stage.layer <= LAYER)
        .map(|r| (r.stage, read(&banks.record_values(r)).to_vec()))
        .collect();
    Row { stages, routes }
}

struct Seam {
    rows: Vec<Row>,
    conv: Vec<f32>,
}

fn serial(model: &mut ReplayModel<'_>, input: &ReplayInput, arm: Arm) -> TestResult<Seam> {
    model.workspace.reset()?;
    let mut banks = Qwen4ExpCompositionTraceBanks::new(model.ctx, 0, 8192, 512)?;
    let mut rows = Vec::new();
    for position in 0..END {
        let bfloat = arm == Arm::F16AndBfloat && position < BEGIN;
        let mut run = || -> TestResult<()> {
            let mut token = || -> TestResult<()> {
                let logits = forward_qwen4exp_text_token_sync(
                    model.ctx,
                    input.ids[position],
                    model.table,
                    &model.weights,
                    &mut model.workspace,
                )?;
                assert_eq!(logits.position(), position);
                Ok(())
            };
            if arm == Arm::Serial {
                token()
            } else {
                with_f16_staging(true, || {
                    if bfloat {
                        with_ple_bfloat(&model.ple_round, token)
                    } else {
                        token()
                    }
                })
            }
        };
        if position < BEGIN - 1 {
            run()?;
        } else {
            banks.target_position = position;
            let ((result, records), routes) = with_routes(model.ctx, 0, 1, 0, || {
                with_qwen4exp_composition_trace(&banks, run)
            })?;
            result?;
            rows.push(collect(&banks, records, routes));
        }
    }
    Ok(Seam {
        rows,
        conv: state(&model.workspace)
            .remove(&State::GdnConv(LAYER))
            .unwrap(),
    })
}

fn packed(model: &mut ReplayModel<'_>, input: &ReplayInput) -> TestResult<Seam> {
    let mut banks = Qwen4ExpCompositionTraceBanks::new(model.ctx, 0, 8192, 512)?;
    let mut rows = Vec::new();
    let mut conv = None;
    for position in BEGIN - 1..END {
        model.workspace.reset()?;
        banks.target_position = position;
        let range = if position < BEGIN {
            0..BEGIN
        } else {
            packed_command(model, input, 0..BEGIN, None)?;
            BEGIN..END
        };
        let ((result, records), routes) =
            with_routes(model.ctx, position - range.start, range.len(), 0, || {
                with_qwen4exp_composition_trace(&banks, || {
                    packed_command(model, input, range, None)
                })
            })?;
        result?;
        rows.push(collect(&banks, records, routes));
        if position >= BEGIN {
            let current = state(&model.workspace)
                .remove(&State::GdnConv(LAYER))
                .unwrap();
            if let Some(previous) = conv.as_ref() {
                assert_eq!(
                    previous, &current,
                    "capture changed packed convolution history"
                );
            } else {
                conv = Some(current);
            }
        }
    }
    Ok(Seam {
        rows,
        conv: conv.unwrap(),
    })
}

fn project(
    ctx: &MetalContext,
    layer: GatedDeltaNetMetalWeights<'_>,
    inputs: &[f32],
    arm: Option<Arm>,
) -> TestResult<Vec<f32>> {
    let g = layer.geometry;
    let input = MetalTensor::from_bytes(
        ctx,
        bytemuck::cast_slice(inputs),
        vec![g.hidden_size() as u64, ROWS as u64],
        GgmlType::F32,
    )?;
    let output = MetalTensor::zeros_f32(ctx, vec![g.conv_width() as u64, ROWS as u64])?;
    let command = ctx.queue.commandBuffer().unwrap();
    let encoder = KernelEncoder::begin(&command);
    if let Some(arm) = arm {
        for row in 0..ROWS {
            let x =
                input.view_subrange((row * g.hidden_size()) as u64, vec![g.hidden_size() as u64]);
            let y =
                output.view_subrange((row * g.conv_width()) as u64, vec![g.conv_width() as u64]);
            let encode = || {
                encode_mat_vec_dispatch(
                    ctx,
                    &encoder,
                    layer.qkv,
                    &x,
                    &y,
                    g.hidden_size(),
                    g.conv_width(),
                )
            };
            if arm == Arm::Serial {
                encode()?;
            } else {
                with_f16_staging(true, encode)?;
            }
        }
    } else {
        encode_qwen4exp_prefill_mat_mat(
            ctx,
            &encoder,
            layer.qkv,
            &input,
            &output,
            g.hidden_size(),
            g.conv_width(),
            ROWS,
        )?;
    }
    encoder.end();
    command.commit();
    command.waitUntilCompleted();
    assert_eq!(
        command.status(),
        objc2_metal::MTLCommandBufferStatus::Completed
    );
    Ok(read(&output).to_vec())
}

fn report(
    model: &ReplayModel<'_>,
    input: &ReplayInput,
    baseline: &Seam,
    f16: &Seam,
    mixed: &Seam,
    batch: &Seam,
) -> TestResult<()> {
    let Qwen4ExpPostPleMixerMetalWeights::GatedDeltaNet(layer) =
        model.weights.post_ple[LAYER as usize - 2].mixer
    else {
        panic!("layer {LAYER} must be GDN")
    };
    for (label, lineage, arm) in [
        ("serial", baseline, Some(Arm::Serial)),
        ("f16", f16, Some(Arm::F16)),
        ("mixed", mixed, Some(Arm::F16AndBfloat)),
        ("packed", batch, None),
    ] {
        let inputs = lineage.rows[1..]
            .iter()
            .flat_map(|r| {
                &r.stages[&Stage {
                    layer: LAYER,
                    phase: Phase::AttentionInput,
                }]
            })
            .copied()
            .collect::<Vec<_>>();
        let own = project(model.ctx, layer, &inputs, arm)?;
        assert_eq!(
            bytemuck::cast_slice::<f32, u32>(&own),
            bytemuck::cast_slice::<f32, u32>(&lineage.conv),
            "{label} GDN history differs from the three staged QKV rows",
        );
        let other = project(
            model.ctx,
            layer,
            &inputs,
            if arm.is_some() { None } else { Some(Arm::F16) },
        )?;
        eprintln!(
            "layer {LAYER} length {END} {label} history reproduces bitwise; alternate projection relative RMS {:.9e}",
            rrms(&own, &other)
        );
    }
    eprintln!(
        "layer {LAYER} length {END} convolution state relative RMS from serial: f16={:.9e} mixed={:.9e} packed={:.9e}",
        rrms(&baseline.conv, &f16.conv),
        rrms(&baseline.conv, &mixed.conv),
        rrms(&baseline.conv, &batch.conv)
    );

    let mut path = input.path.as_os_str().to_os_string();
    path.push(".seam.tsv");
    let mut file = BufWriter::new(
        std::fs::File::options()
            .write(true)
            .create_new(true)
            .open(path)?,
    );
    writeln!(
        file,
        "position\tlayer\tphase\tpacked_vs_serial\tf16_vs_serial\tmixed_vs_serial\tpacked_vs_mixed\tpacked_vs_f16\tpacked_ids\tmixed_ids\tf16_ids\tserial_ids\tpacked_cutoff_margin\tmixed_cutoff_margin"
    )?;
    for (index, position) in (BEGIN - 1..END).enumerate() {
        let slices = [baseline, f16, mixed, batch].map(|o| &o.rows[index]);
        let [base, half, staged, packed] = slices;
        for (&stage, values) in &base.stages {
            let serial = values.as_slice();
            let p = &packed.stages[&stage];
            let m = &staged.stages[&stage];
            let f = &half.stages[&stage];
            write!(
                file,
                "{position}\t{}\t{:?}\t{:.9e}\t{:.9e}\t{:.9e}\t{:.9e}\t{:.9e}",
                stage.layer,
                stage.phase,
                rrms(serial, p),
                rrms(serial, f),
                rrms(serial, m),
                rrms(m, p),
                rrms(f, p),
            )?;
            if stage.phase == Phase::MoeOutput {
                let layer = stage.layer as usize;
                let ids = |row: &Row| {
                    let mut selected =
                        read::<i32>(&row.routes.ids)[layer * TOP_K..(layer + 1) * TOP_K].to_vec();
                    selected.sort_unstable();
                    selected
                };
                let margin = |row: &Row| {
                    let mut scores = read::<f32>(&row.routes.scores)
                        [layer * EXPERTS..(layer + 1) * EXPERTS]
                        .to_vec();
                    scores.sort_unstable_by(|a, b| b.total_cmp(a));
                    scores[TOP_K - 1] - scores[TOP_K]
                };
                write!(
                    file,
                    "\t{:?}\t{:?}\t{:?}\t{:?}\t{:.9e}\t{:.9e}",
                    ids(packed),
                    ids(staged),
                    ids(half),
                    ids(base),
                    margin(packed),
                    margin(staged),
                )?;
            }
            writeln!(file)?;
        }
    }
    file.flush()?;
    cross_moe(model, mixed, batch)?;
    Ok(())
}

fn cross_moe(model: &ReplayModel<'_>, mixed: &Seam, batch: &Seam) -> TestResult<()> {
    const ROUTER_LAYER: u32 = 12;
    const WIDTH: usize = 2048;
    let ctx = model.ctx;
    let layer = model.weights.post_ple[ROUTER_LAYER as usize - 2].moe;
    let layer_index = ROUTER_LAYER as usize;
    let input_stage = Stage {
        layer: ROUTER_LAYER,
        phase: Phase::FfnInput,
    };
    let output_stage = Stage {
        layer: ROUTER_LAYER,
        phase: Phase::MoeOutput,
    };
    let scores = |bank: &RouterBank| {
        let row = &read::<f32>(&bank.scores)[layer_index * EXPERTS..(layer_index + 1) * EXPERTS];
        row[125] - row[159]
    };
    let ids = |bank: &RouterBank| {
        let mut row =
            read::<i32>(&bank.ids)[layer_index * TOP_K..(layer_index + 1) * TOP_K].to_vec();
        row.sort_unstable();
        row
    };
    for (label, origin, from_packed) in [("mixed", mixed, false), ("packed", batch, true)] {
        let inputs: Vec<f32> = origin.rows[1..]
            .iter()
            .flat_map(|r| r.stages[&input_stage].iter().copied())
            .collect();
        let chunk = MetalTensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&inputs),
            vec![WIDTH as u64, ROWS as u64],
            GgmlType::F32,
        )?;
        let row = chunk.view_subrange(((ROWS - 1) * WIDTH) as u64, vec![WIDTH as u64]);
        let serial_out = MetalTensor::zeros_f32(ctx, vec![WIDTH as u64])?;
        let mut workspace = Qwen4ExpMoeMetalWorkspace::new(ctx, layer.geometry)?;
        let scratch = Qwen4ExpMoePackedMotorScratch::new(ctx, layer.geometry, ROWS)?;
        let command = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&command);
        let (serial, serial_routes) = with_routes(ctx, 0, 1, layer_index, || -> TestResult<()> {
            let pending = with_f16_staging(true, || {
                encode_qwen4exp_moe(ctx, &enc, &row, layer, &mut workspace)
            })?;
            pending.output().encode_copy_to(ctx, &enc, &serial_out)?;
            Ok(())
        })?;
        serial?;
        let (packed, packed_routes) = with_routes(ctx, ROWS - 1, ROWS, layer_index, || {
            crate::qwen4exp_packed_prefill::with_packed_dtype_probe(|| {
                // The owning command retains the row inputs and scratch until completion.
                unsafe {
                    encode_qwen4exp_moe_packed_motor_for_layer(
                        ctx,
                        &enc,
                        &chunk,
                        layer,
                        &scratch,
                        ROWS,
                        ROUTER_LAYER,
                        MixerKind::GatedDeltaNet,
                    )
                }
            })
        })?;
        let packed = packed?;
        enc.end();
        command.commit();
        workspace.release_after()?;
        assert_eq!(serial_routes.next.get(), layer_index + 1);
        assert_eq!(packed_routes.next.get(), layer_index + 1);
        let packed_out = &read::<f32>(&packed)[(ROWS - 1) * WIDTH..];
        let serial_out = read::<f32>(&serial_out);
        let observed = origin.rows.last().unwrap();
        let expected = observed.stages[&output_stage].as_slice();
        let own = if from_packed { packed_out } else { serial_out };
        assert_eq!(
            bytemuck::cast_slice::<f32, u32>(own),
            bytemuck::cast_slice::<f32, u32>(expected),
        );
        let error = rrms(serial_out, packed_out);
        eprintln!(
            "layer {ROUTER_LAYER} position {} {label} input: serial/packed expert 125 minus 159 scores {:.9e}/{:.9e}; serial/packed IDs {:?}/{:?}; output relative RMS {error:.9e}",
            END - 1,
            scores(&serial_routes),
            scores(&packed_routes),
            ids(&serial_routes),
            ids(&packed_routes),
        );
        assert_eq!(ids(&serial_routes), ids(&packed_routes));
        assert_eq!(ids(&serial_routes), ids(&observed.routes));
        assert!(error <= 5e-4);
    }
    Ok(())
}

#[test]
#[ignore = "released Qwen4 v3 layer-13 convolution seam at the dense frontier on M4"]
fn qwen4_localize_layer13_prefill_seam() -> TestResult<()> {
    let input = ReplayInput::load()?;
    assert_eq!(input.ids.len(), 4309);
    with_model(&input, |mut model| {
        assert_eq!(model.commands[..2], [0..BEGIN, BEGIN..END]);
        let baseline = serial(&mut model, &input, Arm::Serial)?;
        eprintln!("captured serial through {END}");
        let f16 = serial(&mut model, &input, Arm::F16)?;
        eprintln!("captured f16 through {END}");
        let mixed = serial(&mut model, &input, Arm::F16AndBfloat)?;
        eprintln!("captured mixed through {END}");
        let batch = packed(&mut model, &input)?;
        eprintln!("captured packed through {END}");
        report(&model, &input, &baseline, &f16, &mixed, &batch)
    })
}
