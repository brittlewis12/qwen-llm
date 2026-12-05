//! Capture the actual input and state at a layer-one decode boundary.
use super::*;
use crate::gguf::GgufFile;
use crate::qwen4exp_residency::Qwen4ExpMetalWeightPlan;
use crate::qwen4exp_runtime::forward_qwen4exp_text_token_sync;
use crate::qwen4exp_text_session::{
    Qwen4ExpTextSessionMetalWeights, Qwen4ExpTextSessionMetalWorkspace, Qwen4ExpTextSessionPlan,
    encode_qwen4exp_text_packed,
};
use crate::test_fixtures::Fixture;
use objc2_metal::MTLCommandQueue;
use std::cell::{Cell, RefCell};

const MIXER_ROWS: usize = 32;
const PACKED_ROWS: usize = 2048;
/// Forced token IDs for the layer-one mixer swap witness.
const QWEN4_REPLAY_IDS_ENV: &str = "QWEN_QWEN4_REPLAY_IDS";
const QWEN4_35B_UD_Q4_K_XL: Fixture = Fixture {
    id: "qwen4-35b-a3b-ud-q4_k_xl",
    env: &[],
    filename: "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
};

struct Capture {
    qkv: MetalTensor,
    packed: bool,
    target: usize,
    calls: Cell<usize>,
    input: MetalTensor,
    conv: MetalTensor,
    delta: MetalTensor,
    output: MetalTensor,
}

impl Capture {
    fn new(
        ctx: &MetalContext,
        weights: GatedDeltaNetMetalWeights<'_>,
        packed: bool,
        target: usize,
    ) -> Result<Self, MetalError> {
        let g = weights.geometry;
        let delta_rows = if packed { target } else { 1 };
        Ok(Self {
            qkv: weights.qkv.clone(),
            packed,
            target,
            calls: Cell::new(0),
            input: MetalTensor::zeros_f32(ctx, vec![g.hidden_size() as u64, MIXER_ROWS as u64])?,
            conv: MetalTensor::zeros_f32(ctx, vec![g.conv_state_elements() as u64])?,
            delta: MetalTensor::zeros_f32(
                ctx,
                vec![g.delta_state_elements() as u64, delta_rows as u64],
            )?,
            output: MetalTensor::zeros_f32(ctx, vec![g.hidden_size() as u64])?,
        })
    }

    fn matches(&self, weights: GatedDeltaNetMetalWeights<'_>, packed: bool) -> bool {
        self.packed == packed
            && self.qkv.offset == weights.qkv.offset
            && std::ptr::eq(
                Retained::as_ptr(&self.qkv.buffer),
                Retained::as_ptr(&weights.qkv.buffer),
            )
    }

    fn delta_at_target(&self, g: GatedDeltaNetMetalGeometry) -> MetalTensor {
        let offset = if self.packed { self.target - 1 } else { 0 };
        self.delta.view_subrange(
            (offset * g.delta_state_elements()) as u64,
            vec![g.delta_state_elements() as u64],
        )
    }
}

thread_local! {
    static CAPTURE: RefCell<Option<Capture>> = const { RefCell::new(None) };
}

fn with_capture<R>(capture: Capture, work: impl FnOnce() -> R) -> (R, Capture) {
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            CAPTURE.with(|slot| *slot.borrow_mut() = None);
        }
    }
    CAPTURE.with(|slot| {
        assert!(slot.borrow().is_none());
        *slot.borrow_mut() = Some(capture);
    });
    let _clear = Clear;
    let result = work();
    (
        result,
        CAPTURE.with(|slot| slot.borrow_mut().take().unwrap()),
    )
}

pub(super) fn serial_before(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    weights: GatedDeltaNetMetalWeights<'_>,
    input: &MetalTensor,
    workspace: &GatedDeltaNetMetalWorkspace,
) -> Result<bool, Qwen4ExpGdnError> {
    CAPTURE.with(|slot| {
        let slot = slot.borrow();
        let Some(c) = slot.as_ref().filter(|c| c.matches(weights, false)) else {
            return Ok(false);
        };
        let position = c.calls.get();
        c.calls.set(position + 1);
        if (c.target..c.target + MIXER_ROWS).contains(&position) {
            let width = weights.geometry.hidden_size();
            let dst = c
                .input
                .view_subrange(((position - c.target) * width) as u64, vec![width as u64]);
            encode_copy_offset_f32(ctx, enc, input, 0, &dst, width)?;
        }
        if position == c.target {
            encode_copy_offset_f32(
                ctx,
                enc,
                &workspace.conv_state,
                0,
                &c.conv,
                c.conv.n_elements() as usize,
            )?;
            encode_copy_offset_f32(
                ctx,
                enc,
                &workspace.delta_state,
                0,
                &c.delta,
                c.delta.n_elements() as usize,
            )?;
        }
        Ok(position == c.target)
    })
}

pub(super) fn serial_after(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    capture: bool,
    output: &MetalTensor,
) -> Result<(), Qwen4ExpGdnError> {
    if capture {
        CAPTURE.with(|slot| {
            let slot = slot.borrow();
            let dst = &slot.as_ref().unwrap().output;
            encode_copy_offset_f32(ctx, enc, output, 0, dst, dst.n_elements() as usize)
        })?;
    }
    Ok(())
}

pub(super) fn packed_checkpoint(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    weights: GatedDeltaNetMetalWeights<'_>,
    input: &MetalTensor,
    state: &MetalTensor,
    scratch: &GatedDeltaNetPackedScratch,
    tokens: usize,
) -> Result<bool, Qwen4ExpGdnError> {
    CAPTURE.with(|slot| {
        let slot = slot.borrow();
        let Some(c) = slot.as_ref().filter(|c| c.matches(weights, true)) else {
            return Ok(false);
        };
        assert!(tokens >= c.target + MIXER_ROWS);
        assert_eq!(c.calls.replace(1), 0);
        let g = weights.geometry;
        encode_copy_offset_f32(
            ctx,
            enc,
            input,
            c.target * g.hidden_size(),
            &c.input,
            c.input.n_elements() as usize,
        )?;
        // At the target, a four-tap convolution carries precisely the preceding
        // three raw QKV rows. The packed recurrence writes the post-row states.
        encode_copy_offset_f32(
            ctx,
            enc,
            &scratch.qkv,
            (c.target - 3) * g.conv_width(),
            &c.conv,
            c.conv.n_elements() as usize,
        )?;
        let prefix = |t, width| scratch.prefix_view("layer-one swap recurrence", t, width, tokens);
        crate::metal::encode_gdn_step_decay_packed_ckpt_f32(
            ctx,
            enc,
            &prefix(&scratch.query_norm, g.key_width())?,
            &prefix(&scratch.key_norm, g.key_width())?,
            &prefix(&scratch.value, g.value_width())?,
            &prefix(&scratch.decay, g.value_heads())?,
            &prefix(&scratch.beta, g.value_heads())?,
            state,
            &prefix(&scratch.recurrent, g.value_width())?,
            &c.delta,
            c.target,
            tokens,
            g.value_heads(),
            g.key_heads(),
            g.head_dim(),
        )?;
        Ok(true)
    })
}

pub(super) fn packed_after(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    weights: GatedDeltaNetMetalWeights<'_>,
    output: &MetalTensor,
    tokens: usize,
) -> Result<(), Qwen4ExpGdnError> {
    CAPTURE.with(|slot| {
        let slot = slot.borrow();
        if let Some(c) = slot.as_ref().filter(|c| c.matches(weights, true)) {
            assert!(tokens >= c.target + MIXER_ROWS);
            let width = weights.geometry.hidden_size();
            encode_copy_offset_f32(ctx, enc, output, c.target * width, &c.output, width)?;
        }
        Ok(())
    })
}

fn f32_values(tensor: &MetalTensor) -> &[f32] {
    // The test reads the owned allocation after waiting for the producing command.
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

fn report_pair(target: usize, label: &str, reference: &[f32], actual: &[f32]) -> f64 {
    assert_eq!(reference.len(), actual.len());
    let (mut norm, mut err, mut max) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&a, &b) in reference.iter().zip(actual) {
        assert!(a.is_finite() && b.is_finite());
        let (a, b) = (f64::from(a), f64::from(b));
        norm += a * a;
        err += (a - b).powi(2);
        max = max.max((a - b).abs());
    }
    let rms = (err / norm).sqrt();
    eprintln!("layer-one position {target} {label}: max_abs={max:.8e} relative_rms={rms:.8e}");
    rms
}

#[test]
#[ignore = "model characterization: qwen4-35b-a3b-ud-q4_k_xl"]
fn qwen4_actual_layer_one_mixer_history_swap() -> Result<(), Box<dyn std::error::Error>> {
    let ids = std::fs::read_to_string(
        std::env::var_os(QWEN4_REPLAY_IDS_ENV).expect("set QWEN_QWEN4_REPLAY_IDS"),
    )?;
    let ids = ids
        .split_ascii_whitespace()
        .take(PACKED_ROWS)
        .map(str::parse::<u32>)
        .collect::<Result<Vec<_>, _>>()?;
    let rows = ids.len();
    let targets: &[usize] = if rows < PACKED_ROWS {
        &[10, 87, 160]
    } else {
        &[10]
    };
    let gguf = GgufFile::open(QWEN4_35B_UD_Q4_K_XL.required())?;
    let ctx = MetalContext::new()?;
    assert!(
        !ctx.tensor_ops_status().is_available(),
        "swap requires the qualified M4 recurrence"
    );
    let plan = Qwen4ExpMetalWeightPlan::for_native(&ctx, &gguf)?;
    let session_plan = Qwen4ExpTextSessionPlan::for_config_with_packed_prefill_tokens(
        &ctx,
        plan.config(),
        rows,
        plan.memory_plan(),
        rows,
    )?;
    let realized = Qwen4ExpMetalWeights::realize(&ctx, &gguf, plan.admit(ctx.memory_signals())?)?;
    let weights = realized.weights();
    let text_weights = Qwen4ExpTextSessionMetalWeights::bind(weights, rows)?;
    let table = weights.ple_source().bind(&gguf)?;
    let layer = GatedDeltaNetMetalWeights::bind(weights, 1)?;
    let g = layer.geometry;
    let mut session = Qwen4ExpTextSessionMetalWorkspace::from_admitted(
        &ctx,
        session_plan.admit_after_residency(weights, ctx.memory_signals())?,
    )?;
    session.causal_executor = false;
    for &target in targets {
        session.reset()?;
        let (serial, cpu) = with_capture(Capture::new(&ctx, layer, false, target)?, || {
            for &id in &ids[..target + MIXER_ROWS] {
                forward_qwen4exp_text_token_sync(&ctx, id, table, &text_weights, &mut session)?;
            }
            Ok::<(), crate::qwen4exp_runtime::Qwen4ExpRuntimeError>(())
        });
        serial?;
        assert_eq!(cpu.calls.get(), target + MIXER_ROWS);
        let mut packed =
            || -> Result<Vec<f32>, crate::qwen4exp_text_session::Qwen4ExpTextSessionError> {
                session.reset()?;
                let command = ctx.queue.commandBuffer().unwrap();
                let enc = KernelEncoder::begin(&command);
                let _pending = crate::qwen4exp_packed_prefill::with_packed_dtype_probe(|| {
                    encode_qwen4exp_text_packed(
                        &ctx,
                        &enc,
                        &ids,
                        0,
                        table,
                        &text_weights,
                        &mut session,
                    )
                })?;
                enc.end();
                command.commit();
                session.release_after()?;
                Ok(session.logits()?.to_vec())
            };
        let baseline = packed()?;
        crate::metal::dispatch_census_begin();
        let (observed, batch) = with_capture(Capture::new(&ctx, layer, true, target)?, packed);
        let observed = observed?;
        let census = crate::metal::dispatch_census_take();
        assert_eq!(batch.calls.get(), 1);
        assert!(
            baseline
                .iter()
                .zip(&observed)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        let mut routes = std::collections::BTreeMap::new();
        for row in census {
            *routes.entry(row.kernel).or_insert(0usize) += 1;
        }
        eprintln!("packed dispatches {routes:?}");
        report_pair(
            target,
            "original packed vs serial",
            f32_values(&cpu.output),
            f32_values(&batch.output),
        );
        report_pair(
            target,
            "original mixer input",
            &f32_values(&cpu.input)[..g.hidden_size()],
            &f32_values(&batch.input)[..g.hidden_size()],
        );
        report_pair(
            target,
            "original convolution history",
            f32_values(&cpu.conv),
            f32_values(&batch.conv),
        );
        report_pair(
            target,
            "original recurrent history",
            f32_values(&cpu.delta_at_target(g)),
            f32_values(&batch.delta_at_target(g)),
        );
        for (label, history, input) in [
            ("history only", &batch, &cpu),
            ("input only", &cpu, &batch),
            ("both packed", &batch, &batch),
            ("both serial", &cpu, &cpu),
        ] {
            let (serial, packed) = replay_pair(&ctx, layer, history, input)?;
            let local = report_pair(target, label, &serial, &packed);
            report_pair(
                target,
                &format!("{label} effect on serial"),
                f32_values(&cpu.output),
                &serial,
            );
            if label == "both packed" {
                report_pair(
                    target,
                    "both packed, serial vs observed",
                    f32_values(&batch.output),
                    &serial,
                );
            }
            if label == "both serial" {
                assert_eq!(serial, f32_values(&cpu.output));
            }
            assert!(
                local <= 5e-4,
                "same-input/state GDN mismatch at row {target} ({label})"
            );
        }
    }
    Ok(())
}

fn replay_pair(
    ctx: &MetalContext,
    layer: GatedDeltaNetMetalWeights<'_>,
    history: &Capture,
    input: &Capture,
) -> Result<(Vec<f32>, Vec<f32>), Qwen4ExpGdnError> {
    let g = layer.geometry;
    let mut serial_op = GatedDeltaNetMetalWorkspace::new(ctx, g)?;
    let mut packed_op = GatedDeltaNetMetalWorkspace::new(ctx, g)?;
    let scratch = GatedDeltaNetPackedScratch::new(ctx, g, MIXER_ROWS)?;
    let command = ctx.queue.commandBuffer().unwrap();
    let enc = KernelEncoder::begin(&command);
    for dst in [&serial_op, &packed_op] {
        encode_copy_offset_f32(
            ctx,
            &enc,
            &history.conv,
            0,
            &dst.conv_state,
            g.conv_state_elements(),
        )?;
        encode_copy_offset_f32(
            ctx,
            &enc,
            &history.delta_at_target(g),
            0,
            &dst.delta_state,
            g.delta_state_elements(),
        )?;
    }
    let row = input.input.view_subrange(0, vec![g.hidden_size() as u64]);
    drop(encode_gated_delta_net(
        ctx,
        &enc,
        &row,
        layer,
        &mut serial_op,
    )?);
    // The command retains both workspaces and packed scratch through completion.
    let batch_out = unsafe {
        encode_gated_delta_net_packed_into_workspace(
            ctx,
            &enc,
            &input.input,
            layer,
            &mut packed_op,
            &scratch,
            MIXER_ROWS,
        )
    }?;
    enc.end();
    command.commit();
    serial_op.release_after()?;
    packed_op.release_after()?;
    Ok((
        f32_values(&serial_op.output).to_vec(),
        f32_values(&batch_out)[..g.hidden_size()].to_vec(),
    ))
}
