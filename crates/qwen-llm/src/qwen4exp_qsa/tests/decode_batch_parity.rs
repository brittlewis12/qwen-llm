//! Batched decode must reproduce each member's own serial replay.
//!
//! These cases run on Metal 4 TensorOps hosts only, where batched QSA norms
//! become eligible. Histories straddle both batch-wide cutoffs: 255/256
//! selected ids (the split-attention minimum) and 2,051/2,052 sequence
//! positions (the batched-selection frontier for the 2,048-token budget at
//! ratio four). Every member runs one nonzero prior step and the compared
//! step afterwards.

use super::*;
use crate::qwen4exp::Qwen4ExpConfig;
use crate::qwen4exp_metal::decode_projection::Scratch;
use objc2_metal::MTLCommandQueue;

const CAPACITY: usize = 4_100;
const MAX_BATCH: usize = 4;

#[derive(Clone, Copy, Debug)]
enum GeometryKind {
    FlashNext24,
    Qwen4Sixteen,
}

fn geometry(kind: GeometryKind) -> QwenSparseAttentionMetalGeometry {
    let mut config = Qwen4ExpConfig::flash_next_reference();
    config.context_length = CAPACITY as u32;
    config.hidden_size = 16;
    config.qsa.token_budget = 2_048;
    config.ple = None;
    config.attention.query_heads = match kind {
        GeometryKind::FlashNext24 => 24,
        GeometryKind::Qwen4Sixteen => 16,
    };
    config.attention.kv_heads = 2;
    config.attention.key_head_dim = 256;
    config.attention.value_head_dim = 256;
    config.validate().unwrap();
    QwenSparseAttentionMetalGeometry::from_config(&config, 3, CAPACITY).unwrap()
}

fn scratch(ctx: &MetalContext, g: QwenSparseAttentionMetalGeometry) -> Scratch {
    let max_in = g.hidden_size().max(g.query_width());
    let max_out = g.query_projection_width().max(g.hidden_size());
    Scratch {
        inputs: MetalTensor::zeros_f32(ctx, vec![max_in as u64, MAX_BATCH as u64]).unwrap(),
        outputs: MetalTensor::zeros_f32(ctx, vec![max_out as u64, MAX_BATCH as u64]).unwrap(),
    }
}

fn pseudo(count: usize, seed: usize) -> Vec<f32> {
    (0..count)
        .map(|index| {
            let x = index
                .wrapping_mul(1_103_515_245)
                .wrapping_add(seed.wrapping_mul(12_345))
                .wrapping_add(index / 7) as u64;
            (((x >> 16) & 0xffff) as f32 / 32_768.0 - 1.0) * 0.05
        })
        .collect()
}

fn input(ctx: &MetalContext, g: QwenSparseAttentionMetalGeometry, seed: usize) -> MetalTensor {
    let values = pseudo(g.hidden_size(), seed);
    MetalTensor::from_bytes(
        ctx,
        bytemuck::cast_slice(&values),
        vec![g.hidden_size() as u64],
        GgmlType::F32,
    )
    .unwrap()
}

fn destination(ctx: &MetalContext, g: QwenSparseAttentionMetalGeometry) -> MetalTensor {
    MetalTensor::zeros_f32(ctx, vec![g.hidden_size() as u64]).unwrap()
}

/// Seed every causal buffer a decode step reads from. The compared step ends
/// at sequence length `history`: seed `history - 2` rows, run the prior step at
/// `history - 1`, then compare the step at `history`.
/// Attention gets a nonzero sentinel so a skipped attention launch cannot hide
/// behind a zero-initialized buffer (a reused workspace has stale contents).
fn seed(w: &mut QwenSparseAttentionMetalWorkspace, history: usize, seed: usize) {
    let g = w.geometry();
    let key = pseudo(w.key_cache.n_elements() as usize, seed + 1);
    write_f16_prefix(&w.key_cache, &key);
    let value = pseudo(w.value_cache.n_elements() as usize, seed + 2);
    write_f16_prefix(&w.value_cache, &value);
    let compressed = pseudo(w.compressed_index_keys.n_elements() as usize, seed + 3);
    write_f16_prefix(&w.compressed_index_keys, &compressed);
    let pending = pseudo(w.pending_index_keys.n_elements() as usize, seed + 4);
    write_f32_tensor(&w.pending_index_keys, &pending);
    let stale = pseudo(g.query_width(), seed + 5);
    write_f32_tensor(&w.attention, &stale);
    w.restore_committed_length(history).unwrap();
}

fn run_batch_step(
    ctx: &MetalContext,
    weights: &TestWeights,
    workspaces: &mut [&mut QwenSparseAttentionMetalWorkspace],
    inputs: &[&MetalTensor],
    destinations: &[&MetalTensor],
    projection: &Scratch,
) {
    let positions: Vec<_> = workspaces.iter().map(|w| w.committed_length()).collect();
    let command = ctx.queue.commandBuffer().unwrap();
    let enc = KernelEncoder::begin(&command);
    let members = workspaces.iter_mut().map(|w| &mut **w).collect();
    crate::qwen4exp_qsa::decode_batch::encode_into(
        ctx,
        &enc,
        inputs,
        &positions,
        weights.borrowed(),
        members,
        projection,
        destinations,
        true,
    )
    .unwrap();
    enc.end();
    command.commit();
    crate::metal::wait_completed(&command).expect("batch command completed");
    assert_eq!(command.status(), MTLCommandBufferStatus::Completed);
    assert!(command.error().is_none());
    for w in workspaces {
        w.release_after().unwrap();
    }
}

fn run_serial_step(
    ctx: &MetalContext,
    weights: &TestWeights,
    workspace: &mut QwenSparseAttentionMetalWorkspace,
    input: &MetalTensor,
) {
    let command = ctx.queue.commandBuffer().unwrap();
    let enc = KernelEncoder::begin(&command);
    let read =
        encode_qwen_sparse_attention_text(ctx, &enc, input, weights.borrowed(), workspace).unwrap();
    enc.end();
    command.commit();
    drop(read);
    workspace.release_after().unwrap();
    assert_eq!(command.status(), MTLCommandBufferStatus::Completed);
    assert!(command.error().is_none());
}

/// Report-only maximum absolute difference; NaN for unequal lengths or any
/// non-finite value, so it can never understate an error.
fn max_abs(actual: &[f32], expected: &[f32]) -> f64 {
    crate::compare::report_max_abs_diff_f64(actual, expected)
}

fn relative_rms(actual: &[f32], expected: &[f32]) -> f64 {
    let difference: f64 = actual
        .iter()
        .zip(expected)
        .map(|(&a, &e)| (a as f64 - e as f64).powi(2))
        .sum();
    let reference: f64 = expected.iter().map(|&e| (e as f64).powi(2)).sum();
    (difference / reference.max(1e-30)).sqrt()
}

fn parity_error(actual: &[f32], expected: &[f32]) -> Result<(f64, f64), &'static str> {
    if actual.len() != expected.len() {
        return Err("output length differs");
    }
    if actual
        .iter()
        .chain(expected)
        .any(|value| !value.is_finite())
    {
        return Err("output contains a NaN or infinity");
    }
    let max_abs = max_abs(actual, expected);
    if !max_abs.is_finite() {
        return Err("difference is not finite");
    }
    Ok((max_abs, relative_rms(actual, expected)))
}

struct Case {
    kind: GeometryKind,
    histories: &'static [usize],
}

fn run_case(
    ctx: &MetalContext,
    weights: &TestWeights,
    projection: &Scratch,
    case: &Case,
) -> Vec<String> {
    let g = weights.geometry;
    let histories = case.histories;
    let b = histories.len();
    let mut batch: Vec<_> = histories
        .iter()
        .enumerate()
        .map(|(member, &history)| {
            let mut w = QwenSparseAttentionMetalWorkspace::new(ctx, g).unwrap();
            seed(&mut w, history - 2, 17 + member * 11);
            w
        })
        .collect();
    let mut serial: Vec<_> = histories
        .iter()
        .enumerate()
        .map(|(member, &history)| {
            let mut w = QwenSparseAttentionMetalWorkspace::new(ctx, g).unwrap();
            seed(&mut w, history - 2, 17 + member * 11);
            w
        })
        .collect();
    let prior_inputs: Vec<_> = histories
        .iter()
        .enumerate()
        .map(|(member, _)| input(ctx, g, 101 + member * 13))
        .collect();
    let compared_inputs: Vec<_> = histories
        .iter()
        .enumerate()
        .map(|(member, _)| input(ctx, g, 211 + member * 17))
        .collect();
    let batch_destinations: Vec<_> = (0..b).map(|_| destination(ctx, g)).collect();

    let mut batch_refs: Vec<&mut QwenSparseAttentionMetalWorkspace> = batch.iter_mut().collect();
    let prior_refs: Vec<&MetalTensor> = prior_inputs.iter().collect();
    let destination_refs: Vec<&MetalTensor> = batch_destinations.iter().collect();
    run_batch_step(
        ctx,
        weights,
        &mut batch_refs,
        &prior_refs,
        &destination_refs,
        projection,
    );
    for (workspace, input) in serial.iter_mut().zip(&prior_inputs) {
        run_serial_step(ctx, weights, workspace, input);
    }

    let mut batch_refs: Vec<&mut QwenSparseAttentionMetalWorkspace> = batch.iter_mut().collect();
    let compared_refs: Vec<&MetalTensor> = compared_inputs.iter().collect();
    run_batch_step(
        ctx,
        weights,
        &mut batch_refs,
        &compared_refs,
        &destination_refs,
        projection,
    );
    for (workspace, input) in serial.iter_mut().zip(&compared_inputs) {
        run_serial_step(ctx, weights, workspace, input);
    }

    let mut failures = Vec::new();
    for (member, &history) in histories.iter().enumerate() {
        let batched = read_f32(&batch_destinations[member]);
        let replay = read_f32(&serial[member].output);
        match parity_error(&batched, &replay) {
            Ok((observed, rms)) => {
                eprintln!(
                    "qsa_batch_parity {:?} b={b} member={member} history={history} max_abs={observed:.6e} relative_rms={rms:.6e}",
                    case.kind
                );
                // Batched norms and batched attention use independent SIMD
                // grids and reductions, so the outputs are toleranced, not
                // bitwise. The cutoff defect leaves a stale attention buffer
                // and is orders of magnitude larger than this bound.
                if rms > 2e-5 || observed > 2e-4 {
                    failures.push(format!(
                        "{:?} b={b} member={member} history={history}: max_abs={observed:.6e} relative_rms={rms:.6e}",
                        case.kind
                    ));
                }
            }
            Err(reason) => failures.push(format!(
                "{:?} b={b} member={member} history={history}: {reason}",
                case.kind
            )),
        }
    }
    failures
}

#[test]
fn parity_checker_rejects_non_finite_outputs() {
    let replay = [0.25_f32, -0.5, 1.0];
    assert!(parity_error(&replay, &replay).is_ok());
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut batched = replay;
        batched[1] = bad;
        assert!(
            parity_error(&batched, &replay).is_err(),
            "batched {bad} must fail"
        );
        let mut serial = replay;
        serial[1] = bad;
        assert!(
            parity_error(&replay, &serial).is_err(),
            "serial {bad} must fail"
        );
    }
}

#[test]
fn batched_decode_matches_each_members_serial_replay() {
    let Some(ctx) = context() else { return };
    let _lease = crate::metal::acquire_metal_test_lease().expect("GPU test campaign lease");
    if !ctx.tensor_ops_status().is_available() {
        eprintln!("qsa_batch_parity skipped: Metal 4 TensorOps unavailable");
        return;
    }

    let cases = [
        Case {
            kind: GeometryKind::FlashNext24,
            histories: &[255, 4_096],
        },
        Case {
            kind: GeometryKind::FlashNext24,
            histories: &[256, 4_096],
        },
        Case {
            kind: GeometryKind::FlashNext24,
            histories: &[2_051, 4_096],
        },
        Case {
            kind: GeometryKind::FlashNext24,
            histories: &[2_052, 4_096],
        },
        Case {
            kind: GeometryKind::FlashNext24,
            histories: &[255, 256, 2_051, 4_096],
        },
        Case {
            kind: GeometryKind::FlashNext24,
            histories: &[255, 256, 2_052, 4_096],
        },
        Case {
            kind: GeometryKind::FlashNext24,
            histories: &[256, 257, 2_051, 4_096],
        },
        Case {
            kind: GeometryKind::FlashNext24,
            histories: &[2_052, 2_053, 3_072, 4_096],
        },
        Case {
            kind: GeometryKind::Qwen4Sixteen,
            histories: &[255, 4_096],
        },
        Case {
            kind: GeometryKind::Qwen4Sixteen,
            histories: &[256, 4_096],
        },
        Case {
            kind: GeometryKind::Qwen4Sixteen,
            histories: &[2_051, 4_096],
        },
        Case {
            kind: GeometryKind::Qwen4Sixteen,
            histories: &[2_052, 4_096],
        },
        Case {
            kind: GeometryKind::Qwen4Sixteen,
            histories: &[255, 256, 2_051, 4_096],
        },
        Case {
            kind: GeometryKind::Qwen4Sixteen,
            histories: &[255, 256, 2_052, 4_096],
        },
        Case {
            kind: GeometryKind::Qwen4Sixteen,
            histories: &[256, 257, 2_051, 4_096],
        },
        Case {
            kind: GeometryKind::Qwen4Sixteen,
            histories: &[2_052, 2_053, 3_072, 4_096],
        },
    ];

    let mut all_failures = Vec::new();
    for kind in [GeometryKind::FlashNext24, GeometryKind::Qwen4Sixteen] {
        let g = geometry(kind);
        let weights = test_weights(&ctx, g);
        let projection = scratch(&ctx, g);
        for case in cases.iter().filter(|case| case.kind as u8 == kind as u8) {
            all_failures.extend(run_case(&ctx, &weights, &projection, case));
        }
    }
    assert!(
        all_failures.is_empty(),
        "batched decode differs from serial replay:\n{}",
        all_failures.join("\n")
    );
}
