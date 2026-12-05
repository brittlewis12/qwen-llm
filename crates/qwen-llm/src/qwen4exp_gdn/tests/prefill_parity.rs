use super::*;
use crate::qwen4exp_composition_trace::{
    Qwen4ExpCompositionTraceBanks, Qwen4ExpCompositionTracePhase, Qwen4ExpCompositionTraceStage,
    with_qwen4exp_composition_trace,
};
use crate::qwen4exp_runtime::forward_qwen4exp_text_token_sync;
use crate::qwen4exp_text_session::{
    Qwen4ExpTextSessionMetalWeights, Qwen4ExpTextSessionMetalWorkspace, Qwen4ExpTextSessionPlan,
};
use crate::test_fixtures::Fixture;

const QWEN4_35B_UD_Q4_K_XL: Fixture = Fixture {
    id: "qwen4-35b-a3b-ud-q4_k_xl",
    env: &[],
    filename: "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
};

fn rows(tensor: &MetalTensor, width: usize, start: usize, count: usize) -> MetalTensor {
    tensor.view_subrange((width * start) as u64, vec![width as u64, count as u64])
}

#[test]
fn packed_gdn_offset_core_matches_serial_bitwise() {
    let Some(ctx) = packed_test_context() else {
        return;
    };
    const N: usize = 134;
    const PARTS: [(usize, usize); 2] = [(3, 65), (68, 66)];
    for value_heads in [32, 48] {
        let hidden = if value_heads == 32 { 2048 } else { 2560 };
        let g = GatedDeltaNetMetalGeometry::new(hidden, 16, value_heads, 128, 4, 1e-6).unwrap();
        let (cw, kw, vw) = (g.conv_width(), g.key_width(), g.value_width());
        let input = tensor(&ctx, &values(N * cw, 51, 0.002), vec![cw as u64, N as u64]);
        let conv_weights = weight(&ctx, &values(4 * cw, 61, 0.003), vec![4, cw as u64]);
        let initial_conv = values(g.conv_state_elements(), 77, 0.001);
        let serial_conv = tensor(&ctx, &initial_conv, vec![3, cw as u64]);
        let packed_conv = tensor(&ctx, &initial_conv, vec![3, cw as u64]);
        let initial_delta = values(g.delta_state_elements(), 91, 0.0001);
        let serial_delta = tensor(&ctx, &initial_delta, vec![initial_delta.len() as u64]);
        let packed_delta = tensor(&ctx, &initial_delta, vec![initial_delta.len() as u64]);
        let decay_vals = (0..N * value_heads)
            .map(|i| 0.90 + (i % 17) as f32 * 0.003)
            .collect::<Vec<_>>();
        let beta_vals = (0..N * value_heads)
            .map(|i| 0.13 + (i % 19) as f32 * 0.02)
            .collect::<Vec<_>>();
        let decay = tensor(&ctx, &decay_vals, vec![value_heads as u64, N as u64]);
        let beta = tensor(&ctx, &beta_vals, vec![value_heads as u64, N as u64]);
        let zeros =
            |width: usize| MetalTensor::zeros_f32(&ctx, vec![width as u64, N as u64]).unwrap();
        let (q, k, v) = (zeros(kw), zeros(kw), zeros(vw));
        let (qn, kn) = (zeros(kw), zeros(kw));
        let (serial_recurrent, packed_recurrent) = (zeros(vw), zeros(vw));
        let conv_out = zeros(cw);
        let scratch = zeros(cw);

        for (start, count) in PARTS {
            let command = ctx.queue.commandBuffer().unwrap();
            let enc = KernelEncoder::begin(&command);
            for position in start..start + count {
                encode_ssm_conv_silu_f32(
                    &ctx,
                    &enc,
                    &rows(&input, cw, position, 1),
                    &serial_conv,
                    &conv_weights,
                    &rows(&conv_out, cw, position, 1),
                    cw,
                )
                .unwrap();
            }
            encode_gdn_prep_packed_f32(
                &ctx,
                &enc,
                &rows(&input, cw, start, count),
                &packed_conv,
                &conv_weights,
                &rows(&q, kw, start, count),
                &rows(&k, kw, start, count),
                &rows(&v, vw, start, count),
                count,
                g.key_heads(),
                value_heads,
                g.head_dim(),
            )
            .unwrap();
            // Give both recurrence kernels the same normalized Q/K and V.
            encode_l2_norm_pair_batched_f32(
                &ctx,
                &enc,
                &rows(&q, kw, start, count),
                &rows(&qn, kw, start, count),
                &rows(&k, kw, start, count),
                &rows(&kn, kw, start, count),
                count * g.key_heads(),
                g.head_dim(),
                g.eps(),
            )
            .unwrap();
            for position in start..start + count {
                encode_gdn_step_decay_f32(
                    &ctx,
                    &enc,
                    &rows(&qn, kw, position, 1),
                    &rows(&kn, kw, position, 1),
                    &rows(&v, vw, position, 1),
                    &rows(&decay, value_heads, position, 1),
                    &rows(&beta, value_heads, position, 1),
                    &serial_delta,
                    &rows(&serial_recurrent, vw, position, 1),
                    value_heads,
                    g.key_heads(),
                    g.head_dim(),
                )
                .unwrap();
            }
            crate::metal::dispatch_census_begin();
            encode_gdn_step_decay_packed_prefill_f32(
                &ctx,
                &enc,
                &rows(&qn, kw, start, count),
                &rows(&kn, kw, start, count),
                &rows(&v, vw, start, count),
                &rows(&decay, value_heads, start, count),
                &rows(&beta, value_heads, start, count),
                &packed_delta,
                &rows(&packed_recurrent, vw, start, count),
                &scratch,
                count,
                value_heads,
                g.key_heads(),
                g.head_dim(),
            )
            .unwrap();
            let census = crate::metal::dispatch_census_take();
            assert_eq!(census.len(), 1);
            assert_eq!(census[0].kernel, "kernel_gdn_step_decay_packed_nsg4_f32");
            enc.end();
            command.commit();
            crate::metal::wait_completed(&command).unwrap();
            let label = format!("16/{value_heads} start={start} count={count}");
            let conv = read_f32(&rows(&conv_out, cw, start, count));
            for (name, tensor, width, offset) in
                [("Q", &q, kw, 0), ("K", &k, kw, kw), ("V", &v, vw, 2 * kw)]
            {
                let packed = read_f32(&rows(tensor, width, start, count));
                for (t, (x, y)) in conv
                    .chunks_exact(cw)
                    .zip(packed.chunks_exact(width))
                    .enumerate()
                {
                    assert_bits_eq(
                        &format!("{label} {name} row {t}"),
                        &x[offset..offset + width],
                        y,
                    );
                }
            }
            assert_bits_eq(
                &format!("{label} convolution state"),
                &read_f32(&packed_conv),
                &read_f32(&serial_conv),
            );
            assert_bits_eq(
                &format!("{label} recurrence"),
                &read_f32(&rows(&packed_recurrent, vw, start, count)),
                &read_f32(&rows(&serial_recurrent, vw, start, count)),
            );
            assert_bits_eq(
                &format!("{label} recurrent state"),
                &read_f32(&packed_delta),
                &read_f32(&serial_delta),
            );
            eprintln!(
                "{label} {}: conv, recurrence and carried state bitwise",
                census[0].kernel
            );
        }
    }
}

#[test]
#[ignore = "model characterization: qwen4-35b-a3b-ud-q4_k_xl"]
fn qwen4_layer_one_packed_gdn_same_inputs() -> Result<(), Box<dyn std::error::Error>> {
    released_layer_one(QWEN4_35B_UD_Q4_K_XL, 32)
}

#[test]
#[ignore = "model characterization: qwen3.8-flash-next-ud-q3_k_xl"]
fn flash_next_layer_one_packed_gdn_same_inputs() -> Result<(), Box<dyn std::error::Error>> {
    released_layer_one(crate::test_fixtures::QWEN4EXP_Q3_K_XL, 48)
}

fn released_layer_one(
    fixture: Fixture,
    value_heads: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    const TOKENS: usize = 328;
    const CHUNKS: [(usize, usize); 2] = [(0, 257), (257, 71)];
    let ids = std::fs::read_to_string(
        std::env::var_os("QWEN_QWEN4_REPLAY_IDS").expect("set QWEN_QWEN4_REPLAY_IDS"),
    )?;
    let ids = ids
        .split_ascii_whitespace()
        .take(TOKENS)
        .map(str::parse::<u32>)
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(ids.len(), TOKENS);
    let gguf = GgufFile::open(fixture.required())?;
    let ctx = MetalContext::new()?;
    let plan = Qwen4ExpMetalWeightPlan::for_native(&ctx, &gguf)?;
    let session_plan =
        Qwen4ExpTextSessionPlan::for_config(&ctx, plan.config(), TOKENS, plan.memory_plan())?;
    let admitted = plan.admit(ctx.memory_signals())?;
    let realized = Qwen4ExpMetalWeights::realize(&ctx, &gguf, admitted)?;
    let weights = realized.weights();
    let text_weights = Qwen4ExpTextSessionMetalWeights::bind(weights, TOKENS)?;
    let mixer = GatedDeltaNetMetalWeights::bind(weights, 1)?;
    let g = mixer.geometry;
    assert_eq!(
        (
            g.key_heads(),
            g.value_heads(),
            g.head_dim(),
            g.conv_kernel()
        ),
        (16, value_heads, 128, 4)
    );
    let admitted_session = session_plan.admit_after_residency(weights, ctx.memory_signals())?;
    let mut text = Qwen4ExpTextSessionMetalWorkspace::from_admitted(&ctx, admitted_session)?;
    text.causal_executor = false;
    let table = weights.ple_source().bind(&gguf)?;
    let mut bank = Qwen4ExpCompositionTraceBanks::new(&ctx, 0, g.hidden_size() * 4, 8 * 48)?;
    let mut inputs = Vec::with_capacity(TOKENS * g.hidden_size());
    for (position, token) in ids.into_iter().enumerate() {
        bank.target_position = position;
        let (result, trace) = with_qwen4exp_composition_trace(&bank, || {
            forward_qwen4exp_text_token_sync(&ctx, token, table, &text_weights, &mut text)
        });
        result?;
        let record = trace
            .into_iter()
            .find(|record| {
                record.stage
                    == Qwen4ExpCompositionTraceStage {
                        layer: 1,
                        phase: Qwen4ExpCompositionTracePhase::AttentionInput,
                    }
            })
            .expect("layer-1 mixer input");
        inputs.extend(read_f32(&bank.record_values(record)));
    }
    drop(text);
    let x = tensor(&ctx, &inputs, vec![g.hidden_size() as u64, TOKENS as u64]);
    let scratch = GatedDeltaNetPackedScratch::new(&ctx, g, CHUNKS[0].1)?;
    let rounded = [mixer.qkv, mixer.gate, mixer.output]
        .map(|projection| half_staged_q8_weight(&ctx, projection));
    let mut initial_conv = vec![0.0; g.conv_state_elements()];
    let mut initial_delta = vec![0.0; g.delta_state_elements()];
    for (start, count) in CHUNKS {
        let mut packed = GatedDeltaNetMetalWorkspace::new(&ctx, g)?;
        write_f32(&packed.conv_state, &initial_conv);
        write_f32(&packed.delta_state, &initial_delta);
        let command = ctx.queue.commandBuffer().unwrap();
        let encoder = KernelEncoder::begin(&command);
        crate::metal::dispatch_census_begin();
        // SAFETY: the command owns all the inputs and scratch until release_after.
        let output = unsafe {
            encode_gated_delta_net_packed_into_workspace(
                &ctx,
                &encoder,
                &rows(&x, g.hidden_size(), start, count),
                mixer,
                &mut packed,
                &scratch,
                count,
            )
        }?;
        let census = crate::metal::dispatch_census_take();
        encoder.end();
        command.commit();
        packed.release_after()?;
        let lo = start * g.hidden_size();
        let hi = lo + count * g.hidden_size();
        let serial = serial_gdn_trace(
            &ctx,
            g,
            mixer,
            &inputs[lo..hi],
            count,
            &initial_conv,
            &initial_delta,
        );
        let staged = serial_with_half_staging(
            &ctx,
            g,
            mixer,
            &rounded,
            &inputs[lo..hi],
            &initial_conv,
            &initial_delta,
        )?;
        let label = format!("16/{value_heads} layer=1 start={start} count={count}");
        eprintln!(
            "{label} kernels {:?}",
            census.iter().map(|row| &row.kernel).collect::<Vec<_>>()
        );
        for (stage, tensor, expected, width) in [
            ("qkv", &scratch.qkv, &serial.qkv, g.conv_width()),
            ("gate", &scratch.gate, &serial.gate, g.value_width()),
            ("beta", &scratch.beta, &serial.beta, g.value_heads()),
            ("decay", &scratch.decay, &serial.decay, g.value_heads()),
            (
                "query_norm",
                &scratch.query_norm,
                &serial.query_norm,
                g.key_width(),
            ),
            (
                "key_norm",
                &scratch.key_norm,
                &serial.key_norm,
                g.key_width(),
            ),
            ("value", &scratch.value, &serial.value, g.value_width()),
            (
                "recurrent",
                &scratch.recurrent,
                &serial.recurrent,
                g.value_width(),
            ),
            (
                "normalized",
                &scratch.normalized,
                &serial.normalized,
                g.value_width(),
            ),
            ("output", &output, &serial.output, g.hidden_size()),
        ] {
            report_delta(
                &format!("{label} {stage}"),
                start,
                width,
                expected,
                &read_f32(&rows(tensor, width, 0, count)),
            );
        }
        let packed_output = read_f32(&output);
        report_delta(
            &format!("{label} half-staged serial vs serial"),
            start,
            g.hidden_size(),
            &serial.output,
            &staged,
        );
        report_delta(
            &format!("{label} packed vs half-staged serial"),
            start,
            g.hidden_size(),
            &staged,
            &packed_output,
        );
        let mut digest = blake3::Hasher::new();
        digest.update(bytemuck::cast_slice(&packed_output));
        digest.update(bytemuck::cast_slice(&read_f32(&packed.conv_state)));
        digest.update(bytemuck::cast_slice(&read_f32(&packed.delta_state)));
        eprintln!(
            "{label} packed output and state BLAKE3 {}",
            digest.finalize()
        );
        initial_conv.copy_from_slice(serial.conv_states.last().unwrap());
        initial_delta.copy_from_slice(serial.delta_states.last().unwrap());
        report_delta(
            &format!("{label} conv state"),
            start + count,
            initial_conv.len(),
            &initial_conv,
            &read_f32(&packed.conv_state),
        );
        report_delta(
            &format!("{label} delta state"),
            start + count,
            initial_delta.len(),
            &initial_delta,
            &read_f32(&packed.delta_state),
        );
    }
    Ok(())
}

fn half_staged_q8_weight(ctx: &MetalContext, weights: &MetalTensor) -> MetalTensor {
    assert_eq!(weights.dtype, GgmlType::Q8_0);
    // Both the Q8_0 scale and packed GEMM's dequantized tile are F16.
    // Read the retained storage once to emulate the latter conversion.
    let bytes = unsafe {
        std::slice::from_raw_parts(
            weights
                .buffer
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add(weights.offset as usize),
            weights.n_bytes() as usize,
        )
    };
    let rounded: Vec<f32> = bytes
        .chunks_exact(34)
        .flat_map(|block| {
            let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
            block[2..]
                .iter()
                .map(move |&code| half::f16::from_f32(scale * f32::from(code as i8)).to_f32())
        })
        .collect();
    assert_eq!(rounded.len(), weights.n_elements() as usize);
    weight(ctx, &rounded, weights.shape.to_vec())
}

fn serial_with_half_staging(
    ctx: &MetalContext,
    g: GatedDeltaNetMetalGeometry,
    mixer: GatedDeltaNetMetalWeights<'_>,
    rounded_weights: &[MetalTensor; 3],
    inputs: &[f32],
    initial_conv: &[f32],
    initial_delta: &[f32],
) -> Result<Vec<f32>, Qwen4ExpGdnError> {
    let mut workspace = GatedDeltaNetMetalWorkspace::new(ctx, g)?;
    write_f32(&workspace.conv_state, initial_conv);
    write_f32(&workspace.delta_state, initial_delta);
    let mut outputs = Vec::with_capacity(inputs.len());
    for row in inputs.chunks_exact(g.hidden_size()) {
        let input = tensor(ctx, row, vec![g.hidden_size() as u64]);
        let rounded: Vec<f32> = row
            .iter()
            .map(|&x| half::f16::from_f32(x).to_f32())
            .collect();
        let rounded = tensor(ctx, &rounded, vec![g.hidden_size() as u64]);
        let command = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&command);
        reserve_command(&mut workspace, &enc)?;
        encode_mat_vec_dispatch(
            ctx,
            &enc,
            &rounded_weights[0],
            &rounded,
            &workspace.qkv,
            g.hidden_size(),
            g.conv_width(),
        )?;
        encode_mat_vec_dispatch(
            ctx,
            &enc,
            &rounded_weights[1],
            &rounded,
            &workspace.gate,
            g.hidden_size(),
            g.value_width(),
        )?;
        // The F32 beta/alpha projections and the convolution, norms and
        // recurrence use the serial arithmetic and unrounded control input.
        encode_recurrence(ctx, &enc, &input, mixer, &workspace)?;
        crate::metal::encode_round_trip_f16_f32(ctx, &enc, &workspace.normalized, g.value_width())?;
        encode_mat_vec_dispatch(
            ctx,
            &enc,
            &rounded_weights[2],
            &workspace.normalized,
            &workspace.output,
            g.value_width(),
            g.hidden_size(),
        )?;
        enc.end();
        command.commit();
        workspace.release_after()?;
        outputs.extend(read_f32(&workspace.output));
    }
    Ok(outputs)
}

fn report_delta(label: &str, start: usize, width: usize, reference: &[f32], actual: &[f32]) {
    assert_eq!(reference.len(), actual.len());
    let mut maximum = 0.0_f64;
    let mut row_maximum = (0.0_f64, start);
    for (row, (reference, actual)) in reference
        .chunks_exact(width)
        .zip(actual.chunks_exact(width))
        .enumerate()
    {
        let (mut norm, mut error) = (0.0, 0.0);
        for (&x, &y) in reference.iter().zip(actual) {
            assert!(x.is_finite() && y.is_finite(), "{label} row {row}");
            let (x, y) = (f64::from(x), f64::from(y));
            norm += x * x;
            let delta = (x - y).abs();
            error += delta * delta;
            maximum = maximum.max(delta);
        }
        let rms = (error / norm.max(f64::MIN_POSITIVE)).sqrt();
        if rms > row_maximum.0 {
            row_maximum = (rms, start + row);
        }
    }
    eprintln!(
        "{label} max_abs={maximum:.6e} max_row_relative_rms={:.6e} at {}",
        row_maximum.0, row_maximum.1
    );
}
