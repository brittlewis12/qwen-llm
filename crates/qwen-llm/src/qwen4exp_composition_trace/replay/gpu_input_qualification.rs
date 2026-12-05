use super::*;
use crate::metal::{DispatchCensusRow, dispatch_census_begin, dispatch_census_take};
use crate::qwen4exp_text_session::with_qwen4exp_gpu_replay_tokens;
use crate::sampling::Sampler;

const SERIAL_EXPERT_KERNELS: &[&str] = &[
    "kernel_expert_native_q4_K_f32",
    "kernel_expert_native_q5_K_f32",
    "kernel_expert_native_q6_K_f32",
];
const IQ4_NL_GATHER: &str = "kernel_get_rows_iq4_nl_f32";

fn require_dispatches(arm: &str, census: &[DispatchCensusRow], prefixes: &[&str]) {
    for prefix in prefixes {
        let count = census
            .iter()
            .filter(|row| row.kernel.starts_with(prefix))
            .count();
        eprintln!("{arm} {prefix} dispatches={count}");
        assert!(count > 0, "{arm} missed {prefix}");
    }
}

fn require_token_embedding_gathers(
    arm: &str,
    census: &[DispatchCensusRow],
    rows: usize,
    expected: usize,
) {
    // PLE shares the shader but has head-width rows. This is the token
    // embedding dispatch over the full hidden width.
    let cols = HIDDEN.div_ceil(32) as u64;
    let count = census
        .iter()
        .filter(|row| {
            row.kernel == IQ4_NL_GATHER && row.grid_width == cols && row.grid_height == rows as u64
        })
        .count();
    eprintln!("{arm} IQ4_NL token embedding grid={cols}x{rows} dispatches={count}");
    assert_eq!(count, expected);
}

pub(super) fn gpu_inputs() -> Result<(), Box<dyn std::error::Error>> {
    let gguf = GgufFile::open(QWEN4_35B_UD_Q4_K_XL.required())?;
    let config = Qwen4ExpConfig::from_gguf(&gguf)?;
    let ids = read_replay_ids(config.vocab_size as usize)?;
    assert!(ids.len() >= 2);
    let ctx = MetalContext::new()?;
    let mut model = Qwen4ExpLoadedModel::load_with_decode_options(
        &ctx,
        &gguf,
        Qwen4ExpSessionCapacity::for_forward_limit(&config, ids.len())?,
        None,
        Qwen4ExpDecodeOptions {
            causal_executor: false,
            gpu_token_loop: false,
            ..Default::default()
        },
    )?;
    let mut runner = model.create_runner(&ctx)?;
    for causal in [false, true] {
        runner.reset()?;
        runner.configure_causal_executor(causal);
        runner.configure_gpu_token_loop(false);
        eprintln!("GPU input qualification causal={causal}");
        qualify_mode(&ctx, &mut runner, &ids, causal)?;
    }
    Ok(())
}

fn qualify_mode(
    ctx: &MetalContext,
    runner: &mut crate::qwen4exp_runtime::Qwen4ExpTextRunner<'_, '_, '_>,
    ids: &[u32],
    causal: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    dispatch_census_begin();
    let expected: Vec<Vec<f32>> = ids
        .iter()
        .enumerate()
        .map(|(position, &token)| {
            if causal {
                runner.forward_token(token).map(|row| row.to_vec())
            } else {
                replay_token(runner, position, token).map(|row| row.to_vec())
            }
        })
        .collect::<Result<_, _>>()?;
    let cpu_census = dispatch_census_take();
    require_dispatches("CPU-staged replay", &cpu_census, SERIAL_EXPERT_KERNELS);
    require_token_embedding_gathers("CPU-staged replay", &cpu_census, 1, ids.len());
    assert!(
        !cpu_census
            .iter()
            .any(|row| row.kernel.starts_with("kernel_qwen4exp_gpu_input"))
    );
    runner.reset()?;
    if causal {
        runner.forward_token(ids[0])?;
    } else {
        replay_token(runner, 0, ids[0])?;
    }
    runner.configure_gpu_token_loop(true);
    // The last emitted ID is a carry and is never forwarded. The first
    // completed logits are from the CPU-staged seed at position zero.
    let tape: Vec<i32> = ids[1..]
        .iter()
        .chain(&ids[ids.len() - 1..])
        .map(|&id| id as i32)
        .collect();
    let device_tape = MetalTensor::from_bytes(
        ctx,
        bytemuck::cast_slice(&tape),
        vec![tape.len() as u64],
        GgmlType::I32,
    )?;
    let mut sampler = Sampler::new(Default::default())?;
    let mut position = 0;
    dispatch_census_begin();
    let stats = with_qwen4exp_gpu_replay_tokens(device_tape, || {
        runner.generate_gpu_tokens_observed(&mut sampler, tape.len(), &[], |id, row| {
            assert_eq!(id, tape[position]);
            let cpu_bits = bytemuck::cast_slice::<f32, u32>(&expected[position]);
            let gpu_bits = bytemuck::cast_slice::<f32, u32>(row);
            assert_eq!(cpu_bits.len(), gpu_bits.len());
            if let Some(token) = cpu_bits
                .iter()
                .zip(gpu_bits)
                .position(|(cpu, gpu)| cpu != gpu)
            {
                panic!(
                    "GPU feedback changed position {position}, token {token}: CPU={} GPU={}",
                    expected[position][token], row[token]
                );
            }
            position += 1;
            true
        })
    })?;
    let census = dispatch_census_take();
    require_dispatches(
        "GPU feedback replay",
        &census,
        &[
            "kernel_qwen4exp_gpu_ple_rows",
            "kernel_qwen4exp_gpu_input_controls",
        ],
    );
    require_token_embedding_gathers("GPU feedback replay", &census, 1, ids.len() - 1);
    require_dispatches("GPU feedback replay", &census, SERIAL_EXPERT_KERNELS);
    assert_eq!(position, ids.len());
    assert_eq!(stats.forwarded_tokens, ids.len() - 1);
    assert_eq!(runner.next_position(), ids.len());
    eprintln!(
        "GPU feedback matched all {position} logit rows bit for bit, with {} device-input forwards",
        stats.forwarded_tokens
    );
    Ok(())
}
