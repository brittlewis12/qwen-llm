//! In-process ABBA/BAAB decode A/B through the production V4.1 GPU token loop.
//! One model load serves every depth. Each depth prefills once and restores
//! the exact causal snapshot before each untimed warmup and timed round.
//!
//! Usage:
//!   v41_decode_ab MODEL --knob ENV_NAME [--knob ENV_NAME]...
//!       [--depth D]... [--tokens 64] [--rounds 8] [--seed 1]
//!       [--settle-s 10] [--prompt-file PATH]
//!
//! Defaults to depth 0. Rounds are total, run in blocks of four. Requires
//! `--features perf-ablations` and an active Metal lease.

use anyhow::{Context, Result, anyhow, bail, ensure};
use qwen_llm::{
    deepseek_v41::{
        forward::{Forward, PrefillExecution, RequestPlan, State, plan_cold_prefill_with_target},
        gguf::ResidentWeights,
    },
    env_flag,
    gguf::GgufFile,
    metal::{MetalContext, dispatch_census_begin, dispatch_census_take},
    pid_metrics::{PidDelta, PidSnapshot},
    sampling::{Sampler, SamplingConfig},
    tokenizer::NativeTokenizer,
};
use serde_json::json;
use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::Arc,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

#[path = "support/v41_ab.rs"]
mod v41_ab;
use v41_ab::*;

const EXECUTION: PrefillExecution = PrefillExecution::ShrinkingCed;

struct Cli {
    model: PathBuf,
    depths: Vec<usize>,
    tokens: usize,
    rounds: usize,
    seed: u64,
    settle_s: u64,
    knobs: Vec<String>,
    prompt_file: Option<PathBuf>,
}

fn parse_cli() -> Result<Cli> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: v41_decode_ab MODEL --knob ENV_NAME [--knob ENV_NAME]... \
                 [--depth D]... [--tokens 64] [--rounds 8] [--seed 1] \
                 [--settle-s 10] [--prompt-file PATH]";
    let model = args.next().filter(|arg| arg != "--help").context(usage)?;
    let mut cli = Cli {
        model: model.into(),
        depths: Vec::new(),
        tokens: 64,
        rounds: 8,
        seed: 1,
        settle_s: 10,
        knobs: Vec::new(),
        prompt_file: None,
    };
    while let Some(arg) = args.next() {
        let value = args
            .next()
            .with_context(|| format!("{arg} needs a value"))?;
        match arg.as_str() {
            "--depth" => {
                let depth = value.parse().context("parse --depth")?;
                ensure!(!cli.depths.contains(&depth), "duplicate depth {depth}");
                cli.depths.push(depth);
            }
            "--tokens" => cli.tokens = value.parse().context("parse --tokens")?,
            "--rounds" => cli.rounds = value.parse().context("parse --rounds")?,
            "--seed" => cli.seed = value.parse().context("parse --seed")?,
            "--settle-s" => cli.settle_s = value.parse().context("parse --settle-s")?,
            "--knob" => {
                ensure!(
                    !value.is_empty() && !cli.knobs.contains(&value),
                    "bad knob {value:?}"
                );
                cli.knobs.push(value);
            }
            "--prompt-file" => cli.prompt_file = Some(value.into()),
            _ => bail!("unknown argument {arg:?}\n{usage}"),
        }
    }
    if cli.depths.is_empty() {
        cli.depths.push(0);
    }
    ensure!(!cli.knobs.is_empty(), "at least one --knob is required");
    ensure!(cli.tokens > 0, "--tokens must be positive");
    ensure!(
        (4..=32).contains(&cli.rounds) && cli.rounds.is_multiple_of(4),
        "--rounds must be a multiple of four in 4..=32"
    );
    ensure!(cli.settle_s < 180, "--settle-s must be below 180");
    Ok(cli)
}

fn arm_name(candidate: bool) -> &'static str {
    if candidate { "B" } else { "A" }
}

fn scoped_knobs(cli: &Cli, candidate: bool) -> impl Drop {
    env_flag::scope_bools(cli.knobs.iter().map(move |name| (name.as_str(), candidate)))
}

fn step(forward: &Forward<'_>, state: &mut State, id: u32) -> Result<Vec<f32>> {
    forward
        .step(state, id, Some(&CANCEL))
        .map_err(|error| anyhow!(error))
}

fn decode(
    forward: &Forward<'_>,
    state: &mut State,
    sampler: &mut Sampler,
    mut token: u32,
    tokens: usize,
) -> Result<(Vec<u32>, Vec<f32>)> {
    let mut generated = Vec::with_capacity(tokens);
    let mut logits = Vec::new();
    for _ in 0..tokens {
        logits = step(forward, state, token)?;
        token = sampler.sample(&logits)?.token as u32;
        generated.push(token);
    }
    Ok((generated, logits))
}

struct Witness {
    tokens: Vec<u32>,
    final_logits: blake3::Hash,
}

impl Witness {
    fn new(tokens: Vec<u32>, logits: &[f32]) -> Self {
        Self {
            tokens,
            final_logits: blake3::hash(bytemuck::cast_slice(logits)),
        }
    }

    fn compare(&self, other: &Self) -> Result<()> {
        ensure!(
            self.tokens.len() == other.tokens.len(),
            "greedy length mismatch"
        );
        if let Some((i, (a, b))) = self
            .tokens
            .iter()
            .zip(&other.tokens)
            .enumerate()
            .find(|(_, (a, b))| a != b)
        {
            bail!("greedy token {i} differs: reference={a}, round={b}");
        }
        ensure!(
            self.final_logits == other.final_logits,
            "final logits differ: reference={}, round={}",
            self.final_logits,
            other.final_logits
        );
        Ok(())
    }
}

fn screen_thermal() -> Result<u32> {
    let level = thermal_level()?;
    ensure!(level <= 1, "thermal pressure {level} >= 2");
    Ok(level)
}

fn unix_millis() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock before UNIX epoch")
        .as_millis()
}

fn measure_depth(
    cli: &Cli,
    forward: &Forward<'_>,
    request: &RequestPlan,
    ids: &[u32],
    depth: usize,
    synthetic: bool,
) -> Result<()> {
    let mut sampler = Sampler::new(SamplingConfig {
        temperature: 0.0,
        seed: cli.seed,
        ..Default::default()
    })?;
    let mut state = forward.new_state_from_plan(request)?;
    let start = Instant::now();
    let first = if depth == 0 {
        if synthetic { 100 } else { ids[0] }
    } else {
        let _control = scoped_knobs(cli, false);
        let (logits, _) =
            forward.prefill_with_execution(&mut state, &ids[..depth], Some(&CANCEL), EXECUTION)?;
        sampler.sample(&logits)?.token as u32
    };
    let prefill_ms = start.elapsed().as_secs_f64() * 1e3;
    let snapshot = forward.capture_snapshot(&state)?;
    ensure!(
        snapshot.position() == depth,
        "prefix positioned at {} instead of {depth}",
        snapshot.position()
    );
    emit(json!({
        "kind": "prefix", "depth": depth, "first_token": first,
        "prefill_ms": prefill_ms, "prefill_mode": format!("{:?}", snapshot.prefill_origin()),
        "snapshot_bytes": snapshot.payload_bytes(),
        "snapshot_hash": snapshot.diagnostic_digest(),
        "thermal": screen_thermal()?, "load_1m": load_avg_1m(),
    }));

    // Compile and exercise both routes, and warm the same continuation's Engram
    // rows before timing. Record the active kernels on the synchronous encoder
    // thread so an override that never reaches dispatch is visible in the log.
    let mut reference: Option<Witness> = None;
    for candidate in [false, true] {
        let arm = arm_name(candidate);
        let _override = scoped_knobs(cli, candidate);
        forward.restore_snapshot(&mut state, &snapshot)?;
        dispatch_census_begin();
        let probe = step(forward, &mut state, first);
        let census = dispatch_census_take();
        probe?;
        let mut kernels = BTreeMap::new();
        for row in census {
            *kernels.entry(row.kernel).or_insert(0usize) += 1;
        }
        forward.restore_snapshot(&mut state, &snapshot)?;
        let (tokens, logits) = decode(forward, &mut state, &mut sampler, first, cli.tokens)?;
        let witness = Witness::new(tokens, &logits);
        if let Some(reference) = &reference {
            reference
                .compare(&witness)
                .with_context(|| format!("depth {depth}, warmup arm {arm}"))?;
        }
        emit(json!({
            "kind": "warmup", "depth": depth, "arm": arm, "first_step_kernels": kernels,
            "final_logits_blake3": witness.final_logits.to_hex().as_str(),
            "thermal": screen_thermal()?, "load_1m": load_avg_1m(),
        }));
        reference.get_or_insert(witness);
    }
    let reference = reference.context("missing warmup witness")?;
    settle_thermal(cli.settle_s, 180)?;

    let mut samples = Vec::with_capacity(cli.rounds);
    for (round, (block, position, candidate)) in abba_schedule(cli.rounds).into_iter().enumerate() {
        let arm = arm_name(candidate);
        forward.restore_snapshot(&mut state, &snapshot)?;
        let _override = scoped_knobs(cli, candidate);
        let thermal_before = screen_thermal()?;
        let load_before = load_avg_1m();
        let pid_before = PidSnapshot::now()?;
        let start_unix_ms = unix_millis();
        let start = Instant::now();
        let (tokens, logits) = decode(forward, &mut state, &mut sampler, first, cli.tokens)?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        let end_unix_ms = unix_millis();
        let io = PidDelta::between(pid_before, PidSnapshot::now()?);
        let thermal_after = screen_thermal()?;
        let witness = Witness::new(tokens, &logits);
        reference
            .compare(&witness)
            .with_context(|| format!("depth {depth}, round {round}, arm {arm}"))?;
        let ms_per_token = ms / cli.tokens as f64;
        samples.push((block, candidate, ms_per_token));
        emit(json!({
            "kind": "round", "depth": depth, "round": round, "block": block,
            "block_position": position, "arm": arm, "tokens": cli.tokens,
            "decode_ms": ms, "ms_per_token": ms_per_token, "tok_s": 1000.0 / ms_per_token,
            "start_unix_ms": start_unix_ms, "end_unix_ms": end_unix_ms,
            "token_ids": witness.tokens, "final_logits_blake3": witness.final_logits.to_hex().as_str(),
            "thermal_before": thermal_before, "thermal_after": thermal_after,
            "load_1m_before": load_before, "load_1m_after": load_avg_1m(),
            "disk_read_bytes": io.diskio_bytesread, "pageins": io.pageins,
        }));
    }

    let times = summarize_metric(cli.rounds, &samples);
    let rates = [false, true].map(|arm| {
        samples
            .iter()
            .filter(|(_, candidate, _)| *candidate == arm)
            .map(|(_, _, ms)| 1000.0 / ms)
            .collect::<Vec<_>>()
    });
    let blocks = times["blocks"]
        .as_array()
        .context("missing block summary")?;
    let count = |test: fn(f64) -> bool| {
        blocks
            .iter()
            .filter_map(|block| block["delta_ms"].as_f64())
            .filter(|&delta| test(delta))
            .count()
    };
    let positive = count(|delta| delta > 0.0);
    let negative = count(|delta| delta < 0.0);
    emit(json!({
        "kind": "summary", "depth": depth, "rounds": cli.rounds, "tokens": cli.tokens,
        "ms_per_token": times,
        "arm_a_median_tok_s": median(&rates[0]), "arm_b_median_tok_s": median(&rates[1]),
        "arm_a_tok_s_spread_pct": spread_pct(&rates[0]), "arm_b_tok_s_spread_pct": spread_pct(&rates[1]),
        "positive_blocks": positive, "negative_blocks": negative,
        "tied_blocks": blocks.len() - positive - negative,
        "block_sign_agrees": positive == blocks.len() || negative == blocks.len(),
        "bitwise_final_logits_all_rounds": true, "greedy_tokens_match_all_rounds": true,
    }));
    Ok(())
}

fn main() -> Result<()> {
    install_signal_handlers();
    let cli = parse_cli()?;
    ensure!(process_nice() == 0, "decode A/B requires nice 0");
    settle_thermal(cli.settle_s, 180)?;
    let max_depth = cli.depths.iter().copied().max().context("missing depth")?;
    let capacity = max_depth
        .checked_add(cli.tokens)
        .context("context length overflow")?;
    let ctx = MetalContext::new()?;
    let gguf = Arc::new(GgufFile::open(&cli.model)?);
    let load_start = Instant::now();
    let plan = plan_cold_prefill_with_target(
        &ctx,
        &gguf,
        max_depth.max(1),
        capacity,
        &[EXECUTION],
        0,
        Some(4 << 30),
    )?
    .select_load(ctx.memory_signals())?
    .0;
    let weights =
        ResidentWeights::load_with_storage_plan(&ctx, gguf.clone(), &plan.resident_storage)?;
    let forward = Forward::from_resident_with_cold_plan(
        &ctx,
        &weights,
        weights.token_map.clone(),
        weights.raw_pad,
        &plan,
    )
    .map_err(anyhow::Error::msg)?;
    let load_ms = load_start.elapsed().as_secs_f64() * 1e3;
    let synthetic = cli.prompt_file.is_none();
    let ids = if let Some(path) = &cli.prompt_file {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("read prompt {}", path.display()))?;
        let tokenizer = NativeTokenizer::from_gguf(&gguf).context("load GGUF tokenizer")?;
        tokenizer
            .encode(&text, false)?
            .into_iter()
            .map(|id| id as u32)
            .collect::<Vec<_>>()
    } else {
        synthetic_prompt_ids(max_depth, weights.config.vocab, cli.seed)
    };
    ensure!(
        ids.len()
            >= if synthetic {
                max_depth
            } else {
                max_depth.max(1)
            },
        "prompt file is too short"
    );
    emit(json!({
        "kind": "load", "model": cli.model.file_name().and_then(|name| name.to_str()),
        "device": ctx.device_facts().name, "nice": process_nice(), "depths": cli.depths,
        "tokens": cli.tokens, "rounds": cli.rounds, "knobs": cli.knobs, "seed": cli.seed,
        "prompt_source": if synthetic { "synthetic" } else { "file" },
        "prompt_tokens_blake3": blake3::hash(bytemuck::cast_slice(&ids)).to_hex().as_str(),
        "load_ms": load_ms, "thermal": screen_thermal()?, "load_1m": load_avg_1m(),
    }));
    for &depth in &cli.depths {
        let request = if depth == max_depth {
            forward.plan_request_from_cold(&plan)?
        } else {
            forward.plan_request_for_executions(depth + cli.tokens, depth, 0, &[EXECUTION])?
        };
        measure_depth(&cli, &forward, &request, &ids, depth, synthetic)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn witness_requires_matching_tokens_and_final_logit_bits() {
        let reference = Witness::new(vec![1, 2], &[1.0, 0.0]);
        assert!(
            reference
                .compare(&Witness::new(vec![1, 2], &[1.0, 0.0]))
                .is_ok()
        );
        assert!(
            reference
                .compare(&Witness::new(vec![1, 3], &[1.0, 0.0]))
                .is_err()
        );
        assert!(
            reference
                .compare(&Witness::new(vec![1, 2], &[1.0, -0.0]))
                .is_err()
        );
    }
}
