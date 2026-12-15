//! In-process interleaved ABBA/BAAB cold root prefill A/B for DeepSeek V4.1
//! (`QWEN_V41_PUBLICATION_4K` 0 vs 1).
//!
//! Loads the model once so the 155 GB backbone weights stay resident across
//! rounds, pre-warms weights once with a small untimed prefill, then alternates
//! `pub=0` (A) and `pub=1` (B) in balanced `ABBA BAAB ...` blocks on fresh cold
//! sessions through the production `shrinking_ced` path. Before every round:
//! - settles thermal pressure to <= 1 (aborts campaign at >= 2);
//! - purges the Engram companion's OS page cache via `msync(MS_INVALIDATE)`;
//! - clears the in-process Engram row cache so neither arm inherits rows.
//!
//! Usage:
//!   v41_root_prefill_ab MODEL PP [ROUNDS=8] [SEED=1] [SETTLE_S=30]
//!
//! Requires `--features perf-ablations` and an active Metal lease.

use anyhow::{Context, Result, bail, ensure};
use qwen_llm::{
    cache_probe,
    deepseek_v41::{
        forward::{
            Forward, PrefillExecution, plan_cold_prefill_with_target, profile, publication_4k_scope,
        },
        gguf::ResidentWeights,
    },
    gguf::GgufFile,
    metal::MetalContext,
};
use serde_json::{Value, json};
use std::{
    io::Write,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

static CANCEL: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_signal(_: libc::c_int) {
    CANCEL.store(true, Ordering::Relaxed);
}

fn emit(v: Value) {
    println!("{v}");
    let _ = std::io::stdout().flush();
}

/// Same xorshift64 uniform-vocabulary prompt stream as `qwen-bench suite`.
fn synthetic_prompt_ids(n: usize, vocab_size: usize, seed: u64) -> Vec<u32> {
    let mut state = if seed == 0 { 1 } else { seed };
    let vocab = u32::try_from(vocab_size).unwrap_or(u32::MAX).max(1) as u64;
    let mut ids = Vec::with_capacity(n);
    for _ in 0..n {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ids.push((state % vocab) as u32);
    }
    ids
}

/// Balanced ABBA / BAAB block schedule (`false` = A / pub=0, `true` = B / pub=1).
fn abba_schedule(rounds: usize) -> Vec<(usize, usize, bool)> {
    let mut out = Vec::with_capacity(rounds);
    for r in 0..rounds {
        let block = r / 4;
        let pos = r % 4;
        let abba = matches!(pos, 1 | 2);
        let pub4k = if block % 2 == 0 { abba } else { !abba };
        out.push((block, pos, pub4k));
    }
    out
}

fn thermal_level() -> Result<u32> {
    let out = std::process::Command::new("notifyutil")
        .args(["-g", "com.apple.system.thermalpressurelevel"])
        .output()
        .context("query thermal pressure level")?;
    ensure!(
        out.status.success(),
        "notifyutil exited with {}",
        out.status
    );
    let text = String::from_utf8(out.stdout)?;
    let level: u32 = text
        .split_whitespace()
        .last()
        .ok_or_else(|| anyhow::anyhow!("empty notifyutil output"))?
        .parse()?;
    Ok(level)
}

fn settle_thermal(required_s: u64, max_wait_s: u64) -> Result<(u32, f64)> {
    let started = Instant::now();
    let mut ok_since: Option<Instant> = None;
    loop {
        ensure!(!CANCEL.load(Ordering::Relaxed), "cancelled");
        let lvl = thermal_level()?;
        if lvl <= 1 {
            let since = *ok_since.get_or_insert_with(Instant::now);
            if since.elapsed().as_secs() >= required_s {
                return Ok((lvl, started.elapsed().as_secs_f64()));
            }
        } else {
            ok_since = None;
        }
        if started.elapsed().as_secs() >= max_wait_s {
            bail!("thermal pressure failed to settle <=1 for {required_s}s (last={lvl})");
        }
        thread::sleep(Duration::from_secs(5));
    }
}

fn load_avg_1m() -> Option<f64> {
    let mut avg = [0.0f64; 3];
    let n = unsafe { libc::getloadavg(avg.as_mut_ptr(), 3) };
    (n >= 1).then_some(avg[0])
}

fn process_nice() -> i32 {
    unsafe { libc::getpriority(libc::PRIO_PROCESS, 0) }
}

fn median(values: &[f64]) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

fn spread_pct(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let min = values.iter().copied().fold(f64::INFINITY, f64::min);
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let med = median(values);
    if med > 0.0 {
        (max - min) / med * 100.0
    } else {
        0.0
    }
}

fn total_gpu_ms(report: &profile::Report) -> Option<f64> {
    let mut sum = 0.0;
    let mut any = false;
    for op in &report.operations {
        if op.completed_submits > 0 {
            if let Some(ms) = op.gpu_ms {
                sum += ms;
                any = true;
            }
        }
    }
    any.then_some(sum)
}

fn main() -> Result<()> {
    unsafe {
        libc::signal(
            libc::SIGINT,
            handle_signal as *const () as libc::sighandler_t,
        );
        libc::signal(
            libc::SIGTERM,
            handle_signal as *const () as libc::sighandler_t,
        );
    }

    let args: Vec<String> = std::env::args().collect();
    ensure!(
        args.len() >= 3,
        "usage: {} MODEL PP [ROUNDS=8] [SEED=1] [SETTLE_S=30]",
        args[0]
    );
    let model_path = PathBuf::from(&args[1]);
    let pp: usize = args[2].parse().context("parse PP")?;
    let rounds: usize = args
        .get(3)
        .map_or(Ok(8), |v| v.parse())
        .context("parse ROUNDS")?;
    let seed: u64 = args
        .get(4)
        .map_or(Ok(1), |v| v.parse())
        .context("parse SEED")?;
    let settle_s: u64 = args
        .get(5)
        .map_or(Ok(30), |v| v.parse())
        .context("parse SETTLE_S")?;

    ensure!((2..=196_608).contains(&pp), "PP out of bounds: {pp}");
    ensure!(
        rounds >= 4 && rounds.is_multiple_of(4) && rounds <= 32,
        "ROUNDS must be a multiple of 4 in 4..=32, got {rounds}"
    );

    let initial_thermal = thermal_level()?;
    ensure!(
        initial_thermal < 2,
        "thermal pressure {initial_thermal} >= 2 before load"
    );

    let ctx = MetalContext::new()?;
    let g = Arc::new(GgufFile::open(&model_path)?);
    let load_start = Instant::now();
    let planned = plan_cold_prefill_with_target(
        &ctx,
        &g,
        pp,
        pp,
        &[PrefillExecution::ShrinkingCed],
        0,
        Some(4_294_967_296),
    )?;
    let weights =
        ResidentWeights::load_with_storage_plan(&ctx, g.clone(), &planned.resident_storage)?;
    let forward = Forward::from_resident_with_cold_plan(
        &ctx,
        &weights,
        weights.token_map.clone(),
        weights.raw_pad,
        &planned,
    )
    .map_err(anyhow::Error::msg)?;
    let request_plan = forward.plan_request_from_cold(&planned)?;
    let load_ms = load_start.elapsed().as_secs_f64() * 1e3;

    let engram_paths: Vec<PathBuf> = weights
        .engram
        .source_groups()
        .auxiliary
        .iter()
        .map(|s| s.path.clone())
        .collect();
    ensure!(
        !engram_paths.is_empty(),
        "expected an auxiliary Engram companion file to purge"
    );

    // Pre-compile exact publication pipeline and fault all 155 GB of backbone
    // weights into Metal unified memory once before Round 0 so Round 0 does not
    // pay cold weight page faults.
    let _ = ctx.pipeline("kernel_deepseek_v41_attention_compress_rows_exact")?;
    let ids = synthetic_prompt_ids(pp, weights.config.vocab, seed);
    let warm_tokens = pp.min(4096);
    let warm_start = Instant::now();
    {
        let warm_scope = profile::Scope::begin().map_err(anyhow::Error::msg)?;
        let mut warm_state = forward.new_state_from_plan(&request_plan)?;
        let (warm_logits, _) = forward.prefill_with_execution(
            &mut warm_state,
            &ids[..warm_tokens],
            Some(&CANCEL),
            PrefillExecution::ShrinkingCed,
        )?;
        std::hint::black_box(warm_logits);
        let warm_report = warm_scope.finish();
        emit(json!({
            "kind": "load",
            "device": ctx.device_facts().name,
            "nice": process_nice(),
            "pp": pp,
            "rounds": rounds,
            "seed": seed,
            "settle_s": settle_s,
            "vocab": weights.config.vocab,
            "engram_files": engram_paths.iter().map(|p| p.file_name().and_then(|s| s.to_str()).unwrap_or("")).collect::<Vec<_>>(),
            "engram_row_cache_capacity_bytes": weights.engram.row_cache_capacity_bytes(),
            "load_ms": load_ms,
            "weight_warm_tokens": warm_tokens,
            "weight_warm_ms": warm_start.elapsed().as_secs_f64() * 1e3,
            "weight_warm_disk_read_bytes": warm_report.process_disk_read_bytes,
            "weight_warm_pageins": warm_report.process_pageins,
            "thermal": thermal_level()?,
            "load_1m": load_avg_1m(),
        }));
    }

    let schedule = abba_schedule(rounds);
    let mut expected_hash: Option<String> = None;
    let mut arm_a_wall = Vec::new();
    let mut arm_b_wall = Vec::new();
    let mut arm_a_gpu = Vec::new();
    let mut arm_b_gpu = Vec::new();
    let mut round_walls: Vec<(usize, usize, bool, f64)> = Vec::new();

    for (round_idx, &(block, pos, pub4k)) in schedule.iter().enumerate() {
        ensure!(!CANCEL.load(Ordering::Relaxed), "cancelled");

        // Settle thermal to pressure <= 1 before each round.
        let (thermal_settled, settled_waited_s) = settle_thermal(settle_s, 240)?;
        ensure!(
            thermal_settled < 2,
            "thermal pressure {thermal_settled} >= 2 before round {round_idx}"
        );

        // Purge Engram companion page cache in-process via msync(MS_INVALIDATE).
        let mut purge_before_pages = 0usize;
        let mut purge_after_pages = 0usize;
        for path in &engram_paths {
            let report = cache_probe::invalidate_file_cache(path)
                .with_context(|| format!("invalidate Engram cache for {}", path.display()))?;
            purge_before_pages += report.before.resident_pages;
            purge_after_pages += report.after.resident_pages;
            ensure!(
                report.after.resident_pages == 0,
                "Engram cache purge left {} resident pages in {}",
                report.after.resident_pages,
                path.display()
            );
        }

        // Clear in-process Engram row cache identically before every arm.
        weights.engram.clear_row_cache();

        // Fresh cold session per round.
        let mut state = forward.new_state_from_plan(&request_plan)?;

        let thermal_before = thermal_level()?;
        ensure!(
            thermal_before < 2,
            "thermal pressure {thermal_before} >= 2 at round {round_idx} start"
        );
        let load_before = load_avg_1m();

        let (logits, prefill_report, wall_ms, prof_report) = {
            let _pub_guard = publication_4k_scope(pub4k);
            let scope = profile::Scope::begin().map_err(anyhow::Error::msg)?;
            let t0 = Instant::now();
            let (logits, prefill_report) = forward.prefill_with_execution(
                &mut state,
                &ids,
                Some(&CANCEL),
                PrefillExecution::ShrinkingCed,
            )?;
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            let prof_report = scope.finish();
            (logits, prefill_report, wall_ms, prof_report)
        };
        drop(state);

        let thermal_after = thermal_level()?;
        let load_after = load_avg_1m();

        ensure!(
            logits.iter().all(|v| v.is_finite()),
            "nonfinite logits at round {round_idx}"
        );
        let logit_hash = blake3::hash(bytemuck::cast_slice(&logits))
            .to_hex()
            .to_string();
        let exact = match &expected_hash {
            None => {
                expected_hash = Some(logit_hash.clone());
                true
            }
            Some(want) => want == &logit_hash,
        };

        let gpu_ms = total_gpu_ms(&prof_report);
        let tok_s = pp as f64 * 1000.0 / wall_ms;
        let execution_ok = prefill_report.execution == PrefillExecution::ShrinkingCed
            && prefill_report.fallback.is_none();

        emit(json!({
            "kind": "round",
            "round": round_idx,
            "block": block,
            "pos": pos,
            "arm": if pub4k { "B" } else { "A" },
            "pub4k": pub4k,
            "wall_ms": wall_ms,
            "tok_s": tok_s,
            "gpu_ms": gpu_ms,
            "disk_read_bytes": prof_report.process_disk_read_bytes,
            "pageins": prof_report.process_pageins,
            "engram_read_bytes": prof_report.engram_read_bytes,
            "engram_read_wall_ms": prof_report.engram_read_wall_ms,
            "purge_pages_before": purge_before_pages,
            "purge_pages_after": purge_after_pages,
            "settle_wait_s": settled_waited_s,
            "thermal_before": thermal_before,
            "thermal_after": thermal_after,
            "load_before": load_before,
            "load_after": load_after,
            "execution_shrinking_ced": execution_ok,
            "logit_hash": logit_hash,
            "exact": exact,
        }));

        ensure!(
            exact,
            "bitwise mismatch at round {round_idx} (pub4k={pub4k}): got {logit_hash}, expected {}",
            expected_hash.as_deref().unwrap_or("")
        );
        ensure!(
            execution_ok,
            "expected shrinking_ced without fallback at round {round_idx}"
        );
        ensure!(
            thermal_after < 2,
            "aborted campaign: thermal pressure hit {thermal_after} after round {round_idx}"
        );

        round_walls.push((block, pos, pub4k, wall_ms));
        if pub4k {
            arm_b_wall.push(wall_ms);
            if let Some(g) = gpu_ms {
                arm_b_gpu.push(g);
            }
        } else {
            arm_a_wall.push(wall_ms);
            if let Some(g) = gpu_ms {
                arm_a_gpu.push(g);
            }
        }
    }

    // Per-block paired ratios (each 4-round ABBA/BAAB block has 2 A and 2 B).
    let num_blocks = rounds / 4;
    let mut blocks_json = Vec::with_capacity(num_blocks);
    let mut block_ratios = Vec::with_capacity(num_blocks);
    for b in 0..num_blocks {
        let a_vals: Vec<f64> = round_walls
            .iter()
            .filter(|(blk, _, pub4k, _)| *blk == b && !*pub4k)
            .map(|(_, _, _, ms)| *ms)
            .collect();
        let b_vals: Vec<f64> = round_walls
            .iter()
            .filter(|(blk, _, pub4k, _)| *blk == b && *pub4k)
            .map(|(_, _, _, ms)| *ms)
            .collect();
        let a_mean = mean(&a_vals);
        let b_mean = mean(&b_vals);
        let ratio = a_mean / b_mean;
        block_ratios.push(ratio);
        blocks_json.push(json!({
            "block": b,
            "order": if b % 2 == 0 { "ABBA" } else { "BAAB" },
            "a_mean_ms": a_mean,
            "b_mean_ms": b_mean,
            "ratio": ratio,
            "delta_ms": a_mean - b_mean,
        }));
    }

    let a_med = median(&arm_a_wall);
    let b_med = median(&arm_b_wall);
    let a_mean = mean(&arm_a_wall);
    let b_mean = mean(&arm_b_wall);
    let geo_block_ratio =
        (block_ratios.iter().map(|r| r.ln()).sum::<f64>() / block_ratios.len() as f64).exp();
    let positive_blocks = block_ratios.iter().filter(|&&r| r > 1.0).count();
    let sign_agrees = positive_blocks == 0 || positive_blocks == num_blocks;

    emit(json!({
        "kind": "summary",
        "pp": pp,
        "rounds": rounds,
        "arm_a_median_ms": a_med,
        "arm_b_median_ms": b_med,
        "arm_a_mean_ms": a_mean,
        "arm_b_mean_ms": b_mean,
        "arm_a_median_tok_s": pp as f64 * 1000.0 / a_med,
        "arm_b_median_tok_s": pp as f64 * 1000.0 / b_med,
        "median_ratio": a_med / b_med,
        "mean_ratio": a_mean / b_mean,
        "geo_block_ratio": geo_block_ratio,
        "median_delta_ms": a_med - b_med,
        "arm_a_spread_pct": spread_pct(&arm_a_wall),
        "arm_b_spread_pct": spread_pct(&arm_b_wall),
        "arm_a_gpu_median_ms": (!arm_a_gpu.is_empty()).then(|| median(&arm_a_gpu)),
        "arm_b_gpu_median_ms": (!arm_b_gpu.is_empty()).then(|| median(&arm_b_gpu)),
        "blocks": blocks_json,
        "positive_blocks": positive_blocks,
        "total_blocks": num_blocks,
        "sign_agrees": sign_agrees,
        "all_exact": true,
        "logit_hash": expected_hash,
    }));

    Ok(())
}
