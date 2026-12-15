//! Shared prompt, scheduling and reporting helpers for V4.1 A/B examples.

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    io::Write,
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::{Duration, Instant},
};

pub static CANCEL: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_signal(_: libc::c_int) {
    CANCEL.store(true, Ordering::Relaxed);
}

pub fn install_signal_handlers() {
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
}

pub fn emit(v: Value) {
    println!("{v}");
    let _ = std::io::stdout().flush();
}

/// Same xorshift64 uniform-vocabulary prompt stream as `qwen-bench suite`.
pub fn synthetic_prompt_ids(n: usize, vocab_size: usize, seed: u64) -> Vec<u32> {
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

/// Balanced ABBA / BAAB block schedule (`false` = A / knobs off, `true` = B / knobs on).
pub fn abba_schedule(rounds: usize) -> Vec<(usize, usize, bool)> {
    let mut out = Vec::with_capacity(rounds);
    for r in 0..rounds {
        let block = r / 4;
        let pos = r % 4;
        let abba = matches!(pos, 1 | 2);
        let candidate = if block % 2 == 0 { abba } else { !abba };
        out.push((block, pos, candidate));
    }
    out
}

pub fn thermal_level() -> Result<u32> {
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

pub fn settle_thermal(required_s: u64, max_wait_s: u64) -> Result<(u32, f64)> {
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

pub fn load_avg_1m() -> Option<f64> {
    let mut avg = [0.0f64; 3];
    let n = unsafe { libc::getloadavg(avg.as_mut_ptr(), 3) };
    (n >= 1).then_some(avg[0])
}

pub fn process_nice() -> i32 {
    unsafe { libc::getpriority(libc::PRIO_PROCESS, 0) }
}

pub fn median(values: &[f64]) -> f64 {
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

pub fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

pub fn spread_pct(values: &[f64]) -> f64 {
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

pub fn summarize_metric(rounds: usize, samples: &[(usize, bool, f64)]) -> Value {
    let arm_a: Vec<f64> = samples
        .iter()
        .filter(|(_, cand, _)| !*cand)
        .map(|(_, _, v)| *v)
        .collect();
    let arm_b: Vec<f64> = samples
        .iter()
        .filter(|(_, cand, _)| *cand)
        .map(|(_, _, v)| *v)
        .collect();
    let num_blocks = rounds / 4;
    let mut blocks = Vec::with_capacity(num_blocks);
    let mut block_ratios = Vec::with_capacity(num_blocks);
    for b in 0..num_blocks {
        let a_vals: Vec<f64> = samples
            .iter()
            .filter(|(blk, cand, _)| *blk == b && !*cand)
            .map(|(_, _, v)| *v)
            .collect();
        let b_vals: Vec<f64> = samples
            .iter()
            .filter(|(blk, cand, _)| *blk == b && *cand)
            .map(|(_, _, v)| *v)
            .collect();
        let a_mean = mean(&a_vals);
        let b_mean = mean(&b_vals);
        let ratio = a_mean / b_mean;
        block_ratios.push(ratio);
        blocks.push(json!({
            "block": b,
            "order": if b % 2 == 0 { "ABBA" } else { "BAAB" },
            "a_mean_ms": a_mean,
            "b_mean_ms": b_mean,
            "ratio": ratio,
            "delta_ms": a_mean - b_mean,
        }));
    }
    let a_med = median(&arm_a);
    let b_med = median(&arm_b);
    let a_mean = mean(&arm_a);
    let b_mean = mean(&arm_b);
    let geo_block_ratio =
        (block_ratios.iter().map(|r| r.ln()).sum::<f64>() / block_ratios.len() as f64).exp();
    let positive_blocks = block_ratios.iter().filter(|&&r| r > 1.0).count();
    let sign_agrees = positive_blocks == 0 || positive_blocks == num_blocks;
    json!({
        "arm_a_median_ms": a_med,
        "arm_b_median_ms": b_med,
        "arm_a_mean_ms": a_mean,
        "arm_b_mean_ms": b_mean,
        "median_ratio": a_med / b_med,
        "mean_ratio": a_mean / b_mean,
        "geo_block_ratio": geo_block_ratio,
        "median_delta_ms": a_med - b_med,
        "mean_delta_ms": a_mean - b_mean,
        "arm_a_spread_pct": spread_pct(&arm_a),
        "arm_b_spread_pct": spread_pct(&arm_b),
        "blocks": blocks,
        "positive_blocks": positive_blocks,
        "total_blocks": num_blocks,
        "sign_agrees": sign_agrees,
    })
}
