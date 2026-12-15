//! In-process interleaved ABBA/BAAB cold root prefill A/B for DeepSeek V4.1.
//!
//! Loads the model once so the 155 GB backbone weights stay resident across
//! rounds, then alternates Arm A (all `--knob` flags forced `false`) and Arm B
//! (all `--knob` flags forced `true`) via `qwen_llm::env_flag::scope_bools` in
//! balanced `ABBA BAAB ...` blocks on fresh cold sessions through the
//! production `shrinking_ced` path.
//!
//! Engram modes:
//! - `--engram warm` (default, for GPU-side A/Bs): runs one untimed full-prompt
//!   pass after load so both backbone weights and the prompt's Engram rows sit
//!   in the OS page cache identically for both arms. Still clears the
//!   in-process Engram row cache before every round so neither arm inherits
//!   row-cache state.
//! - `--engram purge` (for I/O changes): warms backbone weights once on a small
//!   prompt, then purges the Engram companion's OS page cache via
//!   `msync(MS_INVALIDATE)` and clears the in-process row cache before every
//!   round.
//!
//! Primary metric: GPU command time (`gpu_ms`); secondary metric: wall time
//! (`wall_ms`). Every round verifies bitwise endpoint logits (`blake3`).
//!
//! Usage:
//!   v41_root_prefill_ab MODEL PP [--rounds 8] [--seed 1] [--settle-s 30]
//!                       [--engram warm|purge] [--knob ENV_NAME]... [--single-arm]
//!                       [--prompt-file PATH]
//!
//! Requires `--features perf-ablations` and an active Metal lease.

use anyhow::{Context, Result, bail, ensure};
use qwen_llm::{
    cache_probe,
    deepseek_v41::{
        forward::{Forward, PrefillExecution, plan_cold_prefill_with_target, profile},
        gguf::ResidentWeights,
    },
    env_flag,
    gguf::GgufFile,
    metal::MetalContext,
    tokenizer::NativeTokenizer,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EngramMode {
    Warm,
    Purge,
}

impl EngramMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Warm => "warm",
            Self::Purge => "purge",
        }
    }
}

struct Cli {
    model_path: PathBuf,
    pp: usize,
    rounds: usize,
    seed: u64,
    settle_s: u64,
    engram_mode: EngramMode,
    knobs: Vec<String>,
    single_arm: bool,
    prompt_file: Option<PathBuf>,
}

fn parse_cli(args: &[String]) -> Result<Cli> {
    let usage = || {
        format!(
            "usage: {} MODEL PP [--rounds 8] [--seed 1] [--settle-s 30] [--engram warm|purge] [--knob ENV_NAME]... [--single-arm] [--prompt-file PATH]",
            args.first().map_or("v41_root_prefill_ab", String::as_str)
        )
    };
    ensure!(args.len() >= 3, "{}", usage());
    let model_path = PathBuf::from(&args[1]);
    let pp: usize = args[2].parse().context("parse PP")?;
    let mut rounds = 8usize;
    let mut seed = 1u64;
    let mut settle_s = 30u64;
    let mut engram_mode = EngramMode::Warm;
    let mut knobs: Vec<String> = Vec::new();
    let mut single_arm = false;
    let mut prompt_file: Option<PathBuf> = None;

    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--rounds" => {
                i += 1;
                ensure!(i < args.len(), "--rounds needs a value");
                rounds = args[i].parse().context("parse --rounds")?;
            }
            "--seed" => {
                i += 1;
                ensure!(i < args.len(), "--seed needs a value");
                seed = args[i].parse().context("parse --seed")?;
            }
            "--settle-s" => {
                i += 1;
                ensure!(i < args.len(), "--settle-s needs a value");
                settle_s = args[i].parse().context("parse --settle-s")?;
            }
            "--engram" => {
                i += 1;
                ensure!(i < args.len(), "--engram needs a value (warm|purge)");
                engram_mode = match args[i].as_str() {
                    "warm" => EngramMode::Warm,
                    "purge" => EngramMode::Purge,
                    other => bail!("invalid --engram value {other:?}; expected warm or purge"),
                };
            }
            "--knob" => {
                i += 1;
                ensure!(i < args.len(), "--knob needs an env-flag name");
                ensure!(!args[i].is_empty(), "--knob name cannot be empty");
                knobs.push(args[i].clone());
            }
            "--single-arm" => {
                single_arm = true;
            }
            "--prompt-file" => {
                i += 1;
                ensure!(i < args.len(), "--prompt-file needs a path");
                prompt_file = Some(PathBuf::from(&args[i]));
            }
            other => bail!("unknown argument {other:?}\n{}", usage()),
        }
        i += 1;
    }

    if single_arm {
        ensure!(
            knobs.is_empty(),
            "--single-arm cannot be combined with --knob"
        );
        ensure!(
            (1..=32).contains(&rounds),
            "ROUNDS must be in 1..=32 for --single-arm, got {rounds}"
        );
    } else {
        if knobs.is_empty() {
            knobs.push("QWEN_V41_PUBLICATION_4K".to_string());
        }
        ensure!(
            rounds >= 4 && rounds.is_multiple_of(4) && rounds <= 32,
            "ROUNDS must be a multiple of 4 in 4..=32, got {rounds}"
        );
    }

    ensure!((2..=196_608).contains(&pp), "PP out of bounds: {pp}");

    Ok(Cli {
        model_path,
        pp,
        rounds,
        seed,
        settle_s,
        engram_mode,
        knobs,
        single_arm,
        prompt_file,
    })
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

/// Balanced ABBA / BAAB block schedule (`false` = A / knobs off, `true` = B / knobs on).
fn abba_schedule(rounds: usize) -> Vec<(usize, usize, bool)> {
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

fn summarize_metric(rounds: usize, samples: &[(usize, bool, f64)]) -> Value {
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
    let cli = parse_cli(&args)?;

    let initial_thermal = thermal_level()?;
    ensure!(
        initial_thermal < 2,
        "thermal pressure {initial_thermal} >= 2 before load"
    );

    let ctx = MetalContext::new()?;
    let g = Arc::new(GgufFile::open(&cli.model_path)?);
    let load_start = Instant::now();
    let planned = plan_cold_prefill_with_target(
        &ctx,
        &g,
        cli.pp,
        cli.pp,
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

    let engram_paths = weights.engram.table_shard_paths();
    if cli.engram_mode == EngramMode::Purge {
        ensure!(
            !engram_paths.is_empty(),
            "expected at least one Engram table shard file for --engram purge"
        );
    }
    let engram_tables: Vec<Value> = weights
        .engram
        .table_summary()
        .into_iter()
        .map(|(layer, dtype, rows, stride)| {
            json!({
                "layer": layer,
                "dtype": dtype,
                "rows": rows,
                "row_stride_bytes": stride,
            })
        })
        .collect();

    // Pre-compile exact publication pipeline so neither arm pays first-use JIT.
    let _ = ctx.pipeline("kernel_deepseek_v41_attention_compress_rows_exact")?;
    let (ids, prompt_source, prompt_file_name, prompt_file_sha256, prompt_corpus_tokens) =
        if let Some(ref path) = cli.prompt_file {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("read prompt file {}", path.display()))?;
            let digest = Sha256::digest(text.as_bytes());
            let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
            let tok = NativeTokenizer::from_gguf(&g).context("load GGUF tokenizer")?;
            let encoded: Vec<u32> = tok
                .encode(&text, false)?
                .into_iter()
                .map(|v| v as u32)
                .collect();
            ensure!(
                encoded.len() >= cli.pp,
                "prompt file {} tokenized to {} tokens, need at least {}",
                path.display(),
                encoded.len(),
                cli.pp
            );
            (
                encoded[..cli.pp].to_vec(),
                "file",
                path.file_name()
                    .and_then(|s| s.to_str())
                    .map(str::to_string),
                Some(hex),
                Some(encoded.len()),
            )
        } else {
            (
                synthetic_prompt_ids(cli.pp, weights.config.vocab, cli.seed),
                "synthetic",
                None,
                None,
                None,
            )
        };

    // Warmup pass:
    // - `--engram warm`: one full untimed pass of `ids` so both backbone
    //   weights and all Engram rows for this prompt sit in the OS page cache
    //   identically before Round 0.
    // - `--engram purge`: small 4K pass to fault all 155 GB of backbone weights
    //   into Metal memory once; Engram will be purged before every round.
    let warm_tokens = match cli.engram_mode {
        EngramMode::Warm => cli.pp,
        EngramMode::Purge => cli.pp.min(4096),
    };
    let warm_start = Instant::now();
    {
        let _warm_guard = env_flag::scope_bools(cli.knobs.iter().map(|k| (k.as_str(), false)));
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
            "pp": cli.pp,
            "rounds": cli.rounds,
            "seed": cli.seed,
            "prompt_source": prompt_source,
            "prompt_file": prompt_file_name,
            "prompt_file_sha256": prompt_file_sha256,
            "prompt_corpus_tokens": prompt_corpus_tokens,
            "settle_s": cli.settle_s,
            "engram_mode": cli.engram_mode.as_str(),
            "single_arm": cli.single_arm,
            "knobs": cli.knobs,
            "vocab": weights.config.vocab,
            "engram_files": engram_paths.iter().map(|p| p.file_name().and_then(|s| s.to_str()).unwrap_or("")).collect::<Vec<_>>(),
            "engram_tables": engram_tables,
            "engram_row_cache_capacity_bytes": weights.engram.row_cache_capacity_bytes(),
            "load_ms": load_ms,
            "warm_tokens": warm_tokens,
            "warm_ms": warm_start.elapsed().as_secs_f64() * 1e3,
            "warm_gpu_ms": total_gpu_ms(&warm_report),
            "warm_disk_read_bytes": warm_report.process_disk_read_bytes,
            "warm_pageins": warm_report.process_pageins,
            "thermal": thermal_level()?,
            "load_1m": load_avg_1m(),
        }));
    }

    let schedule: Vec<(usize, usize, bool)> = if cli.single_arm {
        (0..cli.rounds).map(|r| (0, r, false)).collect()
    } else {
        abba_schedule(cli.rounds)
    };
    let mut expected_hash: Option<String> = None;
    let mut wall_samples: Vec<(usize, bool, f64)> = Vec::with_capacity(cli.rounds);
    let mut gpu_samples: Vec<(usize, bool, f64)> = Vec::with_capacity(cli.rounds);
    let mut wall_minus_gpu_samples: Vec<f64> = Vec::with_capacity(cli.rounds);
    let mut disk_samples: Vec<f64> = Vec::with_capacity(cli.rounds);

    for (round_idx, &(block, pos, candidate)) in schedule.iter().enumerate() {
        ensure!(!CANCEL.load(Ordering::Relaxed), "cancelled");

        // Settle thermal to pressure <= 1 before each round.
        let (thermal_settled, settled_waited_s) = settle_thermal(cli.settle_s, 240)?;
        ensure!(
            thermal_settled < 2,
            "thermal pressure {thermal_settled} >= 2 before round {round_idx}"
        );

        let (mut purge_before_pages, mut purge_after_pages) = (None, None);
        if cli.engram_mode == EngramMode::Purge {
            let mut before = 0usize;
            let mut after = 0usize;
            for path in &engram_paths {
                let report = cache_probe::invalidate_file_cache(path)
                    .with_context(|| format!("invalidate Engram cache for {}", path.display()))?;
                before += report.before.resident_pages;
                after += report.after.resident_pages;
                ensure!(
                    report.after.resident_pages == 0,
                    "Engram cache purge left {} resident pages in {}",
                    report.after.resident_pages,
                    path.display()
                );
            }
            purge_before_pages = Some(before);
            purge_after_pages = Some(after);
        }

        // Keep in-process Engram row cache identical across arms.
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
            let _knob_guard =
                env_flag::scope_bools(cli.knobs.iter().map(|k| (k.as_str(), candidate)));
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
        let wall_minus_gpu_ms = gpu_ms.map(|g| wall_ms - g);
        let tok_s = cli.pp as f64 * 1000.0 / wall_ms;
        let gpu_tok_s = gpu_ms.map(|g| cli.pp as f64 * 1000.0 / g);
        let execution_ok = prefill_report.execution == PrefillExecution::ShrinkingCed
            && prefill_report.fallback.is_none();
        let (rc_rows, rc_bytes, rc_hits, rc_misses) = weights.engram.row_cache_stats();

        emit(json!({
            "kind": "round",
            "round": round_idx,
            "block": block,
            "pos": pos,
            "arm": if cli.single_arm { "single" } else if candidate { "B" } else { "A" },
            "candidate": candidate,
            "gpu_ms": gpu_ms,
            "gpu_tok_s": gpu_tok_s,
            "wall_ms": wall_ms,
            "wall_minus_gpu_ms": wall_minus_gpu_ms,
            "tok_s": tok_s,
            "disk_read_bytes": prof_report.process_disk_read_bytes,
            "pageins": prof_report.process_pageins,
            "engram_read_rows": prof_report.engram_read_rows,
            "engram_read_bytes": prof_report.engram_read_bytes,
            "engram_read_page_bytes": prof_report.engram_read_page_bytes,
            "engram_read_wall_ms": prof_report.engram_read_wall_ms,
            "engram_advise_rows": prof_report.engram_advise_rows,
            "engram_advise_page_bytes": prof_report.engram_advise_page_bytes,
            "engram_advise_wall_ms": prof_report.engram_advise_wall_ms,
            "engram_row_cache_rows": rc_rows,
            "engram_row_cache_bytes": rc_bytes,
            "engram_row_cache_hits": rc_hits,
            "engram_row_cache_misses": rc_misses,
            "engram_unique_row_fraction": if prof_report.engram_read_rows > 0 {
                Some(rc_rows as f64 / prof_report.engram_read_rows as f64)
            } else {
                None
            },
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
            "bitwise mismatch at round {round_idx} (candidate={candidate}): got {logit_hash}, expected {}",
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

        wall_samples.push((block, candidate, wall_ms));
        if let Some(g) = gpu_ms {
            gpu_samples.push((block, candidate, g));
            wall_minus_gpu_samples.push(wall_ms - g);
        }
        if let Some(d) = prof_report.process_disk_read_bytes {
            disk_samples.push(d as f64);
        }
    }

    let primary_metric = match cli.engram_mode {
        EngramMode::Warm => "gpu_ms",
        EngramMode::Purge => "wall_ms",
    };

    if cli.single_arm {
        let walls: Vec<f64> = wall_samples.iter().map(|(_, _, v)| *v).collect();
        let gpus: Vec<f64> = gpu_samples.iter().map(|(_, _, v)| *v).collect();
        emit(json!({
            "kind": "summary",
            "mode": "single_arm",
            "primary_metric": primary_metric,
            "pp": cli.pp,
            "rounds": cli.rounds,
            "engram_mode": cli.engram_mode.as_str(),
            "wall_median_ms": median(&walls),
            "wall_mean_ms": mean(&walls),
            "wall_spread_pct": spread_pct(&walls),
            "gpu_median_ms": (!gpus.is_empty()).then(|| median(&gpus)),
            "gpu_mean_ms": (!gpus.is_empty()).then(|| mean(&gpus)),
            "gpu_spread_pct": (!gpus.is_empty()).then(|| spread_pct(&gpus)),
            "wall_minus_gpu_median_ms": (!wall_minus_gpu_samples.is_empty()).then(|| median(&wall_minus_gpu_samples)),
            "wall_minus_gpu_mean_ms": (!wall_minus_gpu_samples.is_empty()).then(|| mean(&wall_minus_gpu_samples)),
            "disk_read_bytes_median": (!disk_samples.is_empty()).then(|| median(&disk_samples)),
            "all_exact": true,
            "logit_hash": expected_hash,
        }));
    } else {
        let gpu_summary = if gpu_samples.len() == cli.rounds {
            Some(summarize_metric(cli.rounds, &gpu_samples))
        } else {
            None
        };
        let wall_summary = summarize_metric(cli.rounds, &wall_samples);

        emit(json!({
            "kind": "summary",
            "mode": "abba",
            "primary_metric": primary_metric,
            "pp": cli.pp,
            "rounds": cli.rounds,
            "engram_mode": cli.engram_mode.as_str(),
            "knobs": cli.knobs,
            "gpu": gpu_summary,
            "wall": wall_summary,
            "all_exact": true,
            "logit_hash": expected_hash,
        }));
    }

    Ok(())
}
