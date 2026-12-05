//! Qwen4 packed-append price and layer-slice equality at the model's depth.
//! MODEL CORPUS [DEPTH=49152] [SIZES=32,342,1383,1798,2048] [REPS=3]
//!
//! For each append size: the unchanged native command's wall and GPU time (the
//! price `fn_append_price` takes for Flash-Next), then the same command cut at
//! 1/2/4/8 equal layer boundaries of the model's own layer count, checking that
//! the final logits and the snapshot digest equal the unsliced command's and
//! reporting the summed slice GPU time against the unsliced GPU time.
use qwen_llm::{
    gguf::GgufFile,
    metal::MetalContext,
    qwen4exp::Qwen4ExpConfig,
    qwen4exp_runtime::{Qwen4ExpLoadedModel, Qwen4ExpSessionCapacity},
    tokenizer::Tokenizer,
};
use serde_json::json;
use std::{io::Write, time::Instant};

fn emit(v: serde_json::Value) {
    println!("{v}");
    std::io::stdout().flush().unwrap();
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let depth: usize = args.get(3).map_or(Ok(49152), |x| x.parse())?;
    let sizes: Vec<usize> = args
        .get(4)
        .map_or("32,342,1383,1798,2048", String::as_str)
        .split(',')
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    let reps: usize = args.get(5).map_or(Ok(3), |x| x.parse())?;
    let ctx = MetalContext::new()?;
    let gguf = GgufFile::open(&args[1])?;
    let config = Qwen4ExpConfig::from_gguf(&gguf)?;
    let layers = config.layer_count as usize;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let mut text = std::fs::read_to_string(&args[2])?;
    while tokenizer.encode(&text, false)?.len() < depth + sizes.iter().max().unwrap() + 1 {
        let extra = text.clone();
        text.push_str(&extra);
    }
    let ids: Vec<u32> = tokenizer
        .encode(&text, false)?
        .into_iter()
        .map(|x| x as u32)
        .collect();
    let limit = depth + sizes.iter().max().unwrap() + 64;
    let capacity = Qwen4ExpSessionCapacity::for_forward_limit(&config, limit)?;
    let mut model = Qwen4ExpLoadedModel::load_with_packed_prefill(&ctx, &gguf, capacity, limit)?;
    let mut runner = model.create_runner(&ctx)?;
    runner.configure_causal_executor(true);
    runner.configure_gpu_token_loop(true);
    runner.prefill(&ids[..depth])?;
    let root = runner.capture_snapshot()?;
    let root_logits = runner.logits()?.to_vec();
    emit(json!({"kind": "header", "layers": layers, "depth": depth,
        "packed_rows": runner.packed_prefill_capacity()}));
    for n in sizes {
        let append = &ids[depth..depth + n];
        let mut reference = None;
        for rep in 0..reps {
            runner.restore_snapshot_with_logits(&root, &root_logits)?;
            let start = Instant::now();
            let logits = runner
                .prefill_continuation_with_command_checkpoint(append, || Ok(()))?
                .to_vec();
            let wall = start.elapsed().as_secs_f64() * 1e3;
            let timing = runner.last_prefill_timing().ok_or("missing timing")?;
            if reference.is_none() {
                reference = Some((logits, runner.capture_snapshot()?.diagnostic_digest()));
            }
            emit(
                json!({"kind": "append", "rows": n, "rep": rep, "wall_ms": wall,
                "gpu_ms": timing.gpu_ms, "encode_cpu_ms": timing.encode_cpu_ms,
                "commands": timing.command_count}),
            );
        }
        let (want_logits, want_digest) = reference.expect("one unsliced run");
        for slices in [1usize, 2, 4, 8] {
            for rep in 0..reps {
                runner.restore_snapshot_with_logits(&root, &root_logits)?;
                let start = Instant::now();
                let mut gpu = 0.0;
                for i in 1..=slices {
                    let (done, ms) = runner.prefill_layer_slice(append, i * layers / slices)?;
                    gpu += ms;
                    assert_eq!(done, i == slices, "completion boundary");
                }
                let wall = start.elapsed().as_secs_f64() * 1e3;
                let logits = runner.logits()?.to_vec();
                let digest = runner.capture_snapshot()?.diagnostic_digest();
                let identical = logits.len() == want_logits.len()
                    && logits
                        .iter()
                        .zip(&want_logits)
                        .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits());
                emit(
                    json!({"kind": "sliced", "rows": n, "slices": slices, "rep": rep,
                    "wall_ms": wall, "gpu_ms": gpu, "logits_identical": identical,
                    "snapshot_identical": digest == want_digest}),
                );
            }
        }
    }
    Ok(())
}
