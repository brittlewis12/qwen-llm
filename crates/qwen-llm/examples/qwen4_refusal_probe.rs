//! The two engine refusals a Qwen4 serve startup meets, on a real file, and the
//! serial path that replaces them: MODEL [TOKENS=8].
//!
//! 1. Cold warm-up: a session built with a packed-prefill workspace refuses the
//!    first prefill (the IQ4_NL token embedding has no packed path).
//! 2. Native batch: `Qwen4ExpDecodeBatch::new` refuses these dtypes.
//! 3. The serial session (no packed workspace, causal executor off) prefills and
//!    decodes, and the GPU PLE bank price is checked against Metal's own count
//!    before and after the first GPU token loop.
use qwen_llm::{
    gguf::GgufFile,
    metal::MetalContext,
    qwen4exp::Qwen4ExpConfig,
    qwen4exp_runtime::{
        Qwen4ExpDecodeBatch, Qwen4ExpDecodeOptions, Qwen4ExpLoadedModel, Qwen4ExpSessionCapacity,
    },
    sampling::{Sampler, SamplingConfig},
    tokenizer::Tokenizer,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let tokens: usize = args.get(2).map_or(Ok(8), |value| value.parse())?;
    let ctx = MetalContext::new()?;
    let gguf = GgufFile::open(&args[1])?;
    let config = Qwen4ExpConfig::from_gguf(&gguf)?;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let prompt: Vec<u32> = tokenizer
        .encode("The capital of France is", false)?
        .into_iter()
        .map(|id| id as u32)
        .collect();
    let extent = prompt.len() + tokens + 8;
    let capacity = Qwen4ExpSessionCapacity::for_forward_limit(&config, extent)?;

    // 1. Cold warm-up refusal.
    let mut packed = Qwen4ExpLoadedModel::load_with_adaptive_prefill(
        &ctx,
        &gguf,
        capacity,
        extent,
        Qwen4ExpDecodeOptions::default(),
    )?;
    println!(
        "packed session: packed_prefill_capacity={:?}",
        packed.packed_prefill_capacity()
    );
    {
        let mut runner = packed.create_runner(&ctx)?;
        match runner.prefill(&prompt) {
            Ok(_) => println!("COLD WARM-UP: unexpectedly accepted"),
            Err(error) => println!("COLD WARM-UP REFUSED: {error}"),
        }
        // 2. Native batch refusal, on the same runner.
        match Qwen4ExpDecodeBatch::new(&runner, 2) {
            Ok(_) => println!("NATIVE BATCH: unexpectedly accepted"),
            Err(error) => println!("NATIVE BATCH REFUSED: {error}"),
        }
        let workspace = runner.into_workspace();
        packed.restore_workspace(workspace)?;
    }
    drop(packed);

    // 3. The serial session.
    let mut serial = Qwen4ExpLoadedModel::load_with_decode_options(
        &ctx,
        &gguf,
        capacity,
        None,
        Qwen4ExpDecodeOptions {
            causal_executor: false,
            ..Qwen4ExpDecodeOptions::default()
        },
    )?;
    let price = serial.gpu_ple_bank_bytes();
    let before = ctx.memory_signals().current_allocated_bytes;
    println!("serial session: gpu_ple_bank_price_bytes={price} metal_allocated_bytes={before}");
    let mut runner = serial.create_runner(&ctx)?;
    runner.prefill(&prompt)?;
    let mut sampler = Sampler::new(SamplingConfig {
        temperature: 0.0,
        top_k: 1,
        top_p: 1.0,
        min_p: 0.0,
        seed: 0,
    })?;
    let mut out = Vec::new();
    let generated =
        runner.generate_gpu_tokens(&mut sampler, tokens, &[248_046, 248_044], |token| {
            out.push(token);
            true
        });
    let after = ctx.memory_signals().current_allocated_bytes;
    println!(
        "serial decode: {} tokens {:?} text={:?}",
        out.len(),
        out,
        tokenizer.decode(&out)
    );
    println!(
        "metal_allocated_bytes after first GPU token loop={after} growth={} priced={price} gpu_loop={}",
        after.saturating_sub(before),
        match &generated {
            Ok(_) => "ok".to_owned(),
            Err(error) => format!("refused: {error}"),
        }
    );
    Ok(())
}
