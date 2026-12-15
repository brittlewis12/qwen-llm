#![cfg_attr(not(feature = "perf-ablations"), allow(unused))]
//! Isolated V4.1 sorted-expert tile A/B for the IQ fast decoder knob.
//! Requires `--features perf-ablations` and the canonical Metal lease.
use anyhow::{Result, ensure};
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandQueue};
use qwen_llm::{
    env_flag,
    metal::{
        KernelEncoder, MetalContext, MetalTensor, SortedExpertGeometry, SortedExperts,
        commit_and_wait,
    },
    tensor::GgmlType,
};
use serde_json::json;
use std::io::Write;

const HIDDEN: usize = 5120;
const INNER: usize = 2304;
const EXPERTS: usize = 384;
const TOPK: usize = 6;
const CLAMP: f32 = 10.0;
const PATTERN_BYTES: usize = 1 << 20;

fn emit(v: serde_json::Value) {
    println!("{v}");
    std::io::stdout().flush().unwrap();
}

fn pattern_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut pat = vec![0u8; PATTERN_BYTES];
    let mut s = seed | 1;
    for b in &mut pat {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *b = (s >> 32) as u8;
    }
    let mut out = vec![0u8; len];
    for chunk in out.chunks_mut(PATTERN_BYTES) {
        let n = chunk.len();
        chunk.copy_from_slice(&pat[..n]);
    }
    out
}

fn half_pattern_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut pat = Vec::with_capacity(1 << 18);
    let mut s = seed | 1;
    for _ in 0..(1usize << 16) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let v = (((s >> 40) as u32 % 4097) as f32 / 2048.0) - 1.0;
        pat.extend_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
    }
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let n = (len - out.len()).min(pat.len());
        out.extend_from_slice(&pat[..n]);
    }
    out
}

fn bank(
    ctx: &MetalContext,
    dtype: GgmlType,
    k: usize,
    m: usize,
    e: usize,
    seed: u64,
) -> Result<MetalTensor> {
    let (block, block_bytes) = dtype.storage_layout().expect("layout");
    ensure!(k % block as usize == 0, "K not a multiple of block");
    let row = (k / block as usize) * block_bytes as usize;
    let raw = pattern_bytes(row * m * e, seed);
    Ok(MetalTensor::from_bytes(
        ctx,
        &raw,
        vec![k as u64, m as u64, e as u64],
        dtype,
    )?)
}

struct Inputs {
    x: MetalTensor,
    counts: MetalTensor,
    ids: MetalTensor,
    weights: MetalTensor,
    plan: MetalTensor,
    packed: MetalTensor,
    inner: MetalTensor,
    output: MetalTensor,
    slots: usize,
}

fn inputs(ctx: &MetalContext, rows: usize, seed: u64) -> Result<Inputs> {
    let slots = rows * TOPK;
    let mut counts = vec![0i32; EXPERTS];
    let mut ids = vec![-1i32; EXPERTS * rows];
    let mut s = seed | 1;
    for slot in 0..slots {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let e = (s % EXPERTS as u64) as usize;
        let at = counts[e] as usize;
        ensure!(at < rows, "expert bucket overflow");
        ids[e * rows + at] = slot as i32;
        counts[e] += 1;
    }
    let plan_len = 2 * (EXPERTS + 1);
    let mut plan = vec![0i32; plan_len];
    let (mut off, mut tiles) = (0i32, 0i32);
    for e in 0..EXPERTS {
        plan[e] = off;
        plan[EXPERTS + 1 + e] = tiles;
        off += counts[e];
        tiles += (counts[e] + 63) / 64;
    }
    plan[EXPERTS] = off;
    plan[2 * EXPERTS + 1] = tiles;
    let i32_bytes = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let weights: Vec<f32> = (0..slots)
        .map(|i| (i as f32 * 0.618_034).sin().abs() * 0.5 + 0.01)
        .collect();
    let f32_bytes: Vec<u8> = weights.iter().flat_map(|x| x.to_le_bytes()).collect();
    let x_raw = half_pattern_bytes(HIDDEN * rows * 2, seed ^ 0x55);
    Ok(Inputs {
        x: MetalTensor::from_bytes(ctx, &x_raw, vec![HIDDEN as u64, rows as u64], GgmlType::F16)?,
        counts: MetalTensor::from_bytes(
            ctx,
            &i32_bytes(&counts),
            vec![EXPERTS as u64],
            GgmlType::I32,
        )?,
        ids: MetalTensor::from_bytes(
            ctx,
            &i32_bytes(&ids),
            vec![EXPERTS as u64, rows as u64],
            GgmlType::I32,
        )?,
        weights: MetalTensor::from_bytes(ctx, &f32_bytes, vec![slots as u64], GgmlType::F32)?,
        plan: MetalTensor::from_bytes(
            ctx,
            &i32_bytes(&plan),
            vec![plan_len as u64],
            GgmlType::I32,
        )?,
        packed: MetalTensor::zeros_f16(ctx, vec![(HIDDEN * slots) as u64])?,
        inner: MetalTensor::zeros_f16(ctx, vec![(INNER * slots) as u64])?,
        output: MetalTensor::zeros_f32(ctx, vec![(HIDDEN * slots) as u64])?,
        slots,
    })
}

fn tensor_vec(t: &MetalTensor) -> Vec<u8> {
    unsafe {
        std::slice::from_raw_parts(
            t.buffer
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add(t.offset as usize),
            t.n_bytes() as usize,
        )
        .to_vec()
    }
}

fn run_chain(
    ctx: &MetalContext,
    banks: &[MetalTensor; 3],
    inp: &Inputs,
    rows: usize,
    candidate: bool,
    reps: usize,
    capture: bool,
) -> Result<(f64, Option<(Vec<u8>, Vec<u8>)>)> {
    let cmd = ctx.queue.commandBuffer().unwrap();
    let enc = KernelEncoder::begin(&cmd);
    let _knob = env_flag::scope_bool("QWEN_V41_IQ_FAST_DECODE", candidate);
    let op = SortedExperts::prepare(
        ctx,
        &enc,
        [&banks[0], &banks[1], &banks[2]],
        &inp.x,
        &inp.counts,
        &inp.ids,
        &inp.weights,
        &inp.plan,
        &inp.packed,
        &inp.inner,
        &inp.output,
        SortedExpertGeometry {
            hidden: HIDDEN,
            inner: INNER,
            experts: EXPERTS,
            topk: TOPK,
            rows,
            clamp: CLAMP,
        },
    )?;
    for _ in 0..reps {
        op.encode_gate_up(&enc);
        op.encode_down(&enc);
    }
    enc.end();
    commit_and_wait(&cmd)?;
    let ms = (cmd.GPUEndTime() - cmd.GPUStartTime()) * 1e3 / reps as f64;
    let cap = capture.then(|| (tensor_vec(&inp.inner), tensor_vec(&inp.output)));
    Ok((ms, cap))
}

fn main() -> Result<()> {
    assert!(
        std::env::var_os("QWEN_METAL_LEASE_FD").is_some(),
        "run under scripts/bench/with-metal-lease"
    );
    let ctx = MetalContext::new()?;
    let formats = [
        ("iq2_xxs", GgmlType::IQ2_XXS),
        ("iq2_xs", GgmlType::IQ2_XS),
        ("iq2_s", GgmlType::IQ2_S),
        ("iq3_xxs", GgmlType::IQ3_XXS),
    ];
    for (fi, &(name, dtype)) in formats.iter().enumerate() {
        let gate = bank(&ctx, dtype, HIDDEN, INNER, EXPERTS, 0x11 + fi as u64)?;
        let up = bank(&ctx, dtype, HIDDEN, INNER, EXPERTS, 0x22 + fi as u64)?;
        let down = bank(&ctx, dtype, INNER, HIDDEN, EXPERTS, 0x33 + fi as u64)?;
        let banks = [gate, up, down];
        for rows in [512usize, 4096] {
            let inp = inputs(&ctx, rows, 0x100 + fi as u64 * 17 + rows as u64)?;
            let (_, a) = run_chain(&ctx, &banks, &inp, rows, false, 1, true)?;
            let (_, b) = run_chain(&ctx, &banks, &inp, rows, true, 1, true)?;
            let (a, b) = (a.unwrap(), b.unwrap());
            ensure!(a.0 == b.0, "{name} rows={rows}: inner bits differ");
            ensure!(a.1 == b.1, "{name} rows={rows}: output bits differ");
            emit(json!({
                "event": "witness",
                "format": name,
                "rows": rows,
                "slots": inp.slots,
                "inner_equal": true,
                "output_equal": true,
            }));
            for candidate in [false, true] {
                let _ = run_chain(&ctx, &banks, &inp, rows, candidate, 2, false)?;
            }
            for pair in 0..3usize {
                let order = if pair % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                };
                for candidate in order {
                    let (ms, _) = run_chain(&ctx, &banks, &inp, rows, candidate, 4, false)?;
                    emit(json!({
                        "event": "sample",
                        "format": name,
                        "rows": rows,
                        "pair": pair,
                        "arm": if candidate { "fast" } else { "base" },
                        "gpu_ms": ms,
                    }));
                }
            }
            drop(inp);
        }
    }
    Ok(())
}
