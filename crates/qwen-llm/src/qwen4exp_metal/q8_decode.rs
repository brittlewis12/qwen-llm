//! Exact-order Qwen4 singleton Q8_0 projection dispatch.
//! Pre-Apple10 SIMD devices use `QWEN_FN_Q8_0_EXACT_TILES`; Apple10 / tensor
//! devices can opt into concurrency-preserving exact-order Q8_0 variants via
//! `QWEN_FN_Q8_0_M5_EXACT` and `QWEN_FN_SHARED_SWIGLU_M5_EXACT` (default off).
//! Other family callers, batched projection policies and the shared Q8
//! dispatcher remain unchanged.
use super::*;
use objc2_metal::MTLSize;

crate::env_flag!(
    /// Qwen4 singleton Q8_0 projections on pre-Apple10 SIMD devices: exact LCPP row tiling (including packing the unused short-K stripes with independent rows). Retains the same F32 lane-local dots and both SIMD reductions, with no new buffers. Set 0 for the original LCPP grid; QWEN_MATVEC_Q8_0_LCPP=0 retains priority.
    default_on enabled,
    "QWEN_FN_Q8_0_EXACT_TILES"
);

/// Qwen4 singleton Q8_0 decode mat-vec mode on Apple10 / tensor-capable devices (default 0 = incumbent LCPP). Concurrency-preserving exact-order variants (1=sg1_t32, 2=sg1_t64, 3=sg1_t128, 4=sg1_r2_t64, 5=nr1_nsg4, 6=hybrid nr1_nsg4 small-N / sg1_t64 large-N, 7=solo K4096/K512 sg1_t64 only); QWEN_MATVEC_Q8_0_LCPP=0 retains priority.
const M5_EXACT_MODE_ENV: &str = "QWEN_FN_Q8_0_M5_EXACT";

/// Qwen4 singleton Q8_0 shared SwiGLU mode on Apple10 / tensor-capable devices (default 0 = incumbent LCPP). Concurrency-preserving exact-order variants (1=sg1_t64, 2=nr1_nsg4, 3=sg1_t32); QWEN_MATVEC_Q8_0_LCPP=0 retains priority.
const M5_SHARED_SWIGLU_MODE_ENV: &str = "QWEN_FN_SHARED_SWIGLU_M5_EXACT";

fn parse_mode(name: &str) -> u8 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<u8>().ok())
        .unwrap_or(0)
}

fn is_m5_tier(ctx: &MetalContext) -> bool {
    ctx.device
        .supportsFamily(objc2_metal::MTLGPUFamily::Apple10)
        || ctx.tensor_ops_status().is_available()
}

#[cfg(test)]
thread_local! {
    static OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static M5_MODE_OVERRIDE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_m5_exact_mode_override<R>(mode: u8, work: impl FnOnce() -> R) -> R {
    struct Restore(Option<u8>);
    impl Drop for Restore {
        fn drop(&mut self) {
            M5_MODE_OVERRIDE.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(M5_MODE_OVERRIDE.with(|s| s.replace(Some(mode))));
    work()
}

#[cfg(test)]
pub(crate) fn with_enabled_override<R>(enabled: bool, work: impl FnOnce() -> R) -> (R, usize) {
    struct Restore(Option<bool>, usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            OVERRIDE.with(|s| s.set(self.0));
            COUNT.with(|s| s.set(self.1));
        }
    }
    let _restore = Restore(
        OVERRIDE.with(|s| s.replace(Some(enabled))),
        COUNT.with(|s| s.replace(0)),
    );
    let result = work();
    (result, COUNT.with(|s| s.get()))
}

fn row_tile_qualified(k: usize, n: usize) -> bool {
    // R4 won the streaming shape screen for HC up, shared down, and the
    // large K2048 projections. Small-N K2048, K4096 and HC down stay
    // incumbent. The family geometry check also excludes Flash-Next.
    matches!((k, n), (256, 8192) | (512, 2048) | (2048, 4096 | 8192))
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Q8M5ExactArgs {
    n_in: u32,
    n_out: u32,
}

fn select_m5_q8_kernel(mode: u8, k: usize, n: usize) -> Option<(&'static str, usize, usize)> {
    // Returns (kernel_name, rows_per_tg, threads_per_tg)
    match mode {
        1 => Some(("kernel_mat_vec_q8_0_m5_exact_sg1_t32", 1, 32)),
        2 => Some(("kernel_mat_vec_q8_0_m5_exact_sg1_t64", 2, 64)),
        3 => Some(("kernel_mat_vec_q8_0_m5_exact_sg1_t128", 4, 128)),
        4 => Some(("kernel_mat_vec_q8_0_m5_exact_sg1_r2_t64", 4, 64)),
        5 => {
            if k <= 512 {
                Some(("kernel_mat_vec_q8_0_m5_exact_nr1_nsg2_k512", 1, 64))
            } else {
                Some(("kernel_mat_vec_q8_0_m5_exact_nr1_nsg4", 1, 128))
            }
        }
        6 => {
            if n <= 512 {
                Some(("kernel_mat_vec_q8_0_m5_exact_nr1_nsg4", 1, 128))
            } else {
                Some(("kernel_mat_vec_q8_0_m5_exact_sg1_t64", 2, 64))
            }
        }
        7 => match (k, n) {
            (4096, 2048) | (512, 2048) => Some(("kernel_mat_vec_q8_0_m5_exact_sg1_t64", 2, 64)),
            _ => None,
        },
        _ => None,
    }
}

fn try_encode_m5_q8_exact(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    weight: &MetalTensor,
    input: &MetalTensor,
    output: &MetalTensor,
    k: usize,
    n: usize,
    mode: u8,
) -> Result<bool, MetalError> {
    if k == 0 || !k.is_multiple_of(32) || n == 0 || k > u32::MAX as usize || n > u32::MAX as usize {
        return Ok(false);
    }
    let Some((kernel, rows_per_tg, threads)) = select_m5_q8_kernel(mode, k, n) else {
        return Ok(false);
    };
    let pso = match ctx.pipeline(kernel) {
        Ok(p) => p,
        Err(MetalError::NoFunction(_) | MetalError::Pipeline(_, _)) => return Ok(false),
        Err(e) => return Err(e),
    };
    enc.set_pipeline(&pso);
    enc.set_bytes(
        0,
        &Q8M5ExactArgs {
            n_in: k as u32,
            n_out: n as u32,
        },
    );
    enc.set_tensor(1, weight);
    enc.set_tensor(2, input);
    enc.set_tensor(3, output);
    enc.dispatch(
        MTLSize {
            width: n.div_ceil(rows_per_tg),
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: threads,
            height: 1,
            depth: 1,
        },
    );
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn project(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    weight: &MetalTensor,
    input: &MetalTensor,
    output: &MetalTensor,
    k: usize,
    n: usize,
    qwen4_geometry: bool,
) -> Result<(), MfError> {
    let active = enabled();
    #[cfg(test)]
    let active = OVERRIDE.with(|s| s.get().unwrap_or(active));
    let m5 = is_m5_tier(ctx);
    if qwen4_geometry && weight.dtype == GgmlType::Q8_0 && crate::metal::mat_vec_q8_0_lcpp_enabled()
    {
        if m5 {
            let mode = parse_mode(M5_EXACT_MODE_ENV);
            #[cfg(test)]
            let mode = M5_MODE_OVERRIDE.with(|s| s.get().unwrap_or(mode));
            if mode != 0 && try_encode_m5_q8_exact(ctx, enc, weight, input, output, k, n, mode)? {
                return Ok(());
            }
        } else if active
            && ctx.device.supportsFamily(objc2_metal::MTLGPUFamily::Apple7)
            && row_tile_qualified(k, n)
            && crate::metal::try_encode_mat_vec_q8_0_exact_tile(
                ctx, enc, weight, input, output, k, n,
            )?
        {
            #[cfg(test)]
            COUNT.with(|s| s.set(s.get() + 1));
            return Ok(());
        }
    }
    encode_mat_vec_dispatch(ctx, enc, weight, input, output, k, n)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn shared_swiglu(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    gate_weight: &MetalTensor,
    up_weight: &MetalTensor,
    input: &MetalTensor,
    output: &MetalTensor,
    k: usize,
    n: usize,
    qwen4_geometry: bool,
) -> Result<(), MetalError> {
    if qwen4_geometry
        && gate_weight.dtype == GgmlType::Q8_0
        && up_weight.dtype == GgmlType::Q8_0
        && crate::metal::mat_vec_q8_0_lcpp_enabled()
        && is_m5_tier(ctx)
        && k > 0
        && k.is_multiple_of(32)
        && n > 0
        && k <= u32::MAX as usize
        && n <= u32::MAX as usize
    {
        let mode = parse_mode(M5_SHARED_SWIGLU_MODE_ENV);
        let spec = match mode {
            1 => Some((
                "kernel_shared_swiglu_q8_0_m5_exact_sg1_t64",
                2usize,
                64usize,
            )),
            2 => Some((
                "kernel_shared_swiglu_q8_0_m5_exact_nr1_nsg4",
                1usize,
                128usize,
            )),
            3 => Some((
                "kernel_shared_swiglu_q8_0_m5_exact_sg1_t32",
                1usize,
                32usize,
            )),
            _ => None,
        };
        if let Some((kernel, rows_per_tg, threads)) = spec {
            match ctx.pipeline(kernel) {
                Ok(pso) => {
                    enc.set_pipeline(&pso);
                    enc.set_bytes(
                        0,
                        &Q8M5ExactArgs {
                            n_in: k as u32,
                            n_out: n as u32,
                        },
                    );
                    enc.set_tensor(1, gate_weight);
                    enc.set_tensor(2, up_weight);
                    enc.set_tensor(3, input);
                    enc.set_tensor(4, output);
                    enc.dispatch(
                        MTLSize {
                            width: n.div_ceil(rows_per_tg),
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: threads,
                            height: 1,
                            depth: 1,
                        },
                    );
                    return Ok(());
                }
                Err(MetalError::NoFunction(_) | MetalError::Pipeline(_, _)) => {}
                Err(e) => return Err(e),
            }
        }
    }
    crate::metal::encode_shared_swiglu_q8_0_f32(
        ctx,
        enc,
        gate_weight,
        up_weight,
        input,
        output,
        k,
        n,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::{MTLCommandBuffer, MTLCommandQueue};

    fn synthetic_q8_bytes(k: usize, n: usize, seed: u64) -> Vec<u8> {
        let nb = k / 32;
        let mut s = seed;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s
        };
        let mut out = Vec::with_capacity(n * nb * 34);
        for r in 0..n {
            for b in 0..nb {
                let d_f32 = if (r + b) % 19 == 0 {
                    -0.0f32
                } else {
                    (((next() >> 48) as i32 % 401) - 200) as f32 / 1024.0
                };
                out.extend_from_slice(&half::f16::from_f32(d_f32).to_le_bytes());
                for _ in 0..32 {
                    out.push((next() >> 56) as u8);
                }
            }
        }
        out
    }

    fn synthetic_input(k: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..k)
            .map(|i| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                if i % 23 == 0 {
                    -0.0f32
                } else {
                    (((s >> 48) as i32 % 2001) - 1000) as f32 / 512.0
                }
            })
            .collect()
    }

    #[test]
    fn m5_q8_0_exact_variants_and_shared_swiglu_match_incumbent_bits() {
        let ctx = MetalContext::new().unwrap();
        if !ctx.pipeline("kernel_mat_vec_q8_0_m5_exact_sg1_t64").is_ok() {
            return;
        }
        let f32_tensor = |values: &[f32]| {
            MetalTensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(values),
                vec![values.len() as u64],
                GgmlType::F32,
            )
            .unwrap()
        };
        let read_f32 = |t: &MetalTensor, len: usize| unsafe {
            std::slice::from_raw_parts(
                t.buffer
                    .contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(t.offset as usize)
                    .cast::<f32>(),
                len,
            )
            .to_vec()
        };
        for &(k, n) in &[
            (512usize, 64usize),
            (512, 37),
            (96, 37),
            (2048, 65),
            (2048, 512),
            (4096, 65),
        ] {
            let w_bytes = synthetic_q8_bytes(k, n, 0x9e37 ^ (k as u64) ^ ((n as u64) << 16));
            let x_vals = synthetic_input(k, 0x517c ^ (k as u64));
            let w =
                MetalTensor::from_bytes(&ctx, &w_bytes, vec![n as u64, k as u64], GgmlType::Q8_0)
                    .unwrap();
            let x = f32_tensor(&x_vals);
            let ref_y = MetalTensor::zeros_f32(&ctx, vec![n as u64]).unwrap();
            let cmd = ctx.queue.commandBuffer().unwrap();
            let enc = KernelEncoder::begin(&cmd);
            crate::metal::encode_mat_vec_q8_0_f32(&ctx, &enc, &w, &x, &ref_y, k, n).unwrap();
            enc.end();
            cmd.commit();
            cmd.waitUntilCompleted();
            let expected = read_f32(&ref_y, n);

            for mode in 1u8..=6u8 {
                let cand_y = MetalTensor::zeros_f32(&ctx, vec![n as u64]).unwrap();
                let cmd = ctx.queue.commandBuffer().unwrap();
                let enc = KernelEncoder::begin(&cmd);
                assert!(
                    try_encode_m5_q8_exact(&ctx, &enc, &w, &x, &cand_y, k, n, mode).unwrap(),
                    "mode {mode} should dispatch for ({k}, {n})"
                );
                enc.end();
                cmd.commit();
                cmd.waitUntilCompleted();
                let actual = read_f32(&cand_y, n);
                assert_eq!(actual.len(), expected.len());
                for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        e.to_bits(),
                        "matvec mode={mode} shape=({k},{n}) row={i}: got {a} ({:#x}) != {e} ({:#x})",
                        a.to_bits(),
                        e.to_bits()
                    );
                }
            }
        }

        // Shared SwiGLU exact match across all 3 M5 variants
        for &(k, n) in &[(2048usize, 65usize), (2048, 512), (96, 37)] {
            let g_bytes = synthetic_q8_bytes(k, n, 0x1111 ^ (k as u64));
            let u_bytes = synthetic_q8_bytes(k, n, 0x2222 ^ (n as u64));
            let x_vals = synthetic_input(k, 0x3333 ^ (k as u64));
            let gw =
                MetalTensor::from_bytes(&ctx, &g_bytes, vec![n as u64, k as u64], GgmlType::Q8_0)
                    .unwrap();
            let uw =
                MetalTensor::from_bytes(&ctx, &u_bytes, vec![n as u64, k as u64], GgmlType::Q8_0)
                    .unwrap();
            let x = f32_tensor(&x_vals);
            let ref_y = MetalTensor::zeros_f32(&ctx, vec![n as u64]).unwrap();
            let cmd = ctx.queue.commandBuffer().unwrap();
            let enc = KernelEncoder::begin(&cmd);
            crate::metal::encode_shared_swiglu_q8_0_f32(&ctx, &enc, &gw, &uw, &x, &ref_y, k, n)
                .unwrap();
            enc.end();
            cmd.commit();
            cmd.waitUntilCompleted();
            let expected = read_f32(&ref_y, n);

            for (kernel, rows_per_tg, threads) in [
                (
                    "kernel_shared_swiglu_q8_0_m5_exact_sg1_t64",
                    2usize,
                    64usize,
                ),
                ("kernel_shared_swiglu_q8_0_m5_exact_nr1_nsg4", 1, 128),
                ("kernel_shared_swiglu_q8_0_m5_exact_sg1_t32", 1, 32),
            ] {
                let cand_y = MetalTensor::zeros_f32(&ctx, vec![n as u64]).unwrap();
                let cmd = ctx.queue.commandBuffer().unwrap();
                let enc = KernelEncoder::begin(&cmd);
                let pso = ctx.pipeline(kernel).unwrap();
                enc.set_pipeline(&pso);
                enc.set_bytes(
                    0,
                    &Q8M5ExactArgs {
                        n_in: k as u32,
                        n_out: n as u32,
                    },
                );
                enc.set_tensor(1, &gw);
                enc.set_tensor(2, &uw);
                enc.set_tensor(3, &x);
                enc.set_tensor(4, &cand_y);
                enc.dispatch(
                    MTLSize {
                        width: n.div_ceil(rows_per_tg),
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: threads,
                        height: 1,
                        depth: 1,
                    },
                );
                enc.end();
                cmd.commit();
                cmd.waitUntilCompleted();
                let actual = read_f32(&cand_y, n);
                for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        e.to_bits(),
                        "swiglu {kernel} shape=({k},{n}) row={i}: got {a} ({:#x}) != {e} ({:#x})",
                        a.to_bits(),
                        e.to_bits()
                    );
                }
            }
        }
    }
}
