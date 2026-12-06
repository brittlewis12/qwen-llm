//! Exact-order Qwen4 singleton Q8_0 projection dispatch.
//! Pre-Apple10 SIMD devices use `QWEN_FN_Q8_0_EXACT_TILES`; Apple10 / tensor
//! devices use concurrency-preserving exact-order NR=1 Q8_0 kernels via
//! `QWEN_FN_Q8_0_M5_EXACT`. Other family callers, batched projection policies
//! and the shared Q8 dispatcher remain unchanged.
use super::*;
use objc2_metal::MTLSize;

crate::env_flag!(
    /// Qwen4 singleton Q8_0 projections on pre-Apple10 SIMD devices: exact LCPP row tiling (including packing the unused short-K stripes with independent rows). Retains the same F32 lane-local dots and both SIMD reductions, with no new buffers. Set 0 for the original LCPP grid; QWEN_MATVEC_Q8_0_LCPP=0 retains priority.
    default_on enabled,
    "QWEN_FN_Q8_0_EXACT_TILES"
);

crate::env_flag!(
    /// Qwen4 singleton Q8_0 decode projections on Apple10 / tensor-capable devices: concurrency-preserving exact-order NR=1 vectorized kernels (`nr1_nsg4` for K>512, `nr1_nsg2_k512` for K<=512) with 16B/8B shmem and 1 barrier, preserving projection independence and exact LCPP F32 reduction order with no new buffers. Set 0 for incumbent LCPP; QWEN_MATVEC_Q8_0_LCPP=0 retains priority.
    default_on m5_exact_enabled,
    "QWEN_FN_Q8_0_M5_EXACT"
);

fn is_m5_tier(ctx: &MetalContext) -> bool {
    ctx.device
        .supportsFamily(objc2_metal::MTLGPUFamily::Apple10)
        || ctx.tensor_ops_status().is_available()
}

#[cfg(test)]
thread_local! {
    static OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static M5_EXACT_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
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

#[cfg(test)]
pub(crate) fn with_m5_exact_override<R>(enabled: bool, work: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            M5_EXACT_OVERRIDE.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(M5_EXACT_OVERRIDE.with(|s| s.replace(Some(enabled))));
    work()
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

fn try_encode_m5_q8_exact(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    weight: &MetalTensor,
    input: &MetalTensor,
    output: &MetalTensor,
    k: usize,
    n: usize,
) -> Result<bool, MetalError> {
    if k == 0 || !k.is_multiple_of(32) || n == 0 || k > u32::MAX as usize || n > u32::MAX as usize {
        return Ok(false);
    }
    let (kernel, threads) = if k <= 512 {
        ("kernel_mat_vec_q8_0_m5_exact_nr1_nsg2_k512", 64usize)
    } else {
        ("kernel_mat_vec_q8_0_m5_exact_nr1_nsg4", 128usize)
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
            width: n,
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
            let m5_active = m5_exact_enabled();
            #[cfg(test)]
            let m5_active = M5_EXACT_OVERRIDE.with(|s| s.get().unwrap_or(m5_active));
            if m5_active && try_encode_m5_q8_exact(ctx, enc, weight, input, output, k, n)? {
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
    fn m5_q8_0_exact_nr1_matches_incumbent_bits() {
        let ctx = MetalContext::new().unwrap();
        if ctx
            .pipeline("kernel_mat_vec_q8_0_m5_exact_nr1_nsg4")
            .is_err()
        {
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

            let cand_y = MetalTensor::zeros_f32(&ctx, vec![n as u64]).unwrap();
            let cmd = ctx.queue.commandBuffer().unwrap();
            let enc = KernelEncoder::begin(&cmd);
            assert!(
                try_encode_m5_q8_exact(&ctx, &enc, &w, &x, &cand_y, k, n).unwrap(),
                "nr1 exact should dispatch for ({k}, {n})"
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
                    "matvec nr1 shape=({k},{n}) row={i}: got {a} ({:#x}) != {e} ({:#x})",
                    a.to_bits(),
                    e.to_bits()
                );
            }
        }
    }
}
