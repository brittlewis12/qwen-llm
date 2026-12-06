//! Exact-order concurrency-preserving Q8_0 singleton decode mat-vec routes for
//! Qwen4 on Apple10 / tensor-capable GPUs (80-core M5 tier). Keeps incumbent
//! grid=ceil(N/2) and independent per-projection dispatches so causal waves
//! retain full overlap, replacing 8 scalar byte loads and 2 barriers with
//! packed_ushort4/float4 loads and 1 barrier (or 0 barriers at K=512 with 64
//! threads/TG and zero idle threads). Pre-Apple10 (M4) and Flash-Next remain
//! untouched.
use super::*;

const SINGLE_1BAR_KERNEL: &str = "kernel_mat_vec_q8_0_m5_nsg4_r2_1bar";
const SINGLE_K512_KERNEL: &str = "kernel_mat_vec_q8_0_m5_k512_sg1_t64";
const SHARED_SWIGLU_1BAR_KERNEL: &str = "kernel_shared_swiglu_q8_0_m5_nsg4_r2_1bar";

crate::env_flag!(
    /// Exact-order concurrency-preserving Q8_0 singleton decode mat-vec and shared SwiGLU for Qwen4 on Apple10 / tensor-capable GPUs: keeps incumbent grid=ceil(N/2) and independent causal waves while replacing 8 scalar byte loads and 2 barriers with packed_ushort4/float4 loads and 1 barrier (0 barriers at K=512). Bitwise identical to incumbent LCPP; no new GPU buffers; M4 and Flash-Next untouched. Set 0 for incumbent; QWEN_MATVEC_Q8_0_LCPP=0 retains priority.
    default_off enabled_flag,
    "QWEN_FN_Q8_0_M5_VEC"
);

#[cfg(test)]
thread_local! {
    static OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_override<R>(value: bool, work: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            OVERRIDE.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(OVERRIDE.with(|s| s.replace(Some(value))));
    work()
}

pub(crate) fn is_m5_tier(ctx: &MetalContext) -> bool {
    ctx.device
        .supportsFamily(objc2_metal::MTLGPUFamily::Apple10)
        || ctx.tensor_ops_status().is_available()
}

fn enabled() -> bool {
    let flag = enabled_flag();
    #[cfg(test)]
    let flag = OVERRIDE.with(|s| s.get().unwrap_or(flag));
    flag
}

fn load_pipeline(
    ctx: &MetalContext,
    name: &str,
    min_threads: usize,
) -> Result<Option<crate::metal::Pipeline>, MetalError> {
    match ctx.pipeline(name) {
        Ok(p)
            if p.threadExecutionWidth() == 32
                && p.maxTotalThreadsPerThreadgroup() >= min_threads
                && p.staticThreadgroupMemoryLength() <= ctx.device.maxThreadgroupMemoryLength() =>
        {
            Ok(Some(p))
        }
        Ok(_) | Err(MetalError::NoFunction(_) | MetalError::Pipeline(_, _)) => Ok(None),
        Err(e) => Err(e),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_encode_single(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    weight: &MetalTensor,
    input: &MetalTensor,
    output: &MetalTensor,
    k: usize,
    n: usize,
    qwen4_geometry: bool,
) -> Result<bool, MetalError> {
    if !enabled()
        || !qwen4_geometry
        || !is_m5_tier(ctx)
        || !crate::metal::mat_vec_q8_0_lcpp_enabled()
        || weight.dtype != GgmlType::Q8_0
        || input.dtype != GgmlType::F32
        || output.dtype != GgmlType::F32
        || k == 0
        || !k.is_multiple_of(32)
        || n == 0
        || !weight.offset.is_multiple_of(2)
        || !input.offset.is_multiple_of(16)
        || !output.offset.is_multiple_of(4)
        || weight.shape != [k as u64, n as u64]
        || input.n_elements() != k as u64
        || output.n_elements() != n as u64
    {
        return Ok(false);
    }
    let (name, threads) = if k == 512 {
        (SINGLE_K512_KERNEL, 64usize)
    } else {
        (SINGLE_1BAR_KERNEL, 128usize)
    };
    let Some(pso) = load_pipeline(ctx, name, threads)? else {
        return Ok(false);
    };
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Args {
        n_in: u32,
        n_out: u32,
    }
    enc.note_read(weight);
    enc.note_read(input);
    enc.note_write(output);
    enc.set_pipeline(&pso);
    enc.set_bytes(
        0,
        &Args {
            n_in: k as u32,
            n_out: n as u32,
        },
    );
    enc.set_tensor(1, weight);
    enc.set_tensor(2, input);
    enc.set_tensor(3, output);
    enc.dispatch(
        MTLSize {
            width: n.div_ceil(2),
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
pub(crate) fn try_encode_shared_swiglu(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    gate_weight: &MetalTensor,
    up_weight: &MetalTensor,
    input: &MetalTensor,
    output: &MetalTensor,
    k: usize,
    n: usize,
    qwen4_geometry: bool,
) -> Result<bool, MetalError> {
    if !enabled()
        || !qwen4_geometry
        || !is_m5_tier(ctx)
        || !crate::metal::mat_vec_q8_0_lcpp_enabled()
        || gate_weight.dtype != GgmlType::Q8_0
        || up_weight.dtype != GgmlType::Q8_0
        || input.dtype != GgmlType::F32
        || output.dtype != GgmlType::F32
        || k == 0
        || !k.is_multiple_of(32)
        || n == 0
        || !gate_weight.offset.is_multiple_of(2)
        || !up_weight.offset.is_multiple_of(2)
        || !input.offset.is_multiple_of(16)
        || !output.offset.is_multiple_of(4)
        || gate_weight.shape != [k as u64, n as u64]
        || up_weight.shape != [k as u64, n as u64]
        || input.n_elements() != k as u64
        || output.n_elements() != n as u64
    {
        return Ok(false);
    }
    let Some(pso) = load_pipeline(ctx, SHARED_SWIGLU_1BAR_KERNEL, 128)? else {
        return Ok(false);
    };
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Args {
        n_in: u32,
        n_out: u32,
    }
    enc.note_read(gate_weight);
    enc.note_read(up_weight);
    enc.note_read(input);
    enc.note_write(output);
    enc.set_pipeline(&pso);
    enc.set_bytes(
        0,
        &Args {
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
            width: n.div_ceil(2),
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::{encode_mat_vec_q8_0_f32, encode_shared_swiglu_q8_0_f32, wait_completed};
    use objc2_metal::{MTLBuffer, MTLCommandQueue};

    fn next(seed: &mut u64) -> u64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *seed
    }

    fn q8_bytes(k: usize, n: usize, seed: &mut u64) -> Vec<u8> {
        let blocks = (k / 32) * n;
        let mut out = vec![0u8; blocks * 34];
        for b in 0..blocks {
            let base = b * 34;
            let f = ((next(seed) >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 0.2;
            out[base..base + 2].copy_from_slice(&half::f16::from_f32(f).to_le_bytes());
            for i in 0..32 {
                out[base + 2 + i] = (next(seed) >> 56) as u8;
            }
        }
        out
    }

    fn f32_vec(n: usize, seed: &mut u64) -> Vec<f32> {
        (0..n)
            .map(|_| ((next(seed) >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 1.5)
            .collect()
    }

    fn bits(t: &MetalTensor) -> Vec<u32> {
        let n = t.n_elements() as usize;
        let mut out = vec![0u32; n];
        unsafe {
            std::ptr::copy_nonoverlapping(
                t.buffer.contents().as_ptr().cast::<u32>(),
                out.as_mut_ptr(),
                n,
            );
        }
        out
    }

    #[test]
    fn m5_vec_q8_decode_matches_lcpp_bits_and_guards() {
        let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
            return;
        };
        if !crate::metal::mat_vec_q8_0_lcpp_enabled() {
            return;
        }
        let m5 = is_m5_tier(&ctx);
        let mut seed = 0x9182_7364_5544_3322u64;

        for (k, n) in [(512, 2049), (2048, 515), (4096, 131), (256, 37)] {
            let w = MetalTensor::from_bytes(
                &ctx,
                &q8_bytes(k, n, &mut seed),
                vec![k as u64, n as u64],
                GgmlType::Q8_0,
            )
            .unwrap();
            let x = MetalTensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&f32_vec(k, &mut seed)),
                vec![k as u64],
                GgmlType::F32,
            )
            .unwrap();
            let y_ref = MetalTensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&vec![f32::NAN; n]),
                vec![n as u64],
                GgmlType::F32,
            )
            .unwrap();
            let y_cand = MetalTensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&vec![f32::NAN; n]),
                vec![n as u64],
                GgmlType::F32,
            )
            .unwrap();

            let cmd = ctx.queue.commandBuffer().unwrap();
            let enc = KernelEncoder::begin(&cmd);
            with_override(true, || {
                assert!(!try_encode_single(&ctx, &enc, &w, &x, &y_cand, k, n, false).unwrap());
            });
            with_override(false, || {
                assert!(!try_encode_single(&ctx, &enc, &w, &x, &y_cand, k, n, true).unwrap());
            });
            encode_mat_vec_q8_0_f32(&ctx, &enc, &w, &x, &y_ref, k, n).unwrap();
            let ran = with_override(true, || {
                try_encode_single(&ctx, &enc, &w, &x, &y_cand, k, n, true).unwrap()
            });
            assert_eq!(ran, m5);
            enc.end();
            cmd.commit();
            wait_completed(&cmd).unwrap();
            if m5 {
                assert_eq!(bits(&y_ref), bits(&y_cand), "single k={k} n={n}");
            }
        }

        let (k, n) = (2048usize, 513usize);
        let wg = MetalTensor::from_bytes(
            &ctx,
            &q8_bytes(k, n, &mut seed),
            vec![k as u64, n as u64],
            GgmlType::Q8_0,
        )
        .unwrap();
        let wu = MetalTensor::from_bytes(
            &ctx,
            &q8_bytes(k, n, &mut seed),
            vec![k as u64, n as u64],
            GgmlType::Q8_0,
        )
        .unwrap();
        let x = MetalTensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&f32_vec(k, &mut seed)),
            vec![k as u64],
            GgmlType::F32,
        )
        .unwrap();
        let yr = MetalTensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&vec![f32::NAN; n]),
            vec![n as u64],
            GgmlType::F32,
        )
        .unwrap();
        let yc = MetalTensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&vec![f32::NAN; n]),
            vec![n as u64],
            GgmlType::F32,
        )
        .unwrap();

        let cmd = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&cmd);
        encode_shared_swiglu_q8_0_f32(&ctx, &enc, &wg, &wu, &x, &yr, k, n).unwrap();
        let ran = with_override(true, || {
            try_encode_shared_swiglu(&ctx, &enc, &wg, &wu, &x, &yc, k, n, true).unwrap()
        });
        assert_eq!(ran, m5);
        enc.end();
        cmd.commit();
        wait_completed(&cmd).unwrap();
        if m5 {
            assert_eq!(bits(&yr), bits(&yc), "shared swiglu k={k} n={n}");
        }
    }
}
