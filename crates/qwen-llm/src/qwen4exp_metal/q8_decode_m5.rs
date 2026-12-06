//! Exact-order zero-barrier Q8_0 singleton decode mat-vec routes for Qwen4 on
//! Apple10 / tensor-capable GPUs (80-core M5 tier). Preserves the exact LCPP
//! 4-stripe F32 lane dot and both 32-lane SIMD reductions with zero barriers,
//! zero threadgroup memory, vectorized loads, and fused multi-output x2/x3
//! dispatches (GDN qkv+gate, QSA q+k+v) plus shared SwiGLU. Pre-Apple10 (M4)
//! and Flash-Next remain untouched.
use super::*;

const SINGLE_KERNEL: &str = "kernel_mat_vec_q8_0_m5_sg1_r1_t128";
const X2_KERNEL: &str = "kernel_mat_vec_q8_0_m5_sg1_x2_t128";
const X3_KERNEL: &str = "kernel_mat_vec_q8_0_m5_sg1_x3_t128";
const SHARED_SWIGLU_KERNEL: &str = "kernel_shared_swiglu_q8_0_m5_sg1_t128";

crate::env_flag!(
    /// Exact-order zero-barrier Q8_0 singleton decode mat-vec, fused GDN qkv+gate (x2), fused QSA q+k+v (x3), and shared SwiGLU for Qwen4 on Apple10 / tensor-capable GPUs (1 SIMDgroup/row, 4 SGs/TG, vectorized packed_ushort4/float4 loads). Bitwise identical to incumbent LCPP; no new GPU buffers; M4 and Flash-Next untouched. Set 0 for incumbent; QWEN_MATVEC_Q8_0_LCPP=0 retains priority.
    default_off enabled_flag,
    "QWEN_FN_Q8_0_M5_ZERO_BARRIER"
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
) -> Result<Option<crate::metal::Pipeline>, MetalError> {
    match ctx.pipeline(name) {
        Ok(p)
            if p.threadExecutionWidth() == 32
                && p.maxTotalThreadsPerThreadgroup() >= 128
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
    let Some(pso) = load_pipeline(ctx, SINGLE_KERNEL)? else {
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
            width: n.div_ceil(4),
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_encode_x2(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    w0: &MetalTensor,
    w1: &MetalTensor,
    input: &MetalTensor,
    y0: &MetalTensor,
    y1: &MetalTensor,
    k: usize,
    n0: usize,
    n1: usize,
    qwen4_geometry: bool,
) -> Result<bool, MetalError> {
    if !enabled()
        || !qwen4_geometry
        || !is_m5_tier(ctx)
        || !crate::metal::mat_vec_q8_0_lcpp_enabled()
        || w0.dtype != GgmlType::Q8_0
        || w1.dtype != GgmlType::Q8_0
        || input.dtype != GgmlType::F32
        || y0.dtype != GgmlType::F32
        || y1.dtype != GgmlType::F32
        || k == 0
        || !k.is_multiple_of(32)
        || n0 == 0
        || n1 == 0
        || !w0.offset.is_multiple_of(2)
        || !w1.offset.is_multiple_of(2)
        || !input.offset.is_multiple_of(16)
        || !y0.offset.is_multiple_of(4)
        || !y1.offset.is_multiple_of(4)
        || w0.shape != [k as u64, n0 as u64]
        || w1.shape != [k as u64, n1 as u64]
        || input.n_elements() != k as u64
        || y0.n_elements() != n0 as u64
        || y1.n_elements() != n1 as u64
    {
        return Ok(false);
    }
    let Some(total) = n0.checked_add(n1) else {
        return Ok(false);
    };
    let Some(pso) = load_pipeline(ctx, X2_KERNEL)? else {
        return Ok(false);
    };
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Args {
        n_in: u32,
        n0: u32,
        n1: u32,
    }
    enc.note_read(w0);
    enc.note_read(w1);
    enc.note_read(input);
    enc.note_write(y0);
    enc.note_write(y1);
    enc.set_pipeline(&pso);
    enc.set_bytes(
        0,
        &Args {
            n_in: k as u32,
            n0: n0 as u32,
            n1: n1 as u32,
        },
    );
    enc.set_tensor(1, w0);
    enc.set_tensor(2, w1);
    enc.set_tensor(3, input);
    enc.set_tensor(4, y0);
    enc.set_tensor(5, y1);
    enc.dispatch(
        MTLSize {
            width: total.div_ceil(4),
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_encode_x3(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    w0: &MetalTensor,
    w1: &MetalTensor,
    w2: &MetalTensor,
    input: &MetalTensor,
    y0: &MetalTensor,
    y1: &MetalTensor,
    y2: &MetalTensor,
    k: usize,
    n0: usize,
    n1: usize,
    n2: usize,
    qwen4_geometry: bool,
) -> Result<bool, MetalError> {
    if !enabled()
        || !qwen4_geometry
        || !is_m5_tier(ctx)
        || !crate::metal::mat_vec_q8_0_lcpp_enabled()
        || w0.dtype != GgmlType::Q8_0
        || w1.dtype != GgmlType::Q8_0
        || w2.dtype != GgmlType::Q8_0
        || input.dtype != GgmlType::F32
        || y0.dtype != GgmlType::F32
        || y1.dtype != GgmlType::F32
        || y2.dtype != GgmlType::F32
        || k == 0
        || !k.is_multiple_of(32)
        || n0 == 0
        || n1 == 0
        || n2 == 0
        || !w0.offset.is_multiple_of(2)
        || !w1.offset.is_multiple_of(2)
        || !w2.offset.is_multiple_of(2)
        || !input.offset.is_multiple_of(16)
        || !y0.offset.is_multiple_of(4)
        || !y1.offset.is_multiple_of(4)
        || !y2.offset.is_multiple_of(4)
        || w0.shape != [k as u64, n0 as u64]
        || w1.shape != [k as u64, n1 as u64]
        || w2.shape != [k as u64, n2 as u64]
        || input.n_elements() != k as u64
        || y0.n_elements() != n0 as u64
        || y1.n_elements() != n1 as u64
        || y2.n_elements() != n2 as u64
    {
        return Ok(false);
    }
    let Some(total) = n0.checked_add(n1).and_then(|s| s.checked_add(n2)) else {
        return Ok(false);
    };
    let Some(pso) = load_pipeline(ctx, X3_KERNEL)? else {
        return Ok(false);
    };
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Args {
        n_in: u32,
        n0: u32,
        n1: u32,
        n2: u32,
    }
    enc.note_read(w0);
    enc.note_read(w1);
    enc.note_read(w2);
    enc.note_read(input);
    enc.note_write(y0);
    enc.note_write(y1);
    enc.note_write(y2);
    enc.set_pipeline(&pso);
    enc.set_bytes(
        0,
        &Args {
            n_in: k as u32,
            n0: n0 as u32,
            n1: n1 as u32,
            n2: n2 as u32,
        },
    );
    enc.set_tensor(1, w0);
    enc.set_tensor(2, w1);
    enc.set_tensor(3, w2);
    enc.set_tensor(4, input);
    enc.set_tensor(5, y0);
    enc.set_tensor(6, y1);
    enc.set_tensor(7, y2);
    enc.dispatch(
        MTLSize {
            width: total.div_ceil(4),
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
    let Some(pso) = load_pipeline(ctx, SHARED_SWIGLU_KERNEL)? else {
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
            width: n.div_ceil(4),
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
    fn m5_zero_barrier_q8_decode_matches_lcpp_bits_and_guards() {
        let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
            return;
        };
        if !crate::metal::mat_vec_q8_0_lcpp_enabled() {
            return;
        }
        let m5 = is_m5_tier(&ctx);
        let mut seed = 0x9182_7364_5544_3322u64;

        // 1. Single projections across Qwen4 shapes + odd tail
        for (k, n) in [(512, 2048), (2048, 515), (4096, 131), (256, 37)] {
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
            // Non-Qwen4 and flag-off always refuse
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

        // 2. Fused x2, x3, and shared SwiGLU
        let k = 2048usize;
        let (n0, n1, n2) = (515usize, 257usize, 131usize);
        let w0 = MetalTensor::from_bytes(
            &ctx,
            &q8_bytes(k, n0, &mut seed),
            vec![k as u64, n0 as u64],
            GgmlType::Q8_0,
        )
        .unwrap();
        let w1 = MetalTensor::from_bytes(
            &ctx,
            &q8_bytes(k, n1, &mut seed),
            vec![k as u64, n1 as u64],
            GgmlType::Q8_0,
        )
        .unwrap();
        let w2 = MetalTensor::from_bytes(
            &ctx,
            &q8_bytes(k, n2, &mut seed),
            vec![k as u64, n2 as u64],
            GgmlType::Q8_0,
        )
        .unwrap();
        let w1b = MetalTensor::from_bytes(
            &ctx,
            &q8_bytes(k, n1, &mut seed),
            vec![k as u64, n1 as u64],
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
        let make_y = |len: usize| {
            MetalTensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&vec![f32::NAN; len]),
                vec![len as u64],
                GgmlType::F32,
            )
            .unwrap()
        };
        let (r0, r1, r2, rs) = (make_y(n0), make_y(n1), make_y(n2), make_y(n1));
        let (c0, c1, c2, cs) = (make_y(n0), make_y(n1), make_y(n2), make_y(n1));
        let (x2_0, x2_1) = (make_y(n0), make_y(n1));

        let cmd = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&cmd);
        encode_mat_vec_q8_0_f32(&ctx, &enc, &w0, &x, &r0, k, n0).unwrap();
        encode_mat_vec_q8_0_f32(&ctx, &enc, &w1, &x, &r1, k, n1).unwrap();
        encode_mat_vec_q8_0_f32(&ctx, &enc, &w2, &x, &r2, k, n2).unwrap();
        encode_shared_swiglu_q8_0_f32(&ctx, &enc, &w1, &w1b, &x, &rs, k, n1).unwrap();
        let ran_x2 = with_override(true, || {
            try_encode_x2(&ctx, &enc, &w0, &w1, &x, &x2_0, &x2_1, k, n0, n1, true).unwrap()
        });
        let ran_x3 = with_override(true, || {
            try_encode_x3(
                &ctx, &enc, &w0, &w1, &w2, &x, &c0, &c1, &c2, k, n0, n1, n2, true,
            )
            .unwrap()
        });
        let ran_sw = with_override(true, || {
            try_encode_shared_swiglu(&ctx, &enc, &w1, &w1b, &x, &cs, k, n1, true).unwrap()
        });
        assert_eq!((ran_x2, ran_x3, ran_sw), (m5, m5, m5));
        enc.end();
        cmd.commit();
        wait_completed(&cmd).unwrap();
        if m5 {
            assert_eq!(bits(&r0), bits(&x2_0), "x2 y0");
            assert_eq!(bits(&r1), bits(&x2_1), "x2 y1");
            assert_eq!(bits(&r0), bits(&c0), "x3 y0");
            assert_eq!(bits(&r1), bits(&c1), "x3 y1");
            assert_eq!(bits(&r2), bits(&c2), "x3 y2");
            assert_eq!(bits(&rs), bits(&cs), "shared swiglu");
        }
    }
}
