use crate::{
    metal::{KernelEncoder, MetalContext, MetalError, MetalTensor},
    metal_forward::MfError,
    tensor::GgmlType,
};
use objc2_metal::{MTLComputePipelineState, MTLDevice, MTLSize};

crate::env_flag!(
    /// Exact-order Q8_0 prefill tile selection on non-tensor, pre-Apple10 devices for Qwen4's qualified projection shapes (64x64x32 on large K/N, 32x32x32_2sg / 32x16x32 on 8192->256, 32x32x32 on 2048->512 at M<1024). Bitwise-identical to kernel_mat_mat_q8_0_f32. Set 0 for the 64x32x32 incumbent.
    default_on enabled,
    "QWEN_FN_M4_Q8_PREFILL_TILES"
);

crate::env_flag!(
    /// Exact-order Q8_0 prefill tile selection on Apple10 / tensor-capable GPUs for Qwen4's qualified projection shapes (64x64x32_swz on large K/N, 32x32x32_2sg / 32x16x32 on 8192->256, 32x32x32 on 2048->512 at M<1024). Bitwise-identical to kernel_mat_mat_q8_0_f32; Flash-Next and M4 untouched. Default off; set 1 to enable. QWEN_FN_M4_Q8_PREFILL_TILES=0 retains priority.
    default_off m5_flag,
    "QWEN_FN_M5_Q8_PREFILL_TILES"
);

#[cfg(test)]
thread_local! {
    static DISABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static M5_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_m5_override<R>(value: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            M5_OVERRIDE.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(M5_OVERRIDE.with(|s| s.replace(Some(value))));
    f()
}

fn m5_enabled() -> bool {
    let flag = m5_flag();
    #[cfg(test)]
    let flag = M5_OVERRIDE.with(|s| s.get().unwrap_or(flag));
    flag
}

fn is_apple10_or_tensor(ctx: &MetalContext) -> bool {
    ctx.tensor_ops_status().is_available()
        || ctx
            .device
            .supportsFamily(objc2_metal::MTLGPUFamily::Apple10)
}

#[cfg(test)]
pub(crate) fn without_q8_prefill_tiles<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            DISABLED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(DISABLED.with(|s| s.replace(true)));
    f()
}

struct TileSpec {
    kernel: &'static str,
    nr0: usize,
    nr1: usize,
    threads: usize,
    shmem_bytes: usize,
}

fn select_tile(k: usize, n: usize, m: usize) -> Option<TileSpec> {
    if !(512..=2048).contains(&m) {
        return None;
    }
    match (k, n) {
        (2048, 8192) | (2048, 4096) if m.is_multiple_of(64) => Some(TileSpec {
            kernel: "kernel_qwen4exp_q8_0_f32_64x64x32_swz",
            nr0: 64,
            nr1: 64,
            threads: 128,
            shmem_bytes: 8192,
        }),
        (4096, 2048) | (512, 2048) if m >= 1024 && m.is_multiple_of(64) => Some(TileSpec {
            kernel: "kernel_qwen4exp_q8_0_f32_64x64x32_swz",
            nr0: 64,
            nr1: 64,
            threads: 128,
            shmem_bytes: 8192,
        }),
        (8192, 256) if m >= 1024 && m.is_multiple_of(32) => Some(TileSpec {
            kernel: "kernel_qwen4exp_q8_0_f32_32x32x32_2sg",
            nr0: 32,
            nr1: 32,
            threads: 64,
            shmem_bytes: 4096,
        }),
        (8192, 256) if m < 1024 && m.is_multiple_of(16) => Some(TileSpec {
            kernel: "kernel_qwen4exp_q8_0_f32_32x16x32",
            nr0: 32,
            nr1: 16,
            threads: 128,
            shmem_bytes: 3072,
        }),
        (2048, 512) if m < 1024 && m.is_multiple_of(32) => Some(TileSpec {
            kernel: "kernel_qwen4exp_q8_0_f32_32x32x32",
            nr0: 32,
            nr1: 32,
            threads: 128,
            shmem_bytes: 4096,
        }),
        _ => None,
    }
}

pub(crate) fn try_encode(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    w: &MetalTensor,
    x: &MetalTensor,
    y: &MetalTensor,
    k: usize,
    n: usize,
    m: usize,
) -> Result<bool, MfError> {
    #[cfg(test)]
    if DISABLED.with(|s| s.get()) {
        return Ok(false);
    }
    if !enabled() || (is_apple10_or_tensor(ctx) && !m5_enabled()) || w.dtype != GgmlType::Q8_0 {
        return Ok(false);
    }
    let Some(spec) = select_tile(k, n, m) else {
        return Ok(false);
    };
    let p = match ctx.pipeline(spec.kernel) {
        Ok(p)
            if p.threadExecutionWidth() == 32
                && p.maxTotalThreadsPerThreadgroup() >= spec.threads
                && p.staticThreadgroupMemoryLength() + spec.shmem_bytes
                    <= ctx.device.maxThreadgroupMemoryLength() =>
        {
            p
        }
        Ok(_) | Err(MetalError::NoFunction(_) | MetalError::Pipeline(_, _)) => return Ok(false),
        Err(e) => return Err(e.into()),
    };
    use crate::metal::checks::{check_disjoint, check_tensor, require_serial};
    require_serial("qwen4exp_q8_prefill", enc)?;
    check_tensor(
        "qwen4exp_q8_prefill",
        w,
        GgmlType::Q8_0,
        &[k as u64, n as u64],
        false,
        "weight",
    )?;
    check_tensor(
        "qwen4exp_q8_prefill",
        x,
        GgmlType::F32,
        &[k as u64, m as u64],
        false,
        "input",
    )?;
    check_tensor(
        "qwen4exp_q8_prefill",
        y,
        GgmlType::F32,
        &[n as u64, m as u64],
        true,
        "output",
    )?;
    check_disjoint("qwen4exp_q8_prefill", y, &[(w, "weight"), (x, "input")])?;
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Args {
        m: u32,
        n: u32,
        k: u32,
        nb01: u32,
        stride_b: u32,
    }
    enc.set_pipeline(&p);
    enc.set_bytes(
        0,
        &Args {
            m: n as u32,
            n: m as u32,
            k: k as u32,
            nb01: ((k / 32) * 34) as u32,
            stride_b: k as u32,
        },
    );
    enc.set_tensor(1, w);
    enc.set_tensor(2, x);
    enc.set_tensor(3, y);
    enc.set_threadgroup_memory(0, spec.shmem_bytes);
    enc.dispatch(
        MTLSize {
            width: m / spec.nr1,
            height: n / spec.nr0,
            depth: 1,
        },
        MTLSize {
            width: spec.threads,
            height: 1,
            depth: 1,
        },
    );
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::{MTLCommandBuffer, MTLCommandQueue};

    #[test]
    fn m4_q8_prefill_tiles_are_bitwise_with_incumbent_and_guards() {
        use crate::metal::test_support::*;
        let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
            return;
        };
        if !enabled() {
            return;
        }
        with_m5_override(true, || {
            let mut state = 0x55aa_1357_2468_ace0u64;
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let cases: &[(usize, usize, usize, &str)] = &[
                (2048, 8192, 512, "kernel_qwen4exp_q8_0_f32_64x64x32_swz"),
                (2048, 4096, 512, "kernel_qwen4exp_q8_0_f32_64x64x32_swz"),
                (4096, 2048, 1024, "kernel_qwen4exp_q8_0_f32_64x64x32_swz"),
                (512, 2048, 1024, "kernel_qwen4exp_q8_0_f32_64x64x32_swz"),
                (8192, 256, 512, "kernel_qwen4exp_q8_0_f32_32x16x32"),
                (8192, 256, 1024, "kernel_qwen4exp_q8_0_f32_32x32x32_2sg"),
                (2048, 512, 512, "kernel_qwen4exp_q8_0_f32_32x32x32"),
            ];
            for &(k, n, m, expected_kernel) in cases {
                let mut w_bytes = vec![0u8; n * (k / 32) * 34];
                for (i, blk) in w_bytes.chunks_exact_mut(34).enumerate() {
                    let scale =
                        half::f16::from_f32((((next() + i as u64) % 200) as f32 - 100.0) * 0.001);
                    blk[..2].copy_from_slice(&scale.to_le_bytes());
                    for b in &mut blk[2..] {
                        *b = ((next() % 255) as i32 - 127) as i8 as u8;
                    }
                }
                let x_vals: Vec<f32> = (0..m * k)
                    .map(|_| ((next() % 2001) as f32 - 1000.0) * 0.003)
                    .collect();
                let wt = offset_tensor(
                    &ctx,
                    16,
                    &w_bytes,
                    16,
                    vec![k as u64, n as u64],
                    GgmlType::Q8_0,
                );
                let xt = offset_tensor(
                    &ctx,
                    16,
                    bytemuck::cast_slice(&x_vals),
                    16,
                    vec![k as u64, m as u64],
                    GgmlType::F32,
                );
                let old = offset_tensor(
                    &ctx,
                    16,
                    bytemuck::cast_slice(&vec![f32::NAN; n * m]),
                    16,
                    vec![n as u64, m as u64],
                    GgmlType::F32,
                );
                let new = offset_tensor(
                    &ctx,
                    16,
                    bytemuck::cast_slice(&vec![f32::NAN; n * m]),
                    16,
                    vec![n as u64, m as u64],
                    GgmlType::F32,
                );
                let cmd = ctx.queue.commandBuffer().unwrap();
                let enc = KernelEncoder::begin(&cmd);
                crate::metal::encode_mat_mat_q8_0_f32(&ctx, &enc, &wt, &xt, &old, k, n, m).unwrap();
                crate::metal::dispatch_census_begin();
                assert!(try_encode(&ctx, &enc, &wt, &xt, &new, k, n, m).unwrap());
                let census = crate::metal::dispatch_census_take();
                assert_eq!(census.len(), 1);
                assert_eq!(census[0].kernel, expected_kernel);
                enc.end();
                cmd.commit();
                crate::metal::wait_completed(&cmd).unwrap();
                let a = tensor_f32_at_offset(&old);
                let b = tensor_f32_at_offset(&new);
                assert!(a.iter().chain(&b).all(|v| v.is_finite()));
                assert_eq!(
                    bytemuck::cast_slice::<f32, u32>(&a),
                    bytemuck::cast_slice::<f32, u32>(&b),
                    "bitwise mismatch at K{k} N{n} M{m}"
                );
                for t in [&wt, &xt, &old, &new] {
                    assert_offset_guards(t, 16, 16);
                }
            }
            // Flash-Next shapes, out-of-range M, and rollback refuse before dispatch.
            let (k, n, m) = (2048usize, 8192usize, 512usize);
            let w = MetalTensor::from_bytes(
                &ctx,
                &vec![0u8; n * (k / 32) * 34],
                vec![k as u64, n as u64],
                GgmlType::Q8_0,
            )
            .unwrap();
            let x = MetalTensor::zeros_f32(&ctx, vec![k as u64, m as u64]).unwrap();
            let y = MetalTensor::zeros_f32(&ctx, vec![n as u64, m as u64]).unwrap();
            let cmd = ctx.queue.commandBuffer().unwrap();
            let enc = KernelEncoder::begin(&cmd);
            crate::metal::dispatch_census_begin();
            for (bk, bn, bm) in [
                (2560, 6144, 512),
                (256, 8192, 512),
                (2048, 8192, 511),
                (2048, 8192, 2049),
                (2048, 512, 1024),
                (4096, 2048, 512),
            ] {
                assert!(!try_encode(&ctx, &enc, &w, &x, &y, bk, bn, bm).unwrap());
            }
            without_q8_prefill_tiles(|| {
                assert!(!try_encode(&ctx, &enc, &w, &x, &y, k, n, m).unwrap());
            });
            assert!(crate::metal::dispatch_census_take().is_empty());
            enc.end();
            cmd.commit();
            crate::metal::wait_completed(&cmd).unwrap();
        });
    }
}
