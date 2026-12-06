use crate::{
    metal::{KernelEncoder, MetalContext, MetalError, MetalTensor},
    metal_forward::MfError,
    tensor::GgmlType,
};
use objc2_metal::{MTLComputePipelineState, MTLDevice, MTLSize};
crate::env_flag!(
    /// Flash-Next HC injection at H10240/N4 on tensor-tier devices: coalesced F32 four-output dots with SIMD reduction, at aligned M512..M2048 or APPEND_SHAPES rows M128..M2048. No narrowing or new buffers. Zero restores prior dispatch, including scalar fallback for new tails. SHORT_SMALL_F32=0 or SMALL_F32_TILES=0 also disables it.
    default_on enabled,
    "QWEN_FN_PREFILL_HC_DOT"
);
crate::env_flag!(
    /// Family HC injection on non-tensor, pre-Apple10 devices at N4, K>0 (excluding Flash-Next H10240) and M128..M2048: reuse the coalesced F32 four-output SIMD dot kernel, including partial-row tails. Original F32 operands and sums, no narrowing or new buffers. Set 0 to restore prior M4 routing (SIMD MMA at aligned M512..M2048, scalar at ragged rows). Also respects QWEN_FN_PREFILL_HC_DOT=0, QWEN_FN_SHORT_SMALL_F32=0 and QWEN_FN_SMALL_F32_TILES=0. Apple10 devices retain their original route even with tensor operations disabled.
    default_on m4_enabled,
    "QWEN_FN_M4_HC_DOT"
);
#[cfg(test)]
thread_local! {
    static M4_DISABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn without_m4_hc_dot<R>(work: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            M4_DISABLED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(M4_DISABLED.with(|s| s.replace(true)));
    work()
}

pub(super) fn m4_is_enabled() -> bool {
    m4_enabled()
}

pub(super) fn try_encode(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    w: &MetalTensor,
    x: &MetalTensor,
    y: &MetalTensor,
    k: usize,
    n: usize,
    m: usize,
) -> Result<bool, MfError> {
    let qualified = if ctx.tensor_ops_status().is_available() {
        ((512..=2048).contains(&m) && m.is_multiple_of(128) || super::shapes::selected(m))
            && (k, n) == (10240, 4)
    } else {
        #[cfg(test)]
        if M4_DISABLED.with(|s| s.get()) {
            return Ok(false);
        }
        m4_enabled()
            && !ctx
                .device
                .supportsFamily(objc2_metal::MTLGPUFamily::Apple10)
            && (128..=2048).contains(&m)
            && n == 4
            && k > 0
            && k != 10240
            && k.checked_mul(4)
                .is_some_and(|elements| u32::try_from(elements).is_ok())
    };
    if !enabled()
        || !qualified
        || w.dtype != GgmlType::F32
        || [w, x, y].iter().any(|t| !t.offset.is_multiple_of(16))
    {
        return Ok(false);
    }
    let name = if m.is_multiple_of(4) {
        "kernel_qwen4exp_hc_inject_dot4_f32"
    } else {
        "kernel_qwen4exp_hc_inject_dot4_f32_tail"
    };
    let p = match ctx.pipeline(name) {
        Ok(p)
            if p.threadExecutionWidth() == 32
                && p.maxTotalThreadsPerThreadgroup() >= 128
                && p.staticThreadgroupMemoryLength() <= ctx.device.maxThreadgroupMemoryLength() =>
        {
            p
        }
        Ok(_) | Err(MetalError::NoFunction(_) | MetalError::Pipeline(_, _)) => return Ok(false),
        Err(e) => return Err(e.into()),
    };
    use crate::metal::checks::{check_disjoint, check_tensor, require_serial};
    require_serial("fn_hc_dot", enc)?;
    check_tensor(
        "fn_hc_dot",
        w,
        GgmlType::F32,
        &[k as u64, n as u64],
        false,
        "weight",
    )?;
    check_tensor(
        "fn_hc_dot",
        x,
        GgmlType::F32,
        &[k as u64, m as u64],
        false,
        "input",
    )?;
    check_tensor(
        "fn_hc_dot",
        y,
        GgmlType::F32,
        &[n as u64, m as u64],
        true,
        "output",
    )?;
    check_disjoint("fn_hc_dot", y, &[(w, "weight"), (x, "input")])?;
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Args {
        k: u32,
        n: u32,
        m: u32,
    }
    enc.set_pipeline(&p);
    enc.set_bytes(
        0,
        &Args {
            k: k as u32,
            n: n as u32,
            m: m as u32,
        },
    );
    enc.set_tensor(1, w);
    enc.set_tensor(2, x);
    enc.set_tensor(3, y);

    enc.dispatch(
        MTLSize {
            width: m.div_ceil(4),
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
    use objc2_metal::{MTLCommandBuffer, MTLCommandQueue};

    #[test]
    fn hc_dot_refuses_unqualified_views_and_aliases_before_dispatch() {
        let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
            return;
        };
        if !enabled() || !ctx.tensor_ops_status().is_available() {
            return;
        }
        let (k, n, m) = (10240usize, 4usize, 512usize);
        let w = MetalTensor::zeros_f32(&ctx, vec![k as u64, n as u64]).unwrap();
        let x = MetalTensor::zeros_f32(&ctx, vec![k as u64, m as u64]).unwrap();
        let y = MetalTensor::zeros_f32(&ctx, vec![n as u64, m as u64]).unwrap();
        let command = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&command);
        crate::metal::dispatch_census_begin();
        for (bad_k, bad_n, bad_m) in [
            (k, n, 127),
            (k, n, 2049),
            (k, n, 2176),
            (k, 5, m),
            (k - 128, n, m),
        ] {
            assert!(!try_encode(&ctx, &enc, &w, &x, &y, bad_k, bad_n, bad_m).unwrap());
        }
        let storage = MetalTensor::zeros_f32(&ctx, vec![(k * m + 1) as u64]).unwrap();
        let unaligned = storage.view_subrange(1, vec![k as u64, m as u64]);
        assert!(!try_encode(&ctx, &enc, &w, &unaligned, &y, k, n, m).unwrap());
        let alias = x.view_subrange(0, vec![n as u64, m as u64]);
        assert!(try_encode(&ctx, &enc, &w, &x, &alias, k, n, m).is_err());
        let short = y.view_subrange(0, vec![n as u64, (m - 1) as u64]);
        assert!(try_encode(&ctx, &enc, &w, &x, &short, k, n, m).is_err());
        assert!(crate::metal::dispatch_census_take().is_empty());
        enc.end();
        command.commit();
        crate::metal::wait_completed(&command).unwrap();
        let command = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin_concurrent(&command);
        crate::metal::dispatch_census_begin();
        assert!(try_encode(&ctx, &enc, &w, &x, &y, k, n, m).is_err());
        assert!(crate::metal::dispatch_census_take().is_empty());
        enc.end();
        command.commit();
        crate::metal::wait_completed(&command).unwrap();
    }

    #[test]
    fn m4_hc_dot_matches_f64_and_preserves_flash_next_and_guards() {
        use crate::metal::test_support::*;
        let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
            return;
        };
        if !enabled()
            || !m4_enabled()
            || ctx.tensor_ops_status().is_available()
            || ctx
                .device
                .supportsFamily(objc2_metal::MTLGPUFamily::Apple10)
        {
            let tiny = MetalTensor::zeros_f32(&ctx, vec![1]).unwrap();
            let cmd = ctx.queue.commandBuffer().unwrap();
            let enc = KernelEncoder::begin(&cmd);
            crate::metal::dispatch_census_begin();
            assert!(!try_encode(&ctx, &enc, &tiny, &tiny, &tiny, 8192, 4, 512).unwrap());
            assert!(crate::metal::dispatch_census_take().is_empty());
            enc.end();
            cmd.commit();
            crate::metal::wait_completed(&cmd).unwrap();
            return;
        }
        let mut state = 0x5c3e91a7b2d4u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 20001) as f32 / 10000.0 - 1.0
        };
        for &(k, m) in &[
            (8192usize, 128usize),
            (8192, 129),
            (8192, 512),
            (8192, 513),
            (8192, 2045),
            (8192, 2048),
            (4096, 513),
        ] {
            let n = 4usize;
            let w: Vec<f32> = (0..k * n).map(|_| next() * 0.02).collect();
            let x: Vec<f32> = (0..k * m).map(|_| next() * 4.0).collect();
            let guarded = |vals: &[f32], shape: Vec<u64>| {
                offset_tensor(
                    &ctx,
                    16,
                    bytemuck::cast_slice(vals),
                    16,
                    shape,
                    GgmlType::F32,
                )
            };
            let wt = guarded(&w, vec![k as u64, n as u64]);
            let xt = guarded(&x, vec![k as u64, m as u64]);
            let old = guarded(&vec![f32::NAN; n * m], vec![n as u64, m as u64]);
            let new = guarded(&vec![f32::NAN; n * m], vec![n as u64, m as u64]);
            let cmd = ctx.queue.commandBuffer().unwrap();
            let enc = KernelEncoder::begin(&cmd);
            crate::metal::encode_mat_mat_f32(&ctx, &enc, &wt, &xt, &old, k, n, m).unwrap();
            crate::metal::dispatch_census_begin();
            assert!(try_encode(&ctx, &enc, &wt, &xt, &new, k, n, m).unwrap());
            let census = crate::metal::dispatch_census_take();
            assert_eq!(census.len(), 1);
            assert_eq!(
                census[0].kernel,
                if m.is_multiple_of(4) {
                    "kernel_qwen4exp_hc_inject_dot4_f32"
                } else {
                    "kernel_qwen4exp_hc_inject_dot4_f32_tail"
                }
            );
            assert_eq!(census[0].grid_width, m.div_ceil(4) as u64);
            assert_eq!(census[0].threads_width, 128);
            enc.end();
            cmd.commit();
            crate::metal::wait_completed(&cmd).unwrap();
            let a = tensor_f32_at_offset(&old);
            let b = tensor_f32_at_offset(&new);
            assert!(a.iter().chain(&b).all(|v| v.is_finite()));
            let mut errors = [0.0f64; 2];
            for row in (m - 16..m).chain((0..64).map(|i| i * (m - 1) / 63)) {
                for col in 0..n {
                    let expected = (0..k)
                        .map(|j| f64::from(w[col * k + j]) * f64::from(x[row * k + j]))
                        .sum::<f64>();
                    let actual = f64::from(b[row * n + col]);
                    assert!(
                        (actual - expected).abs() <= 3e-5 + 3e-5 * expected.abs(),
                        "K{k} M{m} row {row} col {col}: {actual} vs {expected}"
                    );
                    errors[0] += (f64::from(a[row * n + col]) - expected).powi(2);
                    errors[1] += (actual - expected).powi(2);
                }
            }
            assert!(errors[1] <= 2.25 * errors[0] + 1e-12);
            for t in [&wt, &xt, &old, &new] {
                assert_offset_guards(t, 16, 16);
            }
        }
        // Flash-Next K=10240, out-of-range M, bad N, unaligned offset, rollback, alias, concurrent.
        let (k, n, m) = (8192usize, 4usize, 512usize);
        let w = MetalTensor::zeros_f32(&ctx, vec![k as u64, n as u64]).unwrap();
        let x = MetalTensor::zeros_f32(&ctx, vec![k as u64, m as u64]).unwrap();
        let y = MetalTensor::zeros_f32(&ctx, vec![n as u64, m as u64]).unwrap();
        let cmd = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&cmd);
        crate::metal::dispatch_census_begin();
        for (bk, bn, bm) in [
            (10240, 4, 512),
            (10240, 4, 2048),
            (k, 4, 127),
            (k, 4, 2049),
            (k, 3, m),
            (k, 5, m),
            (0, 4, m),
        ] {
            assert!(!try_encode(&ctx, &enc, &w, &x, &y, bk, bn, bm).unwrap());
        }
        without_m4_hc_dot(|| {
            assert!(!try_encode(&ctx, &enc, &w, &x, &y, k, n, m).unwrap());
        });
        let storage = MetalTensor::zeros_f32(&ctx, vec![(k * m + 1) as u64]).unwrap();
        let unaligned = storage.view_subrange(1, vec![k as u64, m as u64]);
        assert!(!try_encode(&ctx, &enc, &w, &unaligned, &y, k, n, m).unwrap());
        let alias = x.view_subrange(0, vec![n as u64, m as u64]);
        assert!(try_encode(&ctx, &enc, &w, &x, &alias, k, n, m).is_err());
        let short = y.view_subrange(0, vec![n as u64, (m - 1) as u64]);
        assert!(try_encode(&ctx, &enc, &w, &x, &short, k, n, m).is_err());
        assert!(crate::metal::dispatch_census_take().is_empty());
        enc.end();
        cmd.commit();
        crate::metal::wait_completed(&cmd).unwrap();
        let cmd = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin_concurrent(&cmd);
        crate::metal::dispatch_census_begin();
        assert!(try_encode(&ctx, &enc, &w, &x, &y, k, n, m).is_err());
        assert!(crate::metal::dispatch_census_take().is_empty());
        enc.end();
        cmd.commit();
        crate::metal::wait_completed(&cmd).unwrap();
    }
}
