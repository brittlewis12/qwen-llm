use crate::{
    metal::{KernelEncoder, MetalContext, MetalError, MetalTensor},
    metal_forward::MfError,
    tensor::GgmlType,
};
use objc2_metal::{MTLComputePipelineState, MTLDevice, MTLSize};
crate::env_flag!(
    /// Family narrow F32 prefill projections on non-tensor devices: use full-F32 SIMD matrix operations for K128-aligned HC injection (N4) and Flash-Next controls (H2560/N48), 128-aligned M512..M2048. Same operands, no narrowing or new buffers. Set 0 for the scalar-ordered incumbent. Also respects QWEN_FN_SHORT_SMALL_F32=0 and QWEN_FN_SMALL_F32_TILES=0.
    default_on enabled,
    "QWEN_FN_PREFILL_F32_MMA"
);
crate::env_flag!(
    /// Family F32 router projections on non-tensor, pre-Apple10 devices at K128-aligned H and E256..512 (E8-aligned) and qualified M512..2048 (M128-aligned, or non-128-aligned with QWEN_FN_M4_ROUTER_TAIL excluding Flash-Next H2560/E512): reuse full-F32 SIMD matrix operations, without narrowing or new buffers. Set 0 for the incumbent (strict E8P32 where qualified, otherwise generic). The existing strict-router off-switch retains priority; Apple10 devices keep their original route even with tensor operations disabled.
    default_on router_enabled,
    "QWEN_FN_M4_ROUTER_MMA"
);
crate::env_flag!(
    /// Family F32 router projections on non-tensor, pre-Apple10 devices at K128-aligned H and E256..512 (E8-aligned, excluding Flash-Next H2560/E512) at non-128-aligned M512..M2048 rows (e.g. 2045-row selected chunks): reuse full-F32 SIMD matrix operations with the partial-M tail kernel, preserving linear K-order F32 accumulation. Set 0 to restore the scalar incumbent on ragged rows while keeping M128-aligned router MMA active. Also respects QWEN_FN_M4_ROUTER_MMA=0 and QWEN4EXP_PACKED_ROUTER_E8P32_STRICT=0. Apple10 devices retain their original route even with tensor operations disabled.
    default_on router_tail_enabled,
    "QWEN_FN_M4_ROUTER_TAIL"
);
crate::env_flag!(
    /// Family narrow F32 GDN control projections on non-tensor, pre-Apple10 devices at K128-aligned H, N8..64 (N8-aligned, excluding Flash-Next H2560/N48) and M512..M2048 (including partial-M tiles): reuse full-F32 SIMD matrix operations without narrowing or new buffers. Set 0 for the scalar-ordered incumbent. Also respects QWEN_FN_PREFILL_F32_MMA=0, QWEN_FN_SHORT_SMALL_F32=0 and QWEN_FN_SMALL_F32_TILES=0. Apple10 devices retain their original route even with tensor operations disabled.
    default_on gdn_controls_enabled,
    "QWEN_FN_M4_GDN_CONTROLS_MMA"
);
crate::env_flag!(
    /// Family HC injection (N4, K128-aligned, excluding Flash-Next H10240) on non-tensor, pre-Apple10 devices at non-128-aligned M512..M2048 rows (e.g. 2045-row selected chunks): reuse full-F32 SIMD matrix operations with the partial-M tail kernel, preserving linear K-order F32 accumulation. Set 0 to restore the scalar incumbent on ragged rows while keeping M128-aligned HC MMA active. Also respects QWEN_FN_PREFILL_F32_MMA=0, QWEN_FN_SHORT_SMALL_F32=0 and QWEN_FN_SMALL_F32_TILES=0. Apple10 devices retain their original route even with tensor operations disabled.
    default_on hc_inject_tail_enabled,
    "QWEN_FN_M4_HC_INJECT_TAIL"
);
crate::env_flag!(
    /// Family narrow F32 projections on non-tensor, pre-Apple10 devices at 2..511 rows (an append's generation header, short tool results): the same full-F32 SIMD matrix operations and linear K-order as the M512..M2048 routes, for HC injection (N4, K128-aligned, excluding Flash-Next H10240), GDN controls (N8..64) and the router (N256..512, excluding Flash-Next H2560/E512), with a few-row kernel below 8 rows. Replaces the scalar-ordered generic tile, whose K loop costs 0.3-0.6 ms per dispatch regardless of rows. Set 0 to restore the generic tile at these rows. Also respects QWEN_FN_PREFILL_F32_MMA=0, QWEN_FN_SHORT_SMALL_F32=0, QWEN_FN_SMALL_F32_TILES=0 and the per-cohort switches.
    default_on small_rows_enabled,
    "QWEN_FN_M4_SMALL_ROWS_MMA"
);
crate::env_flag!(
    /// Default-on full-F32 small prefill projections (router (2048,256), HC inject (8192,4), GDN controls (2048,32)) on Apple10 / tensor-capable GPUs for Qwen4 using linear K-order full-F32 SIMD MMA (`small_f32_mma`). Bitwise identical to scalar F32 mat-mat across v3/v4 corpora with no operand narrowing or new buffers; Flash-Next shapes and M4 untouched. Set 0 to restore scalar F32 mat-mat on M5; per-cohort M4 rollback flags retain priority.
    default_on m5_flag,
    "QWEN_FN_M5_SMALL_F32_PREFILL"
);

#[cfg(test)]
thread_local! {
    static SMALL_ROWS_DISABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static ROUTER_DISABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static ROUTER_TAIL_DISABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static GDN_CONTROLS_DISABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static HC_INJECT_TAIL_DISABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static MMA_DISABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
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

pub(super) fn m5_enabled() -> bool {
    let flag = m5_flag();
    #[cfg(test)]
    let flag = M5_OVERRIDE.with(|s| s.get().unwrap_or(flag));
    flag
}

#[cfg(test)]
pub(crate) fn without_mma<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            MMA_DISABLED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(MMA_DISABLED.with(|s| s.replace(true)));
    f()
}

/// Keep the strict incumbent differential independent of optional fast routes.
#[cfg(test)]
pub(crate) fn without_small_rows<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            SMALL_ROWS_DISABLED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(SMALL_ROWS_DISABLED.with(|s| s.replace(true)));
    f()
}

/// Keep the strict incumbent differential independent of optional fast routes.
#[cfg(test)]
pub(crate) fn without_router_mma<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            ROUTER_DISABLED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(ROUTER_DISABLED.with(|s| s.replace(true)));
    f()
}

#[cfg(test)]
pub(crate) fn without_router_tail<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            ROUTER_TAIL_DISABLED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(ROUTER_TAIL_DISABLED.with(|s| s.replace(true)));
    f()
}

#[cfg(test)]
pub(crate) fn without_gdn_controls_mma<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            GDN_CONTROLS_DISABLED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(GDN_CONTROLS_DISABLED.with(|s| s.replace(true)));
    f()
}

#[cfg(test)]
pub(crate) fn without_hc_inject_tail<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            HC_INJECT_TAIL_DISABLED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(HC_INJECT_TAIL_DISABLED.with(|s| s.replace(true)));
    f()
}

#[cfg(test)]
pub(super) fn hc_inject_tail_is_enabled() -> bool {
    hc_inject_tail_enabled()
}

/// Working-set cohort for the router's eight-column tiles. K is loaded
/// in complete 128-wide panels; N may be tiled without changing precision.
pub(crate) fn router_shape_qualified(k: usize, n: usize) -> bool {
    k != 0 && k.is_multiple_of(128) && (256..=512).contains(&n) && n.is_multiple_of(8)
}

/// Narrow F32 GDN control cohort (alpha/beta projections). Excludes Flash-Next's
/// literal (2560, 48) so Flash-Next retains its existing route and row gates.
pub(crate) fn gdn_controls_shape_qualified(k: usize, n: usize) -> bool {
    k != 0
        && k.is_multiple_of(128)
        && (8..=64).contains(&n)
        && n.is_multiple_of(8)
        && (k, n) != (2560, 48)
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
    let router = router_shape_qualified(k, n);
    let big_rows = (512..=2048).contains(&m);
    let router_tail = router && (k, n) != (2560, 512) && big_rows && !m.is_multiple_of(128);
    let gdn_controls = gdn_controls_shape_qualified(k, n);
    let hc_inject_tail = n == 4 && k != 10240 && big_rows && !m.is_multiple_of(128);
    // 2..511 rows: only the cohorts whose generic tile is the incumbent.
    let small_rows_cohort = (2..512).contains(&m)
        && ((router && (k, n) != (2560, 512)) || gdn_controls || (n == 4 && k != 10240));
    #[cfg(test)]
    let small_rows_cohort = small_rows_cohort && !SMALL_ROWS_DISABLED.with(|s| s.get());
    let small_rows = small_rows_cohort && small_rows_enabled();
    #[cfg(test)]
    if MMA_DISABLED.with(|s| s.get())
        || (router && ROUTER_DISABLED.with(|s| s.get()))
        || (router_tail && ROUTER_TAIL_DISABLED.with(|s| s.get()))
        || (gdn_controls && GDN_CONTROLS_DISABLED.with(|s| s.get()))
        || (hc_inject_tail && HC_INJECT_TAIL_DISABLED.with(|s| s.get()))
        || (small_rows_cohort
            && !router
            && !gdn_controls
            && HC_INJECT_TAIL_DISABLED.with(|s| s.get()))
    {
        return Ok(false);
    }
    let route_on = if small_rows {
        if router {
            router_enabled()
        } else if gdn_controls {
            enabled() && gdn_controls_enabled()
        } else {
            enabled() && hc_inject_tail_enabled()
        }
    } else if router_tail {
        router_enabled() && router_tail_enabled()
    } else if router {
        router_enabled()
    } else if gdn_controls {
        enabled() && gdn_controls_enabled()
    } else if hc_inject_tail {
        enabled() && hc_inject_tail_enabled()
    } else {
        enabled()
    };
    let rows_ok = small_rows
        || (big_rows && (gdn_controls || hc_inject_tail || router_tail || m.is_multiple_of(128)));
    let apple10 = ctx
        .device
        .supportsFamily(objc2_metal::MTLGPUFamily::Apple10);
    let tensor = ctx.tensor_ops_status().is_available();
    let qwen4_m5_shape = matches!((k, n), (2048, 256) | (8192, 4) | (2048, 32)) && m5_enabled();
    let device_blocked = if apple10 || tensor {
        !qwen4_m5_shape
    } else {
        false
    };
    if !route_on
        || device_blocked
        || w.dtype != GgmlType::F32
        || !rows_ok
        || k == 0
        || !k.is_multiple_of(128)
        || !(router || gdn_controls || n == 4 || (k, n) == (2560, 48))
        || [w, x, y].iter().any(|t| !t.offset.is_multiple_of(16))
    {
        return Ok(false);
    }
    try_encode_pipeline(ctx, enc, w, x, y, k, n, m, WeightStorage::F32)
}

pub(super) enum WeightStorage {
    F32,
    Bf16,
}

/// Call only after the family route has qualified dimensions and alignment.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_encode_pipeline(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    w: &MetalTensor,
    x: &MetalTensor,
    y: &MetalTensor,
    k: usize,
    n: usize,
    m: usize,
    storage: WeightStorage,
) -> Result<bool, MfError> {
    let (name, dtype) = match storage {
        WeightStorage::F32 if m < 8 => (
            "kernel_qwen4exp_small_f32_mma_k128_s4_rows_tiny",
            GgmlType::F32,
        ),
        WeightStorage::F32 if m < 512 => {
            ("kernel_qwen4exp_small_f32_mma_k128_s4_rows", GgmlType::F32)
        }
        WeightStorage::F32 if m.is_multiple_of(32) => {
            ("kernel_qwen4exp_small_f32_mma_k128_s4", GgmlType::F32)
        }
        WeightStorage::F32 => ("kernel_qwen4exp_small_f32_mma_k128_s4_tail", GgmlType::F32),
        WeightStorage::Bf16 => ("kernel_qwen4exp_qsa_index_bf16_f32_mma", GgmlType::BF16),
    };
    // The few-row kernel also stages its query rows in threadgroup memory.
    let panel_bytes = if name.ends_with("_tiny") { 8192 } else { 4096 };
    let p = match ctx.pipeline(name) {
        Ok(p)
            if p.threadExecutionWidth() == 32
                && p.maxTotalThreadsPerThreadgroup() >= 128
                && p.staticThreadgroupMemoryLength() + panel_bytes
                    <= ctx.device.maxThreadgroupMemoryLength() =>
        {
            p
        }
        Ok(_) | Err(MetalError::NoFunction(_) | MetalError::Pipeline(_, _)) => return Ok(false),
        Err(e) => return Err(e.into()),
    };
    use crate::metal::checks::{check_disjoint, check_tensor, require_serial};
    require_serial("fn_f32_mma", enc)?;
    check_tensor(
        "fn_f32_mma",
        w,
        dtype,
        &[k as u64, n as u64],
        false,
        "weight",
    )?;
    check_tensor(
        "fn_f32_mma",
        x,
        GgmlType::F32,
        &[k as u64, m as u64],
        false,
        "input",
    )?;
    check_tensor(
        "fn_f32_mma",
        y,
        GgmlType::F32,
        &[n as u64, m as u64],
        true,
        "output",
    )?;
    check_disjoint("fn_f32_mma", y, &[(w, "weight"), (x, "input")])?;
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
    enc.set_threadgroup_memory(0, panel_bytes);
    enc.dispatch(
        MTLSize {
            width: m.div_ceil(32),
            height: n.div_ceil(8),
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
    fn m4_router_mma_matches_f64_with_offset_guards() {
        use crate::metal::test_support::*;
        let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
            return;
        };
        if !router_enabled()
            || ctx.tensor_ops_status().is_available()
            || ctx
                .device
                .supportsFamily(objc2_metal::MTLGPUFamily::Apple10)
        {
            let tiny = MetalTensor::zeros_f32(&ctx, vec![1]).unwrap();
            let command = ctx.queue.commandBuffer().unwrap();
            let enc = KernelEncoder::begin(&command);
            crate::metal::dispatch_census_begin();
            assert!(!try_encode(&ctx, &enc, &tiny, &tiny, &tiny, 2560, 512, 512).unwrap());
            assert!(crate::metal::dispatch_census_take().is_empty());
            enc.end();
            command.commit();
            crate::metal::wait_completed(&command).unwrap();
            return;
        }
        for (k, n) in [(2560usize, 512usize), (2048, 256)] {
            let guarded = |v: &[f32], shape: Vec<u64>| {
                offset_tensor(&ctx, 16, bytemuck::cast_slice(v), 16, shape, GgmlType::F32)
            };
            let mut state = 0xf13b4e7a9cu64;
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state % 20001) as f32 / 10000. - 1.
            };
            let w: Vec<f32> = (0..k * n).map(|_| next() * 0.02).collect();
            let wt = guarded(&w, vec![k as u64, n as u64]);
            for m in [512usize, 1024, 2048] {
                let x: Vec<f32> = (0..k * m).map(|_| next() * 4.).collect();
                let xt = guarded(&x, vec![k as u64, m as u64]);
                let old = guarded(&vec![f32::NAN; n * m], vec![n as u64, m as u64]);
                let new = guarded(&vec![f32::NAN; n * m], vec![n as u64, m as u64]);
                let command = ctx.queue.commandBuffer().unwrap();
                let enc = KernelEncoder::begin(&command);
                if k == 2560 {
                    crate::metal::encode_mat_mat_f32_router_e8p32_strict(
                        &ctx, &enc, &wt, &xt, &old, k, n, m,
                    )
                    .unwrap();
                } else {
                    crate::metal_forward::encode_mat_mat_dispatch_without_fewrow(
                        &ctx, &enc, &wt, &xt, &old, k, n, m,
                    )
                    .unwrap();
                }
                crate::metal::dispatch_census_begin();
                assert!(try_encode(&ctx, &enc, &wt, &xt, &new, k, n, m).unwrap());
                let census = crate::metal::dispatch_census_take();
                assert_eq!(census.len(), 1);
                assert_eq!(census[0].kernel, "kernel_qwen4exp_small_f32_mma_k128_s4");
                assert_eq!(census[0].grid_width, (m / 32) as u64);
                assert_eq!(census[0].grid_height, (n / 8) as u64);
                enc.end();
                command.commit();
                crate::metal::wait_completed(&command).unwrap();
                let a = tensor_f32_at_offset(&old);
                let b = tensor_f32_at_offset(&new);
                assert!(a.iter().chain(&b).all(|v| v.is_finite()));
                let mut errors = [0f64; 2];
                for i in 0..256 {
                    let row = i * (m - 1) / 255;
                    let col = i * 7919 % n;
                    let expected = (0..k)
                        .map(|j| f64::from(w[col * k + j]) * f64::from(x[row * k + j]))
                        .sum::<f64>();
                    let actual = f64::from(b[row * n + col]);
                    assert!((actual - expected).abs() <= 3e-5 + 3e-5 * expected.abs());
                    errors[0] += (f64::from(a[row * n + col]) - expected).powi(2);
                    errors[1] += (actual - expected).powi(2);
                }
                assert!(errors[1] <= 2.25 * errors[0] + 1e-12);
                for t in [&wt, &xt, &old, &new] {
                    assert_offset_guards(t, 16, 16);
                }
                let command = ctx.queue.commandBuffer().unwrap();
                let enc = KernelEncoder::begin(&command);
                crate::metal::dispatch_census_begin();
                let bad_ms: &[usize] = if k == 2560 {
                    &[511, 513, 2049]
                } else {
                    &[1, 2049]
                };
                for &bad_m in bad_ms {
                    assert!(!try_encode(&ctx, &enc, &wt, &xt, &new, k, n, bad_m).unwrap());
                }
                let alias = xt.view_subrange(0, vec![n as u64, m as u64]);
                assert!(try_encode(&ctx, &enc, &wt, &xt, &alias, k, n, m).is_err());
                let short = new.view_subrange(0, vec![n as u64, (m - 1) as u64]);
                assert!(try_encode(&ctx, &enc, &wt, &xt, &short, k, n, m).is_err());
                assert!(crate::metal::dispatch_census_take().is_empty());
                enc.end();
                command.commit();
                crate::metal::wait_completed(&command).unwrap();
            }
        }
    }

    #[test]
    fn f32_mma_refuses_unqualified_views_and_aliases_before_dispatch() {
        let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
            return;
        };
        if !enabled() || ctx.tensor_ops_status().is_available() {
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
            (k, n, 511),
            (k, n, 513),
            (k, n, 2176),
            (k, 5, m),
            (k - 1, n, m),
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
    fn m4_gdn_controls_mma_matches_f64_with_partial_tiles_and_guards() {
        use crate::metal::test_support::*;
        let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
            return;
        };
        let apple10_or_tensor = ctx.tensor_ops_status().is_available()
            || ctx
                .device
                .supportsFamily(objc2_metal::MTLGPUFamily::Apple10);
        if !enabled() || !gdn_controls_enabled() || (apple10_or_tensor && !m5_enabled()) {
            let tiny = MetalTensor::zeros_f32(&ctx, vec![1]).unwrap();
            let cmd = ctx.queue.commandBuffer().unwrap();
            let enc = KernelEncoder::begin(&cmd);
            crate::metal::dispatch_census_begin();
            assert!(!try_encode(&ctx, &enc, &tiny, &tiny, &tiny, 2048, 32, 2045).unwrap());
            assert!(crate::metal::dispatch_census_take().is_empty());
            enc.end();
            cmd.commit();
            crate::metal::wait_completed(&cmd).unwrap();
            return;
        }
        let mut state = 0x91e7c34b2a5du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 20001) as f32 / 10000.0 - 1.0
        };
        for &(k, n, m) in &[
            (2048usize, 32usize, 512usize),
            (2048, 32, 513),
            (2048, 32, 1024),
            (2048, 32, 2045),
            (2048, 32, 2048),
            (1024, 16, 513),
        ] {
            if apple10_or_tensor && (k, n) != (2048, 32) {
                continue;
            }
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
                if m.is_multiple_of(32) {
                    "kernel_qwen4exp_small_f32_mma_k128_s4"
                } else {
                    "kernel_qwen4exp_small_f32_mma_k128_s4_tail"
                }
            );
            assert_eq!(census[0].grid_width, m.div_ceil(32) as u64);
            assert_eq!(census[0].grid_height, (n / 8) as u64);
            enc.end();
            cmd.commit();
            crate::metal::wait_completed(&cmd).unwrap();
            let a = tensor_f32_at_offset(&old);
            let b = tensor_f32_at_offset(&new);
            assert!(a.iter().chain(&b).all(|v| v.is_finite()));
            let mut errors = [0.0f64; 2];
            for row in (m - 32..m).chain((0..64).map(|i| i * (m - 1) / 63)) {
                for col in [0, n / 2, n - 1] {
                    let expected = (0..k)
                        .map(|j| f64::from(w[col * k + j]) * f64::from(x[row * k + j]))
                        .sum::<f64>();
                    let actual = f64::from(b[row * n + col]);
                    assert!(
                        (actual - expected).abs() <= 3e-5 + 3e-5 * expected.abs(),
                        "K{k} N{n} M{m} row {row} col {col}: {actual} vs {expected}"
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
        // Flash-Next (2560, 48) ragged rows remain refused; rollback and guards reject before dispatch.
        let (k, n, m) = (2048usize, 32usize, 513usize);
        let w = MetalTensor::zeros_f32(&ctx, vec![k as u64, n as u64]).unwrap();
        let x = MetalTensor::zeros_f32(&ctx, vec![k as u64, m as u64]).unwrap();
        let y = MetalTensor::zeros_f32(&ctx, vec![n as u64, m as u64]).unwrap();
        let cmd = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&cmd);
        crate::metal::dispatch_census_begin();
        for (bk, bn, bm) in [
            (2560, 48, 513),
            (2560, 48, 2045),
            (k, n, 1),
            (k, n, 2049),
            (k, 33, m),
            (k, 72, m),
            (k - 1, n, m),
        ] {
            assert!(!try_encode(&ctx, &enc, &w, &x, &y, bk, bn, bm).unwrap());
        }
        without_gdn_controls_mma(|| {
            assert!(!try_encode(&ctx, &enc, &w, &x, &y, k, n, m).unwrap());
            assert!(!try_encode(&ctx, &enc, &w, &x, &y, k, n, 512).unwrap());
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
    }

    #[test]
    fn m4_hc_inject_tail_mma_matches_f64_with_guards() {
        use crate::metal::test_support::*;
        let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
            return;
        };
        let apple10_or_tensor = ctx.tensor_ops_status().is_available()
            || ctx
                .device
                .supportsFamily(objc2_metal::MTLGPUFamily::Apple10);
        if !enabled() || !hc_inject_tail_enabled() || (apple10_or_tensor && !m5_enabled()) {
            let tiny = MetalTensor::zeros_f32(&ctx, vec![1]).unwrap();
            let cmd = ctx.queue.commandBuffer().unwrap();
            let enc = KernelEncoder::begin(&cmd);
            crate::metal::dispatch_census_begin();
            assert!(!try_encode(&ctx, &enc, &tiny, &tiny, &tiny, 8192, 4, 2045).unwrap());
            assert!(crate::metal::dispatch_census_take().is_empty());
            enc.end();
            cmd.commit();
            crate::metal::wait_completed(&cmd).unwrap();
            return;
        }
        let mut state = 0x2468ace13579u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 20001) as f32 / 10000.0 - 1.0
        };
        let (k, n) = (8192usize, 4usize);
        let w: Vec<f32> = (0..k * n).map(|_| next() * 0.02).collect();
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
        for m in [513usize, 544, 1827, 2045, 2047] {
            let x: Vec<f32> = (0..k * m).map(|_| next() * 4.0).collect();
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
                if m.is_multiple_of(32) {
                    "kernel_qwen4exp_small_f32_mma_k128_s4"
                } else {
                    "kernel_qwen4exp_small_f32_mma_k128_s4_tail"
                }
            );
            assert_eq!(census[0].grid_width, m.div_ceil(32) as u64);
            assert_eq!(census[0].grid_height, 1);
            enc.end();
            cmd.commit();
            crate::metal::wait_completed(&cmd).unwrap();
            let a = tensor_f32_at_offset(&old);
            let b = tensor_f32_at_offset(&new);
            assert!(a.iter().chain(&b).all(|v| v.is_finite()));
            for row in (m - 32..m).chain((0..64).map(|i| i * (m - 1) / 63)) {
                for col in 0..n {
                    let expected = (0..k)
                        .map(|j| f64::from(w[col * k + j]) * f64::from(x[row * k + j]))
                        .sum::<f64>();
                    let actual = f64::from(b[row * n + col]);
                    assert!(
                        (actual - expected).abs() <= 3e-5 + 3e-5 * expected.abs(),
                        "HC tail M{m} row {row} col {col}: {actual} vs {expected}"
                    );
                }
            }
            for t in [&wt, &xt, &old, &new] {
                assert_offset_guards(t, 16, 16);
            }
        }
        // Flash-Next (10240, 4) ragged rows stay refused; rollback restores scalar on ragged rows.
        let m = 2045usize;
        let x = MetalTensor::zeros_f32(&ctx, vec![k as u64, m as u64]).unwrap();
        let y = MetalTensor::zeros_f32(&ctx, vec![n as u64, m as u64]).unwrap();
        let cmd = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&cmd);
        crate::metal::dispatch_census_begin();
        for (bk, bn, bm) in [(10240, 4, 513), (10240, 4, 2045), (k, 4, 1), (k, 4, 2049)] {
            assert!(!try_encode(&ctx, &enc, &wt, &x, &y, bk, bn, bm).unwrap());
        }
        without_hc_inject_tail(|| {
            assert!(!try_encode(&ctx, &enc, &wt, &x, &y, k, n, m).unwrap());
        });
        assert!(crate::metal::dispatch_census_take().is_empty());
        enc.end();
        cmd.commit();
        crate::metal::wait_completed(&cmd).unwrap();
    }

    #[test]
    fn m4_router_tail_mma_matches_f64_with_guards() {
        use crate::metal::test_support::*;
        let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
            return;
        };
        let apple10_or_tensor = ctx.tensor_ops_status().is_available()
            || ctx
                .device
                .supportsFamily(objc2_metal::MTLGPUFamily::Apple10);
        if !router_enabled() || !router_tail_enabled() || (apple10_or_tensor && !m5_enabled()) {
            let tiny = MetalTensor::zeros_f32(&ctx, vec![1]).unwrap();
            let cmd = ctx.queue.commandBuffer().unwrap();
            let enc = KernelEncoder::begin(&cmd);
            crate::metal::dispatch_census_begin();
            assert!(!try_encode(&ctx, &enc, &tiny, &tiny, &tiny, 2048, 256, 2045).unwrap());
            assert!(crate::metal::dispatch_census_take().is_empty());
            enc.end();
            cmd.commit();
            crate::metal::wait_completed(&cmd).unwrap();
            return;
        }
        let mut state = 0x3579bdf02468u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 20001) as f32 / 10000.0 - 1.0
        };
        let (k, n) = (2048usize, 256usize);
        let w: Vec<f32> = (0..k * n).map(|_| next() * 0.02).collect();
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
        for m in [513usize, 544, 1021, 1827, 2045, 2047] {
            let x: Vec<f32> = (0..k * m).map(|_| next() * 4.0).collect();
            let xt = guarded(&x, vec![k as u64, m as u64]);
            let old = guarded(&vec![f32::NAN; n * m], vec![n as u64, m as u64]);
            let new = guarded(&vec![f32::NAN; n * m], vec![n as u64, m as u64]);
            let cmd = ctx.queue.commandBuffer().unwrap();
            let enc = KernelEncoder::begin(&cmd);
            crate::metal_forward::encode_mat_mat_dispatch_without_fewrow(
                &ctx, &enc, &wt, &xt, &old, k, n, m,
            )
            .unwrap();
            crate::metal::dispatch_census_begin();
            assert!(try_encode(&ctx, &enc, &wt, &xt, &new, k, n, m).unwrap());
            let census = crate::metal::dispatch_census_take();
            assert_eq!(census.len(), 1);
            assert_eq!(
                census[0].kernel,
                if m.is_multiple_of(32) {
                    "kernel_qwen4exp_small_f32_mma_k128_s4"
                } else {
                    "kernel_qwen4exp_small_f32_mma_k128_s4_tail"
                }
            );
            assert_eq!(census[0].grid_width, m.div_ceil(32) as u64);
            assert_eq!(census[0].grid_height, (n / 8) as u64);
            enc.end();
            cmd.commit();
            crate::metal::wait_completed(&cmd).unwrap();
            let a = tensor_f32_at_offset(&old);
            let b = tensor_f32_at_offset(&new);
            assert!(a.iter().chain(&b).all(|v| v.is_finite()));
            let mut errors = [0.0f64; 2];
            for row in (m - 32..m).chain((0..64).map(|i| i * (m - 1) / 63)) {
                for col in [0usize, 17, 127, 255] {
                    let expected = (0..k)
                        .map(|j| f64::from(w[col * k + j]) * f64::from(x[row * k + j]))
                        .sum::<f64>();
                    let actual = f64::from(b[row * n + col]);
                    assert!(
                        (actual - expected).abs() <= 3e-5 + 3e-5 * expected.abs(),
                        "router tail M{m} row {row} col {col}: {actual} vs {expected}"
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
        // Flash-Next (2560, 512) ragged rows stay refused; rollback restores generic on ragged rows.
        let m = 2045usize;
        let x = MetalTensor::zeros_f32(&ctx, vec![k as u64, m as u64]).unwrap();
        let y = MetalTensor::zeros_f32(&ctx, vec![n as u64, m as u64]).unwrap();
        let cmd = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&cmd);
        crate::metal::dispatch_census_begin();
        for (bk, bn, bm) in [
            (2560, 512, 527),
            (2560, 512, 2045),
            (2560, 512, 300),
            (k, n, 1),
            (k, n, 2049),
        ] {
            assert!(!try_encode(&ctx, &enc, &wt, &x, &y, bk, bn, bm).unwrap());
        }
        without_router_tail(|| {
            assert!(!try_encode(&ctx, &enc, &wt, &x, &y, k, n, m).unwrap());
            assert!(!try_encode(&ctx, &enc, &wt, &x, &y, k, n, 544).unwrap());
        });
        without_router_mma(|| {
            assert!(!try_encode(&ctx, &enc, &wt, &x, &y, k, n, m).unwrap());
            assert!(!try_encode(&ctx, &enc, &wt, &x, &y, k, n, 512).unwrap());
        });
        assert!(crate::metal::dispatch_census_take().is_empty());
        enc.end();
        cmd.commit();
        crate::metal::wait_completed(&cmd).unwrap();
    }

    #[test]
    fn m4_small_rows_mma_is_bitwise_the_scalar_ordered_generic_tile() {
        use crate::metal::test_support::*;
        let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
            return;
        };
        let apple10_or_tensor = ctx.tensor_ops_status().is_available()
            || ctx
                .device
                .supportsFamily(objc2_metal::MTLGPUFamily::Apple10);
        if !enabled() || !small_rows_enabled() || (apple10_or_tensor && !m5_enabled()) {
            let tiny = MetalTensor::zeros_f32(&ctx, vec![1]).unwrap();
            let cmd = ctx.queue.commandBuffer().unwrap();
            let enc = KernelEncoder::begin(&cmd);
            crate::metal::dispatch_census_begin();
            assert!(!try_encode(&ctx, &enc, &tiny, &tiny, &tiny, 8192, 4, 5).unwrap());
            assert!(crate::metal::dispatch_census_take().is_empty());
            enc.end();
            cmd.commit();
            crate::metal::wait_completed(&cmd).unwrap();
            return;
        }
        let mut state = 0x51a11_70e5_c0ffeeu64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 20001) as f32 / 10000.0 - 1.0
        };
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
        // HC injection, GDN controls and the router of the M4 Qwen4 geometry.
        for (k, n) in [(8192usize, 4usize), (2048, 32), (2048, 256)] {
            let w: Vec<f32> = (0..k * n).map(|_| next() * 0.02).collect();
            let wt = guarded(&w, vec![k as u64, n as u64]);
            for m in [
                2usize, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 23, 31, 32, 33, 40, 63, 64, 65, 97, 127,
                128, 129, 255, 256, 257, 300, 384, 500, 511,
            ] {
                let x: Vec<f32> = (0..k * m).map(|_| next() * 4.0).collect();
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
                    if m < 8 {
                        "kernel_qwen4exp_small_f32_mma_k128_s4_rows_tiny"
                    } else {
                        "kernel_qwen4exp_small_f32_mma_k128_s4_rows"
                    },
                    "K{k} N{n} M{m}"
                );
                enc.end();
                cmd.commit();
                crate::metal::wait_completed(&cmd).unwrap();
                let a = tensor_f32_at_offset(&old);
                let b = tensor_f32_at_offset(&new);
                assert_eq!(a.len(), n * m);
                assert!(a.iter().chain(&b).all(|v| v.is_finite()));
                let mismatches = a
                    .iter()
                    .zip(&b)
                    .filter(|(l, r)| l.to_bits() != r.to_bits())
                    .count();
                assert_eq!(
                    mismatches, 0,
                    "K{k} N{n} M{m}: {mismatches} differing outputs"
                );
                for t in [&wt, &xt, &old, &new] {
                    assert_offset_guards(t, 16, 16);
                }
            }
        }
        // Refused: one row, the excluded Flash-Next shapes, and the rollback.
        let (k, n) = (8192usize, 4usize);
        let w = MetalTensor::zeros_f32(&ctx, vec![k as u64, n as u64]).unwrap();
        let x = MetalTensor::zeros_f32(&ctx, vec![k as u64, 64]).unwrap();
        let y = MetalTensor::zeros_f32(&ctx, vec![n as u64, 64]).unwrap();
        let cmd = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&cmd);
        crate::metal::dispatch_census_begin();
        for (bk, bn, bm) in [(k, n, 1), (10240, 4, 64), (2560, 512, 64), (2560, 48, 64)] {
            assert!(!try_encode(&ctx, &enc, &w, &x, &y, bk, bn, bm).unwrap());
        }
        without_small_rows(|| {
            assert!(!try_encode(&ctx, &enc, &w, &x, &y, k, n, 64).unwrap());
        });
        assert!(crate::metal::dispatch_census_take().is_empty());
        enc.end();
        cmd.commit();
        crate::metal::wait_completed(&cmd).unwrap();
    }
}
