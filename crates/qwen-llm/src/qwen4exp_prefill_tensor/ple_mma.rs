//! Full-F32 PLE activation projection for the non-tensor device path.
use crate::{
    metal::{KernelEncoder, MetalContext, MetalTensor},
    metal_forward::MfError,
    tensor::GgmlType,
};
use objc2_metal::MTLDevice;

crate::env_flag!(
    /// Qwen4 packed PLE BF16 projections on non-tensor, pre-Apple10 devices: full-F32 SIMD matrix operations for K128-aligned weights and 512..2048 input rows, including partial tiles. BF16 weights widen exactly; activations and accumulations remain F32. Set 0 for the original BF16/F32 matmul.
    default_on enabled,
    "QWEN_FN_M4_PLE_F32_MMA"
);

crate::env_flag!(
    /// Default-on Qwen4 packed PLE BF16 projections (K=2048) on Apple10 / tensor-capable GPUs: full-F32 SIMD matrix operations for 512..2048 input rows, including partial tiles. BF16 weights widen exactly; activations and accumulations remain F32 (bitwise identical on v3/v4). Flash-Next and M4 untouched. Set 0 for incumbent BF16/F32 matmul on M5; QWEN_FN_M4_PLE_F32_MMA=0 retains priority.
    default_on m5_flag,
    "QWEN_FN_M5_PLE_MMA"
);

#[cfg(test)]
thread_local! {
    static DISABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static M5_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_m5_override<R>(value: bool, work: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            M5_OVERRIDE.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(M5_OVERRIDE.with(|s| s.replace(Some(value))));
    work()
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
pub(crate) fn without_mma<R>(work: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            DISABLED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(DISABLED.with(|s| s.replace(true)));
    work()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_encode(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    weight: &MetalTensor,
    input: &MetalTensor,
    output: &MetalTensor,
    k: usize,
    n: usize,
    m: usize,
) -> Result<bool, MfError> {
    #[cfg(test)]
    if DISABLED.with(|s| s.get()) {
        return Ok(false);
    }
    let m5_blocked = is_apple10_or_tensor(ctx) && (!m5_enabled() || k != 2048);
    if !enabled()
        || m5_blocked
        || weight.dtype != GgmlType::BF16
        || k == 0
        || !k.is_multiple_of(128)
        || n == 0
        || !(512..=2048).contains(&m)
        || [weight, input, output]
            .iter()
            .any(|t| !t.offset.is_multiple_of(16))
    {
        return Ok(false);
    }
    super::small_f32_mma::try_encode_pipeline(
        ctx,
        enc,
        weight,
        input,
        output,
        k,
        n,
        m,
        super::small_f32_mma::WeightStorage::Bf16,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::test_support::*;
    use objc2_metal::{MTLCommandBuffer, MTLCommandQueue};

    #[test]
    fn m4_ple_mma_preserves_f32_and_partial_tiles() {
        let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
            return;
        };
        if !enabled() {
            return;
        }
        with_m5_override(true, || {
            let k = 2048usize;
            let mut state = 0xf86c5d4b123u64;
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state % 20001) as f32 / 10000. - 1.
            };
            for (n, m) in [(8192usize, 513usize), (2048, 2045), (2048, 2048)] {
                let w: Vec<half::bf16> = (0..k * n)
                    .map(|_| half::bf16::from_f32(next() * 0.02))
                    .collect();
                let x: Vec<f32> = (0..k * m).map(|_| next() * 4.).collect();
                let wt = offset_tensor(
                    &ctx,
                    16,
                    bytemuck::cast_slice(&w),
                    16,
                    vec![k as u64, n as u64],
                    GgmlType::BF16,
                );
                let xt = offset_tensor(
                    &ctx,
                    16,
                    bytemuck::cast_slice(&x),
                    16,
                    vec![k as u64, m as u64],
                    GgmlType::F32,
                );
                let out = || {
                    offset_tensor(
                        &ctx,
                        16,
                        bytemuck::cast_slice(&vec![f32::NAN; n * m]),
                        16,
                        vec![n as u64, m as u64],
                        GgmlType::F32,
                    )
                };
                let old = out();
                let new = out();
                let cmd = ctx.queue.commandBuffer().unwrap();
                let enc = KernelEncoder::begin(&cmd);
                crate::metal::encode_mat_mat_bf16_f32(&ctx, &enc, &wt, &xt, &old, k, n, m).unwrap();
                crate::metal::dispatch_census_begin();
                assert!(try_encode(&ctx, &enc, &wt, &xt, &new, k, n, m).unwrap());
                let census = crate::metal::dispatch_census_take();
                assert_eq!(census.len(), 1);
                assert_eq!(census[0].kernel, "kernel_qwen4exp_qsa_index_bf16_f32_mma");
                assert_eq!(census[0].grid_width, m.div_ceil(32) as u64);
                assert_eq!(census[0].grid_height, (n / 8) as u64);
                enc.end();
                cmd.commit();
                crate::metal::wait_completed(&cmd).unwrap();
                let a = tensor_f32_at_offset(&old);
                let b = tensor_f32_at_offset(&new);
                assert!(a.iter().chain(&b).all(|v| v.is_finite()));
                let mut errors = [0f64; 2];
                for row in (m - 32..m).chain((0..64).map(|i| i * (m - 1) / 63)) {
                    for col in [0, n / 2, n - 1] {
                        let r = (0..k)
                            .map(|j| f64::from(w[col * k + j].to_f32()) * f64::from(x[row * k + j]))
                            .sum::<f64>();
                        let v = f64::from(b[row * n + col]);
                        assert!((v - r).abs() <= 3e-5 + 3e-5 * r.abs());
                        errors[0] += (f64::from(a[row * n + col]) - r).powi(2);
                        errors[1] += (v - r).powi(2);
                    }
                }
                assert!(errors[1] <= 2.25 * errors[0] + 1e-12);
                for t in [&wt, &xt, &old, &new] {
                    assert_offset_guards(t, 16, 16);
                }
                let cmd = ctx.queue.commandBuffer().unwrap();
                let enc = KernelEncoder::begin(&cmd);
                crate::metal::dispatch_census_begin();
                for (bk, bn, bm) in [(k, n, 511), (k, n, 2049), (k - 1, n, m), (k, 0, m)] {
                    assert!(!try_encode(&ctx, &enc, &wt, &xt, &new, bk, bn, bm).unwrap());
                }
                let alias = xt.view_subrange(0, vec![k as u64, m as u64]);
                assert!(try_encode(&ctx, &enc, &wt, &xt, &alias, k, k, m).is_err());
                assert!(crate::metal::dispatch_census_take().is_empty());
                enc.end();
                cmd.commit();
                crate::metal::wait_completed(&cmd).unwrap();
            }
        });
    }
}
