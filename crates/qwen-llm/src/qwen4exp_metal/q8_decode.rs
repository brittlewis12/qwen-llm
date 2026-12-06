//! Exact-order Qwen4 singleton Q8_0 projection dispatch on the SIMD tier.
//! Other family callers, batched projection policies and the shared Q8
//! dispatcher remain unchanged.
use super::*;

crate::env_flag!(
    /// Qwen4 singleton Q8_0 projections on pre-Apple10 SIMD devices: exact LCPP row tiling (including packing the unused short-K stripes with independent rows). Retains the same F32 lane-local dots and both SIMD reductions, with no new buffers. Set 0 for the original LCPP grid; QWEN_MATVEC_Q8_0_LCPP=0 retains priority.
    default_on enabled,
    "QWEN_FN_Q8_0_EXACT_TILES"
);

crate::env_flag!(
    /// Qwen4 singleton Q8_0 projections on Apple10 / tensor-capable devices: exact LCPP row tiling (R4/G1, R4/G2, R4/G4). Retains the same F32 lane-local dots and both SIMD reductions, with no new buffers. Set 0 for the original LCPP grid; QWEN_FN_Q8_0_EXACT_TILES=0 and QWEN_MATVEC_Q8_0_LCPP=0 retain priority.
    default_off m5_enabled,
    "QWEN_FN_Q8_0_EXACT_TILES_M5"
);

#[cfg(test)]
thread_local! {
    static OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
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
    let is_tensor_tier = ctx
        .device
        .supportsFamily(objc2_metal::MTLGPUFamily::Apple10)
        || ctx.tensor_ops_status().is_available();
    let active = enabled() && (!is_tensor_tier || m5_enabled());
    #[cfg(test)]
    let active = OVERRIDE.with(|s| s.get().unwrap_or(active));
    if active
        && qwen4_geometry
        && weight.dtype == GgmlType::Q8_0
        && crate::metal::mat_vec_q8_0_lcpp_enabled()
        && ctx.device.supportsFamily(objc2_metal::MTLGPUFamily::Apple7)
        && row_tile_qualified(k, n)
        && crate::metal::try_encode_mat_vec_q8_0_exact_tile(ctx, enc, weight, input, output, k, n)?
    {
        #[cfg(test)]
        COUNT.with(|s| s.set(s.get() + 1));
        return Ok(());
    }
    encode_mat_vec_dispatch(ctx, enc, weight, input, output, k, n)
}
