use super::*;

crate::env_flag!(
    /// Flash-Next BF16 HC decode at branches4/H2560/rank320: fuse down projection with SiLU and prepare F32 injection before the block when its incumbent uses 1024 lanes. Reuses existing buffers and row/reduction order. Set 0 for the incumbent; unsupported PSOs/alignments retain it. Default on; this also respects QWEN_MAT_VEC_BF16_TG=0.
    default_on enabled,
    "QWEN_FN_HC_READ_FUSED"
);

crate::env_flag!(
    /// Qwen4 Q8_0 HC decode at branches4/H2048/rank256: fuse Q8_0 down projection with SiLU (1 row/TG, exact LCPP split-K and SIMD reductions) and prepare F32 injection before the block when its incumbent uses 1024 lanes, unlocking the existing causal FFN-epilogue and copy+inject folds. Default on; set 0 for the incumbent; QWEN_MATVEC_Q8_0_LCPP=0 and QWEN_FN_HC_WIDE=0 retain priority.
    default_on qwen4_flag,
    "QWEN_FN_QWEN4_HC_READ_FUSED"
);

crate::env_flag!(
    /// Vectorized packed_ushort4/float4 Q8_0 HC down(+inject) and up-mix kernels for Qwen4 (branches4/H2048/rank256) on Apple10 / tensor-capable GPUs. Exact incumbent F32 dot, SIMD reduction, and epilogue order (bitwise identical); M4 and Flash-Next untouched. Set 0 for incumbent scalar-load HC kernels; QWEN_FN_QWEN4_HC_READ_FUSED=0 and QWEN_FN_QWEN4_HC_UP_MIX=0 retain priority.
    default_on vec_m5_flag,
    "QWEN_FN_QWEN4_HC_VEC_M5"
);

#[cfg(test)]
thread_local! {
    static QWEN4_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static QWEN4_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static VEC_M5_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_vec_m5_override<R>(value: bool, work: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            VEC_M5_OVERRIDE.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(VEC_M5_OVERRIDE.with(|s| s.replace(Some(value))));
    work()
}

pub(super) fn is_m5_tier(ctx: &MetalContext) -> bool {
    ctx.device
        .supportsFamily(objc2_metal::MTLGPUFamily::Apple10)
        || ctx.tensor_ops_status().is_available()
}

pub(super) fn vec_m5_enabled() -> bool {
    let flag = vec_m5_flag();
    #[cfg(test)]
    let flag = VEC_M5_OVERRIDE.with(|s| s.get().unwrap_or(flag));
    flag
}

#[cfg(test)]
pub(crate) fn with_qwen4_override<R>(value: bool, work: impl FnOnce() -> R) -> (R, usize) {
    struct Restore(Option<bool>, usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            QWEN4_OVERRIDE.with(|s| s.set(self.0));
            QWEN4_COUNT.with(|s| s.set(self.1));
        }
    }
    let _restore = Restore(
        QWEN4_OVERRIDE.with(|s| s.replace(Some(value))),
        QWEN4_COUNT.with(|s| s.replace(0)),
    );
    let result = work();
    (result, QWEN4_COUNT.with(|s| s.get()))
}

pub(super) fn qwen4_enabled() -> bool {
    let flag = qwen4_flag();
    #[cfg(test)]
    let flag = QWEN4_OVERRIDE.with(|s| s.get().unwrap_or(flag));
    flag
}

pub(super) fn route_enabled() -> bool {
    enabled()
}

const DOWN: &str = "kernel_qwen4exp_hc_down_silu_bf16";
pub(super) fn incumbent_tg_enabled() -> bool {
    static TG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TG.get_or_init(|| std::env::var("QWEN_MAT_VEC_BF16_TG").as_deref() != Ok("0"))
}

const INJECT: &str = "kernel_qwen4exp_hc_down_silu_inject_bf16";
const Q8_DOWN: &str = "kernel_qwen4exp_hc_down_silu_q8_k8192";
const Q8_INJECT: &str = "kernel_qwen4exp_hc_down_silu_inject_q8_k8192";
const Q8_DOWN_M5: &str = "kernel_qwen4exp_hc_down_silu_q8_k8192_m5";
const Q8_INJECT_M5: &str = "kernel_qwen4exp_hc_down_silu_inject_q8_k8192_m5";

// All tensor/device/disjointness checks precede this private encoder in the
// parent HC contract. None means incumbent; Some(true) also prepared injection.
pub(super) fn try_encode(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    down: &MetalTensor,
    inject: Option<&MetalTensor>,
    scratch: &GatedResidualMetalScratch,
) -> Result<Option<bool>, MetalError> {
    let geometry = (scratch.branch_count, scratch.hidden_size, scratch.low_rank);
    let (down_kernel, inject_kernel, down_groups, is_qwen4) = match (geometry, down.dtype) {
        ((4, 2560, 320), GgmlType::BF16)
            if enabled()
                && incumbent_tg_enabled()
                && down.offset.is_multiple_of(16)
                && scratch.normalized.offset.is_multiple_of(16) =>
        {
            (DOWN, INJECT, 320usize, false)
        }
        ((4, 2048, 256), GgmlType::Q8_0)
            if qwen4_enabled()
                && crate::metal::mat_vec_q8_0_lcpp_enabled()
                && down.offset.is_multiple_of(2) =>
        {
            if is_m5_tier(ctx) && vec_m5_enabled() && scratch.normalized.offset.is_multiple_of(16) {
                (Q8_DOWN_M5, Q8_INJECT_M5, 256usize, true)
            } else {
                (Q8_DOWN, Q8_INJECT, 256usize, true)
            }
        }
        _ => return Ok(None),
    };
    let prepared = inject.is_some_and(|w| w.dtype == GgmlType::F32)
        && hc_combine_wide()
        && ctx
            .pipeline("kernel_qwen4exp_hc_combine_f32")?
            .maxTotalThreadsPerThreadgroup()
            >= 1024;
    let pipeline = match ctx.pipeline(if prepared { inject_kernel } else { down_kernel }) {
        Ok(p)
            if p.threadExecutionWidth() == 32
                && p.maxTotalThreadsPerThreadgroup() >= 128
                && p.staticThreadgroupMemoryLength() <= ctx.device.maxThreadgroupMemoryLength() =>
        {
            p
        }
        Ok(_) | Err(MetalError::NoFunction(_) | MetalError::Pipeline(_, _)) => return Ok(None),
        Err(e) => return Err(e),
    };
    enc.set_pipeline(&pipeline);
    enc.set_tensor(0, down);
    enc.set_tensor(1, &scratch.normalized);
    enc.set_tensor(2, &scratch.low);
    if prepared {
        enc.set_tensor(3, inject.unwrap());
        enc.set_tensor(4, &scratch.injection);
    }
    enc.set_threadgroup_memory(0, 0);
    enc.dispatch(
        MTLSize {
            width: if prepared {
                down_groups + scratch.branch_count
            } else {
                down_groups
            },
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    #[cfg(test)]
    if is_qwen4 {
        QWEN4_COUNT.with(|s| s.set(s.get() + 1));
    }
    let _ = is_qwen4;
    Ok(Some(prepared))
}

#[cfg(test)]
#[path = "qwen4exp_hc_read/tests.rs"]
mod tests;
