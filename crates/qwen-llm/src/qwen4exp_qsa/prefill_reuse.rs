use super::*;
use crate::metal::Pipeline;

#[cfg(test)]
mod tests;

crate::env_flag!(
    /// Allow ordinary Metal SIMD selected-QSA prefill paths on Apple-family-7+ devices without the tensor tier. Non-tensor value splitting starts at depth 32768; shallower value accumulation retains the incumbent. Default on; qualified M4 Max as well as existing M5 paths. Optional PSO width/thread/memory checks still gate each route; no tensor instructions or new buffers. Set 0 to restore the prior tensor-tier eligibility. Existing per-stage rollback flags remain effective.
    default_on simd_prefill_enabled,
    "QWEN_FN_SIMD_PREFILL_QSA"
);

pub(super) fn simd_available(ctx: &MetalContext) -> bool {
    ctx.tensor_ops_status().is_available()
        || (simd_prefill_enabled() && ctx.device.supportsFamily(objc2_metal::MTLGPUFamily::Apple7))
}

crate::env_flag!(
    /// Flash-Next exact packed QSA selector for N32 bands, K512 and >=8192 block capacity. Parallel stable scans replace serial compaction scans, and radix passes stop when the threshold bucket is fully selected. IDs, ties and error statuses are unchanged; no added GPU buffers or static threadgroup storage. Set 0 for the existing radix4 selector. Unsupported PSOs/devices use the incumbent.
    default_on compact_selector_enabled,
    "QWEN_FN_QSA_SELECTOR_COMPACT"
);

crate::env_flag!(
    /// Default-on singleton QSA top-512 selector on Apple9 GPUs and the tensor tier, using the existing exact radix-prefix and stable SIMD-compaction kernel. Same scores, IDs, ties, status, scratch and dispatch count. Packed callers retain their existing gates. Set 0 for the incumbent decode selector.
    default_on decode_selector_enabled,
    "QWEN_FN_QSA_DECODE_SELECT"
);

pub(super) fn decode_selector_shape(
    singleton: bool,
    capacity: usize,
    budget: usize,
    count: usize,
) -> bool {
    singleton && count == 1 && capacity > 512 && budget == 512
}

crate::env_flag!(
    /// Default-on M5 singleton QSA decode selector for 4096-32768 visible blocks (16K-128K context): each thread holds a contiguous 16- or 32-score chunk in registers across radix passes, using the fewest SIMD groups covering the row. Same radix-4 threshold, index-order compaction, IDs, ties, counts and statuses as QWEN_FN_QSA_DECODE_SELECT; one barrier per radix pass and one packed compaction scan. Shallower rows, where whole tokens measured no gain, and longer rows keep the existing selector. No added device buffers or dispatches. Set 0 for the existing decode selector; QWEN_FN_QSA_DECODE_SELECT=0 still restores radix4.
    default_on wide_decode_selector_enabled,
    "QWEN_FN_QSA_DECODE_SELECT_WIDE"
);

/// Research override for same-process paired arms: 0 follows the environment
/// and depth gate, 1 forces the existing decode selector, 2 forces the wide
/// selector at every depth.
#[cfg(feature = "perf-ablations")]
static WIDE_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(feature = "perf-ablations")]
pub fn diagnostic_wide_decode_selector(mode: u8) -> impl Drop {
    use std::sync::atomic::Ordering;
    assert!(mode <= 2);
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            WIDE_OVERRIDE.store(self.0, Ordering::SeqCst);
        }
    }
    Guard(WIDE_OVERRIDE.swap(mode, Ordering::SeqCst))
}

/// Fewest visible blocks (sequence length / 4) at which whole M5 tokens
/// measured faster with the wide selector; shallower rows keep the incumbent.
pub(super) const WIDE_SELECTOR_MIN_VISIBLE: usize = 4096;

fn wide_decode_selector_active(visible: usize) -> bool {
    #[cfg(feature = "perf-ablations")]
    match WIDE_OVERRIDE.load(std::sync::atomic::Ordering::SeqCst) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    visible >= WIDE_SELECTOR_MIN_VISIBLE && wide_decode_selector_enabled()
}

/// Keys per thread compiled for the wide selector, smallest first. Larger
/// register chunks measured slower on M5 at every row length they cover.
pub(super) const WIDE_SELECTOR_KEYS: [usize; 2] = [16, 32];
/// Keys per thread compiled for the M5 shallow selector (`512 <= visible < 4096`),
/// capped at 768 threads so `decode4` covers `512..=3072` (including 8K decode
/// with generation) and `decode8` covers `3073..4095` (<=512 threads) without
/// paying 1024-thread barrier overhead.
pub(super) const SHALLOW_SELECTOR_KEYS: [usize; 2] = [4, 8];
const WIDE_SELECTOR_MAX_THREADS: usize = 1024;
const SHALLOW_SELECTOR_MAX_THREADS: usize = 768;

crate::env_flag!(
    /// Default-on M5 (Apple10 / tensor tier) Qwen4 singleton QSA decode selector for shallow rows (512 <= visible < 4096 blocks, 2K-16K context): uses register-resident `decode4` (<=3072 blocks) or `decode8` (3073..4095 blocks) capped at 768 threads (<=24 simdgroups), leaving >=4096 blocks on the incumbent wide selector (`decode16`/`decode32`). Preserves exact radix-4 threshold, index-order compaction, ties, counts and statuses (bitwise equal) with no new buffers; M4 and Flash-Next untouched. Set 0 for incumbent `qsa_select_scan_f32`; `QWEN_FN_QSA_DECODE_SELECT=0` retains priority.
    default_on shallow_decode_selector_m5_enabled,
    "QWEN_FN_QSA_SELECT_SHALLOW_M5"
);

#[cfg(test)]
thread_local! {
    static SHALLOW_SELECTOR_M5_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_shallow_decode_selector_m5_override<R>(
    value: bool,
    work: impl FnOnce() -> R,
) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SHALLOW_SELECTOR_M5_OVERRIDE.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(SHALLOW_SELECTOR_M5_OVERRIDE.with(|s| s.replace(Some(value))));
    work()
}

fn shallow_decode_selector_m5_active() -> bool {
    let active = shallow_decode_selector_m5_enabled();
    #[cfg(test)]
    let active = SHALLOW_SELECTOR_M5_OVERRIDE.with(|s| s.get().unwrap_or(active));
    active
}

/// Fewest whole SIMD groups whose `keys`-key chunks cover `visible` blocks.
pub(super) fn wide_selector_threads(keys: usize, visible: usize) -> usize {
    visible.div_ceil(keys).div_ceil(32).max(1) * 32
}

/// Pipeline and width whose `keys * width` covers `visible` blocks.
pub(super) fn wide_selector_for(
    ctx: &MetalContext,
    visible: usize,
) -> Result<Option<(Pipeline, usize)>, MetalError> {
    wide_selector_for_keys(ctx, visible, &WIDE_SELECTOR_KEYS, WIDE_SELECTOR_MAX_THREADS)
}

fn wide_selector_for_keys(
    ctx: &MetalContext,
    visible: usize,
    key_choices: &[usize],
    max_threads: usize,
) -> Result<Option<(Pipeline, usize)>, MetalError> {
    for &keys in key_choices {
        let threads = wide_selector_threads(keys, visible);
        if threads > max_threads {
            continue;
        }
        let name = format!("kernel_qwen4exp_qsa_select_decode{keys}_f32");
        let pso = match ctx.pipeline(&name) {
            Ok(p) => p,
            Err(MetalError::NoFunction(_) | MetalError::Pipeline(_, _)) => return Ok(None),
            Err(e) => return Err(e),
        };
        if pso.threadExecutionWidth() == 32
            && threads <= pso.maxTotalThreadsPerThreadgroup()
            && pso.staticThreadgroupMemoryLength() <= ctx.device.maxThreadgroupMemoryLength()
        {
            return Ok(Some((pso, threads)));
        }
    }
    Ok(None)
}

pub(super) fn wide_decode_selector(
    ctx: &MetalContext,
    capacity: usize,
    budget: usize,
    visible: usize,
    qwen4_geometry: bool,
) -> Result<Option<(Pipeline, usize)>, MetalError> {
    if !decode_selector_shape(true, capacity, budget, 1)
        || !ctx.tensor_ops_status().is_available()
        || !decode_selector_enabled()
    {
        return Ok(None);
    }
    if qwen4_geometry
        && (512..WIDE_SELECTOR_MIN_VISIBLE).contains(&visible)
        && shallow_decode_selector_m5_active()
    {
        return wide_selector_for_keys(
            ctx,
            visible,
            &SHALLOW_SELECTOR_KEYS,
            SHALLOW_SELECTOR_MAX_THREADS,
        );
    }
    if !wide_decode_selector_active(visible) {
        return Ok(None);
    }
    wide_selector_for(ctx, visible)
}

crate::env_flag!(
    /// Flash-Next selected QSA logits at N32 and depth >=32768: reuse original F32 query vectors across eight selected keys, preserving the incumbent dimension and SIMD reduction order. No operand narrowing or new device buffers. Set 0 for the incumbent.
    default_on logits_reuse_enabled,
    "QWEN_FN_QSA_LOGITS_REUSE"
);

crate::env_flag!(
    /// Flash-Next selected QSA value at N32: depth >=32768 on qualified SIMD devices; the tensor tier also includes shallower selected bands with QWEN_FN_QSA_SHALLOW_VALUE_VECTOR. Explicit F32 vector accumulators with the existing eight-way split and slot/reduction order. Original F32 masses and F16 values; no added GPU buffers. Set 0 for the existing split8 kernel on the tensor tier, or chronological GQA12 on SIMD devices.
    default_on value_vector_enabled,
    "QWEN_FN_QSA_VALUE_VECTOR"
);

fn optional(
    ctx: &MetalContext,
    name: &str,
    threads: usize,
    dynamic: usize,
) -> Result<Option<Pipeline>, MetalError> {
    match ctx.pipeline(name) {
        Ok(p)
            if p.threadExecutionWidth() == 32
                && p.maxTotalThreadsPerThreadgroup() >= threads
                && p.staticThreadgroupMemoryLength()
                    .checked_add(dynamic)
                    .is_some_and(|v| v <= ctx.device.maxThreadgroupMemoryLength()) =>
        {
            Ok(Some(p))
        }
        Ok(_) | Err(MetalError::NoFunction(_) | MetalError::Pipeline(_, _)) => Ok(None),
        Err(e) => Err(e),
    }
}

pub(super) fn selector_pipeline(
    ctx: &MetalContext,
    capacity: usize,
    budget: usize,
    count: usize,
    threads: usize,
    singleton: bool,
) -> Result<Option<Pipeline>, MetalError> {
    let decode = decode_selector_shape(singleton, capacity, budget, count)
        && decode_price_mode() != 4
        && (ctx.tensor_ops_status().is_available()
            || ctx.device.supportsFamily(objc2_metal::MTLGPUFamily::Apple9)
            || decode_price_mode() == 2)
        && decode_selector_enabled();
    let packed = !singleton
        && compact_selector_enabled()
        && simd_available(ctx)
        && count == 32
        && capacity >= 8192
        && budget == 512;
    if !decode && !packed {
        return Ok(None);
    }
    optional(
        ctx,
        "kernel_qwen4exp_qsa_select_scan_f32",
        threads,
        threads * 8,
    )
}

pub(super) fn logits_pipeline(
    ctx: &MetalContext,
    g: QwenSparseAttentionMetalGeometry,
    start: usize,
    count: usize,
) -> Result<Option<Pipeline>, MetalError> {
    if !logits_reuse_enabled()
        || !simd_available(ctx)
        || !selected_value::geometry_qualified(g)
        || count != 32
        || start < 32768
    {
        return Ok(None);
    }
    optional(
        ctx,
        "kernel_qwen4exp_qsa_logits_reuse4_f32",
        PACKED_ATTENTION_THREADS,
        0,
    )
}

pub(super) fn value_pipeline(ctx: &MetalContext) -> Result<Option<Pipeline>, MetalError> {
    if !value_vector_enabled() || !simd_available(ctx) {
        return Ok(None);
    }
    optional(ctx, "kernel_qwen4exp_qsa_selected_value_vec8_f32", 256, 0)
}
