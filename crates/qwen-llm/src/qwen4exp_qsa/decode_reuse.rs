use super::*;
crate::env_flag!(
    /// Flash-Next Q24/KV2/D256 decode logits at >=256 keys: reuse four F32 query heads across eight keys per SIMD. Same dimension/FMA/SIMD sum order and scalar invalid-ID/padding behavior, F16 cache, no new buffers. Default on; set 0 for the one-head decoder. Unsupported PSOs keep the incumbent.
    default_on enabled,
    "QWEN_FN_DECODE_QSA_REUSE"
);

crate::env_flag!(
    /// Qwen4 singleton Q16/KV2/D256 QSA decode logits reuse on the M5 tensor-capable tier; same F32 query/F16 key dot and SIMD reduction. Set 0 for incumbent; QWEN_FN_DECODE_QSA_REUSE=0 retains priority.
    default_off m5_q16_flag,
    "QWEN_FN_QSA_LOGITS_REUSE_Q16_M5"
);

#[cfg(test)]
thread_local! {
    static M5_Q16_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_m5_q16_override<R>(value: bool, work: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            M5_Q16_OVERRIDE.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(M5_Q16_OVERRIDE.with(|s| s.replace(Some(value))));
    work()
}

fn m5_q16_enabled() -> bool {
    let flag = m5_q16_flag();
    #[cfg(test)]
    let flag = M5_Q16_OVERRIDE.with(|s| s.get().unwrap_or(flag));
    flag
}

pub(super) fn batch_enabled() -> bool {
    enabled()
}
pub(super) fn try_encode(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    w: &QwenSparseAttentionMetalWorkspace,
    ids: usize,
    singleton: bool,
) -> Result<bool, MetalError> {
    let g = w.geometry;
    let qwen4_singleton = singleton
        && g.hidden_size == 2048
        && g.query_heads == 16
        && g.kv_heads == 2
        && g.head_dim == 256
        && ((ctx.tensor_ops_status().is_available() && m5_q16_enabled())
            || crate::qwen4exp_metal::decode_structure::selected(
                crate::qwen4exp_metal::decode_structure::Lever::Reuse,
                ctx,
            ));
    if !enabled()
        || !(selected_value::geometry_qualified(g) || qwen4_singleton)
        || ids < 256
        || ids > g.output_width()
    {
        return Ok(false);
    }
    let p = match ctx.pipeline("kernel_qwen4exp_qsa_decode_logits_reuse_f32") {
        Ok(p)
            if p.threadExecutionWidth() == 32
                && p.maxTotalThreadsPerThreadgroup() >= 128
                && p.staticThreadgroupMemoryLength() <= ctx.device.maxThreadgroupMemoryLength() =>
        {
            p
        }
        Ok(_) | Err(MetalError::NoFunction(_) | MetalError::Pipeline(_, _)) => return Ok(false),
        Err(e) => return Err(e),
    };
    enc.set_pipeline(&p);
    enc.set_bytes(0, &attention_args(g, ids));
    enc.set_tensor(1, &w.query);
    enc.set_tensor(2, &w.key_cache);
    enc.set_tensor(3, &w.token_ids);
    enc.set_tensor(4, &w.attention_logits);
    enc.dispatch(
        MTLSize {
            width: (g.query_heads / g.kv_heads / 4) * ids.div_ceil(32),
            height: 2,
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
mod tests;
