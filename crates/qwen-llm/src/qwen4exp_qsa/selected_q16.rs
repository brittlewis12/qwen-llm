//! Exact-order Qwen4 Q16/KV2/D256 selected-prefill value and logits routes on pre-Apple10 SIMD GPUs.
//! Reuses existing selected scratch (`attention_denominators`); Flash-Next (24 heads) and M5 stay untouched.

use super::*;
use crate::metal::Pipeline;

const SOFTMAX_Q16: &str = "kernel_qwen4exp_qsa_selected_softmax_q16_f32";
const VALUE_Q16: &str = "kernel_qwen4exp_qsa_selected_value_q16_d64_sg1_p4";
const LOGITS_Q16: &str = "kernel_qwen4exp_qsa_logits_q16_gqa8_s16_b4";
const STATS_TGM: usize = 4 * ATTENTION_SCRATCH_FLOATS * size_of::<f32>();

crate::env_flag!(
    /// Exact-order head_dim-split GQA8 selected-prefill value accumulation for Qwen4 (16Q/2KV/D256) on pre-Apple10 SIMD devices: 1 SIMDgroup per 64 dims (half2 = 128B cache line), simd_broadcast tile loads, 4-way value prefetch, and exact chronological F32 accumulation order. Reuses existing selected denominator scratch; bitwise identical to incumbent GQA4. Set 0 for incumbent; QWEN4EXP_QSA_GQA4_VALUE=0 retains priority.
    default_on value_flag,
    "QWEN_FN_QSA_PREFILL_Q16_VALUE"
);

crate::env_flag!(
    /// Exact-order batched-4 shared-key GQA8 selected-prefill logits for Qwen4 (16Q/2KV/D256) on pre-Apple10 SIMD devices: loads 4 F16 key rows once per KV head into 4 KB threadgroup memory while reusing register-cached F32 queries across 16 keys/SIMDgroup. Bitwise identical F32 dot and simd_sum order; no new buffers. Set 0 for incumbent; QWEN4EXP_QSA_GQA4_LOGITS=0 retains priority.
    default_on logits_flag,
    "QWEN_FN_QSA_PREFILL_Q16_LOGITS"
);

crate::env_flag!(
    /// Default-on exact-order Qwen4 Q16/KV2/D256 selected-prefill value (`d64_sg1_p4`) and logits (`gqa8_s16_b4`) on Apple10 / tensor-capable GPUs: enables the exact-order Q16 kernels (bitwise identical to GQA4) while retaining M5's TensorOps QSA index scoring. No new buffers; Flash-Next (24 heads) and M4 untouched. Set 0 to restore incumbent GQA4 on M5; existing `QWEN_FN_QSA_PREFILL_Q16_VALUE=0`, `QWEN_FN_QSA_PREFILL_Q16_LOGITS=0`, and `QWEN4EXP_QSA_GQA4_*=0` rollbacks retain priority.
    default_on m5_flag,
    "QWEN_FN_QSA_PREFILL_Q16_M5"
);

#[cfg(test)]
thread_local! {
    static VALUE_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static LOGITS_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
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

#[cfg(test)]
pub(crate) fn with_value_override<R>(value: bool, work: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            VALUE_OVERRIDE.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(VALUE_OVERRIDE.with(|s| s.replace(Some(value))));
    work()
}

#[cfg(test)]
pub(crate) fn with_logits_override<R>(value: bool, work: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            LOGITS_OVERRIDE.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(LOGITS_OVERRIDE.with(|s| s.replace(Some(value))));
    work()
}

fn value_enabled() -> bool {
    let flag = value_flag();
    #[cfg(test)]
    let flag = VALUE_OVERRIDE.with(|s| s.get().unwrap_or(flag));
    flag
}

fn logits_enabled() -> bool {
    let flag = logits_flag();
    #[cfg(test)]
    let flag = LOGITS_OVERRIDE.with(|s| s.get().unwrap_or(flag));
    flag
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

fn tier_qualified(ctx: &MetalContext) -> bool {
    if is_apple10_or_tensor(ctx) {
        m5_enabled()
    } else {
        ctx.device.supportsFamily(objc2_metal::MTLGPUFamily::Apple7)
    }
}

pub(super) fn geometry_qualified(g: QwenSparseAttentionMetalGeometry) -> bool {
    (
        g.query_heads,
        g.kv_heads,
        g.head_dim,
        g.token_budget,
        g.ratio,
    ) == (16, 2, 256, 2048, 4)
}

fn optional_pipeline(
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
                    .is_some_and(|n| n <= ctx.device.maxThreadgroupMemoryLength()) =>
        {
            Ok(Some(p))
        }
        Ok(_) | Err(MetalError::NoFunction(_) | MetalError::Pipeline(_, _)) => Ok(None),
        Err(e) => Err(e),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_encode_logits(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    query: &MetalTensor,
    key_cache: &MetalTensor,
    token_ids: &MetalTensor,
    selected_count: &MetalTensor,
    selector_status: &MetalTensor,
    logits: &MetalTensor,
    g: QwenSparseAttentionMetalGeometry,
    start_position: usize,
    query_count: usize,
) -> Result<bool, MetalError> {
    if !logits_enabled()
        || !tier_qualified(ctx)
        || !geometry_qualified(g)
        || !(1..=DENSE_PACKED_QUERY_TILE).contains(&query_count)
        || start_position < 2051
        || g.capacity > i32::MAX as usize
        || start_position
            .checked_add(query_count)
            .is_none_or(|end| end > g.capacity)
        || !key_cache.offset.is_multiple_of(8)
    {
        return Ok(false);
    }
    let Some(pso) = optional_pipeline(ctx, LOGITS_Q16, 128, 0)? else {
        return Ok(false);
    };
    let slot_tiles = g.output_width().div_ceil(32);
    enc.set_pipeline(&pso);
    enc.set_bytes(0, &packed_attention_args(g, start_position, query_count));
    enc.set_tensor(1, query);
    enc.set_tensor(2, key_cache);
    enc.set_tensor(3, token_ids);
    enc.set_tensor(4, selected_count);
    enc.set_tensor(5, selector_status);
    enc.set_tensor(6, logits);
    enc.dispatch(
        MTLSize {
            width: query_count,
            height: slot_tiles,
            depth: g.kv_heads,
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
pub(super) fn try_encode_value(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    query_gate_projection: &MetalTensor,
    value_cache: &MetalTensor,
    token_ids: &MetalTensor,
    selected_count: &MetalTensor,
    selector_status: &MetalTensor,
    logits: &MetalTensor,
    output: &MetalTensor,
    denominators: &MetalTensor,
    g: QwenSparseAttentionMetalGeometry,
    start_position: usize,
    query_count: usize,
) -> Result<bool, MetalError> {
    if !value_enabled()
        || !tier_qualified(ctx)
        || !geometry_qualified(g)
        || !(1..=DENSE_PACKED_QUERY_TILE).contains(&query_count)
        || start_position < 2051
        || g.capacity > i32::MAX as usize
        || start_position
            .checked_add(query_count)
            .is_none_or(|end| end > g.capacity)
        || !value_cache.offset.is_multiple_of(4)
    {
        return Ok(false);
    }
    let rows = query_count as u64;
    if !matches!(denominators.shape.as_slice(), [16, cap] if (rows..=32).contains(cap))
        || denominators.dtype != GgmlType::F32
    {
        return Ok(false);
    }
    let (Some(p_sm), Some(p_val)) = (
        optional_pipeline(ctx, SOFTMAX_Q16, ATTENTION_THREADS, STATS_TGM)?,
        optional_pipeline(ctx, VALUE_Q16, 32, 0)?,
    ) else {
        return Ok(false);
    };
    let args = packed_attention_args(g, start_position, query_count);
    enc.set_pipeline(&p_sm);
    enc.set_bytes(0, &args);
    enc.set_tensor(1, selected_count);
    enc.set_tensor(2, selector_status);
    enc.set_tensor(3, logits);
    enc.set_tensor(4, denominators);
    enc.set_threadgroup_memory(0, STATS_TGM);
    enc.dispatch(
        MTLSize {
            width: 2,
            height: 2,
            depth: query_count,
        },
        MTLSize {
            width: ATTENTION_THREADS,
            height: 1,
            depth: 1,
        },
    );

    enc.set_pipeline(&p_val);
    enc.set_bytes(0, &args);
    enc.set_tensor(1, query_gate_projection);
    enc.set_tensor(2, value_cache);
    enc.set_tensor(3, token_ids);
    enc.set_tensor(4, selected_count);
    enc.set_tensor(5, selector_status);
    enc.set_tensor(6, logits);
    enc.set_tensor(7, output);
    enc.set_tensor(8, denominators);
    enc.set_threadgroup_memory(0, 0);
    enc.dispatch(
        MTLSize {
            width: query_count,
            height: 4,
            depth: 2,
        },
        MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        },
    );
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandQueue};

    fn guarded(ctx: &MetalContext, bytes: &[u8], dtype: GgmlType, shape: Vec<u64>) -> MetalTensor {
        let mut data = vec![0xa5; bytes.len() + 128];
        data[64..64 + bytes.len()].copy_from_slice(bytes);
        let elem = if dtype == GgmlType::F16 { 2 } else { 4 };
        MetalTensor::from_bytes(ctx, &data, vec![(data.len() / elem) as u64], dtype)
            .unwrap()
            .view_bytes(64, shape)
    }

    fn bits(t: &MetalTensor) -> Vec<u32> {
        unsafe {
            std::slice::from_raw_parts(
                t.buffer
                    .contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(t.offset as usize)
                    .cast::<u32>(),
                t.n_bytes() as usize / 4,
            )
            .to_vec()
        }
    }

    fn check_guards(t: &MetalTensor) {
        let b = unsafe {
            std::slice::from_raw_parts(t.buffer.contents().as_ptr().cast::<u8>(), t.buffer.length())
        };
        assert!(
            b[..64]
                .iter()
                .chain(&b[64 + t.n_bytes() as usize..64 + t.n_bytes() as usize + 64])
                .all(|&v| v == 0xa5),
            "guard bytes overwritten for shape {:?}",
            t.shape
        );
    }

    #[test]
    fn q16_exact_selected_value_and_logits_match_incumbent_bits_and_guards() {
        let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
            return;
        };
        if !ctx.device.supportsFamily(objc2_metal::MTLGPUFamily::Apple7) {
            return;
        }
        with_m5_override(true, || {
            let _lease = crate::metal::acquire_metal_test_lease().expect("metal lease");
            let cap = 4096usize;
            let g = QwenSparseAttentionMetalGeometry {
                hidden_size: 2048,
                index_query_heads: 4,
                index_head_dim: 128,
                query_heads: 16,
                kv_heads: 2,
                head_dim: 256,
                rotary_dim: 64,
                token_budget: 2048,
                ratio: 4,
                capacity: cap,
                theta: 1_000_000.0,
                eps: 1e-6,
            };
            let fn_g = QwenSparseAttentionMetalGeometry {
                hidden_size: 2560,
                query_heads: 24,
                ..g
            };
            let mut seed = 0x71e3_9a45_1122_3344u64;
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed % 20001) as f32 / 10000.0 - 1.0
            };
            let kv_vec: Vec<half::f16> = (0..cap * 2 * 256)
                .map(|_| half::f16::from_f32(next() * 0.5))
                .collect();
            let kv_t = guarded(
                &ctx,
                bytemuck::cast_slice(&kv_vec),
                GgmlType::F16,
                vec![256, 2, cap as u64],
            );

            for (start, n) in [(2051usize, 1usize), (2052, 13), (2053, 32), (3000, 32)] {
                let q_vec: Vec<f32> = (0..n * 16 * 256).map(|_| next() * 0.5).collect();
                let qg_vec: Vec<f32> = (0..n * 16 * 512).map(|_| next() * 1.5).collect();
                let mut ids_vec = vec![0i32; n * 2051];
                let mut counts_vec = vec![512i32; n];
                let mut status_vec = vec![0i32; n];
                if n >= 13 {
                    status_vec[n - 2] = 1;
                    counts_vec[n - 1] = 511;
                }
                for q in 0..n {
                    for b in 0..512 {
                        let blk = (b * 13 + q * 3) % (start / 4);
                        for r in 0..4 {
                            ids_vec[q * 2051 + b * 4 + r] = (blk * 4 + r) as i32;
                        }
                    }
                    for r in 0..3 {
                        ids_vec[q * 2051 + 2048 + r] = (start + q - r) as i32;
                    }
                    ids_vec[q * 2051 + 17] = -1;
                    ids_vec[q * 2051 + 33] = cap as i32;
                    ids_vec[q * 2051 + 65] = (start + q + 1) as i32;
                }
                let q_t = guarded(
                    &ctx,
                    bytemuck::cast_slice(&q_vec),
                    GgmlType::F32,
                    vec![4096, n as u64],
                );
                let qg_t = guarded(
                    &ctx,
                    bytemuck::cast_slice(&qg_vec),
                    GgmlType::F32,
                    vec![8192, n as u64],
                );
                let ids_t = guarded(
                    &ctx,
                    bytemuck::cast_slice(&ids_vec),
                    GgmlType::I32,
                    vec![2051, n as u64],
                );
                let cnt_t = guarded(
                    &ctx,
                    bytemuck::cast_slice(&counts_vec),
                    GgmlType::I32,
                    vec![n as u64],
                );
                let st_t = guarded(
                    &ctx,
                    bytemuck::cast_slice(&status_vec),
                    GgmlType::I32,
                    vec![n as u64],
                );
                let ref_l = guarded(
                    &ctx,
                    bytemuck::cast_slice(&vec![0x7fc00001u32; n * 16 * 2051]),
                    GgmlType::F32,
                    vec![2051, 16, n as u64],
                );
                let cand_l = guarded(
                    &ctx,
                    bytemuck::cast_slice(&vec![0x7fc00001u32; n * 16 * 2051]),
                    GgmlType::F32,
                    vec![2051, 16, n as u64],
                );
                let ref_o = guarded(
                    &ctx,
                    bytemuck::cast_slice(&vec![0x7fc00001u32; n * 4096]),
                    GgmlType::F32,
                    vec![4096, n as u64],
                );
                let cand_o = guarded(
                    &ctx,
                    bytemuck::cast_slice(&vec![0x7fc00001u32; n * 4096]),
                    GgmlType::F32,
                    vec![4096, n as u64],
                );
                let denoms = guarded(
                    &ctx,
                    bytemuck::cast_slice(&vec![0x7fc00001u32; 16 * 32]),
                    GgmlType::F32,
                    vec![16, 32],
                );

                // Flash-Next 24-head refusal and off-flag refusal
                let cmd = ctx.queue.commandBuffer().unwrap();
                let enc = KernelEncoder::begin(&cmd);
                with_logits_override(true, || {
                    assert!(
                        !try_encode_logits(
                            &ctx, &enc, &q_t, &kv_t, &ids_t, &cnt_t, &st_t, &cand_l, fn_g, start, n
                        )
                        .unwrap()
                    );
                });
                with_logits_override(false, || {
                    assert!(
                        !try_encode_logits(
                            &ctx, &enc, &q_t, &kv_t, &ids_t, &cnt_t, &st_t, &cand_l, g, start, n
                        )
                        .unwrap()
                    );
                });
                with_value_override(true, || {
                    assert!(
                        !try_encode_value(
                            &ctx, &enc, &qg_t, &kv_t, &ids_t, &cnt_t, &st_t, &cand_l, &cand_o,
                            &denoms, fn_g, start, n
                        )
                        .unwrap()
                    );
                });
                with_value_override(false, || {
                    assert!(
                        !try_encode_value(
                            &ctx, &enc, &qg_t, &kv_t, &ids_t, &cnt_t, &st_t, &cand_l, &cand_o,
                            &denoms, g, start, n
                        )
                        .unwrap()
                    );
                });

                // Incumbent logits + softmax_value
                let args = packed_attention_args(g, start, n);
                enc.set_pipeline(
                    &ctx.pipeline("kernel_qwen4exp_qsa_attention_logits_packed_gqa4_f16")
                        .unwrap(),
                );
                enc.set_bytes(0, &args);
                for (i, t) in [&q_t, &kv_t, &ids_t, &cnt_t, &st_t, &ref_l]
                    .iter()
                    .enumerate()
                {
                    enc.set_tensor(i + 1, t);
                }
                enc.dispatch(
                    MTLSize {
                        width: 2 * 65,
                        height: 2,
                        depth: n,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                );

                // Candidate logits
                with_logits_override(true, || {
                    assert!(
                        try_encode_logits(
                            &ctx, &enc, &q_t, &kv_t, &ids_t, &cnt_t, &st_t, &cand_l, g, start, n
                        )
                        .unwrap()
                    );
                });
                enc.end();
                cmd.commit();
                crate::metal::wait_completed(&cmd).unwrap();
                assert_eq!(bits(&ref_l), bits(&cand_l), "logits start={start} n={n}");
                check_guards(&cand_l);

                // Now incumbent vs candidate softmax+value on identical logits
                let cmd = ctx.queue.commandBuffer().unwrap();
                let enc = KernelEncoder::begin(&cmd);
                enc.set_pipeline(
                    &ctx.pipeline("kernel_qwen4exp_qsa_attention_softmax_value_packed_gqa4_f16")
                        .unwrap(),
                );
                enc.set_bytes(0, &args);
                for (i, t) in [&qg_t, &kv_t, &ids_t, &cnt_t, &st_t, &ref_l, &ref_o]
                    .iter()
                    .enumerate()
                {
                    enc.set_tensor(i + 1, t);
                }
                enc.set_threadgroup_memory(0, STATS_TGM);
                enc.dispatch(
                    MTLSize {
                        width: 2,
                        height: 2,
                        depth: n,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );

                with_value_override(true, || {
                    assert!(
                        try_encode_value(
                            &ctx, &enc, &qg_t, &kv_t, &ids_t, &cnt_t, &st_t, &cand_l, &cand_o,
                            &denoms, g, start, n
                        )
                        .unwrap()
                    );
                });
                enc.end();
                cmd.commit();
                crate::metal::wait_completed(&cmd).unwrap();
                assert_eq!(bits(&ref_l), bits(&cand_l), "masses start={start} n={n}");
                assert_eq!(bits(&ref_o), bits(&cand_o), "output start={start} n={n}");
                for t in [
                    &q_t, &qg_t, &kv_t, &ids_t, &cnt_t, &st_t, &cand_l, &cand_o, &denoms,
                ] {
                    check_guards(t);
                }
            }
        });
    }
}
