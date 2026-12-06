//! Independent HC owners, preserving each incumbent reduction and scratch.
use super::*;
crate::env_flag!(
    /// Combine independent M5 native-decode HC launches along a sequence axis.
    /// Uses the incumbent BF16 reduction and injection; 0 keeps member launches.
    default_on enabled, "QWEN_FN_NATIVE_HC_BATCH"
);
crate::env_flag!(
    /// Batch Qwen4 Q8_0 HC reads (norm, weight-shared down+SiLU+inject, weight-shared exact up-mix) and residual injection across 2..=4 independent native-decode members, bitwise against singleton. Set 0 for per-member launches; QWEN_FN_NATIVE_HC_BATCH=0, QWEN_FN_BATCH_HC_INJECTION=0, QWEN_FN_QWEN4_HC_READ_FUSED=0, QWEN_FN_QWEN4_HC_UP_MIX=0, QWEN_MATVEC_Q8_0_LCPP=0 and QWEN_FN_HC_WIDE=0 retain priority.
    default_off qwen4_batch_flag, "QWEN_FN_QWEN4_HC_BATCH"
);
#[cfg(test)]
thread_local! {
    static QWEN4_BATCH_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}
#[cfg(test)]
pub(crate) fn with_qwen4_batch_override<R>(value: bool, work: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            QWEN4_BATCH_OVERRIDE.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(QWEN4_BATCH_OVERRIDE.with(|s| s.replace(Some(value))));
    work()
}
fn qwen4_batch_enabled() -> bool {
    let flag = qwen4_batch_flag();
    #[cfg(test)]
    let flag = QWEN4_BATCH_OVERRIDE.with(|s| s.get().unwrap_or(flag));
    flag
}
pub(crate) struct Member<'s, 'r> {
    pub input: &'r MetalTensor,
    pub output: &'r MetalTensor,
    pub scratch: &'s mut GatedResidualMetalScratch,
}
pub(crate) struct FinalMember<'s, 'r> {
    pub input: &'r MetalTensor,
    pub scratch: &'s mut GatedResidualMetalScratch,
}
const NORM: &str = "kernel_qwen4exp_hc_rms_norm_batch";
const DOWN: &str = "kernel_qwen4exp_hc_down_inject_bf16_batch";
const UP: &str = "kernel_qwen4exp_hc_up_mix_bf16_batch";
const Q8_DOWN: &str = "kernel_qwen4exp_hc_down_silu_q8_k8192_batch";
const Q8_DOWN_INJECT: &str = "kernel_qwen4exp_hc_down_silu_inject_q8_k8192_batch";
const Q8_UP: &str = "kernel_qwen4exp_hc_up_mix_q8_exact_k256_batch";
crate::env_flag!(
    /// Span native independent members in the existing HC residual injection operation. 0 restores one injection launch per member. The prepared coefficients and F32 expression are unchanged.
    default_on combine_enabled, "QWEN_FN_BATCH_HC_INJECTION"
);

pub(crate) fn combine(
    reads: Vec<GatedResidualMetalRead<'_, '_, '_>>,
) -> Result<(), Qwen4ExpMetalError> {
    #[cfg(feature = "perf-ablations")]
    let selected = crate::metal::fn_batch_probe::axis("hc", combine_enabled());
    #[cfg(not(feature = "perf-ablations"))]
    let selected = combine_enabled();
    let geometry = reads
        .first()
        .map(|r| (r.scratch.branch_count, r.scratch.hidden_size));
    let geometry_allowed = match geometry {
        Some((4, 2560)) => true,
        Some((4, 2048)) => qwen4_batch_enabled(),
        _ => false,
    };
    let eligible = enabled()
        && selected
        && geometry_allowed
        && (2..=4).contains(&reads.len())
        && reads.iter().all(|r| {
            r.injection_prepared
                && Some((r.scratch.branch_count, r.scratch.hidden_size)) == geometry
                && std::ptr::eq(r.ctx, reads[0].ctx)
                && std::ptr::eq(r.encoder, reads[0].encoder)
        });
    if !eligible {
        for read in reads {
            read.encode_combine()?;
        }
        return Ok(());
    }
    let (branches, hidden) = geometry.unwrap();
    let ctx = reads[0].ctx;
    let enc = reads[0].encoder;
    enc.set_pipeline(&ctx.pipeline("kernel_fn_batch_hc_inject")?);
    enc.set_bytes_slice(0, &[branches as u32, hidden as u32]);
    for i in 0..4 {
        let r = &reads[i.min(reads.len() - 1)];
        enc.set_tensor(1 + i, r.block_output);
        enc.set_tensor(5 + i, &r.scratch.injection);
        enc.set_tensor(9 + i, r.hyper_input);
    }
    enc.dispatch(
        MTLSize {
            width: hidden.div_ceil(256),
            height: branches,
            depth: reads.len(),
        },
        MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

fn pipeline_ready(ctx: &MetalContext, name: &str, min_threads: usize) -> bool {
    ctx.pipeline(name).is_ok_and(|p| {
        p.threadExecutionWidth() == 32
            && p.maxTotalThreadsPerThreadgroup() >= min_threads
            && p.staticThreadgroupMemoryLength() <= ctx.device.maxThreadgroupMemoryLength()
    })
}

pub(crate) fn encode<'s, 'r, 'p>(
    ctx: &'p MetalContext,
    enc: &'p KernelEncoder,
    eps: f32,
    weights: GatedResidualMetalReadWeights<'_>,
    inject: &'r MetalTensor,
    mut members: Vec<Member<'s, 'r>>,
) -> Result<Vec<GatedResidualMetalRead<'s, 'r, 'p>>, Qwen4ExpMetalError> {
    validate_encoder(ctx, enc)?;
    for m in &members {
        validate_and_preflight_gated_residual_mix(
            ctx, m.input, m.output, eps, weights, inject, m.scratch,
        )?;
    }
    let use_bf16 = enabled()
        && (2..=4).contains(&members.len())
        && hc_read::route_enabled()
        && hc_read::incumbent_tg_enabled()
        && hc_up::bf16_enabled()
        && hc_combine_wide()
        && weights.down.dtype == GgmlType::BF16
        && weights.up.dtype == GgmlType::BF16
        && inject.dtype == GgmlType::F32
        && weights.down.offset.is_multiple_of(16)
        && members.iter().all(|m| {
            (
                m.scratch.branch_count,
                m.scratch.hidden_size,
                m.scratch.low_rank,
            ) == (4, 2560, 320)
                && m.scratch.hc_up_mix
                && m.scratch.normalized.offset.is_multiple_of(16)
                && m.scratch.low.offset.is_multiple_of(16)
        });
    let use_q8 = enabled()
        && qwen4_batch_enabled()
        && (2..=4).contains(&members.len())
        && hc_read::qwen4_enabled()
        && hc_up::qwen4_enabled()
        && crate::metal::mat_vec_q8_0_lcpp_enabled()
        && hc_combine_wide()
        && weights.down.dtype == GgmlType::Q8_0
        && weights.up.dtype == GgmlType::Q8_0
        && inject.dtype == GgmlType::F32
        && weights.down.offset.is_multiple_of(2)
        && members.iter().all(|m| {
            (
                m.scratch.branch_count,
                m.scratch.hidden_size,
                m.scratch.low_rank,
            ) == (4, 2048, 256)
                && m.scratch.hc_up_mix
        });
    let incumbent_threads = ctx
        .pipeline("kernel_qwen4exp_hc_rms_norm_f32")?
        .maxTotalThreadsPerThreadgroup()
        .min(1024);
    let combine_wide_ok = ctx
        .pipeline("kernel_qwen4exp_hc_combine_f32")?
        .maxTotalThreadsPerThreadgroup()
        >= 1024;
    let bf16_capable = use_bf16
        && combine_wide_ok
        && pipeline_ready(ctx, NORM, incumbent_threads)
        && pipeline_ready(ctx, DOWN, 128)
        && pipeline_ready(ctx, UP, 128);
    let q8_capable = use_q8
        && combine_wide_ok
        && pipeline_ready(ctx, NORM, incumbent_threads)
        && pipeline_ready(ctx, Q8_DOWN_INJECT, 128)
        && pipeline_ready(ctx, Q8_UP, 128);
    if !bf16_capable && !q8_capable {
        return members
            .into_iter()
            .map(|m| {
                encode_gated_residual_mix(
                    ctx, enc, m.input, m.output, eps, weights, inject, m.scratch,
                )
            })
            .collect();
    }
    for m in &mut members {
        reserve_command(m.scratch, enc)?;
    }
    let bind_four = |first, which| {
        for i in 0..4 {
            let m = &members[i.min(members.len() - 1)];
            let t = match which {
                0 => m.input,
                1 => &m.scratch.normalized,
                2 => &m.scratch.low,
                3 => &m.scratch.injection,
                4 => &m.scratch.raw_gate,
                5 => &m.scratch.mixed,
                _ => unreachable!(),
            };
            enc.set_tensor(first + i, t);
        }
    };
    let (branches, hidden) = (
        members[0].scratch.branch_count,
        members[0].scratch.hidden_size,
    );
    enc.set_pipeline(&ctx.pipeline(NORM)?);
    enc.set_bytes(
        0,
        &HcNormArgs {
            branch_count: branches as u32,
            hidden_size: hidden as u32,
            eps,
        },
    );
    bind_four(1, 0);
    enc.set_tensor(5, weights.norm);
    bind_four(6, 1);
    enc.set_threadgroup_memory(0, (incumbent_threads.div_ceil(32) * 4).max(32));
    enc.dispatch(
        MTLSize {
            width: branches,
            height: members.len(),
            depth: 1,
        },
        MTLSize {
            width: incumbent_threads,
            height: 1,
            depth: 1,
        },
    );
    if q8_capable {
        let batch = members.len() as u32;
        enc.set_pipeline(&ctx.pipeline(Q8_DOWN_INJECT)?);
        enc.set_bytes(0, &batch);
        enc.set_tensor(1, weights.down);
        bind_four(2, 1);
        bind_four(6, 2);
        enc.set_tensor(10, inject);
        bind_four(11, 3);
        enc.set_threadgroup_memory(0, 0);
        enc.dispatch(
            MTLSize {
                width: 260,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        enc.set_pipeline(&ctx.pipeline(Q8_UP)?);
        enc.set_bytes(0, &batch);
        enc.set_tensor(1, weights.up);
        bind_four(2, 2);
        bind_four(6, 1);
        bind_four(10, 4);
        bind_four(14, 5);
        enc.dispatch(
            MTLSize {
                width: hidden / 4,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    } else {
        let dispatch = |width, threads| {
            enc.dispatch(
                MTLSize {
                    width,
                    height: members.len(),
                    depth: 1,
                },
                MTLSize {
                    width: threads,
                    height: 1,
                    depth: 1,
                },
            )
        };
        enc.set_pipeline(&ctx.pipeline(DOWN)?);
        enc.set_tensor(0, weights.down);
        bind_four(1, 1);
        bind_four(5, 2);
        enc.set_tensor(9, inject);
        bind_four(10, 3);
        enc.set_threadgroup_memory(0, 0);
        dispatch(324, 128);
        enc.set_pipeline(&ctx.pipeline(UP)?);
        enc.set_tensor(0, weights.up);
        bind_four(1, 2);
        bind_four(5, 1);
        bind_four(9, 4);
        bind_four(13, 5);
        dispatch(640, 128);
    }
    Ok(members
        .into_iter()
        .map(|m| GatedResidualMetalRead {
            injection_prepared: true,
            ctx,
            encoder: enc,
            hyper_input: m.input,
            block_output: m.output,
            inject,
            scratch: m.scratch,
        })
        .collect())
}

pub(crate) fn encode_final<'s, 'r>(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    eps: f32,
    weights: GatedResidualMetalReadWeights<'_>,
    mut members: Vec<FinalMember<'s, 'r>>,
) -> Result<Vec<GatedResidualMetalFinalRead<'s>>, Qwen4ExpMetalError> {
    validate_encoder(ctx, enc)?;
    for m in &members {
        validate_and_preflight_final_gated_residual_mix(ctx, m.input, eps, weights, m.scratch)?;
    }
    let incumbent_threads = ctx
        .pipeline("kernel_qwen4exp_hc_rms_norm_f32")?
        .maxTotalThreadsPerThreadgroup()
        .min(1024);
    let q8_capable = enabled()
        && qwen4_batch_enabled()
        && (2..=4).contains(&members.len())
        && hc_read::qwen4_enabled()
        && hc_up::qwen4_enabled()
        && crate::metal::mat_vec_q8_0_lcpp_enabled()
        && weights.down.dtype == GgmlType::Q8_0
        && weights.up.dtype == GgmlType::Q8_0
        && weights.down.offset.is_multiple_of(2)
        && members.iter().all(|m| {
            (
                m.scratch.branch_count,
                m.scratch.hidden_size,
                m.scratch.low_rank,
            ) == (4, 2048, 256)
                && m.scratch.hc_up_mix
        })
        && pipeline_ready(ctx, NORM, incumbent_threads)
        && pipeline_ready(ctx, Q8_DOWN, 128)
        && pipeline_ready(ctx, Q8_UP, 128);
    if !q8_capable {
        return members
            .into_iter()
            .map(|m| {
                encode_final_gated_residual_mix_with_policy(
                    ctx, enc, m.input, eps, weights, m.scratch, true,
                )
            })
            .collect();
    }
    for m in &mut members {
        reserve_command(m.scratch, enc)?;
    }
    let bind_four = |first, which| {
        for i in 0..4 {
            let m = &members[i.min(members.len() - 1)];
            let t = match which {
                0 => m.input,
                1 => &m.scratch.normalized,
                2 => &m.scratch.low,
                4 => &m.scratch.raw_gate,
                5 => &m.scratch.mixed,
                _ => unreachable!(),
            };
            enc.set_tensor(first + i, t);
        }
    };
    let batch = members.len() as u32;
    enc.set_pipeline(&ctx.pipeline(NORM)?);
    enc.set_bytes(
        0,
        &HcNormArgs {
            branch_count: 4,
            hidden_size: 2048,
            eps,
        },
    );
    bind_four(1, 0);
    enc.set_tensor(5, weights.norm);
    bind_four(6, 1);
    enc.set_threadgroup_memory(0, (incumbent_threads.div_ceil(32) * 4).max(32));
    enc.dispatch(
        MTLSize {
            width: 4,
            height: members.len(),
            depth: 1,
        },
        MTLSize {
            width: incumbent_threads,
            height: 1,
            depth: 1,
        },
    );
    enc.set_pipeline(&ctx.pipeline(Q8_DOWN)?);
    enc.set_bytes(0, &batch);
    enc.set_tensor(1, weights.down);
    bind_four(2, 1);
    bind_four(6, 2);
    enc.set_threadgroup_memory(0, 0);
    enc.dispatch(
        MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    enc.set_pipeline(&ctx.pipeline(Q8_UP)?);
    enc.set_bytes(0, &batch);
    enc.set_tensor(1, weights.up);
    bind_four(2, 2);
    bind_four(6, 1);
    bind_four(10, 4);
    bind_four(14, 5);
    enc.dispatch(
        MTLSize {
            width: 512,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    Ok(members
        .into_iter()
        .map(|m| GatedResidualMetalFinalRead { scratch: m.scratch })
        .collect())
}
