use super::*;
use objc2_metal::MTLComputePipelineState;

crate::env_flag!(
    /// Flash-Next one-token H2560/48-head GDN on the Metal tensor-capable tier combines independent F32 alpha/beta projections and the decay epilogue. Reuses existing scratch and reduction orders. Set 0 for separate dispatches. M4 and unsupported geometry, alignment or PSOs, and QWEN_MATVEC_F32_LCPP_R2=0, retain the incumbent.
    default_on enabled,
    "QWEN_FN_GDN_CONTROLS_FUSED"
);

crate::env_flag!(
    /// Flash-Next one-token M5 GDN at H2560/key16/value48/HD128: combine controls, causal conv+SiLU and Q/K L2 normalization in one dispatch. Reuses existing state/scratch and reduction orders. Set 0 to keep the controls dispatch plus separate conv/norm. Also respects QWEN_FN_GDN_CONTROLS_FUSED=0 and QWEN_L2_PAIR_HD128_R4=0.
    default_on prep_enabled,
    "QWEN_FN_GDN_PREP_FUSED"
);

crate::env_flag!(
    /// Generalize M5 singleton GDN controls and prep fusion beyond Flash-Next (2560/48/128) to aligned HD128/K4 geometries such as Qwen4 (2048/16/32/128). Exact incumbent F32 control reductions and causal conv/L2 order; no new buffers. Set 0 to retain separate dispatches for non-Flash-Next geometries; QWEN_FN_GDN_CONTROLS_FUSED=0, QWEN_FN_GDN_PREP_FUSED=0, QWEN_MATVEC_F32_LCPP_R2=0 and QWEN_L2_PAIR_HD128_R4=0 retain priority.
    default_off qwen4_m5_flag,
    "QWEN_FN_GDN_QWEN4_M5"
);

#[cfg(test)]
thread_local! {
    static QWEN4_M5_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_qwen4_m5_override<R>(value: bool, work: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            QWEN4_M5_OVERRIDE.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(QWEN4_M5_OVERRIDE.with(|s| s.replace(Some(value))));
    work()
}

fn qwen4_m5_enabled() -> bool {
    let flag = qwen4_m5_flag();
    #[cfg(test)]
    let flag = QWEN4_M5_OVERRIDE.with(|s| s.get().unwrap_or(flag));
    flag
}

crate::env_flag!(
    /// Batch the independent member GDN controls and prep in row-axis grids, replacing per-member controls+prep dispatches. Keeps the same F32 control reductions and causal conv/L2 arithmetic. 0 restores per-member controls+prep; unsupported geometry, alignment, PSOs or a disabled fused route also fall back.
    default_on batch_members_enabled,
    "QWEN_FN_GDN_BATCH_MEMBERS"
);

fn batch_members_selected() -> bool {
    #[cfg(feature = "perf-ablations")]
    {
        return crate::metal::fn_batch_probe::axis("gdn_batch_members", batch_members_enabled());
    }
    #[cfg(not(feature = "perf-ablations"))]
    {
        batch_members_enabled()
    }
}

const CONTROLS_MEMBERS: &str = "kernel_qwen4exp_gdn_controls_members_f32";
const PREP_MEMBERS: &str = "kernel_qwen4exp_gdn_prep_members_f32";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fusion {
    Incumbent,
    Controls,
    ControlsAndPrep,
}

const PREP: &str = "kernel_qwen4exp_gdn_controls_prep_f32";
const KERNEL: &str = "kernel_qwen4exp_gdn_controls_f32";

fn is_flash_next_shape(g: GatedDeltaNetMetalGeometry) -> bool {
    (g.hidden_size, g.value_heads, g.head_dim) == (2560, 48, 128)
}

fn is_generalized_shape(g: GatedDeltaNetMetalGeometry) -> bool {
    g.head_dim == 128
        && g.conv_kernel == 4
        && g.hidden_size > 0
        && g.hidden_size.is_multiple_of(16)
        && g.key_heads > 0
        && g.value_heads > 0
        && g.key_heads.is_multiple_of(2)
        && g.value_heads.is_multiple_of(4)
}

fn eligible(g: GatedDeltaNetMetalGeometry) -> bool {
    enabled()
        && crate::metal::mat_vec_f32_cooperative_enabled()
        && (is_flash_next_shape(g) || (qwen4_m5_enabled() && is_generalized_shape(g)))
}

fn pipeline(
    ctx: &MetalContext,
    g: GatedDeltaNetMetalGeometry,
    prep: bool,
) -> Result<Option<crate::metal::Pipeline>, MetalError> {
    if !eligible(g) || !ctx.tensor_ops_status().is_available() {
        return Ok(None);
    }
    let prep_shape_ok = if is_flash_next_shape(g) {
        g.key_heads == 16 && g.conv_kernel == 4
    } else {
        is_generalized_shape(g)
    };
    if prep && (!prep_enabled() || !prep_shape_ok || !crate::metal::l2_pair_cooperative_enabled()) {
        return Ok(None);
    }
    match ctx.pipeline(if prep { PREP } else { KERNEL }) {
        Ok(p)
            if p.threadExecutionWidth() == 32
                && p.maxTotalThreadsPerThreadgroup() >= 128
                && p.staticThreadgroupMemoryLength() + 256
                    <= ctx.device.maxThreadgroupMemoryLength() =>
        {
            Ok(Some(p))
        }
        Ok(_) | Err(MetalError::NoFunction(_) | MetalError::Pipeline(_, _)) => Ok(None),
        Err(e) => Err(e),
    }
}

pub(super) fn preflight(
    ctx: &MetalContext,
    g: GatedDeltaNetMetalGeometry,
) -> Result<(), MetalError> {
    pipeline(ctx, g, false)?;
    pipeline(ctx, g, true)?;
    Ok(())
}

// Parent validates types, writable ranges, disjointness and device custody
// before reserving or mutating the serial encoder. Decline before mutation.
pub(super) fn try_encode(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    input: &MetalTensor,
    weights: GatedDeltaNetMetalWeights<'_>,
    workspace: &GatedDeltaNetMetalWorkspace,
) -> Result<Fusion, MetalError> {
    if [input, weights.alpha, weights.beta]
        .iter()
        .any(|t| !t.offset.is_multiple_of(16))
    {
        return Ok(Fusion::Incumbent);
    }
    let (p, prepared) = if let Some(p) = pipeline(ctx, workspace.geometry, true)? {
        (p, true)
    } else if let Some(p) = pipeline(ctx, workspace.geometry, false)? {
        (p, false)
    } else {
        return Ok(Fusion::Incumbent);
    };
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Args {
        n_in: u32,
        heads: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct PrepArgs {
        n_in: u32,
        heads: u32,
        eps: f32,
        key_heads: u32,
        qkv_width: u32,
    }
    let g = workspace.geometry;
    enc.set_pipeline(&p);
    if prepared {
        enc.set_bytes(
            0,
            &PrepArgs {
                n_in: g.hidden_size as u32,
                heads: g.value_heads as u32,
                eps: g.eps,
                key_heads: g.key_heads as u32,
                qkv_width: g.conv_width() as u32,
            },
        );
    } else {
        enc.set_bytes(
            0,
            &Args {
                n_in: g.hidden_size as u32,
                heads: g.value_heads as u32,
            },
        );
    }
    for (slot, tensor) in [
        input,
        weights.beta,
        weights.alpha,
        weights.dt_bias,
        weights.a,
        &workspace.beta,
        &workspace.alpha,
        &workspace.decay,
    ]
    .into_iter()
    .enumerate()
    {
        enc.set_tensor(slot + 1, tensor);
    }
    if prepared {
        for (slot, tensor) in [
            &workspace.qkv,
            &workspace.conv_state,
            weights.conv,
            &workspace.qkv_conv,
            &workspace.query_norm,
            &workspace.key_norm,
        ]
        .into_iter()
        .enumerate()
        {
            enc.set_tensor(slot + 9, tensor);
        }
    }
    let control_groups = g.value_heads / 2 + g.value_heads / 4;
    let prep_groups = (2 * g.key_heads + g.value_heads).div_ceil(4);
    enc.set_threadgroup_memory(0, 256);
    enc.dispatch(
        MTLSize {
            width: if prepared {
                control_groups + prep_groups
            } else {
                control_groups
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
    Ok(if prepared {
        Fusion::ControlsAndPrep
    } else {
        Fusion::Controls
    })
}

fn batch_eligible(ctx: &MetalContext, g: GatedDeltaNetMetalGeometry) -> bool {
    batch_members_selected()
        && enabled()
        && prep_enabled()
        && crate::metal::mat_vec_f32_cooperative_enabled()
        && crate::metal::l2_pair_cooperative_enabled()
        && ctx.tensor_ops_status().is_available()
        && g.head_dim == 128
        && g.conv_kernel == 4
        && g.hidden_size > 0
        && g.hidden_size.is_multiple_of(16)
        && g.key_heads > 0
        && g.value_heads > 0
        && g.key_heads.is_multiple_of(2)
        && g.value_heads.is_multiple_of(4)
        && [CONTROLS_MEMBERS, PREP_MEMBERS].into_iter().all(|name| {
            ctx.pipeline(name).is_ok_and(|p| {
                p.threadExecutionWidth() == 32
                    && p.maxTotalThreadsPerThreadgroup() >= 128
                    && p.staticThreadgroupMemoryLength() <= ctx.device.maxThreadgroupMemoryLength()
            })
        })
}

/// Encode the member-axis controls and prep pair. Returns false without
/// encoding when the fused prep route, layout or PSOs are unavailable.
pub(super) fn encode_batch(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    inputs: &[&MetalTensor],
    weights: GatedDeltaNetMetalWeights<'_>,
    members: &[&mut GatedDeltaNetMetalWorkspace],
) -> Result<bool, MetalError> {
    let b = inputs.len();
    if members.len() != b || !(2..=4).contains(&b) {
        return Ok(false);
    }
    let g = members[0].geometry;
    if !batch_eligible(ctx, g) {
        return Ok(false);
    }
    if !weights.beta.offset.is_multiple_of(16) || !weights.alpha.offset.is_multiple_of(16) {
        return Ok(false);
    }
    for (member, input) in members.iter().zip(inputs) {
        if member.geometry != g || member.state_poisoned || !input.offset.is_multiple_of(16) {
            return Ok(false);
        }
        for tensor in [
            &member.beta,
            &member.alpha,
            &member.decay,
            &member.qkv,
            &member.conv_state,
            &member.qkv_conv,
            &member.query_norm,
            &member.key_norm,
        ] {
            if !tensor.offset.is_multiple_of(4) {
                return Ok(false);
            }
        }
    }
    if !weights.conv.offset.is_multiple_of(4) {
        return Ok(false);
    }
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Args {
        n_in: u32,
        heads: u32,
        eps: f32,
        key_heads: u32,
        qkv_width: u32,
    }
    let args = Args {
        n_in: g.hidden_size as u32,
        heads: g.value_heads as u32,
        eps: g.eps,
        key_heads: g.key_heads as u32,
        qkv_width: g.conv_width() as u32,
    };
    let controls_groups = g.value_heads / 2 + g.value_heads.div_ceil(4);
    let prep_groups = (2 * g.key_heads + g.value_heads).div_ceil(4);

    enc.set_pipeline(&ctx.pipeline(CONTROLS_MEMBERS)?);
    enc.set_bytes(0, &args);
    for i in 0..4 {
        enc.set_tensor(1 + i, inputs[i.min(b - 1)]);
    }
    for (slot, tensor) in [
        (5, weights.beta),
        (6, weights.alpha),
        (7, weights.dt_bias),
        (8, weights.a),
    ] {
        enc.set_tensor(slot, tensor);
    }
    for i in 0..4 {
        let member = &members[i.min(b - 1)];
        enc.set_tensor(9 + i, &member.beta);
        enc.set_tensor(13 + i, &member.alpha);
        enc.set_tensor(17 + i, &member.decay);
    }
    enc.set_threadgroup_memory(0, 256);
    enc.dispatch(
        MTLSize {
            width: controls_groups,
            height: 1,
            depth: b,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );

    enc.set_pipeline(&ctx.pipeline(PREP_MEMBERS)?);
    enc.set_bytes(0, &args);
    for i in 0..4 {
        let member = &members[i.min(b - 1)];
        enc.set_tensor(1 + i, &member.qkv);
        enc.set_tensor(5 + i, &member.conv_state);
        enc.set_tensor(10 + i, &member.qkv_conv);
        enc.set_tensor(14 + i, &member.query_norm);
        enc.set_tensor(18 + i, &member.key_norm);
    }
    enc.set_tensor(9, weights.conv);
    enc.set_threadgroup_memory(0, 0);
    enc.dispatch(
        MTLSize {
            width: prep_groups,
            height: 1,
            depth: b,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    #[cfg(feature = "perf-ablations")]
    crate::metal::fn_batch_probe::observe("gdn_batch_members", b);
    Ok(true)
}

#[cfg(test)]
mod tests;
