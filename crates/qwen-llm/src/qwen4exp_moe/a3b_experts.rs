//! Singleton-decode routed experts for the Qwen3.6-35B-A3B-shaped Qwen4
//! geometry (hidden 2048, expert width 512, 256 experts, top-8) through the
//! kernels the ordinary Qwen MoE path already tunes for that shape.
//! `expert_native` stays the parity reference and the rollback.
//!
//! Only the Q6_K down projection is routed: it passed the v3/v4 teacher-forced
//! bounds. The Q4_K gate/up and Q5_K down routes were faster but failed the v4
//! KL bound (reorder-only kernels), and the Q5_K gate/up route and the packed
//! prefill kernels were neutral; all are removed (docs/PERF-LOG.md). Exact-order
//! variants of the first two are the follow-up. Qualification is bound to the
//! exact geometry: other `qwen4exp` models (Flash-Next) never take this route.

use super::*;
use crate::metal_forward::{
    RoutedDownRecipe, encode_routed_down_decode, moe_routed_down_decode_selector,
};
use objc2_metal::MTLSize;

crate::env_flag!(
    /// Singleton decode routed down for Q6_K banks through the ordinary Qwen MoE fused weighted-sum kernel; set to 0 to keep `expert_native`.
    default_on decode_down_q6k_env,
    "QWEN4EXP_A3B_DECODE_DOWN_Q6K"
);

crate::env_flag!(
    /// Exact-order one-row-per-SIMDgroup (NR0=1, NSG=2) Q6_K MoE down weighted-sum kernel for Qwen4 A3B (2048/512/256/top-8) on Apple10 / tensor-capable GPUs. Doubles threadgroups across 80 cores while preserving exact incumbent Q6_K lane dot, SIMD sum, and top-k accumulation order (bitwise identical); M4 and Flash-Next untouched. Set 0 for incumbent NR0=2 kernel; QWEN4EXP_A3B_DECODE_DOWN_Q6K=0 retains priority.
    default_on decode_down_q6k_r1_m5_flag,
    "QWEN_FN_MOE_DOWN_Q6K_R1_M5"
);

const Q6K_R1_KERNEL: &str = "kernel_moe_down_weighted_sum_q6_K_r1_f32";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stage {
    DecodeDownQ6k,
}

impl Stage {
    #[cfg(test)]
    pub(crate) const ALL: [Self; 1] = [Self::DecodeDownQ6k];

    #[cfg(test)]
    const fn bit(self) -> u8 {
        1 << self as u8
    }

    fn configured(self) -> bool {
        match self {
            Self::DecodeDownQ6k => decode_down_q6k_env(),
        }
    }
}

#[cfg(test)]
thread_local! {
    static OVERRIDE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    static Q6K_R1_M5_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_q6k_r1_m5_override<R>(value: bool, work: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            Q6K_R1_M5_OVERRIDE.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(Q6K_R1_M5_OVERRIDE.with(|s| s.replace(Some(value))));
    work()
}

fn q6k_r1_m5_enabled() -> bool {
    let flag = decode_down_q6k_r1_m5_flag();
    #[cfg(test)]
    let flag = Q6K_R1_M5_OVERRIDE.with(|s| s.get().unwrap_or(flag));
    flag
}

/// Run `f` with exactly `stages` enabled on this thread, whatever the
/// environment says (an empty slice is the `expert_native`/generic route).
#[cfg(test)]
pub(crate) fn with_stages<R>(stages: &[Stage], f: impl FnOnce() -> R) -> R {
    struct Restore(Option<u8>);
    impl Drop for Restore {
        fn drop(&mut self) {
            OVERRIDE.with(|slot| slot.set(self.0));
        }
    }
    let mask = stages.iter().fold(0, |mask, stage| mask | stage.bit());
    let previous = OVERRIDE.with(|slot| slot.replace(Some(mask)));
    let _restore = Restore(previous);
    f()
}

fn enabled(stage: Stage) -> bool {
    #[cfg(test)]
    if let Some(mask) = OVERRIDE.with(|slot| slot.get()) {
        return mask & stage.bit() != 0;
    }
    stage.configured()
}

/// The shape the ordinary Qwen MoE kernels are tuned and qualified for.
pub(super) fn geometry_qualified(g: Qwen4ExpMoeMetalGeometry) -> bool {
    (
        g.hidden_size,
        g.routed_intermediate_size,
        g.expert_count,
        g.experts_per_token,
    ) == (2_048, 512, 256, 8)
}

pub(super) fn decode_down_recipe(
    g: Qwen4ExpMoeMetalGeometry,
    down: GgmlType,
) -> Option<RoutedDownRecipe> {
    if !geometry_qualified(g) {
        return None;
    }
    let recipe = moe_routed_down_decode_selector(down)?;
    (recipe == RoutedDownRecipe::Q6K && enabled(Stage::DecodeDownQ6k)).then_some(recipe)
}

/// Singleton down through the shared decode recipe, finishing the weighted
/// sum into `output` whichever way the recipe splits it.
pub(super) fn encode_decode_down(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    recipe: RoutedDownRecipe,
    weights: Qwen4ExpMoeMetalWeights<'_>,
    buffers: Qwen4ExpMoeSingletonBuffers<'_>,
) -> Result<(), Qwen4ExpMoeError> {
    let g = weights.geometry;
    let is_m5_tier = ctx
        .device
        .supportsFamily(objc2_metal::MTLGPUFamily::Apple10)
        || ctx.tensor_ops_status().is_available();
    if recipe == RoutedDownRecipe::Q6K
        && is_m5_tier
        && q6k_r1_m5_enabled()
        && try_encode_q6k_r1(
            ctx,
            enc,
            weights.routed_down,
            buffers.routed_inner,
            buffers.topk_ids,
            buffers.topk_weights,
            buffers.output,
            g.routed_intermediate_size,
            g.hidden_size,
            g.expert_count,
            g.experts_per_token,
        )?
    {
        return Ok(());
    }
    let pending = encode_routed_down_decode(
        ctx,
        enc,
        recipe,
        weights.routed_down,
        buffers.routed_inner,
        buffers.topk_ids,
        buffers.topk_weights,
        buffers.routed_expert_output,
        buffers.output,
        g.hidden_size,
        g.routed_intermediate_size,
        g.expert_count,
        g.experts_per_token,
    )?;
    if pending {
        encode_moe_weighted_sum_f32(
            ctx,
            enc,
            buffers.routed_expert_output,
            buffers.topk_weights,
            buffers.output,
            g.hidden_size,
            g.experts_per_token,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn try_encode_q6k_r1(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    weight: &MetalTensor,
    inner: &MetalTensor,
    topk_idx: &MetalTensor,
    topk_w: &MetalTensor,
    out: &MetalTensor,
    n_in: usize,
    n_out: usize,
    n_expert: usize,
    topk: usize,
) -> Result<bool, MetalError> {
    if !n_in.is_multiple_of(256)
        || weight.dtype != GgmlType::Q6_K
        || inner.n_elements() as usize != topk * n_in
        || topk_idx.n_elements() as usize != topk
        || topk_w.n_elements() as usize != topk
        || out.n_elements() as usize != n_out
    {
        return Ok(false);
    }
    let pso = match ctx.pipeline(Q6K_R1_KERNEL) {
        Ok(p)
            if p.threadExecutionWidth() == 32
                && p.maxTotalThreadsPerThreadgroup() >= 64
                && p.staticThreadgroupMemoryLength() <= ctx.device.maxThreadgroupMemoryLength() =>
        {
            p
        }
        Ok(_) | Err(MetalError::NoFunction(_) | MetalError::Pipeline(_, _)) => return Ok(false),
        Err(e) => return Err(e),
    };
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Args {
        n_in: u32,
        n_out: u32,
        n_expert: u32,
        topk: u32,
    }
    enc.note_read(weight);
    enc.note_read(inner);
    enc.note_read(topk_idx);
    enc.note_read(topk_w);
    enc.note_write(out);
    enc.set_pipeline(&pso);
    enc.set_bytes(
        0,
        &Args {
            n_in: n_in as u32,
            n_out: n_out as u32,
            n_expert: n_expert as u32,
            topk: topk as u32,
        },
    );
    enc.set_tensor(1, weight);
    enc.set_tensor(2, inner);
    enc.set_tensor(3, topk_idx);
    enc.set_tensor(4, topk_w);
    enc.set_tensor(5, out);
    enc.dispatch(
        MTLSize {
            width: n_out.div_ceil(2),
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        },
    );
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::{encode_moe_down_weighted_sum_q6_K_f32, wait_completed};
    use objc2_metal::{MTLBuffer, MTLCommandQueue};

    #[test]
    fn m5_moe_down_q6k_r1_matches_incumbent_bits_with_tails_and_invalid_ids() {
        let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
            return;
        };
        let mut seed = 0x3141_5926_5358_9793u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };
        let (n_in, n_out, n_expert, topk) = (512usize, 259usize, 12usize, 8usize);
        let blocks = (n_in / 256) * n_out * n_expert;
        let mut w_bytes = vec![0u8; blocks * 210];
        for b in 0..blocks {
            let base = b * 210;
            for i in 0..208 {
                w_bytes[base + i] = (next() >> 56) as u8;
            }
            let d = half::f16::from_f32(((next() >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 0.1);
            w_bytes[base + 208..base + 210].copy_from_slice(&d.to_le_bytes());
        }
        let w = MetalTensor::from_bytes(
            &ctx,
            &w_bytes,
            vec![n_in as u64, n_out as u64, n_expert as u64],
            GgmlType::Q6_K,
        )
        .unwrap();
        let inner_v: Vec<f32> = (0..topk * n_in)
            .map(|_| ((next() >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 2.0)
            .collect();
        let inner = MetalTensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&inner_v),
            vec![(topk * n_in) as u64],
            GgmlType::F32,
        )
        .unwrap();
        // Mix valid, duplicate, negative, and out-of-range expert ids
        let idx_v = [0i32, 3, -1, 11, 12, 3, 7, 99];
        let idx = MetalTensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&idx_v),
            vec![topk as u64],
            GgmlType::I32,
        )
        .unwrap();
        let tw_v = [0.2f32, 0.15, 0.1, 0.12, 0.08, 0.11, 0.14, 0.1];
        let tw = MetalTensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&tw_v),
            vec![topk as u64],
            GgmlType::F32,
        )
        .unwrap();
        let out_r = MetalTensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&vec![f32::NAN; n_out]),
            vec![n_out as u64],
            GgmlType::F32,
        )
        .unwrap();
        let out_c = MetalTensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&vec![f32::NAN; n_out]),
            vec![n_out as u64],
            GgmlType::F32,
        )
        .unwrap();

        let cmd = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&cmd);
        encode_moe_down_weighted_sum_q6_K_f32(
            &ctx, &enc, &w, &inner, &idx, &tw, &out_r, n_in, n_out, n_expert, topk,
        )
        .unwrap();
        assert!(
            try_encode_q6k_r1(
                &ctx, &enc, &w, &inner, &idx, &tw, &out_c, n_in, n_out, n_expert, topk,
            )
            .unwrap()
        );
        enc.end();
        cmd.commit();
        wait_completed(&cmd).unwrap();

        let bits = |t: &MetalTensor| {
            let mut out = vec![0u32; n_out];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    t.buffer.contents().as_ptr().cast::<u32>(),
                    out.as_mut_ptr(),
                    n_out,
                );
            }
            out
        };
        assert_eq!(bits(&out_r), bits(&out_c), "q6k r1 bits mismatch");
    }
}
