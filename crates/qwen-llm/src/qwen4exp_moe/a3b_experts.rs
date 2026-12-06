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

crate::env_flag!(
    /// Singleton decode routed down for Q6_K banks through the ordinary Qwen MoE fused weighted-sum kernel; set to 0 to keep `expert_native`.
    default_on decode_down_q6k_env,
    "QWEN4EXP_A3B_DECODE_DOWN_Q6K"
);
crate::env_flag!(
    /// Metal 4 grouped-expert prefill tensor tiles for the A3B-shaped Qwen4 geometry (H2048/F512/E256/top-8, Q4_K gate/up and Q5_K/Q6_K down, 512..=2048 rows); set to 0 to keep the generic grouped kernels. Also respects QWEN_A3B_EXPERT_PREFILL_TENSOR=0, QWEN_SHORT_APPEND_TENSOR=0, and QWEN_EXPERT_TENSOR_TILE=0.
    default_on prefill_tensor_env,
    "QWEN4EXP_A3B_PREFILL_TENSOR"
);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stage {
    DecodeDownQ6k,
    PrefillTensor,
}

impl Stage {
    #[cfg(test)]
    pub(crate) const ALL: [Self; 2] = [Self::DecodeDownQ6k, Self::PrefillTensor];

    #[cfg(test)]
    const fn bit(self) -> u8 {
        1 << self as u8
    }

    fn configured(self) -> bool {
        match self {
            Self::DecodeDownQ6k => decode_down_q6k_env(),
            Self::PrefillTensor => prefill_tensor_env(),
        }
    }
}

#[cfg(test)]
thread_local! {
    static OVERRIDE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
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

/// Disable only `Stage::PrefillTensor` on this thread, leaving decode and
/// other routes at their configured values.
#[cfg(test)]
pub(crate) fn without_prefill_tensor<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(Option<u8>);
    impl Drop for Restore {
        fn drop(&mut self) {
            OVERRIDE.with(|slot| slot.set(self.0));
        }
    }
    let current = OVERRIDE
        .with(|slot| slot.get())
        .unwrap_or_else(|| u8::from(decode_down_q6k_env()) | (u8::from(prefill_tensor_env()) << 1));
    let previous = OVERRIDE.with(|slot| slot.replace(Some(current & !Stage::PrefillTensor.bit())));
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

pub(super) fn prefill_tensor_roles(
    ctx: &MetalContext,
    weights: Qwen4ExpMoeMetalWeights<'_>,
    tokens: usize,
) -> [bool; 2] {
    if !enabled(Stage::PrefillTensor) || !crate::metal::moe_grouped_tensor_selected(ctx) {
        return [false, false];
    }
    let g = weights.geometry;
    crate::metal_forward::qwen_a3b_expert_prefill_tensor_roles_for_geometry(
        ctx,
        g.hidden_size,
        g.routed_intermediate_size,
        g.expert_count,
        g.experts_per_token,
        weights.routed_gate.dtype,
        weights.routed_up.dtype,
        weights.routed_down.dtype,
        tokens,
    )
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
