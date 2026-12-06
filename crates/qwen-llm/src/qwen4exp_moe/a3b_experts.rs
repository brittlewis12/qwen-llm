//! Routed experts for the Qwen3.6-35B-A3B-shaped Qwen4 geometry (hidden 2048,
//! expert width 512, 256 experts, top-8) through the kernels the ordinary
//! Qwen MoE path already tunes for that shape. `expert_native` and the
//! generic grouped kernels stay the parity reference and the rollback.
//!
//! Every stage is its own switch, per expert dtype, so each can be measured
//! and rolled back alone. Qualification is bound to the exact geometry: other
//! `qwen4exp` models (Flash-Next) never take these routes.

use super::*;
use crate::metal_forward::{
    RoutedDownRecipe, RoutedGateUpRecipe, encode_routed_down_decode, encode_routed_gate_up_decode,
    moe_routed_down_decode_selector, moe_routed_gate_up_decode_selector,
};

crate::env_flag!(
    /// Singleton decode routed gate/up for Q4_K banks through the ordinary Qwen MoE fused SwiGLU kernel; off keeps `expert_native`.
    default_off decode_gate_up_q4k_env,
    "QWEN4EXP_A3B_DECODE_GATE_UP_Q4K"
);
crate::env_flag!(
    /// Singleton decode routed gate/up for Q5_K banks through the ordinary Qwen MoE Q5_K kernels; off keeps `expert_native`.
    default_off decode_gate_up_q5k_env,
    "QWEN4EXP_A3B_DECODE_GATE_UP_Q5K"
);
crate::env_flag!(
    /// Singleton decode routed down for Q5_K banks through the ordinary Qwen MoE fused weighted-sum kernel; off keeps `expert_native`.
    default_off decode_down_q5k_env,
    "QWEN4EXP_A3B_DECODE_DOWN_Q5K"
);
crate::env_flag!(
    /// Singleton decode routed down for Q6_K banks through the ordinary Qwen MoE fused weighted-sum kernel; off keeps `expert_native`.
    default_off decode_down_q6k_env,
    "QWEN4EXP_A3B_DECODE_DOWN_Q6K"
);
crate::env_flag!(
    /// Packed prefill routed gate/up for Q4_K banks through the ordinary Qwen MoE grouped n16/n32 kernels; off keeps the generic grouped kernel.
    default_off prefill_gate_up_q4k_env,
    "QWEN4EXP_A3B_PREFILL_GATE_UP_Q4K"
);
crate::env_flag!(
    /// Packed prefill routed gate/up for Q5_K banks through the ordinary Qwen MoE grouped n16 kernel; off keeps the generic grouped kernel.
    default_off prefill_gate_up_q5k_env,
    "QWEN4EXP_A3B_PREFILL_GATE_UP_Q5K"
);
crate::env_flag!(
    /// Packed prefill routed down for Q5_K banks through the ordinary Qwen MoE grouped kernels; off keeps the generic grouped kernel.
    default_off prefill_down_q5k_env,
    "QWEN4EXP_A3B_PREFILL_DOWN_Q5K"
);
crate::env_flag!(
    /// Packed prefill routed down for Q6_K banks through the ordinary Qwen MoE grouped kernel; off keeps the generic grouped kernel.
    default_off prefill_down_q6k_env,
    "QWEN4EXP_A3B_PREFILL_DOWN_Q6K"
);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stage {
    DecodeGateUpQ4k,
    DecodeGateUpQ5k,
    DecodeDownQ5k,
    DecodeDownQ6k,
    PrefillGateUpQ4k,
    PrefillGateUpQ5k,
    PrefillDownQ5k,
    PrefillDownQ6k,
}

impl Stage {
    pub(crate) const ALL: [Self; 8] = [
        Self::DecodeGateUpQ4k,
        Self::DecodeGateUpQ5k,
        Self::DecodeDownQ5k,
        Self::DecodeDownQ6k,
        Self::PrefillGateUpQ4k,
        Self::PrefillGateUpQ5k,
        Self::PrefillDownQ5k,
        Self::PrefillDownQ6k,
    ];

    const fn bit(self) -> u8 {
        1 << self as u8
    }

    fn configured(self) -> bool {
        match self {
            Self::DecodeGateUpQ4k => decode_gate_up_q4k_env(),
            Self::DecodeGateUpQ5k => decode_gate_up_q5k_env(),
            Self::DecodeDownQ5k => decode_down_q5k_env(),
            Self::DecodeDownQ6k => decode_down_q6k_env(),
            Self::PrefillGateUpQ4k => prefill_gate_up_q4k_env(),
            Self::PrefillGateUpQ5k => prefill_gate_up_q5k_env(),
            Self::PrefillDownQ5k => prefill_down_q5k_env(),
            Self::PrefillDownQ6k => prefill_down_q6k_env(),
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

pub(super) fn decode_gate_up_recipe(
    g: Qwen4ExpMoeMetalGeometry,
    gate: GgmlType,
    up: GgmlType,
) -> Option<RoutedGateUpRecipe> {
    if !geometry_qualified(g) {
        return None;
    }
    let recipe = moe_routed_gate_up_decode_selector(gate, up)?;
    let stage = match recipe {
        RoutedGateUpRecipe::Q4K => Stage::DecodeGateUpQ4k,
        RoutedGateUpRecipe::Q5K => Stage::DecodeGateUpQ5k,
        _ => return None,
    };
    enabled(stage).then_some(recipe)
}

pub(super) fn decode_down_recipe(
    g: Qwen4ExpMoeMetalGeometry,
    down: GgmlType,
) -> Option<RoutedDownRecipe> {
    if !geometry_qualified(g) {
        return None;
    }
    let recipe = moe_routed_down_decode_selector(down)?;
    let stage = match recipe {
        RoutedDownRecipe::Q5K => Stage::DecodeDownQ5k,
        RoutedDownRecipe::Q6K => Stage::DecodeDownQ6k,
        _ => return None,
    };
    enabled(stage).then_some(recipe)
}

pub(super) fn prefill_gate_up_selected(
    g: Qwen4ExpMoeMetalGeometry,
    gate: GgmlType,
    up: GgmlType,
) -> bool {
    geometry_qualified(g)
        && match (gate, up) {
            (GgmlType::Q4_K, GgmlType::Q4_K) => enabled(Stage::PrefillGateUpQ4k),
            (GgmlType::Q5_K, GgmlType::Q5_K) => enabled(Stage::PrefillGateUpQ5k),
            _ => false,
        }
}

pub(super) fn prefill_down_selected(g: Qwen4ExpMoeMetalGeometry, down: GgmlType) -> bool {
    geometry_qualified(g)
        && match down {
            GgmlType::Q5_K => enabled(Stage::PrefillDownQ5k),
            GgmlType::Q6_K => enabled(Stage::PrefillDownQ6k),
            _ => false,
        }
}

/// Singleton gate/up through the shared decode recipe. `scratch` is the
/// routed-output buffer, dead until down, for the multi-pass recipes.
pub(super) fn encode_decode_gate_up(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    recipe: RoutedGateUpRecipe,
    input: &MetalTensor,
    weights: Qwen4ExpMoeMetalWeights<'_>,
    buffers: Qwen4ExpMoeSingletonBuffers<'_>,
) -> Result<(), Qwen4ExpMoeError> {
    let g = weights.geometry;
    encode_routed_gate_up_decode(
        ctx,
        enc,
        recipe,
        weights.routed_gate,
        weights.routed_up,
        input,
        buffers.topk_ids,
        buffers.routed_inner,
        buffers.routed_expert_output,
        g.hidden_size,
        g.routed_intermediate_size,
        g.expert_count,
        g.experts_per_token,
    )?;
    Ok(())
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
