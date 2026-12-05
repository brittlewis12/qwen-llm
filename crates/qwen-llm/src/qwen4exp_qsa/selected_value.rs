//! Full-band selected-prefill value reuse and parallel F32 accumulation. Storage belongs to the
//! session's packed scratch; these prepared pipelines own no tensor allocation.

use super::*;
use crate::metal::Pipeline;

pub(super) const SOFTMAX: &str = "kernel_qwen4exp_qsa_selected_softmax_gqa4_f32";
pub(super) const VALUE: &str = "kernel_qwen4exp_qsa_selected_value_gqa12_f32";
pub(super) const VALUE_GQA8: &str = "kernel_qwen4exp_qsa_selected_value_gqa8_f32";
pub(super) const SPLIT_VALUE: &str = "kernel_qwen4exp_qsa_selected_value_split8_f32";
const STATS_TGM: usize = 4 * ATTENTION_SCRATCH_FLOATS * size_of::<f32>();

crate::env_flag!(
    /// Parallel F32 selected-prefill value accumulation on qualified tensor or SIMD devices, default on for full N32 bands. Changes addition order with unchanged softmax, cache and operand precision. Set to 0 to retain chronological GQA12 accumulation for A/B or rollback; no additional GPU allocations.
    default_on split_value_enabled,
    "QWEN_FN_QSA_PREFILL_SPLIT_VALUE"
);

crate::env_flag!(
    /// Flash-Next selected QSA value vector accumulators below depth 32768 on the tensor tier, default on for qualified full N32 selected bands. Retains split8 arithmetic, F32 masses/F16 values and buffers. Set 0 to restore the prior 32768 depth boundary; QWEN_FN_QSA_VALUE_VECTOR=0 disables vector values at every depth.
    default_on shallow_vector_enabled,
    "QWEN_FN_QSA_SHALLOW_VALUE_VECTOR"
);

crate::env_flag!(
    /// Enable chronological GQA8 value reuse for full selected Qwen4 prefill
    /// bands (16 query heads, 2 KV at D256). Set 0 for incumbent packed GQA4.
    /// Decode reuse and Flash-Next routes are unchanged.
    default_on qwen4_value_enabled,
    "QWEN_FN_QSA_PREFILL_GQA8"
);

/// Incumbent decode/logit-reuse qualification. Do not widen with prefill.
pub(super) fn geometry_qualified(g: QwenSparseAttentionMetalGeometry) -> bool {
    (
        g.query_heads,
        g.kv_heads,
        g.head_dim,
        g.token_budget,
        g.ratio,
    ) == (24, 2, 256, 2048, 4)
}

fn gqa8_geometry(g: QwenSparseAttentionMetalGeometry) -> bool {
    (
        g.query_heads,
        g.kv_heads,
        g.head_dim,
        g.token_budget,
        g.ratio,
    ) == (16, 2, 256, 2048, 4)
}

pub(super) fn prefill_geometry_qualified(g: QwenSparseAttentionMetalGeometry) -> bool {
    geometry_qualified(g) || (gqa8_geometry(g) && qwen4_value_enabled())
}

pub(super) fn eligible(
    g: QwenSparseAttentionMetalGeometry,
    start_position: usize,
    query_count: usize,
    gqa4_enabled: bool,
) -> bool {
    gqa4_enabled
        && prefill_geometry_qualified(g)
        && query_count == DENSE_PACKED_QUERY_TILE
        && start_position >= 2051
        && g.capacity <= i32::MAX as usize
        && start_position
            .checked_add(query_count)
            .is_some_and(|end| end <= g.capacity)
}

pub(super) fn capacity_supported(
    simd_width: usize,
    max_threads: usize,
    static_bytes: usize,
    dynamic: usize,
    limit: usize,
) -> bool {
    simd_width == 32
        && max_threads >= ATTENTION_THREADS
        && static_bytes
            .checked_add(dynamic)
            .is_some_and(|n| n <= limit)
}

fn pipeline_supported(pso: &Pipeline, dynamic: usize, limit: usize) -> bool {
    capacity_supported(
        pso.threadExecutionWidth(),
        pso.maxTotalThreadsPerThreadgroup(),
        pso.staticThreadgroupMemoryLength(),
        dynamic,
        limit,
    )
}

fn optional_pipeline(ctx: &MetalContext, name: &str) -> Result<Option<Pipeline>, MetalError> {
    match ctx.pipeline(name) {
        Ok(pso) => Ok(Some(pso)),
        Err(MetalError::NoFunction(_) | MetalError::Pipeline(_, _)) => Ok(None),
        Err(error) => Err(error),
    }
}

pub(super) struct Pipelines {
    softmax: Pipeline,
    value: Pipeline,
    split_value: Option<Pipeline>,
    vector_value: Option<Pipeline>,
    split_from: usize,
    vector_from: usize,
    device: u64,
    query_heads: usize,
}

impl Pipelines {
    pub(super) fn prepare_for(
        ctx: &MetalContext,
        g: QwenSparseAttentionMetalGeometry,
        query_tile: usize,
        gqa4_enabled: bool,
    ) -> Result<Option<Self>, MetalError> {
        if !gqa4_enabled || !prefill_geometry_qualified(g) || query_tile != DENSE_PACKED_QUERY_TILE
        {
            return Ok(None);
        }
        // Keep Qwen4 chronological until a split-value variant is measured.
        Self::prepare_for_heads(
            ctx,
            g.query_heads,
            g.query_heads == 24 && split_value_enabled(),
        )
    }

    /// Optional capability: absence or an unsupported PSO selects the incumbent
    /// before any encoding. Other errors, and all binding errors, propagate.
    pub(super) fn prepare(ctx: &MetalContext) -> Result<Option<Self>, MetalError> {
        Self::prepare_with_split(ctx, split_value_enabled())
    }

    pub(super) fn prepare_with_split(
        ctx: &MetalContext,
        split_enabled: bool,
    ) -> Result<Option<Self>, MetalError> {
        Self::prepare_for_heads(ctx, 24, split_enabled)
    }

    pub(super) fn prepare_for_heads(
        ctx: &MetalContext,
        query_heads: usize,
        split_enabled: bool,
    ) -> Result<Option<Self>, MetalError> {
        let Some(softmax) = optional_pipeline(ctx, SOFTMAX)? else {
            return Ok(None);
        };
        let Some(value) =
            optional_pipeline(ctx, if query_heads == 16 { VALUE_GQA8 } else { VALUE })?
        else {
            return Ok(None);
        };
        let limit = ctx.device.maxThreadgroupMemoryLength();
        if !pipeline_supported(&softmax, STATS_TGM, limit) || !pipeline_supported(&value, 0, limit)
        {
            return Ok(None);
        }
        let tensor = ctx.tensor_ops_status().is_available();
        let vector_value = if split_enabled {
            super::prefill_reuse::value_pipeline(ctx)?
        } else {
            None
        };
        Ok(Some(Self {
            softmax,
            value,
            split_value: if split_enabled
                && super::prefill_reuse::simd_available(ctx)
                && (tensor || vector_value.is_some())
            {
                optional_pipeline(ctx, SPLIT_VALUE)?.filter(|p| pipeline_supported(p, 0, limit))
            } else {
                None
            },
            // Neither split variant pays at the M4 dense frontier. Extend only
            // deep selected bands on SIMD devices. The tensor tier may extend vector values.
            vector_value,
            vector_from: if tensor && shallow_vector_enabled() {
                2051
            } else {
                32768
            },
            split_from: if tensor { 0 } else { 32768 },
            device: ctx.device.registryID(),
            query_heads,
        }))
    }

    pub(super) fn validate_support(&self, ctx: &MetalContext) -> Result<(), Qwen4ExpQsaError> {
        let limit = ctx.device.maxThreadgroupMemoryLength();
        if self.device != ctx.device.registryID()
            || !pipeline_supported(&self.softmax, STATS_TGM, limit)
            || !pipeline_supported(&self.value, 0, limit)
            || self
                .split_value
                .as_ref()
                .is_some_and(|p| !pipeline_supported(p, 0, limit))
            || self
                .vector_value
                .as_ref()
                .is_some_and(|p| !pipeline_supported(p, 0, limit))
        {
            return invalid("selected value pipelines do not support this context");
        }
        Ok(())
    }

    pub(super) fn uses_split(&self, n: usize, start: usize) -> bool {
        n == DENSE_PACKED_QUERY_TILE && start >= self.split_from && self.split_value.is_some()
    }

    pub(super) fn uses_vector(&self, n: usize, start: usize) -> bool {
        self.uses_split(n, start) && start >= self.vector_from && self.vector_value.is_some()
    }

    /// The direct leaf accepts N1..32 for product-metallib qualification. Only
    /// `eligible` selects it in production, and that requires an actual N32 band.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn validate(
        &self,
        ctx: &MetalContext,
        enc: &KernelEncoder,
        gate: &MetalTensor,
        cache: &MetalTensor,
        ids: &MetalTensor,
        counts: &MetalTensor,
        status: &MetalTensor,
        logits: &MetalTensor,
        output: &MetalTensor,
        denominators: &MetalTensor,
        g: QwenSparseAttentionMetalGeometry,
        start: usize,
        n: usize,
    ) -> Result<(), Qwen4ExpQsaError> {
        if !prefill_geometry_qualified(g)
            || self.query_heads != g.query_heads
            || !(1..=32).contains(&n)
            || start < 2051
            || g.capacity > i32::MAX as usize
            || start.checked_add(n).is_none_or(|end| end > g.capacity)
        {
            return invalid("selected value leaf requires a bounded released selected band");
        }
        g.validate(g.capacity)?;
        validate_encoder(ctx, enc)?;
        self.validate_support(ctx)?;
        let rows = n as u64;
        let heads = g.query_heads as u64;
        let denominator_rows = match denominators.shape.as_slice() {
            [h, capacity] if *h == heads && (rows..=32).contains(capacity) => *capacity,
            _ => {
                return invalid("selected value denominator shape must cover N rows within 1..=32");
            }
        };
        for (name, tensor, dtype, shape, writable) in [
            (
                "selected value query/gate",
                gate,
                GgmlType::F32,
                &[g.query_projection_width() as u64, rows][..],
                false,
            ),
            (
                "selected value cache",
                cache,
                GgmlType::F16,
                &[256, 2, g.capacity as u64][..],
                false,
            ),
            (
                "selected value IDs",
                ids,
                GgmlType::I32,
                &[2051, rows][..],
                false,
            ),
            (
                "selected value counts",
                counts,
                GgmlType::I32,
                &[rows][..],
                false,
            ),
            (
                "selected value status",
                status,
                GgmlType::I32,
                &[rows][..],
                false,
            ),
            (
                "selected value logits",
                logits,
                GgmlType::F32,
                &[2051, heads, rows][..],
                true,
            ),
            (
                "selected value output",
                output,
                GgmlType::F32,
                &[g.query_width() as u64, rows][..],
                true,
            ),
            (
                "selected value denominators",
                denominators,
                GgmlType::F32,
                &[heads, denominator_rows][..],
                true,
            ),
        ] {
            require_tensor(name, tensor, dtype, shape, writable)?;
        }
        let tensors = [
            ("selected value query/gate", gate),
            ("selected value cache", cache),
            ("selected value IDs", ids),
            ("selected value counts", counts),
            ("selected value status", status),
            ("selected value logits", logits),
            ("selected value output", output),
            ("selected value denominators", denominators),
        ];
        require_same_device(ctx, &tensors)?;
        require_disjoint(&tensors)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode(
        &self,
        ctx: &MetalContext,
        enc: &KernelEncoder,
        gate: &MetalTensor,
        cache: &MetalTensor,
        ids: &MetalTensor,
        counts: &MetalTensor,
        status: &MetalTensor,
        logits: &MetalTensor,
        output: &MetalTensor,
        denominators: &MetalTensor,
        g: QwenSparseAttentionMetalGeometry,
        start: usize,
        n: usize,
    ) -> Result<(), MetalError> {
        self.validate(
            ctx,
            enc,
            gate,
            cache,
            ids,
            counts,
            status,
            logits,
            output,
            denominators,
            g,
            start,
            n,
        )
        .map_err(|error| match error {
            Qwen4ExpQsaError::Metal(error) => error,
            error => MetalError::BadShape {
                kernel: VALUE,
                detail: error.to_string(),
            },
        })?;
        let args = packed_attention_args(g, start, n);
        enc.set_pipeline(&self.softmax);
        enc.set_bytes(0, &args);
        enc.set_tensor(1, counts);
        enc.set_tensor(2, status);
        enc.set_tensor(3, logits);
        enc.set_tensor(4, denominators);
        enc.set_threadgroup_memory(0, STATS_TGM);
        enc.dispatch(
            size(g.query_heads / g.kv_heads / 4, g.kv_heads, n),
            size(256, 1, 1),
        );
        let split = self.uses_split(n, start);
        enc.set_pipeline(if self.uses_vector(n, start) {
            self.vector_value.as_ref().unwrap()
        } else if split {
            self.split_value.as_ref().unwrap()
        } else {
            &self.value
        });
        enc.set_bytes(0, &args);
        enc.set_tensor(1, gate);
        enc.set_tensor(2, cache);
        enc.set_tensor(3, ids);
        enc.set_tensor(4, counts);
        enc.set_tensor(5, status);
        enc.set_tensor(6, logits);
        enc.set_tensor(7, output);
        enc.set_tensor(8, denominators);
        enc.set_threadgroup_memory(0, 0);
        enc.dispatch(size(if split { 8 } else { 1 }, 2, n), size(256, 1, 1));
        Ok(())
    }
}

fn size(width: usize, height: usize, depth: usize) -> MTLSize {
    MTLSize {
        width,
        height,
        depth,
    }
}
