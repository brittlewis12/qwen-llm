//! Decode attention with the value accumulation split across key ranges.
//!
//! The incumbent kernel runs one threadgroup per query head looping over
//! every selected key, so at the 2,048-key budget it occupies one
//! threadgroup per query head and reads each value row once per query head.
//! The split path keeps the incumbent logits and global softmax, then accumulates
//! values over `splits` key ranges per KV head (up to 128 threadgroups,
//! each value row read once per KV head) and merges the partials with the
//! sigmoid gate. Only the F32 summation order of the value sum changes.
use super::*;

/// Per head: `splits` partial records of `[denominator, pad, 256 dims]`.
pub(crate) const SCRATCH_FLOATS: usize = 24 * MAX_SPLITS * 258;
const MAX_SPLITS: usize = 64;
const KEYS_PER_SPLIT: usize = 32;
/// Below this many selected keys the incumbent single-pass kernel is used:
/// the split path costs two extra dispatches, and short key lists finish
/// inside one threadgroup's loop before that overhead pays back.
pub(crate) const MIN_IDS: usize = 256;

crate::env_flag!(
    /// Split QSA decode value accumulation over key ranges on qualified
    /// head geometries. Default on; set 0 for chronological single-pass attention.
    default_on enabled,
    "QWEN_FN_QSA_SPLIT_DECODE"
);

crate::env_flag!(
    /// Flash-Next QSA split decode merge with 256 threads per head (1 thread per head dim, exact-order bitwise with tg=32). Set to 0 for the tg=32 merge kernel.
    default_on merge_tg256_enabled,
    "QWEN_FN_QSA_SPLIT_MERGE_TG256"
);

fn merge_kernel_and_threads(head_dim: usize) -> (&'static str, usize) {
    if head_dim == 256 && merge_tg256_enabled() {
        ("kernel_qwen4exp_qsa_split_merge_tg256_f32", 256)
    } else {
        ("kernel_qwen4exp_qsa_split_merge_f32", 32)
    }
}

pub(crate) fn eligible(g: QwenSparseAttentionMetalGeometry, ids: usize) -> bool {
    enabled() && g.supports_split_decode() && ids >= MIN_IDS
}

pub(crate) fn splits_for(ids: usize) -> usize {
    ids.div_ceil(KEYS_PER_SPLIT).clamp(1, MAX_SPLITS)
}

pub(crate) fn preflight(ctx: &MetalContext) -> Result<(), Qwen4ExpQsaError> {
    let (merge_name, merge_threads) = merge_kernel_and_threads(256);
    for (name, threads) in [
        ("kernel_qwen4exp_qsa_attention_logits_f16", 256),
        ("kernel_qwen4exp_qsa_split_softmax_f32", 256),
        ("kernel_qwen4exp_qsa_split_f16", 128),
        (merge_name, merge_threads),
    ] {
        let pso = ctx.pipeline(name)?;
        validate_cooperative_pipeline_threads(
            name,
            pso.threadExecutionWidth(),
            pso.maxTotalThreadsPerThreadgroup(),
            threads,
            pso.staticThreadgroupMemoryLength(),
            if name == "kernel_qwen4exp_qsa_split_softmax_f32" {
                ATTENTION_SCRATCH_BYTES
            } else {
                0
            },
            ctx.device.maxThreadgroupMemoryLength(),
        )?;
    }
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Args {
    ids: u32,
    capacity: u32,
    splits: u32,
    keys_per_split: u32,
    row_stride: u32,
    heads_per_kv: u32,
}

pub(super) fn encode_singleton_policy(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    workspace: &QwenSparseAttentionMetalWorkspace,
    scratch: &MetalTensor,
    ids: usize,
    singleton: bool,
) -> Result<(), MetalError> {
    encode_to_inner(
        ctx,
        enc,
        workspace,
        scratch,
        &workspace.attention,
        ids,
        singleton,
    )
}

pub(super) fn encode_to(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    workspace: &QwenSparseAttentionMetalWorkspace,
    scratch: &MetalTensor,
    output: &MetalTensor,
    ids: usize,
) -> Result<(), MetalError> {
    encode_to_inner(ctx, enc, workspace, scratch, output, ids, false)
}

fn encode_to_inner(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    workspace: &QwenSparseAttentionMetalWorkspace,
    scratch: &MetalTensor,
    output: &MetalTensor,
    ids: usize,
    singleton: bool,
) -> Result<(), MetalError> {
    let splits = splits_for(ids);
    let args = Args {
        ids: ids as u32,
        capacity: workspace.geometry.capacity as u32,
        splits: splits as u32,
        keys_per_split: ids.div_ceil(splits).max(1) as u32,
        row_stride: workspace.geometry.output_width() as u32,
        heads_per_kv: (workspace.geometry.query_heads / workspace.geometry.kv_heads) as u32,
    };
    if ids > 0 {
        encode_attention_logits_inner(ctx, enc, workspace, ids, singleton)?;
    }
    enc.set_pipeline(&ctx.pipeline("kernel_qwen4exp_qsa_split_softmax_f32")?);
    enc.set_bytes(0, &args);
    enc.set_tensor(1, &workspace.attention_logits);
    enc.set_tensor(2, scratch);
    enc.set_threadgroup_memory(0, ATTENTION_SCRATCH_BYTES);
    enc.dispatch(
        MTLSize {
            width: workspace.geometry.query_heads,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    let pso = ctx.pipeline("kernel_qwen4exp_qsa_split_f16")?;
    enc.set_pipeline(&pso);
    enc.set_bytes(0, &args);
    enc.set_tensor(1, &workspace.attention_logits);
    enc.set_tensor(3, &workspace.value_cache);
    enc.set_tensor(4, &workspace.token_ids);
    enc.set_tensor(5, scratch);
    enc.dispatch(
        MTLSize {
            width: splits,
            height: workspace.geometry.kv_heads,
            depth: 1,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    let (merge_name, merge_threads) = merge_kernel_and_threads(workspace.geometry.head_dim);
    let pso = ctx.pipeline(merge_name)?;
    enc.set_pipeline(&pso);
    enc.set_bytes(0, &args);
    enc.set_tensor(1, scratch);
    enc.set_tensor(2, &workspace.raw_gate);
    enc.set_tensor(3, output);
    enc.dispatch(
        MTLSize {
            width: workspace.geometry.query_heads,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: merge_threads,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}
