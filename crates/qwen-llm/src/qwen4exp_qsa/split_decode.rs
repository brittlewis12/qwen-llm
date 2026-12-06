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
    /// Qwen4 singleton QSA split-merge on Apple10 / tensor-capable devices: spread 16 heads x 8 dim-slices across 128 threadgroups (1 simdgroup each) instead of 16, preserving identical F32 split summation order and gate math with no new buffers. Default on; set 0 to disable.
    default_on split_merge_m5_enabled,
    "QWEN_FN_QSA_SPLIT_MERGE_M5"
);

crate::env_flag!(
    /// Qwen4 singleton QSA split value accumulation on Apple10 / tensor-capable devices: contiguous 2x half4 value loads and 4x float2 partial stores per lane for Q16/KV2/D256, preserving exact chronological slot FMA order (bitwise equal) with no new buffers. Default off; set 1 to enable.
    default_off split_vec_m5_enabled,
    "QWEN_FN_QSA_SPLIT_VEC_M5"
);

#[cfg(test)]
thread_local! {
    static SPLIT_MERGE_M5_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static SPLIT_VEC_M5_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_split_vec_m5_override<R>(value: bool, work: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SPLIT_VEC_M5_OVERRIDE.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(SPLIT_VEC_M5_OVERRIDE.with(|s| s.replace(Some(value))));
    work()
}

fn split_vec_m5_active(ctx: &MetalContext, g: QwenSparseAttentionMetalGeometry) -> bool {
    let active = split_vec_m5_enabled();
    #[cfg(test)]
    let active = SPLIT_VEC_M5_OVERRIDE.with(|s| s.get().unwrap_or(active));
    active
        && g.query_heads == 16
        && g.kv_heads == 2
        && g.head_dim == 256
        && (ctx
            .device
            .supportsFamily(objc2_metal::MTLGPUFamily::Apple10)
            || ctx.tensor_ops_status().is_available())
}

#[cfg(test)]
pub(crate) fn with_split_merge_m5_override<R>(value: bool, work: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SPLIT_MERGE_M5_OVERRIDE.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(SPLIT_MERGE_M5_OVERRIDE.with(|s| s.replace(Some(value))));
    work()
}

fn split_merge_m5_active(ctx: &MetalContext, g: QwenSparseAttentionMetalGeometry) -> bool {
    let active = split_merge_m5_enabled();
    #[cfg(test)]
    let active = SPLIT_MERGE_M5_OVERRIDE.with(|s| s.get().unwrap_or(active));
    active
        && g.query_heads == 16
        && g.kv_heads == 2
        && g.head_dim == 256
        && (ctx
            .device
            .supportsFamily(objc2_metal::MTLGPUFamily::Apple10)
            || ctx.tensor_ops_status().is_available())
}

pub(crate) fn eligible(g: QwenSparseAttentionMetalGeometry, ids: usize) -> bool {
    enabled() && g.supports_split_decode() && ids >= MIN_IDS
}

pub(crate) fn splits_for(ids: usize) -> usize {
    ids.div_ceil(KEYS_PER_SPLIT).clamp(1, MAX_SPLITS)
}

pub(crate) fn preflight(ctx: &MetalContext) -> Result<(), Qwen4ExpQsaError> {
    for (name, threads) in [
        ("kernel_qwen4exp_qsa_attention_logits_f16", 256),
        ("kernel_qwen4exp_qsa_split_softmax_f32", 256),
        ("kernel_qwen4exp_qsa_split_f16", 128),
        ("kernel_qwen4exp_qsa_split_merge_f32", 32),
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
    let split_pso = if split_vec_m5_active(ctx, workspace.geometry) {
        match ctx.pipeline("kernel_qwen4exp_qsa_split_vec_m5_f16") {
            Ok(p) => p,
            Err(MetalError::NoFunction(_) | MetalError::Pipeline(_, _)) => {
                ctx.pipeline("kernel_qwen4exp_qsa_split_f16")?
            }
            Err(e) => return Err(e.into()),
        }
    } else {
        ctx.pipeline("kernel_qwen4exp_qsa_split_f16")?
    };
    enc.set_pipeline(&split_pso);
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
    let use_d8_m5 = split_merge_m5_active(ctx, workspace.geometry);
    let pso = if use_d8_m5 {
        match ctx.pipeline("kernel_qwen4exp_qsa_split_merge_d8_m5_f32") {
            Ok(p) => Some(p),
            Err(MetalError::NoFunction(_) | MetalError::Pipeline(_, _)) => None,
            Err(e) => return Err(e.into()),
        }
    } else {
        None
    };
    if let Some(pso) = pso {
        enc.set_pipeline(&pso);
        enc.set_bytes(0, &args);
        enc.set_tensor(1, scratch);
        enc.set_tensor(2, &workspace.raw_gate);
        enc.set_tensor(3, output);
        enc.dispatch(
            MTLSize {
                width: workspace.geometry.query_heads,
                height: 8,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    } else {
        let pso = ctx.pipeline("kernel_qwen4exp_qsa_split_merge_f32")?;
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
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::{MTLCommandBuffer, MTLCommandQueue};

    #[test]
    fn m5_qsa_split_merge_d8_matches_incumbent_bits() {
        let ctx = MetalContext::new().unwrap();
        let Ok(d8_pso) = ctx.pipeline("kernel_qwen4exp_qsa_split_merge_d8_m5_f32") else {
            return;
        };
        let inc_pso = ctx.pipeline("kernel_qwen4exp_qsa_split_merge_f32").unwrap();
        let heads = 16usize;
        let splits = 64usize;
        let mut s = 0xfeed_face_cafe_beefu64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s
        };
        let mut partials = vec![0.0f32; heads * splits * 258];
        for h in 0..heads {
            // Test both positive denominator and zero denominator edge case (head 15).
            partials[h * splits * 258] = if h == 15 { 0.0 } else { 1.5 + h as f32 * 0.25 };
            for sp in 0..splits {
                for d in 0..256 {
                    let v = (((next() >> 48) as i32 % 2001) - 1000) as f32 / 1024.0;
                    partials[(h * splits + sp) * 258 + 2 + d] = v;
                }
            }
        }
        let gate: Vec<f32> = (0..heads * 256)
            .map(|_| (((next() >> 48) as i32 % 2001) - 1000) as f32 / 512.0)
            .collect();
        let partials_t = MetalTensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&partials),
            vec![partials.len() as u64],
            GgmlType::F32,
        )
        .unwrap();
        let gate_t = MetalTensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&gate),
            vec![gate.len() as u64],
            GgmlType::F32,
        )
        .unwrap();
        let out_inc = MetalTensor::zeros_f32(&ctx, vec![(heads * 256) as u64]).unwrap();
        let out_d8 = MetalTensor::zeros_f32(&ctx, vec![(heads * 256) as u64]).unwrap();
        let args = Args {
            ids: 2048,
            capacity: 8192,
            splits: splits as u32,
            keys_per_split: 32,
            row_stride: 2048,
            heads_per_kv: 8,
        };
        let cmd = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&cmd);
        enc.set_pipeline(&inc_pso);
        enc.set_bytes(0, &args);
        enc.set_tensor(1, &partials_t);
        enc.set_tensor(2, &gate_t);
        enc.set_tensor(3, &out_inc);
        enc.dispatch(
            MTLSize {
                width: heads,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
        enc.set_pipeline(&d8_pso);
        enc.set_bytes(0, &args);
        enc.set_tensor(1, &partials_t);
        enc.set_tensor(2, &gate_t);
        enc.set_tensor(3, &out_d8);
        enc.dispatch(
            MTLSize {
                width: heads,
                height: 8,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
        enc.end();
        cmd.commit();
        cmd.waitUntilCompleted();
        let read_f32 = |t: &MetalTensor, len: usize| unsafe {
            std::slice::from_raw_parts(
                t.buffer
                    .contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(t.offset as usize)
                    .cast::<f32>(),
                len,
            )
            .to_vec()
        };
        let a = read_f32(&out_d8, heads * 256);
        let b = read_f32(&out_inc, heads * 256);
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "split_merge mismatch at {i}");
        }
    }

    #[test]
    fn m5_qsa_split_vec_matches_incumbent_bits() {
        let ctx = MetalContext::new().unwrap();
        let Ok(vec_pso) = ctx.pipeline("kernel_qwen4exp_qsa_split_vec_m5_f16") else {
            return;
        };
        let inc_pso = ctx.pipeline("kernel_qwen4exp_qsa_split_f16").unwrap();
        let heads = 16usize;
        let kv_heads = 2usize;
        let capacity = 128usize;
        let id_count = 95usize;
        let splits = splits_for(id_count);
        let row_stride = 128usize;
        let mut s = 0xabcd_ef01_2345_6789u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s
        };
        let masses: Vec<f32> = (0..heads * row_stride)
            .map(|_| ((next() >> 40) as f32 / (1u32 << 24) as f32) * 0.25)
            .collect();
        let values: Vec<half::f16> = (0..capacity * kv_heads * 256)
            .map(|_| half::f16::from_f32(((next() >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 4.0))
            .collect();
        let ids: Vec<i32> = (0..id_count)
            .map(|i| {
                if i % 17 == 0 {
                    -1
                } else if i % 29 == 0 {
                    capacity as i32 + 5
                } else {
                    (next() as usize % capacity) as i32
                }
            })
            .collect();
        let masses_t = MetalTensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&masses),
            vec![masses.len() as u64],
            GgmlType::F32,
        )
        .unwrap();
        let values_t = MetalTensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&values),
            vec![values.len() as u64],
            GgmlType::F16,
        )
        .unwrap();
        let ids_t = MetalTensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&ids),
            vec![ids.len() as u64],
            GgmlType::I32,
        )
        .unwrap();
        let p_inc = MetalTensor::zeros_f32(&ctx, vec![(heads * splits * 258) as u64]).unwrap();
        let p_vec = MetalTensor::zeros_f32(&ctx, vec![(heads * splits * 258) as u64]).unwrap();
        let args = Args {
            ids: id_count as u32,
            capacity: capacity as u32,
            splits: splits as u32,
            keys_per_split: KEYS_PER_SPLIT as u32,
            row_stride: row_stride as u32,
            heads_per_kv: 8,
        };
        let cmd = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&cmd);
        for (pso, dst) in [(&inc_pso, &p_inc), (&vec_pso, &p_vec)] {
            enc.set_pipeline(pso);
            enc.set_bytes(0, &args);
            enc.set_tensor(1, &masses_t);
            enc.set_tensor(3, &values_t);
            enc.set_tensor(4, &ids_t);
            enc.set_tensor(5, dst);
            enc.dispatch(
                MTLSize {
                    width: splits,
                    height: kv_heads,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
        }
        enc.end();
        cmd.commit();
        cmd.waitUntilCompleted();
        let read_f32 = |t: &MetalTensor, len: usize| unsafe {
            std::slice::from_raw_parts(
                t.buffer
                    .contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(t.offset as usize)
                    .cast::<f32>(),
                len,
            )
            .to_vec()
        };
        let a = read_f32(&p_vec, heads * splits * 258);
        let b = read_f32(&p_inc, heads * splits * 258);
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "split_vec mismatch at {i}");
        }
    }
}
