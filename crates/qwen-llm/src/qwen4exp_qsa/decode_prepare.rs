use super::*;
use crate::qwen4exp_metal::decode_structure::{Lever, selected};

crate::env_flag!(
    /// Qwen4 M5 (tensor-capable tier) singleton QSA preparation packets: serial-order norm shared per head, pending index write and optional parallel pool publication, main Q/K normalization and F16 KV publication. Exact bitwise outputs; no new buffers. Set 0 for separate dispatches; QWEN_FN_QSA_POOL_PAR=0 retains priority for pool publication.
    default_off m5_qsa_prep_flag,
    "QWEN_FN_QWEN4_QSA_PREP_M5"
);

#[cfg(test)]
thread_local! {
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

fn m5_qsa_prep_enabled() -> bool {
    let flag = m5_qsa_prep_flag();
    #[cfg(test)]
    let flag = M5_OVERRIDE.with(|s| s.get().unwrap_or(flag));
    flag
}

fn eligible(ctx: &MetalContext, g: QwenSparseAttentionMetalGeometry) -> bool {
    let m5 = ctx.tensor_ops_status().is_available() && m5_qsa_prep_enabled();
    (selected(Lever::QsaPrep, ctx) || m5)
        && (
            g.hidden_size,
            g.query_heads,
            g.kv_heads,
            g.head_dim,
            g.index_query_heads,
            g.index_head_dim,
            g.ratio,
        ) == (2048, 16, 2, 256, 4, 128, 4)
}
fn pipeline(
    ctx: &MetalContext,
    name: &str,
    threads: usize,
) -> Result<Option<crate::metal::Pipeline>, MetalError> {
    match ctx.pipeline(name) {
        Ok(p)
            if p.threadExecutionWidth() == 32
                && p.maxTotalThreadsPerThreadgroup() >= threads
                && p.staticThreadgroupMemoryLength() <= ctx.device.maxThreadgroupMemoryLength() =>
        {
            Ok(Some(p))
        }
        Ok(_) | Err(MetalError::NoFunction(_) | MetalError::Pipeline(_, _)) => Ok(None),
        Err(e) => Err(e),
    }
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct IndexArgs {
    position: u32,
    rotary_dim: u32,
    theta: f32,
    eps: f32,
    publish: u32,
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MainArgs {
    position: u32,
    rotary_dim: u32,
    theta: f32,
    eps: f32,
}

/// None means no dispatch; Some(true) includes block publication, Some(false)
/// publishes pending only. Caller retains separate scalar pool when rolled back.
pub(super) fn index(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    w: &QwenSparseAttentionMetalWorkspace,
    query_norm: &MetalTensor,
    key_norm: &MetalTensor,
    position: usize,
    sequence: usize,
) -> Result<Option<bool>, MetalError> {
    let g = w.geometry;
    if !eligible(ctx, g) {
        return Ok(None);
    }
    let Some(p) = pipeline(ctx, "kernel_qwen4exp_qsa_index_prepare_qwen4", 128)? else {
        return Ok(None);
    };
    let publish = sequence.is_multiple_of(4)
        && (ctx.tensor_ops_status().is_available() || selected(Lever::Pool, ctx))
        && crate::env_flag::read_default_on(PARALLEL_POOL);
    enc.note_read(&w.index_query_raw);
    enc.note_read(query_norm);
    enc.note_write(&w.index_query);
    enc.note_read(&w.index_key_raw);
    enc.note_write(&w.pending_index_keys);
    if publish {
        enc.note_read(&w.pending_index_keys);
        enc.note_read(key_norm);
        enc.note_write(&w.compressed_index_keys);
    }
    enc.set_pipeline(&p);
    enc.set_bytes(
        0,
        &IndexArgs {
            position: position as u32,
            rotary_dim: g.rotary_dim as u32,
            theta: g.theta,
            eps: g.eps,
            publish: u32::from(publish),
        },
    );
    for (i, t) in [
        &w.index_query_raw,
        query_norm,
        &w.index_query,
        &w.index_key_raw,
        &w.pending_index_keys,
        key_norm,
        &w.compressed_index_keys,
    ]
    .into_iter()
    .enumerate()
    {
        enc.set_tensor(i + 1, t);
    }
    enc.dispatch(
        MTLSize {
            width: 5,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    Ok(Some(publish))
}

pub(super) fn main(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    w: &QwenSparseAttentionMetalWorkspace,
    query_norm: &MetalTensor,
    key_norm: &MetalTensor,
    position: usize,
) -> Result<bool, MetalError> {
    let g = w.geometry;
    if !eligible(ctx, g) {
        return Ok(false);
    }
    let Some(p) = pipeline(ctx, "kernel_qwen4exp_qsa_main_prepare_qwen4", 256)? else {
        return Ok(false);
    };
    for t in [
        &w.query_gate_projection,
        query_norm,
        &w.key_raw,
        key_norm,
        &w.value,
    ] {
        enc.note_read(t);
    }
    for t in [&w.query, &w.raw_gate, &w.key, &w.key_cache, &w.value_cache] {
        enc.note_write(t);
    }
    enc.set_pipeline(&p);
    enc.set_bytes(
        0,
        &MainArgs {
            position: position as u32,
            rotary_dim: g.rotary_dim as u32,
            theta: g.theta,
            eps: g.eps,
        },
    );
    for (i, t) in [
        &w.query_gate_projection,
        query_norm,
        &w.query,
        &w.raw_gate,
        &w.key_raw,
        key_norm,
        &w.key,
        &w.value,
        &w.key_cache,
        &w.value_cache,
    ]
    .into_iter()
    .enumerate()
    {
        enc.set_tensor(i + 1, t);
    }
    enc.dispatch(
        MTLSize {
            width: 18,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 256,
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
    fn bytes(t: &MetalTensor) -> Vec<u8> {
        unsafe {
            std::slice::from_raw_parts(
                t.buffer
                    .contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(t.offset as usize),
                t.n_bytes() as usize,
            )
            .to_vec()
        }
    }
    #[test]
    fn qwen4_qsa_preparation_packets_match_separate_bits() {
        let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
            return;
        };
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
            capacity: 2056,
            theta: 1_000_000.,
            eps: 1e-6,
        };
        if ctx.tensor_ops_status().is_available() {
            with_m5_override(false, || assert!(!eligible(&ctx, g)));
        }
        with_m5_override(true, || {
            if !eligible(&ctx, g) {
                return;
            }
            let mut seed = 0x83ef1a341u64;
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed % 20001) as f32 / 10000. - 1.
            };
            let mut a = QwenSparseAttentionMetalWorkspace::new(&ctx, g).unwrap();
            let mut b = QwenSparseAttentionMetalWorkspace::new(&ctx, g).unwrap();
            let mut fill = |shape: Vec<u64>| {
                let v: Vec<f32> = (0..shape.iter().product::<u64>())
                    .map(|_| next() * 3.)
                    .collect();
                MetalTensor::from_bytes(&ctx, bytemuck::cast_slice(&v), shape, GgmlType::F32)
                    .unwrap()
            };
            for (x, y) in [
                (&mut a.index_query_raw, &mut b.index_query_raw),
                (&mut a.index_key_raw, &mut b.index_key_raw),
                (&mut a.query_gate_projection, &mut b.query_gate_projection),
                (&mut a.key_raw, &mut b.key_raw),
                (&mut a.value, &mut b.value),
            ] {
                *x = fill(x.shape.clone());
                *y = x.clone();
            }
            // Pending's independent buffers start from the same bytes.
            a.pending_index_keys = fill(a.pending_index_keys.shape.clone());
            b.pending_index_keys = MetalTensor::from_bytes(
                &ctx,
                &bytes(&a.pending_index_keys),
                a.pending_index_keys.shape.clone(),
                GgmlType::F32,
            )
            .unwrap();
            let iq = fill(vec![128]);
            let ik = fill(vec![128]);
            let q = fill(vec![256]);
            let k = fill(vec![256]);
            for position in [0usize, 1, 2, 3, 4, 2047, 2050, 2051] {
                let cmd = ctx.queue.commandBuffer().unwrap();
                let enc = KernelEncoder::begin(&cmd);
                encode_norm_rope(
                    &ctx,
                    &enc,
                    &a.index_query_raw,
                    &iq,
                    &a.index_query,
                    4,
                    128,
                    64,
                    position,
                    g.theta,
                    g.eps,
                )
                .unwrap();
                encode_write_pending(&ctx, &enc, &a, position % 4).unwrap();
                if (position + 1) % 4 == 0 {
                    encode_pool_publish(&ctx, &enc, &a, &ik, position / 4, false).unwrap();
                }
                encode_qgate_norm_rope(&ctx, &enc, &a, &q, position).unwrap();
                encode_norm_rope(
                    &ctx, &enc, &a.key_raw, &k, &a.key, 2, 256, 64, position, g.theta, g.eps,
                )
                .unwrap();
                encode_publish_kv(&ctx, &enc, &a, position).unwrap();
                let published = index(&ctx, &enc, &b, &iq, &ik, position, position + 1)
                    .unwrap()
                    .unwrap();
                if (position + 1) % 4 == 0 && !published {
                    encode_pool_publish(&ctx, &enc, &b, &ik, position / 4, false).unwrap();
                }
                assert!(main(&ctx, &enc, &b, &q, &k, position).unwrap());
                enc.end();
                cmd.commit();
                crate::metal::wait_completed(&cmd).unwrap();
                for (x, y) in [
                    (&a.index_query, &b.index_query),
                    (&a.pending_index_keys, &b.pending_index_keys),
                    (&a.compressed_index_keys, &b.compressed_index_keys),
                    (&a.query, &b.query),
                    (&a.raw_gate, &b.raw_gate),
                    (&a.key, &b.key),
                    (&a.key_cache, &b.key_cache),
                    (&a.value_cache, &b.value_cache),
                ] {
                    assert!(
                        bytes(x) == bytes(y),
                        "position={position}, shape={:?}",
                        x.shape
                    );
                }
            }
        });
    }
}
