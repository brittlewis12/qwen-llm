use super::*;

const TREE_KERNEL: &str = "kernel_qwen4exp_topk_guarded_f32";
const SIMD_KERNEL: &str = "kernel_qwen4exp_topk_guarded_simd_f32";
const MEMBERS_KERNEL: &str = "kernel_qwen4exp_topk_guarded_simd_members_f32";

/// `0` keeps the tree-reduction guarded top-k; the default takes each round's
/// arg-max with SIMD reductions (same selection, ties, nonfinite fallback and
/// weights; 3 instead of ~11 barriers per selected expert).
const TOPK_SIMD_ENV: &str = "QWEN_FN_TOPK_SIMD";

/// The guarded top-k kernel this process dispatches.
pub(crate) fn kernel() -> &'static str {
    static SIMD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *SIMD.get_or_init(|| std::env::var(TOPK_SIMD_ENV).as_deref() != Ok("0")) {
        SIMD_KERNEL
    } else {
        TREE_KERNEL
    }
}

pub(crate) fn supported(ctx: &MetalContext) -> Result<bool, Qwen4ExpMoeError> {
    let p = ctx.pipeline(kernel())?;
    Ok(p.threadExecutionWidth() == 32
        && p.maxTotalThreadsPerThreadgroup() >= 512
        && p.staticThreadgroupMemoryLength()
            .checked_add(6144)
            .is_some_and(|bytes| bytes <= ctx.device.maxThreadgroupMemoryLength()))
}

pub(super) fn eligible(n: usize, k: usize) -> bool {
    // One lane per expert, the tree rollback halves its active range, and
    // both kernels have a 16-entry serial/softmax array.
    (32..=512).contains(&n) && n.is_power_of_two() && (1..=16).contains(&k)
}

pub(crate) fn preflight(ctx: &MetalContext) -> Result<(), Qwen4ExpMoeError> {
    require_pipeline_capacity(ctx, kernel(), 512, 6144)?;
    if ctx.pipeline(kernel())?.threadExecutionWidth() != 32 {
        return invalid("guarded top-k requires SIMD width32");
    }
    Ok(())
}

pub(crate) fn encode(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    logits: &MetalTensor,
    ids: &MetalTensor,
    weights: &MetalTensor,
) -> Result<(), Qwen4ExpMoeError> {
    let status = MetalTensor::zeros_i32(ctx, vec![1])?;
    encode_with_status(ctx, enc, logits, ids, weights, &status)
}

pub(crate) fn encode_with_status(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    logits: &MetalTensor,
    ids: &MetalTensor,
    weights: &MetalTensor,
    status: &MetalTensor,
) -> Result<(), Qwen4ExpMoeError> {
    validate_encoder(ctx, enc)?;
    let n = logits.shape.first().copied().unwrap_or(0) as usize;
    let k = ids.shape.first().copied().unwrap_or(0) as usize;
    if !eligible(n, k) {
        return invalid("guarded top-k requires power-of-two N=32..512 and K=1..16");
    }
    require_tensor(
        "guarded top-k logits",
        logits,
        GgmlType::F32,
        &[n as u64],
        false,
    )?;
    require_tensor("guarded top-k IDs", ids, GgmlType::I32, &[k as u64], true)?;
    require_tensor(
        "guarded top-k weights",
        weights,
        GgmlType::F32,
        &[k as u64],
        true,
    )?;
    require_tensor("guarded top-k status", status, GgmlType::I32, &[1], true)?;
    let tensors = [
        ("logits", logits),
        ("IDs", ids),
        ("weights", weights),
        ("status", status),
    ];
    require_same_device(ctx, &tensors)?;
    require_disjoint(&tensors)?;
    preflight(ctx)?;
    enc.set_pipeline(&ctx.pipeline(kernel())?);
    enc.set_bytes_slice(0, &[n as u32, k as u32]);
    enc.set_tensor(1, logits);
    enc.set_tensor(2, ids);
    enc.set_tensor(3, weights);
    enc.set_tensor(4, status);
    for slot in 0..3 {
        enc.set_threadgroup_memory(slot, n * 4);
    }
    enc.dispatch(
        objc2_metal::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: n,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

/// Encode one guarded top-k threadgroup per independent member. Returns false
/// without encoding when the SIMD kernel is rolled back or a layout/PSO does
/// not fit, so the caller can use the per-member route.
pub(crate) fn encode_members_with_status(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    logits: &[&MetalTensor],
    ids: &[&MetalTensor],
    weights: &[&MetalTensor],
    status: &[&MetalTensor],
) -> Result<bool, Qwen4ExpMoeError> {
    let b = logits.len();
    if b != ids.len() || b != weights.len() || b != status.len() || !(2..=4).contains(&b) {
        return Ok(false);
    }
    let n = logits[0].shape.first().copied().unwrap_or(0) as usize;
    let k = ids[0].shape.first().copied().unwrap_or(0) as usize;
    if kernel() != SIMD_KERNEL || !eligible(n, k) {
        return Ok(false);
    }
    validate_encoder(ctx, enc)?;
    let mut tensors: Vec<(&str, &MetalTensor)> = Vec::with_capacity(4 * b);
    for i in 0..b {
        require_tensor(
            "guarded top-k logits",
            logits[i],
            GgmlType::F32,
            &[n as u64],
            false,
        )?;
        require_tensor(
            "guarded top-k IDs",
            ids[i],
            GgmlType::I32,
            &[k as u64],
            true,
        )?;
        require_tensor(
            "guarded top-k weights",
            weights[i],
            GgmlType::F32,
            &[k as u64],
            true,
        )?;
        require_tensor("guarded top-k status", status[i], GgmlType::I32, &[1], true)?;
        tensors.extend([
            ("logits", logits[i]),
            ("IDs", ids[i]),
            ("weights", weights[i]),
            ("status", status[i]),
        ]);
    }
    require_same_device(ctx, &tensors)?;
    require_disjoint(&tensors)?;
    require_pipeline_capacity(ctx, MEMBERS_KERNEL, 512, 6144)?;
    if ctx.pipeline(MEMBERS_KERNEL)?.threadExecutionWidth() != 32 {
        return Ok(false);
    }
    enc.set_pipeline(&ctx.pipeline(MEMBERS_KERNEL)?);
    enc.set_bytes_slice(0, &[n as u32, k as u32]);
    for i in 0..4 {
        let j = i.min(b - 1);
        enc.set_tensor(1 + i, logits[j]);
        enc.set_tensor(5 + i, ids[j]);
        enc.set_tensor(9 + i, weights[j]);
        enc.set_tensor(13 + i, status[j]);
    }
    for slot in 0..3 {
        enc.set_threadgroup_memory(slot, n * 4);
    }
    enc.dispatch(
        objc2_metal::MTLSize {
            width: b,
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: n,
            height: 1,
            depth: 1,
        },
    );
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::{MTLCommandBuffer, MTLCommandQueue};

    fn run(
        ctx: &MetalContext,
        kernel: &str,
        logits: &[f32],
        k: usize,
    ) -> (Vec<i32>, Vec<u32>, i32) {
        let n = logits.len();
        let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        let input = MetalTensor::from_bytes(ctx, &bytes, vec![n as u64], GgmlType::F32).unwrap();
        let ids = MetalTensor::zeros_i32(ctx, vec![k as u64]).unwrap();
        let weights = MetalTensor::zeros_f32(ctx, vec![k as u64]).unwrap();
        let status = MetalTensor::zeros_i32(ctx, vec![1]).unwrap();
        let command = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&command);
        enc.set_pipeline(&ctx.pipeline(kernel).unwrap());
        enc.set_bytes_slice(0, &[n as u32, k as u32]);
        enc.set_tensor(1, &input);
        enc.set_tensor(2, &ids);
        enc.set_tensor(3, &weights);
        enc.set_tensor(4, &status);
        for slot in 0..3 {
            enc.set_threadgroup_memory(slot, n * 4);
        }
        enc.dispatch(
            objc2_metal::MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: n,
                height: 1,
                depth: 1,
            },
        );
        enc.end();
        command.commit();
        crate::metal::wait_completed(&command).expect("command buffer completed");
        let read = |t: &MetalTensor| unsafe {
            std::slice::from_raw_parts(
                t.buffer
                    .contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(t.offset as usize)
                    .cast::<u32>(),
                k,
            )
            .to_vec()
        };
        let idx = read(&ids).into_iter().map(|v| v as i32).collect();
        let word = unsafe { *(status.buffer.contents().as_ptr().cast::<i32>()) };
        (idx, read(&weights), word)
    }

    fn run_serial(ctx: &MetalContext, logits: &[f32], k: usize) -> (Vec<i32>, Vec<u32>, i32) {
        let n = logits.len();
        let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        let input = MetalTensor::from_bytes(ctx, &bytes, vec![n as u64], GgmlType::F32).unwrap();
        let ids = MetalTensor::zeros_i32(ctx, vec![k as u64]).unwrap();
        let weights = MetalTensor::zeros_f32(ctx, vec![k as u64]).unwrap();
        let status = MetalTensor::zeros_i32(ctx, vec![1]).unwrap();
        let command = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&command);
        crate::metal::encode_topk_logits_softmax_f32_status(
            ctx, &enc, &input, &ids, &weights, &status, n, k,
        )
        .unwrap();
        enc.end();
        command.commit();
        crate::metal::wait_completed(&command).expect("command buffer completed");
        let read = |t: &MetalTensor| unsafe {
            std::slice::from_raw_parts(
                t.buffer
                    .contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(t.offset as usize)
                    .cast::<u32>(),
                k,
            )
            .to_vec()
        };
        let idx = read(&ids).into_iter().map(|v| v as i32).collect();
        let word = unsafe { *(status.buffer.contents().as_ptr().cast::<i32>()) };
        (idx, read(&weights), word)
    }

    /// The SIMD guarded top-k selects the same experts in the same order with
    /// bit-identical weights as the tree kernel, including heavy ties, signed
    /// zeros, -inf entries and the nonfinite serial fallback.
    #[test]
    fn simd_guarded_topk_matches_tree_kernel() {
        let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
            return;
        };
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut cases: Vec<Vec<f32>> = Vec::new();
        for levels in [3u64, 7, 40, 1 << 20] {
            for _ in 0..6 {
                cases.push(
                    (0..512)
                        .map(|_| (next() % levels) as f32 * 0.25 - 2.0)
                        .collect(),
                );
            }
        }
        let mut zeros = vec![-1.0f32; 512];
        for (i, v) in zeros.iter_mut().enumerate().step_by(37) {
            *v = if i % 2 == 0 { 0.0 } else { -0.0 };
        }
        cases.push(zeros);
        let mut minus_inf = vec![f32::NEG_INFINITY; 512];
        minus_inf[300] = 1.0;
        minus_inf[7] = 1.0;
        cases.push(minus_inf);
        let mut nan = cases[0].clone();
        nan[123] = f32::NAN;
        cases.push(nan);
        let mut inf = cases[1].clone();
        inf[400] = f32::INFINITY;
        cases.push(inf);
        for (n, k) in [(512, 10), (256, 8), (32, 1), (64, 16)] {
            for (case, logits) in cases.iter().enumerate() {
                let logits = &logits[..n];
                let expected = run(&ctx, TREE_KERNEL, logits, k);
                assert_eq!(
                    run(&ctx, SIMD_KERNEL, logits, k),
                    expected,
                    "N={n} K={k} case {case} simd"
                );
                if logits.iter().all(|v| v.is_finite()) {
                    assert_eq!(
                        run_serial(&ctx, logits, k),
                        expected,
                        "N={n} K={k} case {case} serial"
                    );
                }
            }
        }
    }

    #[test]
    fn members_guarded_topk_matches_singleton_at_n256() {
        let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
            return;
        };
        let mut nonfinite = vec![0.0f32; 256];
        nonfinite[111] = f32::INFINITY;
        let rows = [
            (0..256).map(|i| (i % 11) as f32 - 5.0).collect::<Vec<_>>(),
            nonfinite,
        ];
        let logits: Vec<_> = rows
            .iter()
            .map(|row| {
                MetalTensor::from_bytes(&ctx, bytemuck::cast_slice(row), vec![256], GgmlType::F32)
                    .unwrap()
            })
            .collect();
        let ids: Vec<_> = (0..2)
            .map(|_| MetalTensor::zeros_i32(&ctx, vec![8]).unwrap())
            .collect();
        let weights: Vec<_> = (0..2)
            .map(|_| MetalTensor::zeros_f32(&ctx, vec![8]).unwrap())
            .collect();
        let status: Vec<_> = (0..2)
            .map(|_| MetalTensor::zeros_i32(&ctx, vec![1]).unwrap())
            .collect();
        let command = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&command);
        assert!(
            encode_members_with_status(
                &ctx,
                &enc,
                &logits.iter().collect::<Vec<_>>(),
                &ids.iter().collect::<Vec<_>>(),
                &weights.iter().collect::<Vec<_>>(),
                &status.iter().collect::<Vec<_>>(),
            )
            .unwrap()
        );
        enc.end();
        command.commit();
        crate::metal::wait_completed(&command).expect("command buffer completed");
        let bits = |t: &MetalTensor| unsafe {
            std::slice::from_raw_parts(
                t.buffer
                    .contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(t.offset as usize)
                    .cast::<u32>(),
                t.n_elements() as usize,
            )
            .to_vec()
        };
        for i in 0..2 {
            let expected = run(&ctx, SIMD_KERNEL, &rows[i], 8);
            assert_eq!(
                bits(&ids[i]),
                expected.0.iter().map(|&v| v as u32).collect::<Vec<_>>()
            );
            assert_eq!(bits(&weights[i]), expected.1);
            assert_eq!(bits(&status[i]), vec![expected.2 as u32]);
        }
    }

    #[test]
    fn nonfinite_guarded_topk_is_unique_and_flagged() {
        let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
            return;
        };
        for logits in [vec![f32::NAN; 512], vec![f32::NEG_INFINITY; 512], {
            let mut v = vec![f32::NEG_INFINITY; 512];
            v[7] = 1.0;
            v[300] = 1.0;
            v
        }] {
            for kernel in [TREE_KERNEL, SIMD_KERNEL] {
                let (ids, weights, status) = run(&ctx, kernel, &logits, 10);
                for (slot, &id) in ids.iter().enumerate() {
                    assert!((0..512).contains(&id), "{kernel} slot {slot} id {id}");
                    assert!(
                        !ids[..slot].contains(&id),
                        "{kernel} duplicate id {id} in {ids:?}"
                    );
                }
                assert_ne!(status & 2, 0, "{kernel} status {status}");
            }
        }
    }
}
