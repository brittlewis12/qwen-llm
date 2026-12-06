use super::*;
use objc2_metal::{MTLCommandBuffer, MTLCommandQueue};
fn guarded(ctx: &MetalContext, bytes: &[u8], shape: Vec<u64>, dtype: GgmlType) -> MetalTensor {
    let size = if dtype == GgmlType::BF16 { 2 } else { 4 };
    let mut b = vec![0xa5; bytes.len() + 128];
    b[64..64 + bytes.len()].copy_from_slice(bytes);
    MetalTensor::from_bytes(ctx, &b, vec![(b.len() / size) as u64], dtype)
        .unwrap()
        .view_bytes(64, shape)
}
fn bits(t: &MetalTensor) -> Vec<u32> {
    unsafe {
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
    }
}
fn guard(t: &MetalTensor) {
    let b = unsafe {
        std::slice::from_raw_parts(t.buffer.contents().as_ptr().cast::<u8>(), t.buffer.length())
    };
    assert!(
        b[..64]
            .iter()
            .chain(&b[64 + t.n_bytes() as usize..64 + t.n_bytes() as usize + 64])
            .all(|&v| v == 0xa5)
    );
}
#[test]
fn fused_hc_matches_incumbent_bits_with_offsets_and_keeps_fallbacks() {
    let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
        return;
    };
    if !enabled() || !incumbent_tg_enabled() {
        return;
    }
    let mut state = 0x734acdf012345678u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % 20001) as f32 / 10000. - 1.
    };
    for cancellation in [false, true] {
        let x: Vec<f32> = (0..10240)
            .map(|i| {
                if cancellation {
                    if i % 2 == 0 { 1. } else { -1. }
                } else {
                    next() * 3.
                }
            })
            .collect();
        let w: Vec<half::bf16> = (0..10240 * 320)
            .map(|_| half::bf16::from_f32(next() * 0.03))
            .collect();
        let iw: Vec<f32> = (0..10240 * 4)
            .map(|_| half::bf16::from_f32(next() * 0.03).to_f32())
            .collect();
        let out: Vec<f32> = (0..2560).map(|_| next()).collect();
        let f = |v: &[f32], s| guarded(&ctx, bytemuck::cast_slice(v), s, GgmlType::F32);
        let input = f(&x, vec![10240]);
        let down = guarded(
            &ctx,
            bytemuck::cast_slice(&w),
            vec![10240, 320],
            GgmlType::BF16,
        );
        let inject = f(&iw, vec![10240, 4]);
        let block = f(&out, vec![2560]);
        let base_low = f(&vec![0.; 320], vec![320]);
        let base_raw = f(&vec![0.; 4], vec![4]);
        let base_res = f(&x, vec![2560, 4]);
        let cmd = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&cmd);
        encode_mat_vec_dispatch(&ctx, &enc, &down, &input, &base_low, 10240, 320).unwrap();
        encode_hc_low_activation(&ctx, &enc, &base_low, 4).unwrap();
        encode_hc_combine(
            &ctx, &enc, &inject, &input, &block, &base_res, &base_raw, 4, 2560,
        )
        .unwrap();
        enc.end();
        cmd.commit();
        crate::metal::wait_completed(&cmd).unwrap();
        for prepare in [false, true] {
            let mut scratch = GatedResidualMetalScratch::new(&ctx, 4, 2560, 320).unwrap();
            scratch.normalized = f(&x, vec![10240]);
            scratch.low = f(&vec![0.; 320], vec![320]);
            scratch.injection = f(&vec![f32::from_bits(0x7fc12345); 4], vec![4]);
            let residual = f(&x, vec![2560, 4]);
            let cmd = ctx.queue.commandBuffer().unwrap();
            let enc = KernelEncoder::begin(&cmd);
            crate::metal::dispatch_census_begin();
            let result =
                try_encode(&ctx, &enc, &down, prepare.then_some(&inject), &scratch).unwrap();
            assert!(result.is_some());
            let prepared = result.unwrap();
            let census = crate::metal::dispatch_census_take();
            assert_eq!(census.len(), 1);
            assert_eq!(census[0].grid_width, if prepared { 324 } else { 320 });
            assert_eq!(census[0].threads_width, 128);
            if prepare {
                if prepared {
                    encode_hc_injection(&ctx, &enc, &block, &scratch.injection, &residual, 4, 2560)
                        .unwrap();
                } else {
                    encode_hc_combine(
                        &ctx,
                        &enc,
                        &inject,
                        &input,
                        &block,
                        &residual,
                        &scratch.injection,
                        4,
                        2560,
                    )
                    .unwrap();
                }
            }
            enc.end();
            cmd.commit();
            crate::metal::wait_completed(&cmd).unwrap();
            assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
            assert_eq!(bits(&scratch.low), bits(&base_low));
            if prepare {
                assert_eq!(bits(&scratch.injection), bits(&base_raw));
                assert_eq!(bits(&residual), bits(&base_res));
            } else {
                assert_eq!(bits(&scratch.injection), vec![0x7fc12345; 4]);
            }
            for t in [
                &scratch.normalized,
                &scratch.low,
                &scratch.injection,
                &residual,
            ] {
                guard(t);
            }
            let cmd = ctx.queue.commandBuffer().unwrap();
            let enc = KernelEncoder::begin(&cmd);
            crate::metal::dispatch_census_begin();
            let mut unaligned = down.clone();
            unaligned.offset += 2;
            assert!(
                try_encode(&ctx, &enc, &unaligned, None, &scratch)
                    .unwrap()
                    .is_none()
            );
            let saved = scratch.low_rank;
            scratch.low_rank = 321;
            assert!(
                try_encode(&ctx, &enc, &down, None, &scratch)
                    .unwrap()
                    .is_none()
            );
            scratch.low_rank = saved;
            assert!(crate::metal::dispatch_census_take().is_empty());
            enc.end();
        }
        for t in [
            &input, &down, &inject, &block, &base_low, &base_raw, &base_res,
        ] {
            guard(t);
        }
    }
}

#[test]
fn native_hc_axis_matches_member_reductions_and_guards() {
    let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
        return;
    };
    let mut seed = 0x6a09e667f3bcc909u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % 20001) as f32 / 10000. - 1.
    };
    let f = |v: &[f32], shape| guarded(&ctx, bytemuck::cast_slice(v), shape, GgmlType::F32);
    let down: Vec<half::bf16> = (0..10240 * 320)
        .map(|_| half::bf16::from_f32(next() * 0.03))
        .collect();
    let up: Vec<half::bf16> = (0..320 * 10240)
        .map(|_| half::bf16::from_f32(next() * 0.03))
        .collect();
    let down = guarded(
        &ctx,
        bytemuck::cast_slice(&down),
        vec![10240, 320],
        GgmlType::BF16,
    );
    let up = guarded(
        &ctx,
        bytemuck::cast_slice(&up),
        vec![320, 10240],
        GgmlType::BF16,
    );
    let norm = f(&vec![1.; 10240], vec![10240]);
    let iw: Vec<_> = (0..10240 * 4).map(|_| next() * 0.03).collect();
    let inject = f(&iw, vec![10240, 4]);
    let b: Vec<_> = (0..2560).map(|_| next()).collect();
    let output = f(&b, vec![2560]);
    let values: Vec<Vec<_>> = (0..4)
        .map(|s| {
            (0..10240)
                .map(|i| {
                    if s == 3 {
                        if i % 2 == 0 { 1. } else { -1. }
                    } else {
                        next() * 3.
                    }
                })
                .collect()
        })
        .collect();
    let weights = GatedResidualMetalReadWeights {
        norm: &norm,
        down: &down,
        up: &up,
    };
    let make = |n: usize| {
        let xs: Vec<_> = values[..n].iter().map(|x| f(x, vec![10240])).collect();
        let scratches: Vec<_> = (0..n)
            .map(|_| {
                let mut s = GatedResidualMetalScratch::new(&ctx, 4, 2560, 320).unwrap();
                s.bind_hc_up_mix(true);
                s.normalized = f(&vec![f32::NAN; 10240], vec![10240]);
                s.low = f(&vec![f32::NAN; 320], vec![320]);
                s.raw_gate = f(&vec![f32::NAN; 10240], vec![10240]);
                s.mixed = f(&vec![f32::NAN; 2560], vec![2560]);
                s.injection = f(&vec![f32::NAN; 4], vec![4]);
                s
            })
            .collect();
        (xs, scratches)
    };
    let (baseline, mut original) = make(4);
    let cmd = ctx.queue.commandBuffer().unwrap();
    let enc = KernelEncoder::begin(&cmd);
    for (x, s) in baseline.iter().zip(&mut original) {
        encode_gated_residual_mix(&ctx, &enc, x, &output, 1e-6, weights, &inject, s)
            .unwrap()
            .encode_combine()
            .unwrap();
    }
    enc.end();
    cmd.commit();
    for s in &mut original {
        s.release_after().unwrap();
    }
    for width in [2, 3, 4] {
        let (actual, mut scratch) = make(width);
        let cmd = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&cmd);
        let members = actual
            .iter()
            .zip(&mut scratch)
            .map(
                |(input, scratch)| crate::qwen4exp_metal::decode_batch::Member {
                    input,
                    output: &output,
                    scratch,
                },
            )
            .collect();
        crate::metal::dispatch_census_begin();
        let reads = crate::qwen4exp_metal::decode_batch::encode(
            &ctx, &enc, 1e-6, weights, &inject, members,
        )
        .unwrap();
        let census = crate::metal::dispatch_census_take();
        assert_eq!(census.len(), 3);
        assert!(census.iter().all(|d| d.grid_height == width as u64));
        for r in reads {
            r.encode_combine().unwrap();
        }
        enc.end();
        cmd.commit();
        for s in &mut scratch {
            s.release_after().unwrap();
        }
        for i in 0..width {
            assert_eq!(bits(&actual[i]), bits(&baseline[i]));
            guard(&actual[i]);
            for (a, b) in [
                &scratch[i].normalized,
                &scratch[i].low,
                &scratch[i].raw_gate,
                &scratch[i].mixed,
                &scratch[i].injection,
            ]
            .into_iter()
            .zip([
                &original[i].normalized,
                &original[i].low,
                &original[i].raw_gate,
                &original[i].mixed,
                &original[i].injection,
            ]) {
                assert_eq!(bits(a), bits(b));
                guard(a);
            }
        }
    }
    for t in [&down, &up, &norm, &inject, &output] {
        guard(t);
    }
}

fn q8_blocks(state: &mut u64, blocks: usize, amplitude: f32) -> Vec<u8> {
    let next_u32 = |s: &mut u64| {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        (*s >> 32) as u32
    };
    let mut out = Vec::with_capacity(blocks * 34);
    for b in 0..blocks {
        let scale = if b % 97 == 0 {
            -0.0f32
        } else {
            ((next_u32(state) >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * amplitude
        };
        out.extend_from_slice(&half::f16::from_f32(scale).to_bits().to_le_bytes());
        for _ in 0..32 {
            out.push(next_u32(state) as u8);
        }
    }
    out
}

fn guarded_q8(ctx: &MetalContext, bytes: &[u8], shape: Vec<u64>, offset: usize) -> MetalTensor {
    let mut storage = vec![0xa5u8; offset + bytes.len() + 64];
    storage[offset..offset + bytes.len()].copy_from_slice(bytes);
    let len = storage.len();
    assert!(len >= offset + bytes.len() + 64);
    let buffer = ctx.buffer_from(&storage).unwrap();
    MetalTensor {
        buffer,
        offset: offset as u64,
        shape,
        dtype: GgmlType::Q8_0,
        provenance: crate::metal::MetalTensorProvenance::OwnedWritable,
    }
}

fn guard_at(t: &MetalTensor, prefix: usize) {
    let b = unsafe {
        std::slice::from_raw_parts(t.buffer.contents().as_ptr().cast::<u8>(), t.buffer.length())
    };
    assert!(b[..prefix].iter().all(|&v| v == 0xa5));
    assert!(
        b[prefix + t.n_bytes() as usize..prefix + t.n_bytes() as usize + 64]
            .iter()
            .all(|&v| v == 0xa5)
    );
}

#[test]
fn qwen4_q8_hc_read_and_up_mix_match_incumbent_bits_with_offsets() {
    let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
        return;
    };
    if !crate::metal::mat_vec_q8_0_lcpp_enabled() || !hc_combine_wide() {
        return;
    }
    let mut state = 0x510e527fade682d1u64;
    let mut q8_state = 0x9b05688c2b3e6c1fu64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % 20001) as f32 / 10000. - 1.
    };
    for mode in 0..3 {
        let x: Vec<f32> = (0..8192)
            .map(|i| match mode {
                0 => next() * 3.0,
                1 => {
                    if i % 2 == 0 {
                        1.0
                    } else {
                        -1.0
                    }
                }
                _ => {
                    if i % 4 == 0 {
                        -0.0
                    } else {
                        next() * 0.25
                    }
                }
            })
            .collect();
        let down_bytes = q8_blocks(&mut q8_state, 8192 * 256 / 32, 0.01);
        let up_bytes = q8_blocks(&mut q8_state, 256 * 8192 / 32, 0.02);
        let iw: Vec<f32> = (0..8192 * 4).map(|_| next() * 0.05).collect();
        let nw: Vec<f32> = (0..8192).map(|_| 1.0 + next() * 0.2).collect();
        let out: Vec<f32> = (0..2048).map(|_| next()).collect();
        let f = |v: &[f32], s| guarded(&ctx, bytemuck::cast_slice(v), s, GgmlType::F32);
        // Use a non-16-byte-aligned (2-byte aligned) offset for Q8_0 to verify
        // no 16-byte alignment assumption exists in the Q8_0 kernels.
        let down = guarded_q8(&ctx, &down_bytes, vec![8192, 256], 66);
        let up = guarded_q8(&ctx, &up_bytes, vec![256, 8192], 66);
        let norm_w = f(&nw, vec![8192]);
        let inject = f(&iw, vec![8192, 4]);
        let block = f(&out, vec![2048]);
        let weights = GatedResidualMetalReadWeights {
            norm: &norm_w,
            down: &down,
            up: &up,
        };
        let make_scratch = || {
            let mut s = GatedResidualMetalScratch::new(&ctx, 4, 2048, 256).unwrap();
            s.bind_hc_up_mix(true);
            s.normalized = f(&vec![f32::NAN; 8192], vec![8192]);
            s.low = f(&vec![f32::NAN; 256], vec![256]);
            s.raw_gate = f(&vec![f32::NAN; 8192], vec![8192]);
            s.mixed = f(&vec![f32::NAN; 2048], vec![2048]);
            s.injection = f(&vec![f32::from_bits(0x7fc12345); 4], vec![4]);
            s
        };

        // Incumbent baseline: both Qwen4 HC flags off.
        let base_in = f(&x, vec![8192]);
        let mut base_s = make_scratch();
        let (((), base_up_calls), base_read_calls) = with_qwen4_override(false, || {
            hc_up::with_qwen4_override(false, || {
                let cmd = ctx.queue.commandBuffer().unwrap();
                let enc = KernelEncoder::begin(&cmd);
                encode_gated_residual_mix(
                    &ctx,
                    &enc,
                    &base_in,
                    &block,
                    1e-6,
                    weights,
                    &inject,
                    &mut base_s,
                )
                .unwrap()
                .encode_combine()
                .unwrap();
                enc.end();
                cmd.commit();
                base_s.release_after().unwrap();
            })
        });
        assert_eq!(base_read_calls, 0);
        assert_eq!(base_up_calls, 0);

        // Candidate: both Qwen4 HC read fusion and exact up-mix enabled.
        let cand_in = f(&x, vec![8192]);
        let mut cand_s = make_scratch();
        let ((census, cand_up_calls), cand_read_calls) = with_qwen4_override(true, || {
            hc_up::with_qwen4_override(true, || {
                let cmd = ctx.queue.commandBuffer().unwrap();
                let enc = KernelEncoder::begin(&cmd);
                crate::metal::dispatch_census_begin();
                encode_gated_residual_mix(
                    &ctx,
                    &enc,
                    &cand_in,
                    &block,
                    1e-6,
                    weights,
                    &inject,
                    &mut cand_s,
                )
                .unwrap()
                .encode_combine()
                .unwrap();
                let census = crate::metal::dispatch_census_take();
                enc.end();
                cmd.commit();
                cand_s.release_after().unwrap();
                census
            })
        });
        assert_eq!(cand_read_calls, 1);
        assert_eq!(cand_up_calls, 1);
        // norm + down_silu_inject + up_mix + inject = 4 dispatches (down from 6).
        assert_eq!(census.len(), 4);
        assert_eq!(census[1].grid_width, 260);
        assert_eq!(census[2].grid_width, 512);
        assert_eq!(bits(&cand_in), bits(&base_in));
        assert_eq!(bits(&cand_s.normalized), bits(&base_s.normalized));
        assert_eq!(bits(&cand_s.low), bits(&base_s.low));
        assert_eq!(bits(&cand_s.raw_gate), bits(&base_s.raw_gate));
        assert_eq!(bits(&cand_s.mixed), bits(&base_s.mixed));
        assert_eq!(bits(&cand_s.injection), bits(&base_s.injection));

        // Final read (no inject): injection scratch stays untouched, 3 dispatches.
        let final_in = f(&x, vec![8192]);
        let mut final_base = make_scratch();
        let mut final_cand = make_scratch();
        with_qwen4_override(false, || {
            hc_up::with_qwen4_override(false, || {
                let cmd = ctx.queue.commandBuffer().unwrap();
                let enc = KernelEncoder::begin(&cmd);
                let _ = encode_final_gated_residual_mix(
                    &ctx,
                    &enc,
                    &final_in,
                    1e-6,
                    weights,
                    &mut final_base,
                )
                .unwrap();
                enc.end();
                cmd.commit();
                final_base.release_after().unwrap();
            })
        });
        let ((final_census, _), _) = with_qwen4_override(true, || {
            hc_up::with_qwen4_override(true, || {
                let cmd = ctx.queue.commandBuffer().unwrap();
                let enc = KernelEncoder::begin(&cmd);
                crate::metal::dispatch_census_begin();
                let _ = encode_final_gated_residual_mix(
                    &ctx,
                    &enc,
                    &final_in,
                    1e-6,
                    weights,
                    &mut final_cand,
                )
                .unwrap();
                let census = crate::metal::dispatch_census_take();
                enc.end();
                cmd.commit();
                final_cand.release_after().unwrap();
                census
            })
        });
        assert_eq!(final_census.len(), 3);
        assert_eq!(final_census[1].grid_width, 256);
        assert_eq!(final_census[2].grid_width, 512);
        assert_eq!(bits(&final_cand.low), bits(&final_base.low));
        assert_eq!(bits(&final_cand.raw_gate), bits(&final_base.raw_gate));
        assert_eq!(bits(&final_cand.mixed), bits(&final_base.mixed));
        assert_eq!(bits(&final_cand.injection), vec![0x7fc12345; 4]);

        for t in [
            &base_in,
            &cand_in,
            &final_in,
            &norm_w,
            &inject,
            &block,
            &cand_s.normalized,
            &cand_s.low,
            &cand_s.raw_gate,
            &cand_s.mixed,
            &cand_s.injection,
            &final_cand.mixed,
        ] {
            guard(t);
        }
        guard_at(&down, 66);
        guard_at(&up, 66);
    }
}

#[test]
fn qwen4_q8_native_hc_batch_matches_singleton_bits_and_guards() {
    let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
        return;
    };
    if !crate::metal::mat_vec_q8_0_lcpp_enabled() || !hc_combine_wide() {
        return;
    }
    let mut seed = 0x3c6ef372fe94f82bu64;
    let mut q8_seed = 0xa54ff53a5f1d36f1u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % 20001) as f32 / 10000. - 1.
    };
    let f = |v: &[f32], shape| guarded(&ctx, bytemuck::cast_slice(v), shape, GgmlType::F32);
    let down_bytes = q8_blocks(&mut q8_seed, 8192 * 256 / 32, 0.01);
    let up_bytes = q8_blocks(&mut q8_seed, 256 * 8192 / 32, 0.02);
    let down = guarded_q8(&ctx, &down_bytes, vec![8192, 256], 66);
    let up = guarded_q8(&ctx, &up_bytes, vec![256, 8192], 66);
    let norm = f(
        &(0..8192).map(|_| 1.0 + next() * 0.2).collect::<Vec<_>>(),
        vec![8192],
    );
    let inject = f(
        &(0..8192 * 4).map(|_| next() * 0.05).collect::<Vec<_>>(),
        vec![8192, 4],
    );
    let outputs: Vec<_> = (0..4)
        .map(|_| f(&(0..2048).map(|_| next()).collect::<Vec<_>>(), vec![2048]))
        .collect();
    let values: Vec<Vec<f32>> = (0..4)
        .map(|s| {
            (0..8192)
                .map(|i| match s {
                    2 => {
                        if i % 4 == 0 {
                            -0.0
                        } else {
                            next() * 0.25
                        }
                    }
                    3 => {
                        if i % 2 == 0 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    _ => next() * 3.0,
                })
                .collect()
        })
        .collect();
    let weights = GatedResidualMetalReadWeights {
        norm: &norm,
        down: &down,
        up: &up,
    };
    let make = |n: usize| {
        let xs: Vec<_> = values[..n].iter().map(|x| f(x, vec![8192])).collect();
        let scratches: Vec<_> = (0..n)
            .map(|_| {
                let mut s = GatedResidualMetalScratch::new(&ctx, 4, 2048, 256).unwrap();
                s.bind_hc_up_mix(true);
                s.normalized = f(&vec![f32::NAN; 8192], vec![8192]);
                s.low = f(&vec![f32::NAN; 256], vec![256]);
                s.raw_gate = f(&vec![f32::NAN; 8192], vec![8192]);
                s.mixed = f(&vec![f32::NAN; 2048], vec![2048]);
                s.injection = f(&vec![f32::from_bits(0x7fc12345); 4], vec![4]);
                s
            })
            .collect();
        (xs, scratches)
    };
    let (baseline, mut original) = make(4);
    let (baseline_final_in, mut original_final) = make(4);
    with_qwen4_override(true, || {
        hc_up::with_qwen4_override(true, || {
            let cmd = ctx.queue.commandBuffer().unwrap();
            let enc = KernelEncoder::begin(&cmd);
            for i in 0..4 {
                encode_gated_residual_mix(
                    &ctx,
                    &enc,
                    &baseline[i],
                    &outputs[i],
                    1e-6,
                    weights,
                    &inject,
                    &mut original[i],
                )
                .unwrap()
                .encode_combine()
                .unwrap();
                let _ = encode_final_gated_residual_mix(
                    &ctx,
                    &enc,
                    &baseline_final_in[i],
                    1e-6,
                    weights,
                    &mut original_final[i],
                )
                .unwrap();
            }
            enc.end();
            cmd.commit();
            for s in &mut original {
                s.release_after().unwrap();
            }
            for s in &mut original_final {
                s.release_after().unwrap();
            }
        })
    });
    for width in [2, 3, 4] {
        let (actual, mut scratch) = make(width);
        let (actual_final_in, mut scratch_final) = make(width);
        let (((census, final_census), _), _) = with_qwen4_override(true, || {
            hc_up::with_qwen4_override(true, || {
                crate::qwen4exp_metal::decode_batch::with_qwen4_batch_override(true, || {
                    let cmd = ctx.queue.commandBuffer().unwrap();
                    let enc = KernelEncoder::begin(&cmd);
                    let members = actual
                        .iter()
                        .zip(&outputs[..width])
                        .zip(&mut scratch)
                        .map(|((input, output), scratch)| {
                            crate::qwen4exp_metal::decode_batch::Member {
                                input,
                                output,
                                scratch,
                            }
                        })
                        .collect();
                    crate::metal::dispatch_census_begin();
                    let reads = crate::qwen4exp_metal::decode_batch::encode(
                        &ctx, &enc, 1e-6, weights, &inject, members,
                    )
                    .unwrap();
                    crate::qwen4exp_metal::decode_batch::combine(reads).unwrap();
                    let census = crate::metal::dispatch_census_take();

                    let final_members =
                        actual_final_in
                            .iter()
                            .zip(&mut scratch_final)
                            .map(|(input, scratch)| {
                                crate::qwen4exp_metal::decode_batch::FinalMember { input, scratch }
                            })
                            .collect();
                    crate::metal::dispatch_census_begin();
                    let _ = crate::qwen4exp_metal::decode_batch::encode_final(
                        &ctx,
                        &enc,
                        1e-6,
                        weights,
                        final_members,
                    )
                    .unwrap();
                    let final_census = crate::metal::dispatch_census_take();

                    enc.end();
                    cmd.commit();
                    for s in &mut scratch {
                        s.release_after().unwrap();
                    }
                    for s in &mut scratch_final {
                        s.release_after().unwrap();
                    }
                    (census, final_census)
                })
            })
        });
        // norm_batch + down_silu_inject_batch + up_mix_batch + fn_batch_hc_inject = 4 dispatches
        assert_eq!(census.len(), 4);
        assert!(census[..3].iter().all(|d| d.grid_height == width as u64));
        assert_eq!(census[1].grid_width, 260);
        assert_eq!(census[2].grid_width, 512);
        assert_eq!(census[3].grid_width, 8);
        assert_eq!(census[3].grid_depth, width as u64);
        // final: norm_batch + down_silu_batch + up_mix_batch = 3 dispatches
        assert_eq!(final_census.len(), 3);
        assert!(final_census.iter().all(|d| d.grid_height == width as u64));
        assert_eq!(final_census[1].grid_width, 256);
        assert_eq!(final_census[2].grid_width, 512);
        for i in 0..width {
            assert_eq!(bits(&actual[i]), bits(&baseline[i]));
            guard(&actual[i]);
            for (a, b) in [
                &scratch[i].normalized,
                &scratch[i].low,
                &scratch[i].raw_gate,
                &scratch[i].mixed,
                &scratch[i].injection,
            ]
            .into_iter()
            .zip([
                &original[i].normalized,
                &original[i].low,
                &original[i].raw_gate,
                &original[i].mixed,
                &original[i].injection,
            ]) {
                assert_eq!(bits(a), bits(b));
                guard(a);
            }
            for (a, b) in [
                &scratch_final[i].normalized,
                &scratch_final[i].low,
                &scratch_final[i].raw_gate,
                &scratch_final[i].mixed,
            ]
            .into_iter()
            .zip([
                &original_final[i].normalized,
                &original_final[i].low,
                &original_final[i].raw_gate,
                &original_final[i].mixed,
            ]) {
                assert_eq!(bits(a), bits(b));
                guard(a);
            }
            assert_eq!(bits(&scratch_final[i].injection), vec![0x7fc12345; 4]);
        }
    }
    guard_at(&down, 66);
    guard_at(&up, 66);
    for t in [&norm, &inject] {
        guard(t);
    }
    for o in &outputs {
        guard(o);
    }
}
