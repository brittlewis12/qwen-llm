use super::*;
use objc2_metal::{MTLCommandBuffer, MTLCommandQueue};

fn guarded(ctx: &MetalContext, values: &[f32], shape: Vec<u64>) -> MetalTensor {
    let mut bytes = vec![0xa5; values.len() * 4 + 128];
    bytes[64..64 + values.len() * 4].copy_from_slice(bytemuck::cast_slice(values));
    MetalTensor::from_bytes(ctx, &bytes, vec![(bytes.len() / 4) as u64], GgmlType::F32)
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
    let bytes = unsafe {
        std::slice::from_raw_parts(t.buffer.contents().as_ptr().cast::<u8>(), t.buffer.length())
    };
    assert!(
        bytes[..64]
            .iter()
            .chain(&bytes[64 + t.n_bytes() as usize..])
            .all(|&b| b == 0xa5)
    );
}

#[test]
fn fused_controls_match_separate_projections_and_decay_with_offsets_and_guards() {
    let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
        return;
    };
    let g = GatedDeltaNetMetalGeometry::new(2560, 16, 48, 128, 4, 1e-6).unwrap();
    if pipeline(&ctx, g, false).unwrap().is_none() {
        return;
    }
    let mut seed = 0x673fe8ab12456u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % 20001) as f32 / 10000. - 1.
    };
    for cancellation in [false, true] {
        let x: Vec<_> = (0..2560)
            .map(|i| {
                if cancellation {
                    if i % 2 == 0 { 1. } else { -1. }
                } else {
                    next() * 3.
                }
            })
            .collect();
        let bw: Vec<_> = (0..2560 * 48).map(|_| next() * 0.03).collect();
        let aw: Vec<_> = (0..2560 * 48).map(|_| next() * 0.03).collect();
        let dt: Vec<_> = (0..48).map(|i| [-80., 0., 80.][i % 3]).collect();
        let a: Vec<_> = (0..48).map(|_| -next().abs()).collect();
        let f = |v: &[f32], shape| guarded(&ctx, v, shape);
        let input = f(&x, vec![2560]);
        let beta = f(&bw, vec![2560, 48]);
        let alpha = f(&aw, vec![2560, 48]);
        let dt = f(&dt, vec![48]);
        let a = f(&a, vec![48]);
        let cv: Vec<_> = (0..10240 * 4).map(|_| next() * 0.1).collect();
        let current: Vec<_> = (0..10240).map(|_| next() * 3.).collect();
        let past: Vec<_> = (0..10240 * 3).map(|_| next() * 3.).collect();
        let conv = f(&cv, vec![4, 10240]);
        let dummy = f(&[0.], vec![1]);
        let weights = GatedDeltaNetMetalWeights {
            geometry: g,
            qkv: &dummy,
            gate: &dummy,
            beta: &beta,
            alpha: &alpha,
            a: &a,
            dt_bias: &dt,
            conv: &conv,
            norm: &dummy,
            output: &dummy,
        };
        let base_beta = f(&vec![0.; 48], vec![48]);
        let base_alpha = f(&vec![0.; 48], vec![48]);
        let base_decay = f(&vec![0.; 48], vec![48]);
        let mut workspace = GatedDeltaNetMetalWorkspace::new(&ctx, g).unwrap();
        workspace.beta = f(&vec![f32::NAN; 48], vec![48]);
        workspace.alpha = f(&vec![f32::NAN; 48], vec![48]);
        workspace.decay = f(&vec![f32::NAN; 48], vec![48]);
        workspace.qkv = f(&current, vec![10240]);
        workspace.conv_state = f(&past, vec![3 * 10240]);
        workspace.qkv_conv = f(&vec![f32::NAN; 10240], vec![10240]);
        workspace.query_norm = f(&vec![f32::NAN; 2048], vec![2048]);
        workspace.key_norm = f(&vec![f32::NAN; 2048], vec![2048]);
        let base_state = f(&past, vec![3 * 10240]);
        let base_conv = f(&vec![0.; 10240], vec![10240]);
        let base_q = f(&vec![0.; 2048], vec![2048]);
        let base_k = f(&vec![0.; 2048], vec![2048]);
        let cmd = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&cmd);
        encode_ssm_conv_silu_f32(
            &ctx,
            &enc,
            &workspace.qkv,
            &base_state,
            &conv,
            &base_conv,
            10240,
        )
        .unwrap();
        encode_l2_norm_pair_batched_f32(
            &ctx,
            &enc,
            &base_conv.view_subrange(0, vec![2048]),
            &base_q,
            &base_conv.view_subrange(2048, vec![2048]),
            &base_k,
            16,
            128,
            g.eps,
        )
        .unwrap();
        encode_mat_vec_f32_sigmoid(&ctx, &enc, &beta, &input, &base_beta, 2560, 48).unwrap();
        encode_mat_vec_dispatch(&ctx, &enc, &alpha, &input, &base_alpha, 2560, 48).unwrap();
        encode_gdn_decay_chain_f32(&ctx, &enc, &base_alpha, &dt, &a, &base_decay).unwrap();
        crate::metal::dispatch_census_begin();
        let fusion = try_encode(&ctx, &enc, &input, weights, &workspace).unwrap();
        assert_ne!(fusion, Fusion::Incumbent);
        let prepared = fusion == Fusion::ControlsAndPrep;
        let census = crate::metal::dispatch_census_take();
        assert_eq!(census.len(), 1);
        assert_eq!(census[0].kernel, if prepared { PREP } else { KERNEL });
        assert_eq!(census[0].grid_width, if prepared { 56 } else { 36 });
        enc.end();
        cmd.commit();
        crate::metal::wait_completed(&cmd).unwrap();
        for (base, candidate) in [
            (&base_alpha, &workspace.alpha),
            (&base_beta, &workspace.beta),
            (&base_decay, &workspace.decay),
        ] {
            assert_eq!(bits(base), bits(candidate));
            guard(candidate);
        }
        if prepared {
            for (base, candidate) in [
                (&base_state, &workspace.conv_state),
                (&base_conv, &workspace.qkv_conv),
                (&base_q, &workspace.query_norm),
                (&base_k, &workspace.key_norm),
            ] {
                assert_eq!(bits(base), bits(candidate));
                guard(candidate);
            }
        }
        for tensor in [&input, &beta, &alpha, &dt, &a, &conv, &workspace.qkv] {
            guard(tensor);
        }
        let cmd = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&cmd);
        let mut unaligned = input.clone();
        unaligned.offset += 4;
        crate::metal::dispatch_census_begin();
        assert_eq!(
            try_encode(&ctx, &enc, &unaligned, weights, &workspace).unwrap(),
            Fusion::Incumbent
        );
        assert!(crate::metal::dispatch_census_take().is_empty());
        enc.end();
        cmd.commit();
        crate::metal::wait_completed(&cmd).unwrap();
        let small = GatedDeltaNetMetalGeometry::new(128, 1, 1, 128, 4, 1e-6).unwrap();
        assert!(pipeline(&ctx, small, false).unwrap().is_none());
    }
}

#[test]
fn batch_controls_match_singleton_prepare_for_flash_next_and_qwen4() {
    let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
        return;
    };
    let _lease = crate::metal::acquire_metal_test_lease().expect("GPU test campaign lease");
    if !ctx.tensor_ops_status().is_available() {
        return;
    }
    let mut seed = 0x91e5_31ab_401f_7721u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % 20001) as f32 / 10000. - 1.
    };
    for (hidden, key_heads, value_heads, expected_ctrl_w, expected_prep_w) in
        [(2560, 16, 48, 36, 20), (2048, 16, 32, 24, 16)]
    {
        let g =
            GatedDeltaNetMetalGeometry::new(hidden, key_heads, value_heads, 128, 4, 1e-6).unwrap();
        assert!(batch_eligible(&ctx, g));
        let conv_w = g.conv_width();
        let kw = g.key_width();
        let bw: Vec<_> = (0..hidden * value_heads).map(|_| next() * 0.03).collect();
        let aw: Vec<_> = (0..hidden * value_heads).map(|_| next() * 0.03).collect();
        let dt: Vec<_> = (0..value_heads).map(|i| [-80., 0., 80.][i % 3]).collect();
        let a: Vec<_> = (0..value_heads).map(|_| -next().abs()).collect();
        let cv: Vec<_> = (0..conv_w * 4).map(|_| next() * 0.1).collect();
        let f = |v: &[f32], shape| guarded(&ctx, v, shape);
        let beta = f(&bw, vec![hidden as u64, value_heads as u64]);
        let alpha = f(&aw, vec![hidden as u64, value_heads as u64]);
        let dt = f(&dt, vec![value_heads as u64]);
        let a = f(&a, vec![value_heads as u64]);
        let conv = f(&cv, vec![4, conv_w as u64]);
        let dummy = f(&[0.], vec![1]);
        let weights = GatedDeltaNetMetalWeights {
            geometry: g,
            qkv: &dummy,
            gate: &dummy,
            beta: &beta,
            alpha: &alpha,
            a: &a,
            dt_bias: &dt,
            conv: &conv,
            norm: &dummy,
            output: &dummy,
        };
        let b = 3usize;
        let mut inputs = Vec::with_capacity(b);
        let mut batch_ws = Vec::with_capacity(b);
        let mut serial_ws = Vec::with_capacity(b);
        for m in 0..b {
            let x: Vec<_> = (0..hidden)
                .map(|i| {
                    if m == 1 {
                        if i % 2 == 0 { 1. } else { -1. }
                    } else {
                        next() * 3.
                    }
                })
                .collect();
            let current: Vec<_> = (0..conv_w).map(|_| next() * 3.).collect();
            let past: Vec<_> = (0..conv_w * 3).map(|_| next() * 3.).collect();
            inputs.push(f(&x, vec![hidden as u64]));
            for target in [&mut batch_ws, &mut serial_ws] {
                let mut w = GatedDeltaNetMetalWorkspace::new(&ctx, g).unwrap();
                w.beta = f(&vec![f32::NAN; value_heads], vec![value_heads as u64]);
                w.alpha = f(&vec![f32::NAN; value_heads], vec![value_heads as u64]);
                w.decay = f(&vec![f32::NAN; value_heads], vec![value_heads as u64]);
                w.qkv = f(&current, vec![conv_w as u64]);
                w.conv_state = f(&past, vec![(3 * conv_w) as u64]);
                w.qkv_conv = f(&vec![f32::NAN; conv_w], vec![conv_w as u64]);
                w.query_norm = f(&vec![f32::NAN; kw], vec![kw as u64]);
                w.key_norm = f(&vec![f32::NAN; kw], vec![kw as u64]);
                target.push(w);
            }
        }
        let cmd = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&cmd);
        let input_refs: Vec<_> = inputs.iter().collect();
        let mut batch_refs: Vec<_> = batch_ws.iter_mut().collect();
        crate::metal::dispatch_census_begin();
        assert!(encode_batch(&ctx, &enc, &input_refs, weights, &mut batch_refs).unwrap());
        let census = crate::metal::dispatch_census_take();
        assert_eq!(census.len(), 2);
        assert_eq!(census[0].kernel, CONTROLS_MEMBERS);
        assert_eq!(census[0].grid_width, expected_ctrl_w);
        assert_eq!(census[1].kernel, PREP_MEMBERS);
        assert_eq!(census[1].grid_width, expected_prep_w);
        for (w, x) in serial_ws.iter().zip(&input_refs) {
            encode_recurrence_prepare(&ctx, &enc, x, weights, w).unwrap();
        }
        enc.end();
        cmd.commit();
        crate::metal::wait_completed(&cmd).unwrap();
        drop(batch_refs);
        for (bw, sw) in batch_ws.iter().zip(&serial_ws) {
            for (batch_t, serial_t) in [
                (&bw.alpha, &sw.alpha),
                (&bw.beta, &sw.beta),
                (&bw.decay, &sw.decay),
                (&bw.conv_state, &sw.conv_state),
                (&bw.qkv_conv, &sw.qkv_conv),
                (&bw.query_norm, &sw.query_norm),
                (&bw.key_norm, &sw.key_norm),
            ] {
                assert_eq!(bits(batch_t), bits(serial_t));
                guard(batch_t);
            }
        }
        let cmd = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&cmd);
        let mut unaligned = inputs[0].clone();
        unaligned.offset += 4;
        let bad_inputs = [&unaligned, &inputs[1], &inputs[2]];
        let mut batch_refs: Vec<_> = batch_ws.iter_mut().collect();
        assert!(!encode_batch(&ctx, &enc, &bad_inputs, weights, &mut batch_refs).unwrap());
        enc.end();
        cmd.commit();
        crate::metal::wait_completed(&cmd).unwrap();
    }
}

#[test]
fn fused_controls_and_prep_match_separate_bits_for_qwen4() {
    let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
        return;
    };
    let _lease = crate::metal::acquire_metal_test_lease().expect("GPU test campaign lease");
    if !ctx.tensor_ops_status().is_available() {
        return;
    }
    let g = GatedDeltaNetMetalGeometry::new(2048, 16, 32, 128, 4, 1e-6).unwrap();
    with_qwen4_m5_override(false, || {
        assert!(pipeline(&ctx, g, false).unwrap().is_none());
        assert!(pipeline(&ctx, g, true).unwrap().is_none());
    });
    with_qwen4_m5_override(true, || {
        assert!(pipeline(&ctx, g, false).unwrap().is_some());
        assert!(pipeline(&ctx, g, true).unwrap().is_some());
        let mut seed = 0x51a7_29c3_801b_4411u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 20001) as f32 / 10000. - 1.
        };
        let conv_w = g.conv_width();
        let kw = g.key_width();
        for cancellation in [false, true] {
            let x: Vec<_> = (0..g.hidden_size)
                .map(|i| {
                    if cancellation {
                        if i % 2 == 0 { 1. } else { -1. }
                    } else {
                        next() * 3.
                    }
                })
                .collect();
            let bw: Vec<_> = (0..g.hidden_size * g.value_heads)
                .map(|_| next() * 0.03)
                .collect();
            let aw: Vec<_> = (0..g.hidden_size * g.value_heads)
                .map(|_| next() * 0.03)
                .collect();
            let dt: Vec<_> = (0..g.value_heads).map(|i| [-80., 0., 80.][i % 3]).collect();
            let a: Vec<_> = (0..g.value_heads).map(|_| -next().abs()).collect();
            let cv: Vec<_> = (0..conv_w * 4).map(|_| next() * 0.1).collect();
            let current: Vec<_> = (0..conv_w).map(|_| next() * 3.).collect();
            let past: Vec<_> = (0..conv_w * 3).map(|_| next() * 3.).collect();
            let f = |v: &[f32], shape| guarded(&ctx, v, shape);
            let input = f(&x, vec![g.hidden_size as u64]);
            let beta = f(&bw, vec![g.hidden_size as u64, g.value_heads as u64]);
            let alpha = f(&aw, vec![g.hidden_size as u64, g.value_heads as u64]);
            let dt = f(&dt, vec![g.value_heads as u64]);
            let a = f(&a, vec![g.value_heads as u64]);
            let conv = f(&cv, vec![4, conv_w as u64]);
            let dummy = f(&[0.], vec![1]);
            let weights = GatedDeltaNetMetalWeights {
                geometry: g,
                qkv: &dummy,
                gate: &dummy,
                beta: &beta,
                alpha: &alpha,
                a: &a,
                dt_bias: &dt,
                conv: &conv,
                norm: &dummy,
                output: &dummy,
            };
            let base_beta = f(&vec![0.; g.value_heads], vec![g.value_heads as u64]);
            let base_alpha = f(&vec![0.; g.value_heads], vec![g.value_heads as u64]);
            let base_decay = f(&vec![0.; g.value_heads], vec![g.value_heads as u64]);
            let base_state = f(&past, vec![(3 * conv_w) as u64]);
            let base_conv = f(&vec![0.; conv_w], vec![conv_w as u64]);
            let base_q = f(&vec![0.; kw], vec![kw as u64]);
            let base_k = f(&vec![0.; kw], vec![kw as u64]);
            let mut workspace = GatedDeltaNetMetalWorkspace::new(&ctx, g).unwrap();
            workspace.beta = f(&vec![f32::NAN; g.value_heads], vec![g.value_heads as u64]);
            workspace.alpha = f(&vec![f32::NAN; g.value_heads], vec![g.value_heads as u64]);
            workspace.decay = f(&vec![f32::NAN; g.value_heads], vec![g.value_heads as u64]);
            workspace.qkv = f(&current, vec![conv_w as u64]);
            workspace.conv_state = f(&past, vec![(3 * conv_w) as u64]);
            workspace.qkv_conv = f(&vec![f32::NAN; conv_w], vec![conv_w as u64]);
            workspace.query_norm = f(&vec![f32::NAN; kw], vec![kw as u64]);
            workspace.key_norm = f(&vec![f32::NAN; kw], vec![kw as u64]);
            let cmd = ctx.queue.commandBuffer().unwrap();
            let enc = KernelEncoder::begin(&cmd);
            encode_ssm_conv_silu_f32(
                &ctx,
                &enc,
                &workspace.qkv,
                &base_state,
                &conv,
                &base_conv,
                conv_w,
            )
            .unwrap();
            encode_l2_norm_pair_batched_f32(
                &ctx,
                &enc,
                &base_conv.view_subrange(0, vec![kw as u64]),
                &base_q,
                &base_conv.view_subrange(kw as u64, vec![kw as u64]),
                &base_k,
                g.key_heads,
                g.head_dim,
                g.eps,
            )
            .unwrap();
            encode_mat_vec_f32_sigmoid(
                &ctx,
                &enc,
                &beta,
                &input,
                &base_beta,
                g.hidden_size,
                g.value_heads,
            )
            .unwrap();
            encode_mat_vec_dispatch(
                &ctx,
                &enc,
                &alpha,
                &input,
                &base_alpha,
                g.hidden_size,
                g.value_heads,
            )
            .unwrap();
            encode_gdn_decay_chain_f32(&ctx, &enc, &base_alpha, &dt, &a, &base_decay).unwrap();
            crate::metal::dispatch_census_begin();
            let fusion = try_encode(&ctx, &enc, &input, weights, &workspace).unwrap();
            assert_eq!(fusion, Fusion::ControlsAndPrep);
            let census = crate::metal::dispatch_census_take();
            assert_eq!(census.len(), 1);
            assert_eq!(census[0].kernel, PREP);
            assert_eq!(census[0].grid_width, 40);
            enc.end();
            cmd.commit();
            crate::metal::wait_completed(&cmd).unwrap();
            for (base, candidate) in [
                (&base_alpha, &workspace.alpha),
                (&base_beta, &workspace.beta),
                (&base_decay, &workspace.decay),
                (&base_state, &workspace.conv_state),
                (&base_conv, &workspace.qkv_conv),
                (&base_q, &workspace.query_norm),
                (&base_k, &workspace.key_norm),
            ] {
                assert_eq!(bits(base), bits(candidate));
                guard(candidate);
            }
            for tensor in [&input, &beta, &alpha, &dt, &a, &conv, &workspace.qkv] {
                guard(tensor);
            }
            let cmd = ctx.queue.commandBuffer().unwrap();
            let enc = KernelEncoder::begin(&cmd);
            let mut unaligned = input.clone();
            unaligned.offset += 4;
            crate::metal::dispatch_census_begin();
            assert_eq!(
                try_encode(&ctx, &enc, &unaligned, weights, &workspace).unwrap(),
                Fusion::Incumbent
            );
            assert!(crate::metal::dispatch_census_take().is_empty());
            enc.end();
            cmd.commit();
            crate::metal::wait_completed(&cmd).unwrap();
        }
    });
}
