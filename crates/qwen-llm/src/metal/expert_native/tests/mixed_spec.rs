use super::*;

const BANKS: usize = 384;
const ROUTES: [i32; 6] = [383, 0, 383, -1, 384, 271];
const CHANNELS: usize = 12;

fn select_v41_specs(mixed: bool, exact: bool) -> impl Drop {
    struct Restore(Option<bool>, Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            V41_MIXED_DECODE_SPEC_OVERRIDE.with(|mode| mode.set(self.0));
            V41_EXACT_ROUTED_GEMV_OVERRIDE.with(|mode| mode.set(self.1));
        }
    }
    Restore(
        V41_MIXED_DECODE_SPEC_OVERRIDE.with(|mode| mode.replace(Some(mixed))),
        V41_EXACT_ROUTED_GEMV_OVERRIDE.with(|mode| mode.replace(Some(exact))),
    )
}

#[test]
fn native_v41_mixed_specs_match_incumbent_bits_and_codec() {
    check_v41_specs(
        &[
            (GgmlType::Q3_K, 5120, Some(true)),
            (GgmlType::Q3_K, 5120, Some(false)),
            (GgmlType::IQ3_XXS, 5120, Some(true)),
            (GgmlType::IQ3_XXS, 5120, Some(false)),
            (GgmlType::Q3_K, 2304, None),
            (GgmlType::MXFP4, 2304, None),
        ],
        false,
    );
}

#[test]
fn native_v41_exact_routed_gemvs_match_incumbent_bits_and_codec() {
    check_v41_specs(
        &[
            (GgmlType::Q3_K, 5120, Some(true)),
            (GgmlType::IQ3_XXS, 5120, Some(true)),
            (GgmlType::Q3_K, 2304, None),
            (GgmlType::IQ3_S, 2304, None),
            (GgmlType::MXFP4, 2304, None),
        ],
        true,
    );
}

fn check_v41_specs(cases: &[(GgmlType, usize, Option<bool>)], exact: bool) {
    let _lease = test_lease();
    let Some(ctx) = metal_test_context() else {
        return;
    };
    let ids = i32_view(&ctx, &ROUTES);
    for &(dtype, k, fuse) in cases {
        let mut bytes = bank_bytes_for_experts(dtype, k, CHANNELS, 3, BANKS);
        let up_bytes = bank_bytes_for_experts(dtype, k, CHANNELS, 7, BANKS);
        let mut x = values(k * if fuse.is_none() { ROUTES.len() } else { 1 }, 9);
        if dtype == GgmlType::MXFP4 {
            for row in bytes.chunks_exact_mut(k / 32 * 17) {
                row[0] = 0;
                row[17] = 1;
                row[(k / 32 - 2) * 17] = 0;
                row[(k / 32 - 1) * 17] = 1;
            }
            x[64..k - 64].fill(0.0);
            for value in x[..k].iter_mut() {
                *value *= 2.0f32.powi(120);
            }
        }
        let bank = |bytes: &[u8]| {
            offset_tensor(
                &ctx,
                32,
                bytes,
                16,
                vec![k as u64, CHANNELS as u64, BANKS as u64],
                dtype,
            )
        };
        let gate = bank(&bytes);
        let up = fuse.map(|_| bank(&up_bytes));
        let shape = if fuse.is_none() {
            vec![k as u64, ROUTES.len() as u64]
        } else {
            vec![k as u64]
        };
        let input = offset_tensor(&ctx, 16, bytemuck::cast_slice(&x), 16, shape, GgmlType::F32);
        for route_state in [ROUTE_STATUS_READY, ROUTE_STATUS_PENDING] {
            let status = i32_view(&ctx, &[route_state]);
            let mut results = Vec::new();
            for specialized in [false, true] {
                let _mode = select_v41_specs(exact || specialized, exact && specialized);
                let out = f32_view(
                    &ctx,
                    &[f32::NAN; CHANNELS * ROUTES.len()],
                    &[CHANNELS, ROUTES.len()],
                    16,
                );
                dispatch_census_begin();
                one_shot(&ctx, |enc| {
                    if let Some(fuse) = fuse {
                        encode_gate_up_with(
                            &ctx,
                            enc,
                            &gate,
                            up.as_ref().unwrap(),
                            &input,
                            &ids,
                            &status,
                            &out,
                            k,
                            CHANNELS,
                            BANKS,
                            ROUTES.len(),
                            1.0,
                            None,
                            NativeOperands::F32,
                            fuse,
                            false,
                        )
                    } else {
                        encode_down_with(
                            &ctx,
                            enc,
                            &gate,
                            &input,
                            &ids,
                            &status,
                            &out,
                            k,
                            CHANNELS,
                            BANKS,
                            ROUTES.len(),
                            None,
                            NativeOperands::F32,
                            false,
                        )
                    }
                })
                .unwrap();
                let census = dispatch_census_take();
                assert_eq!(census.len(), if fuse == Some(false) { 2 } else { 1 });
                let suffix = if exact { "_exact" } else { "_r4" };
                assert!(
                    census
                        .iter()
                        .all(|row| row.kernel.ends_with(suffix) == specialized)
                );
                assert_offset_guards(&out, 20, 16);
                results.push(tensor_f32_at_offset(&out));
            }
            let (incumbent, specialized) = (&results[0], &results[1]);
            assert!(
                incumbent
                    .iter()
                    .zip(specialized)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{dtype:?}, K={k}, fused={fuse:?}, route state={route_state}",
            );
            let mut want = [0.0; CHANNELS * ROUTES.len()];
            for (slot, route) in ROUTES.into_iter().enumerate() {
                if route_state != ROUTE_STATUS_READY || !(0..BANKS as i32).contains(&route) {
                    continue;
                }
                let w = dequant_expert(&bytes, dtype, k, CHANNELS, route as usize);
                let start = if fuse.is_none() { slot * k } else { 0 };
                let input = &x[start..start + k];
                let up =
                    fuse.map(|_| dequant_expert(&up_bytes, dtype, k, CHANNELS, route as usize));
                for (row, w_row) in w.chunks_exact(k).enumerate() {
                    let g = dot(w_row, input);
                    want[slot * CHANNELS + row] = if let Some(up) = &up {
                        let g = g.min(1.0);
                        let u = dot(&up[row * k..(row + 1) * k], input).clamp(-1.0, 1.0);
                        (g / (1.0 + (-g).exp())) * u
                    } else {
                        g
                    };
                }
            }
            if route_state == ROUTE_STATUS_READY {
                assert!(want[..CHANNELS].iter().any(|value| *value != 0.0));
            }
            close("fixed-K mixed expert", specialized, &want);
        }
    }
}
