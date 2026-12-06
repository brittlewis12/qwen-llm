use super::*;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Args {
    n_in: u32,
    n_out: u32,
}

fn pipeline(
    ctx: &MetalContext,
    name: &str,
    dynamic: usize,
) -> Result<Option<crate::metal::Pipeline>, MetalError> {
    match ctx.pipeline(name) {
        Ok(p)
            if p.threadExecutionWidth() == 32
                && p.maxTotalThreadsPerThreadgroup() >= 128
                && p.staticThreadgroupMemoryLength()
                    .checked_add(dynamic)
                    .is_some_and(|n| n <= ctx.device.maxThreadgroupMemoryLength()) =>
        {
            Ok(Some(p))
        }
        Ok(_) | Err(MetalError::NoFunction(_) | MetalError::Pipeline(_, _)) => Ok(None),
        Err(e) => Err(e),
    }
}

fn validate(
    enc: &KernelEncoder,
    ws: &[&MetalTensor],
    x: &MetalTensor,
    ys: &[&MetalTensor],
    dtype: GgmlType,
    widths: &[usize],
) -> Result<(), MetalError> {
    use crate::metal::checks::{check_disjoint, check_physical, require_serial};
    const K: &str = "qwen4_projection_packet";
    require_serial(K, enc)?;
    let bad = || MetalError::BadShape {
        kernel: K,
        detail: "packet requires exact [2048,N] matrices and F32 vectors".into(),
    };
    if x.dtype != GgmlType::F32 || x.n_elements() != 2048 {
        return Err(bad());
    }
    check_physical(K, x, 4, false, "input")?;
    for ((w, y), &n) in ws.iter().zip(ys).zip(widths) {
        if w.dtype != dtype
            || w.shape != [2048, n as u64]
            || y.dtype != GgmlType::F32
            || y.n_elements() != n as u64
        {
            return Err(bad());
        }
        check_physical(K, w, 2, false, "weight")?;
        check_physical(K, y, 4, true, "output")?;
    }
    let mut inputs = vec![(x, "input")];
    inputs.extend(ws.iter().map(|w| (*w, "weight")));
    for (i, &y) in ys.iter().enumerate() {
        check_disjoint(K, y, &inputs)?;
        for &other in &ys[i + 1..] {
            check_disjoint(K, y, &[(other, "other output")])?;
        }
    }
    Ok(())
}

pub(crate) fn q8(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    ws: &[&MetalTensor],
    x: &MetalTensor,
    ys: &[&MetalTensor],
) -> Result<bool, MetalError> {
    if !selected(Lever::Packets, ctx)
        || !crate::qwen4exp_metal::q8_decode::selected(ctx)
        || ws.len() != ys.len()
        || ws
            .iter()
            .any(|w| w.dtype != GgmlType::Q8_0 || w.shape.len() != 2 || w.shape[0] != 2048)
    {
        return Ok(false);
    }
    let widths: Vec<_> = ws.iter().map(|w| w.shape[1] as usize).collect();
    if widths != [8192, 4096] && widths != [8192, 512, 512] {
        return Ok(false);
    }
    let Some(p) = pipeline(ctx, "kernel_qwen4exp_q8_projection_packet", 64)? else {
        return Ok(false);
    };
    validate(enc, ws, x, ys, GgmlType::Q8_0, &widths)?;
    let arg = |i| Args {
        n_in: 2048,
        n_out: widths.get(i).copied().unwrap_or(0) as u32,
    };
    for w in ws {
        enc.note_read(w);
    }
    enc.note_read(x);
    for y in ys {
        enc.note_write(y);
    }
    enc.set_pipeline(&p);
    enc.set_bytes_slice(0, &[arg(0), arg(1), arg(2)]);
    for i in 0..3 {
        enc.set_tensor(i + 1, ws[i.min(ws.len() - 1)]);
        enc.set_tensor(i + 5, ys[i.min(ys.len() - 1)]);
    }
    enc.set_tensor(4, x);
    enc.set_threadgroup_memory(0, 64);
    let groups = widths[0] / 4
        + widths[1] / if widths[1] >= 4096 { 4 } else { 2 }
        + widths.get(2).copied().unwrap_or(0) / 2;
    enc.dispatch(
        MTLSize {
            width: groups,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    Ok(true)
}

pub(crate) fn bf16(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    ws: [&MetalTensor; 2],
    x: &MetalTensor,
    ys: [&MetalTensor; 2],
) -> Result<bool, MetalError> {
    if !selected(Lever::Packets, ctx)
        || !crate::metal::bf16_split_k_enabled()
        || ws[0].dtype != GgmlType::BF16
        || ws[1].dtype != GgmlType::BF16
        || ws[0].shape != [2048, 512]
        || ws[1].shape != [2048, 128]
        || [ws[0], ws[1], x]
            .iter()
            .any(|t| !t.offset.is_multiple_of(16))
    {
        return Ok(false);
    }
    let Some(p) = pipeline(ctx, "kernel_qwen4exp_bf16_index_packet", 0)? else {
        return Ok(false);
    };
    validate(enc, &ws, x, &ys, GgmlType::BF16, &[512, 128])?;
    for w in ws {
        enc.note_read(w);
    }
    enc.note_read(x);
    for y in ys {
        enc.note_write(y);
    }
    enc.set_pipeline(&p);
    enc.set_bytes_slice(
        0,
        &[
            Args {
                n_in: 2048,
                n_out: 512,
            },
            Args {
                n_in: 2048,
                n_out: 128,
            },
        ],
    );
    for (i, t) in [ws[0], ws[1], x, ys[0], ys[1]].into_iter().enumerate() {
        enc.set_tensor(i + 1, t);
    }
    enc.dispatch(
        MTLSize {
            width: 640,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::test_support::*;
    use objc2_metal::{MTLCommandBuffer, MTLCommandQueue};
    #[test]
    fn qwen4_projection_packets_match_separate_bits() {
        let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
            return;
        };
        if !selected(Lever::Packets, &ctx) {
            return;
        }
        let x = offset_tensor(
            &ctx,
            16,
            bytemuck::cast_slice(
                &(0..2048)
                    .map(|i| ((i * 17) % 101) as f32 * 0.031 - 1.5)
                    .collect::<Vec<_>>(),
            ),
            16,
            vec![2048],
            GgmlType::F32,
        );
        for widths in [&[8192, 4096][..], &[8192, 512, 512][..], &[512, 128][..]] {
            let dtype = if widths[0] == 512 {
                GgmlType::BF16
            } else {
                GgmlType::Q8_0
            };
            let ws: Vec<_> = widths
                .iter()
                .enumerate()
                .map(|(i, &n)| {
                    let mut bytes = Vec::new();
                    if dtype == GgmlType::Q8_0 {
                        for b in 0..n * 64 {
                            bytes.extend_from_slice(
                                &half::f16::from_f32((b % 13 + 1) as f32 / 512.)
                                    .to_bits()
                                    .to_le_bytes(),
                            );
                            for j in 0..32 {
                                bytes.push(
                                    (((b * 13 + j * 7 + i * 3) % 255) as i16 - 127) as i8 as u8,
                                );
                            }
                        }
                    } else {
                        for k in 0..2048 * n {
                            bytes.extend_from_slice(
                                &half::bf16::from_f32(
                                    ((k * 19 + i * 3) % 101) as f32 * 0.001 - 0.05,
                                )
                                .to_bits()
                                .to_le_bytes(),
                            );
                        }
                    }
                    offset_tensor(&ctx, 16, &bytes, 16, vec![2048, n as u64], dtype)
                })
                .collect();
            let make = |n| {
                offset_tensor(
                    &ctx,
                    16,
                    bytemuck::cast_slice(&vec![f32::NAN; n]),
                    16,
                    vec![n as u64],
                    GgmlType::F32,
                )
            };
            let a: Vec<_> = widths.iter().map(|n| make(*n)).collect();
            let out: Vec<_> = widths.iter().map(|n| make(*n)).collect();
            let cmd = ctx.queue.commandBuffer().unwrap();
            let enc = KernelEncoder::begin(&cmd);
            for ((w, y), &n) in ws.iter().zip(&a).zip(widths) {
                if dtype == GgmlType::Q8_0 && n >= 4096 {
                    assert!(
                        crate::metal::try_encode_mat_vec_q8_0_exact_tile(
                            &ctx, &enc, w, &x, y, 2048, n
                        )
                        .unwrap()
                    );
                } else {
                    encode_mat_vec_dispatch(&ctx, &enc, w, &x, y, 2048, n).unwrap();
                }
            }
            crate::metal::dispatch_census_begin();
            if dtype == GgmlType::Q8_0 {
                assert!(
                    q8(
                        &ctx,
                        &enc,
                        &ws.iter().collect::<Vec<_>>(),
                        &x,
                        &out.iter().collect::<Vec<_>>()
                    )
                    .unwrap()
                );
            } else {
                assert!(bf16(&ctx, &enc, [&ws[0], &ws[1]], &x, [&out[0], &out[1]]).unwrap());
            }
            assert_eq!(crate::metal::dispatch_census_take().len(), 1);
            enc.end();
            cmd.commit();
            crate::metal::wait_completed(&cmd).unwrap();
            for (a, b) in a.iter().zip(&out) {
                let aa = tensor_f32_at_offset(a);
                let bb = tensor_f32_at_offset(b);
                assert!(aa.iter().all(|x| x.is_finite()));
                assert!(
                    bytemuck::cast_slice::<f32, u8>(&aa) == bytemuck::cast_slice::<f32, u8>(&bb)
                );
                assert_offset_guards(b, 16, 16);
            }
        }
    }
}
