//! The one-pass mHC collapse + RMS norm equals collapse, store, norm bitwise.
use super::*;

fn fill(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale
        })
        .collect()
}

#[test]
fn collapse_norm_rows_match_separate_dispatches_bitwise() {
    let _lease = crate::metal::acquire_metal_benchmark_lease().expect("production GPU lease");
    let ctx = MetalContext::new().unwrap();
    for (hidden, rows) in [(5120usize, 67usize), (1030, 5), (4096, 33), (7168, 9)] {
        let x = upload(
            &ctx,
            &fill(4 * hidden * rows, 3, 40.0),
            vec![hidden as u64, 4, rows as u64],
        )
        .unwrap();
        let pre = upload(&ctx, &fill(4 * rows, 5, 2.0), vec![4, rows as u64]).unwrap();
        let weight = upload(&ctx, &fill(hidden, 7, 3.0), vec![hidden as u64]).unwrap();
        let collapsed = allocate(&ctx, hidden, rows, GgmlType::F32).unwrap();
        let expected = allocate(&ctx, hidden, rows, GgmlType::F32).unwrap();
        let actual = allocate(&ctx, hidden, rows, GgmlType::F32).unwrap();
        let eps = 1e-6f32;
        let command = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&command);
        metal::encode_mhc4_collapse_rows(&ctx, &enc, hidden, rows, &x, &pre, &collapsed).unwrap();
        metal::encode_rms_norm_mul_rows_f32(
            &ctx, &enc, &collapsed, &weight, &expected, rows, hidden, eps,
        )
        .unwrap();
        let fused = metal::encode_mhc4_collapse_norm_rows(
            &ctx, &enc, hidden, rows, &x, &pre, &weight, eps, &actual,
        )
        .unwrap();
        enc.end();
        metal::commit_and_wait(&command).unwrap();
        assert!(fused, "hidden {hidden} must be served by the fused kernel");
        let (expected, actual) = (f32_slice(&expected).unwrap(), f32_slice(&actual).unwrap());
        for (i, (a, b)) in expected.iter().zip(actual).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "hidden {hidden} element {i}");
        }
    }
}

fn read_status(t: &MetalTensor) -> i32 {
    assert_eq!(t.dtype, GgmlType::I32);
    unsafe {
        *t.buffer
            .contents()
            .as_ptr()
            .cast::<i32>()
            .add((t.offset / 4) as usize)
    }
}

#[test]
fn post_rows_finite_matches_post_rows_and_flags_non_finite_blocks() {
    let _lease = crate::metal::acquire_metal_benchmark_lease().expect("production GPU lease");
    let ctx = MetalContext::new().unwrap();
    let (hidden, rows) = (5120usize, 37usize);
    let x = upload(
        &ctx,
        &fill(4 * hidden * rows, 11, 40.0),
        vec![hidden as u64, 4, rows as u64],
    )
    .unwrap();
    let post = upload(&ctx, &fill(4 * rows, 13, 2.0), vec![4, rows as u64]).unwrap();
    let comb = upload(&ctx, &fill(16 * rows, 17, 2.0), vec![4, 4, rows as u64]).unwrap();
    for poison in [None, Some(f32::NAN), Some(f32::NEG_INFINITY)] {
        let mut block_values = fill(hidden * rows, 19, 10.0);
        if let Some(value) = poison {
            block_values[hidden * 9 + 1234] = value;
        }
        let block = upload(&ctx, &block_values, vec![hidden as u64, rows as u64]).unwrap();
        let expected = allocate(&ctx, 4 * hidden, rows, GgmlType::F32)
            .unwrap()
            .view_bytes(0, vec![hidden as u64, 4, rows as u64]);
        let actual = allocate(&ctx, 4 * hidden, rows, GgmlType::F32)
            .unwrap()
            .view_bytes(0, vec![hidden as u64, 4, rows as u64]);
        let status = allocate(&ctx, 1, 1, GgmlType::I32).unwrap();
        let command = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&command);
        metal::encode_mhc4_post_rows(
            &ctx, &enc, hidden, rows, &block, &x, &post, &comb, &expected,
        )
        .unwrap();
        metal::encode_mhc4_post_rows_finite(
            &ctx, &enc, hidden, rows, &block, &x, &post, &comb, &actual, &status,
        )
        .unwrap();
        enc.end();
        metal::commit_and_wait(&command).unwrap();
        let (expected, actual) = (f32_slice(&expected).unwrap(), f32_slice(&actual).unwrap());
        for (i, (a, b)) in expected.iter().zip(actual).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "poison {poison:?} element {i}");
        }
        assert_eq!(read_status(&status), if poison.is_some() { 4 } else { 0 });
    }
}
