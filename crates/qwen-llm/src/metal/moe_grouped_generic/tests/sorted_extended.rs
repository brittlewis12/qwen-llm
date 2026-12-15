use super::*;

const V41_SORTED: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../kernels/tensor/v41_sorted_experts.metalh"
));

#[test]
fn sorted_extended_host_instantiations_match_generic_dequant() {
    for (needle, deq, bytes) in [
        (
            "V41_SORTED_GU(q3_K, 3, QT_Q3_K_BYTES, qt_dequantize_q3_K)",
            "qt_dequantize_q3_K",
            "QT_Q3_K_BYTES",
        ),
        (
            "V41_SORTED_DOWN(q3_K, 3, QT_Q3_K_BYTES, qt_dequantize_q3_K)",
            "qt_dequantize_q3_K",
            "QT_Q3_K_BYTES",
        ),
        (
            "V41_SORTED_DOWN(iq3_s, 3, QT_IQ3_S_BYTES, qt_dequantize_iq3_s)",
            "qt_dequantize_iq3_s",
            "QT_IQ3_S_BYTES",
        ),
    ] {
        assert!(V41_SORTED.contains(needle), "missing {needle}");
        assert!(
            QUANT_TILES_H.contains(&format!("inline void {deq}(")),
            "{deq} missing"
        );
        assert!(
            QUANT_TILES_H.contains(&format!("#define {bytes}")),
            "{bytes} missing"
        );
    }
    assert!(V41_SORTED.contains("host_name(\"v41_sorted_down_mxfp4\")"));
    assert!(V41_SORTED.contains("v41_sorted_down<4, QT_MXFP4_BYTES, qt_dequantize_mxfp4, 32>"));
    assert!(QUANT_TILES_H.contains("inline void qt_dequantize_mxfp4("));
    assert!(!V41_SORTED.contains("v41_sorted_gu_fast_"));
    assert!(!V41_SORTED.contains("v41_sorted_down_fast_"));

    let layout = |dtype| {
        MOE_GROUPED_GENERIC_LAYOUTS
            .iter()
            .find(|l| l.dtype == dtype)
            .unwrap()
    };
    for dtype in [GgmlType::Q3_K, GgmlType::IQ3_S, GgmlType::MXFP4] {
        let l = layout(dtype);
        assert_eq!(
            l.block_elems / 16,
            header_define_for_test(&format!("QT_{}_NL", l.suffix.to_uppercase()))
        );
        assert_eq!(
            l.block_bytes,
            header_define_for_test(&format!("QT_{}_BYTES", l.suffix.to_uppercase()))
        );
    }
}

fn header_define_for_test(name: &str) -> usize {
    QUANT_TILES_H
        .lines()
        .find_map(|line| {
            let mut it = line.split_whitespace();
            (it.next() == Some("#define") && it.next() == Some(name))
                .then(|| it.next().and_then(|v| v.parse().ok()))
                .flatten()
        })
        .unwrap_or_else(|| panic!("missing define {name}"))
}

fn chunk_for(k: usize, qblock: usize) -> (usize, usize) {
    (k / qblock, (k % qblock) / 16)
}

/// The generic tensor tile's two threads per weight row advance `il` and the
/// block pointer in a fixed pattern. Verify every 16-value chunk lands on the
/// same `(block_offset, il)` the sorted slab passes to the same DEQ function.
fn generic_schedule(qblock: usize, nl: usize, k_dim: usize) -> Vec<(usize, usize)> {
    let stride = (2 + nl - 1) / nl;
    let mut keyed = Vec::with_capacity(k_dim / 16);
    for il0 in 0..2usize {
        let mut il = il0;
        let mut block = il0 / nl;
        for loop_k in (0..k_dim).step_by(32) {
            let k = loop_k + 16 * il0;
            assert_eq!(chunk_for(k, qblock), (block, il), "generic k={k}");
            keyed.push((k, (block, il)));
            il = if il + 2 < nl { il + 2 } else { il % 2 };
            if il < 2 {
                block += stride;
            }
        }
    }
    keyed.sort_by_key(|&(k, _)| k);
    keyed.into_iter().map(|(_, pair)| pair).collect()
}

fn sorted_schedule(qblock: usize, k_dim: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(k_dim / 16);
    for k in (0..k_dim).step_by(64) {
        if qblock == 32 {
            let base = k / qblock;
            for b in 0..2 {
                for il in 0..2 {
                    out.push((base + b, il));
                }
            }
        } else {
            for j in 0..4 {
                out.push((k / qblock, ((k % qblock) / 16) + j));
            }
        }
    }
    out
}

fn check_schedule(qblock: usize, nl: usize) {
    for k_dim in [256usize, 2304, 5120] {
        let generic = generic_schedule(qblock, nl, k_dim);
        let sorted = sorted_schedule(qblock, k_dim);
        assert_eq!(generic, sorted, "qblock={qblock} k={k_dim}");
        for (k, &(block, il)) in (0..k_dim).step_by(16).zip(sorted.iter()) {
            assert_eq!(chunk_for(k, qblock), (block, il));
        }
    }
}

#[test]
fn sorted_q3_k_dequant_schedule_matches_generic_tile() {
    check_schedule(256, 16);
}

#[test]
fn sorted_iq3_s_dequant_schedule_matches_generic_tile() {
    check_schedule(256, 16);
}

#[test]
fn sorted_mxfp4_dequant_schedule_matches_generic_tile() {
    check_schedule(32, 2);
}
