//! Teacher-forced singleton-decode witness for the A3B routed-expert stages:
//! the forced-ID corpus is replayed token by token once with `expert_native`
//! and once with the stages, comparing every full-vocabulary row (exact rows,
//! top-1 agreement, dNLL on the forced targets, mean KL reference -> candidate).
//!
//! `FLASH_PREFILL_MODEL=<first shard> QWEN_QWEN4_REPLAY_IDS=<ids file> \
//!  cargo test --lib qwen4_decode_a3b_experts_corpus -- --ignored --nocapture`
use super::*;
use crate::qwen4exp_moe::a3b_experts::{Stage, with_stages};

#[test]
#[ignore = "real Qwen4 teacher-forced decode witness"]
fn qwen4_decode_a3b_experts_corpus() {
    let model = std::env::var_os("FLASH_PREFILL_MODEL").expect("Qwen4 model path");
    let corpus = std::env::var_os("QWEN_QWEN4_REPLAY_IDS").expect("forced IDs");
    let ids: Vec<u32> = std::fs::read_to_string(corpus)
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert!(ids.len() > 256);
    let ctx = MetalContext::new().unwrap();
    let gguf = GgufFile::open(model).unwrap();
    let config = Qwen4ExpConfig::from_gguf(&gguf).unwrap();
    let capacity = Qwen4ExpSessionCapacity::for_forward_limit(&config, ids.len()).unwrap();
    let mut model = Qwen4ExpLoadedModel::load_with_decode_options(
        &ctx,
        &gguf,
        capacity,
        None,
        Qwen4ExpDecodeOptions::default(),
    )
    .unwrap();
    let mut runner = model.create_runner(&ctx).unwrap();
    let empty = runner.workspace.checkpoint_for_tests();
    let log_z = |v: &[f32]| {
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        m + v
            .iter()
            .map(|&x| (f64::from(x) - m).exp())
            .sum::<f64>()
            .ln()
    };
    let top = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0
    };
    let mut rows: Vec<Vec<f32>> = Vec::with_capacity(ids.len() - 1);
    let mut nll_ref = 0.0f64;
    // The reference arm first, then a control (the same route again must be
    // bitwise), then the Q6_K down stage.
    let arms: [(&str, &[Stage]); 3] = [
        ("reference", &[]),
        ("control", &[]),
        ("q6k_down", &[Stage::DecodeDownQ6k]),
    ];
    for (arm, (label, stages)) in arms.into_iter().enumerate() {
        let candidate = arm > 0;
        let (mut exact, mut same_top1, mut delta, mut kl, mut max_abs) = (0, 0, 0.0, 0.0, 0.0f64);
        let mut nll_cand = 0.0f64;
        // Paired per-target NLL differences, for the standard error of dNLL.
        let (mut sum_d, mut sum_d2) = (0.0f64, 0.0f64);
        runner.reset().unwrap();
        runner.workspace.restore_checkpoint_for_tests(&empty);
        with_stages(stages, || {
            for (p, &token) in ids[..ids.len() - 1].iter().enumerate() {
                let logits = runner.forward_token(token).unwrap();
                let row = logits.as_slice();
                assert!(row.iter().all(|x| x.is_finite()));
                let target = ids[p + 1] as usize;
                let nll = log_z(row) - f64::from(row[target]);
                if !candidate {
                    nll_ref += nll;
                    rows.push(row.to_vec());
                    continue;
                }
                nll_cand += nll;
                let reference = &rows[p];
                let equal = bytemuck::cast_slice::<f32, u8>(row)
                    == bytemuck::cast_slice::<f32, u8>(reference);
                exact += usize::from(equal);
                same_top1 += usize::from(top(row) == top(reference));
                if !equal {
                    let (za, zb) = (log_z(reference), log_z(row));
                    let d = zb - f64::from(row[target]) - za + f64::from(reference[target]);
                    delta += d;
                    sum_d += d;
                    sum_d2 += d * d;
                    kl += reference
                        .iter()
                        .zip(row)
                        .map(|(&a, &b)| {
                            (f64::from(a) - za).exp() * (f64::from(a) - za - f64::from(b) + zb)
                        })
                        .sum::<f64>();
                    let error = crate::compare::report_max_abs_diff_f64(reference, row);
                    assert!(error.is_finite());
                    max_abs = max_abs.max(error);
                }
            }
        });
        let targets = rows.len() as f64;
        if candidate {
            let mean_d = sum_d / targets;
            let se = ((sum_d2 / targets - mean_d * mean_d).max(0.0) / targets).sqrt();
            eprintln!(
                "a3b_experts_decode_corpus arm={label} targets={} exact={exact} top1={same_top1} \
                 nll_ref={:.9} nll_cand={:.9} dNLL={:.9} dNLL_se={se:.9} mean_KL={:.9} \
                 max_abs={max_abs:.9}",
                rows.len(),
                nll_ref / targets,
                nll_cand / targets,
                delta / targets,
                kl / targets
            );
            if label == "control" {
                assert_eq!(
                    exact,
                    rows.len(),
                    "the incumbent route is not deterministic"
                );
            }
        }
    }
}

/// Same corpus replay for the exact-order routed-expert kernels (fused Q4_K and
/// Q5_K gate/up, paired Q5_K down rows): every full-vocabulary row must be
/// bitwise equal with the routes off and on.
#[test]
#[ignore = "real Qwen4 teacher-forced decode witness"]
fn qwen4_decode_exact_experts_corpus() {
    let model = std::env::var_os("FLASH_PREFILL_MODEL").expect("Qwen4 model path");
    let corpus = std::env::var_os("QWEN_QWEN4_REPLAY_IDS").expect("forced IDs");
    let ids: Vec<u32> = std::fs::read_to_string(corpus)
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert!(ids.len() > 256);
    let ctx = MetalContext::new().unwrap();
    let gguf = GgufFile::open(model).unwrap();
    let config = Qwen4ExpConfig::from_gguf(&gguf).unwrap();
    let capacity = Qwen4ExpSessionCapacity::for_forward_limit(&config, ids.len()).unwrap();
    let mut model = Qwen4ExpLoadedModel::load_with_decode_options(
        &ctx,
        &gguf,
        capacity,
        None,
        Qwen4ExpDecodeOptions::default(),
    )
    .unwrap();
    let mut runner = model.create_runner(&ctx).unwrap();
    let empty = runner.workspace.checkpoint_for_tests();
    let log_z = |v: &[f32]| {
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        m + v
            .iter()
            .map(|&x| (f64::from(x) - m).exp())
            .sum::<f64>()
            .ln()
    };
    let top = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0
    };
    let mut rows: Vec<Vec<f32>> = Vec::with_capacity(ids.len() - 1);
    let mut nll_ref = 0.0f64;
    // The default routes with the exact-order expert kernels off, a control
    // (the same again must be bitwise), then with them on: every row must be
    // bitwise equal.
    let arms: [(&str, bool); 3] = [
        ("reference", false),
        ("control", false),
        ("exact_experts", true),
    ];
    let stages: &[Stage] = &[Stage::DecodeDownQ6k];
    for (arm, (label, exact_experts)) in arms.into_iter().enumerate() {
        let candidate = arm > 0;
        let (mut exact, mut same_top1, mut delta, mut kl, mut max_abs) = (0, 0, 0.0, 0.0, 0.0f64);
        let mut nll_cand = 0.0f64;
        // Paired per-target NLL differences, for the standard error of dNLL.
        let (mut sum_d, mut sum_d2) = (0.0f64, 0.0f64);
        runner.reset().unwrap();
        runner.workspace.restore_checkpoint_for_tests(&empty);
        crate::qwen4exp_moe::with_exact_experts(exact_experts, || {
            with_stages(stages, || {
                for (p, &token) in ids[..ids.len() - 1].iter().enumerate() {
                    let logits = runner.forward_token(token).unwrap();
                    let row = logits.as_slice();
                    assert!(row.iter().all(|x| x.is_finite()));
                    let target = ids[p + 1] as usize;
                    let nll = log_z(row) - f64::from(row[target]);
                    if !candidate {
                        nll_ref += nll;
                        rows.push(row.to_vec());
                        continue;
                    }
                    nll_cand += nll;
                    let reference = &rows[p];
                    let equal = bytemuck::cast_slice::<f32, u8>(row)
                        == bytemuck::cast_slice::<f32, u8>(reference);
                    exact += usize::from(equal);
                    same_top1 += usize::from(top(row) == top(reference));
                    if !equal {
                        let (za, zb) = (log_z(reference), log_z(row));
                        let d = zb - f64::from(row[target]) - za + f64::from(reference[target]);
                        delta += d;
                        sum_d += d;
                        sum_d2 += d * d;
                        kl += reference
                            .iter()
                            .zip(row)
                            .map(|(&a, &b)| {
                                (f64::from(a) - za).exp() * (f64::from(a) - za - f64::from(b) + zb)
                            })
                            .sum::<f64>();
                        let error = crate::compare::report_max_abs_diff_f64(reference, row);
                        assert!(error.is_finite());
                        max_abs = max_abs.max(error);
                    }
                }
            })
        });
        let targets = rows.len() as f64;
        if candidate {
            let mean_d = sum_d / targets;
            let se = ((sum_d2 / targets - mean_d * mean_d).max(0.0) / targets).sqrt();
            eprintln!(
                "exact_experts_decode_corpus arm={label} targets={} exact={exact} top1={same_top1} \
                 nll_ref={:.9} nll_cand={:.9} dNLL={:.9} dNLL_se={se:.9} mean_KL={:.9} \
                 max_abs={max_abs:.9}",
                rows.len(),
                nll_ref / targets,
                nll_cand / targets,
                delta / targets,
                kl / targets
            );
            assert_eq!(
                exact,
                rows.len(),
                "{label}: every row must be bitwise the reference's"
            );
        }
    }
}
