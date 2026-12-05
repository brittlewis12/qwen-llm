//! Final P1 fast-path judgment, with the native serial decision trajectory.
//! The seed ensemble and pointwise gate are part of the frozen manifest.

use super::*;
use sha2::{Digest, Sha256};

const FROZEN: &str =
    include_str!("../../../../scripts/reference/qwen4/p1-packed-decision-bounds.json");

struct Policy {
    injected: Vec<u32>,
    natural: Vec<u32>,
    multiplier: f64,
    nll_cap: f64,
}

impl Policy {
    fn read(input: &ReplayInput) -> TestResult<Self> {
        let p: Value = serde_json::from_str(FROZEN)?;
        let corpus = match input.ids.len() {
            920 => "v2",
            4309 => "v3",
            3942 => "v4",
            n => panic!("unfrozen corpus length {n}"),
        };
        assert_eq!(p["corpora"][corpus]["tokens"], input.ids.len());
        if corpus == "v4" {
            let bytes = std::fs::read(std::env::var_os(REPLAY_IDS_ENV).unwrap())?;
            assert_eq!(
                format!("{:x}", Sha256::digest(bytes)),
                p["corpora"][corpus]["ids_sha256"].as_str().unwrap()
            );
            assert_eq!(input.ids[2475], 248044);
        }
        let seed_list = |key: &str| {
            p[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap().try_into().unwrap())
                .collect::<Vec<u32>>()
        };
        let injected = seed_list("injected_control_seeds");
        let natural = seed_list("natural_control_seeds");
        assert_eq!((injected.len(), natural.len()), (5, 8));
        assert_eq!(
            injected
                .iter()
                .chain(&natural)
                .collect::<BTreeSet<_>>()
                .len(),
            13
        );
        let gate = &p["injected_gate"];
        assert_eq!(gate["control_quantile"], 1);
        assert_eq!(p["decision_check"]["reference_rms_cap"], 0.004);
        assert_eq!(p["decision_check"]["error_multiplier"], 4);
        let multiplier = gate["control_multiplier"].as_f64().unwrap();
        let nll_cap = gate["absolute_mean_nll_change_max"].as_f64().unwrap();
        assert_eq!(multiplier, 3.0);
        assert_eq!(nll_cap, 0.02);
        assert_eq!(
            gate["absolute_mean_nll_change_max_control_multiplier"],
            multiplier
        );
        assert_eq!(p["natural_gate"]["absolute_mean_nll_change_max"], nll_cap);
        eprintln!("frozen policy: {FROZEN}");
        Ok(Self {
            injected,
            natural,
            multiplier,
            nll_cap,
        })
    }
}

fn write_json(input: &ReplayInput, arm: &str, suffix: &str, value: &Value) -> TestResult<()> {
    let mut file = BufWriter::new(create_arm_artifact(&input.path, arm, suffix)?);
    serde_json::to_writer_pretty(&mut file, value)?;
    file.write_all(b"\n")?;
    file.flush()?;
    Ok(())
}

fn export_decisions(bank: &Bank, input: &ReplayInput, arm: &str) -> TestResult<()> {
    let write = |suffix: &str, bytes: &[u8]| -> TestResult<()> {
        let mut file = BufWriter::new(create_arm_artifact(&input.path, arm, suffix)?);
        file.write_all(bytes)?;
        file.flush()?;
        Ok(())
    };
    write(
        "moe-scores.f32",
        bytemuck::cast_slice(read::<f32>(&bank.moe_scores)),
    )?;
    write(
        "moe-ids.i32",
        bytemuck::cast_slice(read::<i32>(&bank.moe_ids)),
    )?;
    write(
        "qsa-scores.f32",
        bytemuck::cast_slice(read::<f32>(&bank.qsa_scores)),
    )?;
    write(
        "qsa-ids.i32",
        bytemuck::cast_slice(read::<i32>(&bank.qsa_ids)),
    )?;
    write_json(
        input,
        arm,
        "decisions.json",
        &json!({
            "tokens": bank.tokens, "moe_layers": bank.layers, "moe_score_width": EXPERTS,
            "moe_id_width": TOP_K, "qsa_layers": (3..bank.layers).step_by(4).collect::<Vec<_>>(),
            "qsa_score_capacity": bank.block_capacity, "qsa_id_width": QSA_K,
            "qsa_scores_visible": "floor((position+1)/4); ignore padded scores",
            "qsa_dense_positions": "0..min(tokens,2051): implicit all complete block IDs in increasing order; no ranking",
            "qsa_ranked_positions": SELECTED_START..bank.tokens.max(SELECTED_START),
            "layout": "layer-major, position-major, width-minor, little endian; natural pre-override scores and ids"
        }),
    )
}

fn serial_arm(
    model: &mut ReplayModel<'_>,
    input: &ReplayInput,
    arm: &str,
    bank: &Bank,
    inject: Option<Rc<Overrides>>,
    seed: Option<u32>,
    early: Option<&Rc<boundary::Probe>>,
    capture_decisions: bool,
) -> TestResult<f64> {
    model.workspace.reset()?;
    let mut out = Output::new(
        &input.path,
        arm,
        model.workspace.geometry().vocab_size(),
        input.steps.len(),
    )?;
    for range in model.commands.clone() {
        for pos in range.clone() {
            let observed = pos == range.start;
            if observed {
                dispatch_census_begin();
            }
            let bfloat = range.len() >= 16;
            let dense = pos < model.dense_end;
            let mut execute = || {
                let mut forward = || -> TestResult<Vec<f32>> {
                    let logits = forward_qwen4exp_text_token_sync(
                        model.ctx,
                        input.ids[pos],
                        model.table,
                        &model.weights,
                        &mut model.workspace,
                    )?;
                    assert_eq!(logits.position(), pos);
                    Ok(logits.as_slice().to_vec())
                };
                if let Some(seed) = seed {
                    with_stochastic(seed, pos, range.start, || {
                        with_f16_staging(dense, || {
                            if bfloat {
                                with_ple_bfloat(&model.ple_round, forward)
                            } else {
                                forward()
                            }
                        })
                    })
                } else {
                    forward()
                }
            };
            let row = visit_mode(
                bank,
                pos..pos + 1,
                false,
                inject.clone(),
                capture_decisions,
                || {
                    if let Some(probe) = early {
                        boundary::with_visit(probe, pos..pos + 1, false, execute)
                    } else {
                        execute()
                    }
                },
            )?;
            out.row(input, pos, &row)?;
            if observed {
                let stoch = usize::from(seed.is_some());
                census(
                    &format!("{arm} position={pos}"),
                    &[
                        ("kernel_gdn_step_decay_f32", 30),
                        (
                            "kernel_qwen4exp_diag_force_moe",
                            if inject.is_some() { 40 } else { 0 },
                        ),
                        ("kernel_mat_vec_q8_0_stochastic_operands_probe", 330 * stoch),
                        (
                            "kernel_expert_native_q4_K_stochastic_operands_probe",
                            48 * stoch,
                        ),
                        (
                            "kernel_expert_native_q5_K_stochastic_operands_probe",
                            48 * stoch,
                        ),
                        (
                            "kernel_expert_native_q6_K_stochastic_operands_probe",
                            24 * stoch,
                        ),
                        (
                            "kernel_shared_swiglu_q8_0_stochastic_operands_probe",
                            40 * stoch,
                        ),
                        (
                            "kernel_qwen4exp_qsa_logits_stochastic_operands_probe",
                            10 * stoch * usize::from(dense),
                        ),
                        (
                            "kernel_qwen4exp_qsa_softmax_value_stochastic_operands_probe",
                            10 * stoch * usize::from(dense),
                        ),
                        (
                            "kernel_qwen4exp_bfloat_stochastic_probe",
                            2 * stoch * usize::from(bfloat),
                        ),
                    ],
                );
            }
        }
        eprintln!("{arm} committed through {}", range.end);
    }
    if let Some(probe) = early {
        probe.write_layer_streams(input, arm, &mut out)?;
    }
    let mean = out.nll / out.count as f64;
    out.finish(arm, input)?;
    if capture_decisions {
        export_decisions(bank, input, arm)?;
    }
    Ok(mean)
}

fn packed_arm(
    model: &mut ReplayModel<'_>,
    input: &ReplayInput,
    arm: &str,
    bank: &Bank,
    inject: Option<Rc<Overrides>>,
    early: Option<&Rc<boundary::Probe>>,
) -> TestResult<f64> {
    model.workspace.reset()?;
    let geometry = model.workspace.geometry();
    let capacity = model.commands.iter().map(Range::len).max().unwrap();
    let mut logits = Qwen4ExpRowLogitsBank::allocate(
        model.ctx,
        Qwen4ExpRowLogitsPlan::new(geometry, capacity)?,
    )?;
    let mut out = Output::new(&input.path, arm, geometry.vocab_size(), input.steps.len())?;
    for range in model.commands.clone() {
        dispatch_census_begin();
        visit(bank, range.clone(), true, inject.clone(), || {
            let mut execute = || packed_command(model, input, range.clone(), Some(&mut logits));
            if let Some(probe) = early {
                boundary::with_visit(probe, range.clone(), true, execute)
            } else {
                execute()
            }
        })?;
        census(
            &format!("{arm} {range:?}"),
            &[
                ("kernel_gdn_step_decay_packed_nsg4_f32", 30),
                ("kernel_moe_route_bucket_slots_f32", 40),
                (
                    "kernel_qwen4exp_diag_force_moe",
                    if inject.is_some() { 40 } else { 0 },
                ),
            ],
        );
        let readout = logits.sink(range.clone())?.complete();
        for (row, pos) in range.enumerate() {
            out.row(input, pos, readout.row(row).unwrap())?;
        }
    }
    if let Some(probe) = early {
        probe.write_layer_streams(input, arm, &mut out)?;
    }
    let mean = out.nll / out.count as f64;
    out.finish(arm, input)?;
    export_decisions(bank, input, arm)?;
    Ok(mean)
}

fn hc_errors(reference: &boundary::Probe, candidate: &boundary::Probe) -> Vec<f64> {
    (0..4)
        .flat_map(|l| {
            reference
                .early_layer(l)
                .chunks_exact(HIDDEN)
                .zip(candidate.early_layer(l).chunks_exact(HIDDEN))
                .map(|(a, b)| boundary::rrms(a, b))
        })
        .collect()
}

fn check_rank(scores: &[f32], selected: &[i32]) -> bool {
    if scores.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let mut membership = vec![false; scores.len()];
    for &id in selected {
        let Some(element) = membership.get_mut(id as usize) else {
            return false;
        };
        if std::mem::replace(element, true) {
            return false;
        }
    }
    let better = |a: usize, b: usize| scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
    let mut worst = selected[0] as usize;
    for &id in selected.iter().skip(1) {
        if better(worst, id as usize) {
            worst = id as usize;
        }
    }
    !(0..scores.len()).any(|id| !membership[id] && better(id, worst))
}

fn check_decisions(reference: &Bank, packed: &Bank) -> Value {
    assert_eq!((reference.layers, packed.layers), (40, 40));
    let mut checks = vec![];
    let mut violations = vec![];
    let mut invalid_ranks = vec![];
    let mut max_score_rrms = 0f64;
    for k in (0..40)
        .map(Kind::Moe)
        .chain((3..40).step_by(4).map(Kind::Qsa))
    {
        let start = if matches!(k, Kind::Qsa(_)) {
            SELECTED_START
        } else {
            0
        };
        let mut max = 0f64;
        for pos in start..reference.tokens {
            let (a, ai) = reference.row_values(k, pos);
            let (b, bi) = packed.row_values(k, pos);
            if !check_rank(a, ai) || !check_rank(b, bi) {
                invalid_ranks.push(json!({"kind":format!("{k:?}"),"position":pos,
                    "reference_ranked":check_rank(a,ai),"packed_ranked":check_rank(b,bi)}));
            }
            max = max.max(boundary::rrms(a, b));
        }
        max_score_rrms = max_score_rrms.max(max);
        let events = flips(reference, packed, k);
        let member = events.iter().filter(|e| e["order_only"] == false).count();
        violations.extend(
            events
                .iter()
                .filter(|e| e["order_only"] == false && e["allowed"] == false)
                .cloned(),
        );
        checks.push(
            json!({"kind":format!("{k:?}"),"rows":reference.tokens.saturating_sub(start),
            "membership_flips":member,"order_only":events.len()-member,
            "worst_score_rrms":max,"events":events}),
        );
    }
    json!({"pass":violations.is_empty() && invalid_ranks.is_empty(), "worst_score_rrms_report_only":max_score_rrms,
        "violations":violations,"invalid_ranks":invalid_ranks,"layers":checks})
}

fn hc_gate(errors: &[f64], limits: &[f64], tokens: usize) -> Value {
    assert_eq!(errors.len(), limits.len());
    let mut worst = 0f64;
    let mut worst_index = 0;
    let mut violations = vec![];
    for (i, (&err, &lim)) in errors.iter().zip(limits).enumerate() {
        let ratio = if err == 0.0 { 0.0 } else { err / lim };
        if ratio > worst {
            worst = ratio;
            worst_index = i;
        }
        if !(err <= lim) {
            violations.push(
                json!({"layer":i/(tokens*STREAMS),"position":(i/STREAMS)%tokens,
                "stream":i%STREAMS,"error":err,"limit":lim,"ratio":ratio}),
            );
        }
    }
    json!({"pass":violations.is_empty(),"total":errors.len(),"worst_ratio":worst,
        "worst_layer":worst_index/(tokens*STREAMS),"worst_position":(worst_index/STREAMS)%tokens,
        "worst_stream":worst_index%STREAMS,"violations":violations})
}

#[test]
#[ignore = "final released Qwen4 packed decision-injection gate; frozen seed ensemble"]
fn qwen4_packed_final_decision_gate() -> TestResult<()> {
    let input = ReplayInput::load()?;
    let policy = Policy::read(&input)?;
    with_model(&input, |mut model| {
        let n = input.ids.len();
        let reference = Bank::full(&model, n)?;
        let baseline = boundary::Probe::for_layer_streams(&model, &input)?;
        let baseline_nll = serial_arm(
            &mut model,
            &input,
            "reference",
            &reference,
            None,
            None,
            Some(&baseline),
            true,
        )?;
        let inject = Rc::new(Overrides::full(&reference));
        let candidate = Bank::full(&model, n)?;
        let mut limits = vec![0.0f64; 4 * n * STREAMS];
        let mut control_nlls = vec![];
        for &seed in &policy.injected {
            let label = format!("injected-control-{seed}");
            let probe = boundary::Probe::for_layer_streams(&model, &input)?;
            let nll = serial_arm(
                &mut model,
                &input,
                &label,
                &candidate,
                Some(inject.clone()),
                Some(seed),
                Some(&probe),
                false,
            )?;
            control_nlls.push(nll);
            let errors = hc_errors(&baseline, &probe);
            for (limit, err) in limits.iter_mut().zip(errors) {
                *limit = limit.max(err);
            }
        }
        for x in &mut limits {
            *x *= policy.multiplier;
        }
        let control_nll_error = crate::compare::assert_max_abs_diff_f64(
            "injected control NLL",
            &control_nlls,
            std::iter::repeat_n(baseline_nll, control_nlls.len()),
        );
        let nll_limit = policy.nll_cap.min(policy.multiplier * control_nll_error);
        let mut file = BufWriter::new(create_arm_artifact(
            &input.path,
            "injected-bounds",
            "early-limits.f64",
        )?);
        file.write_all(bytemuck::cast_slice(&limits))?;
        file.flush()?;
        write_json(
            &input,
            "injected-bounds",
            "json",
            &json!({"seed_values":policy.injected,
            "reference_nll":baseline_nll,"control_nlls":control_nlls,"nll_limit":nll_limit,
            "early_limit_max":limits.iter().copied().fold(0f64,f64::max),"quantile":1,"multiplier":policy.multiplier}),
        )?;
        eprintln!(
            "FROZEN MEASURED BOUNDS: seeds {:?}, control NLLs {:?}, NLL limit {nll_limit}",
            policy.injected, control_nlls
        );

        // No candidate capture takes place before the measured bounds exist.
        let probe = boundary::Probe::for_layer_streams(&model, &input)?;
        let nll = packed_arm(
            &mut model,
            &input,
            "injected-packed",
            &candidate,
            Some(inject.clone()),
            Some(&probe),
        )?;
        let decisions = check_decisions(&reference, &candidate);
        let hc = hc_gate(&hc_errors(&baseline, &probe), &limits, n);
        let injected_nll_delta = (nll - baseline_nll).abs();
        let pass =
            decisions["pass"] == true && hc["pass"] == true && injected_nll_delta <= nll_limit;
        eprintln!(
            "injected candidate: decisions pass={}, violating swaps={}, invalid ranks={}, HC pass={}, violating HC points={}, worst HC ratio={}, NLL delta={injected_nll_delta} limit={nll_limit}",
            decisions["pass"],
            decisions["violations"].as_array().unwrap().len(),
            decisions["invalid_ranks"].as_array().unwrap().len(),
            hc["pass"],
            hc["violations"].as_array().unwrap().len(),
            hc["worst_ratio"]
        );
        write_json(
            &input,
            "injected-packed",
            "gate.json",
            &json!({"pass":pass,
            "reference_nll":baseline_nll,"nll":nll,"absolute_nll_delta":injected_nll_delta,"nll_limit":nll_limit,
            "decisions":decisions,"hc":hc,"scope":"decision, early HC and quality; local swaps and plants are separate gates"}),
        )?;
        assert!(
            pass,
            "final injected continuous/decision/quality gate failed"
        );
        drop(probe);

        // Natural controls use the same staging points but no forced decisions.
        let mut natural_nlls = vec![];
        for &seed in &policy.natural {
            natural_nlls.push(serial_arm(
                &mut model,
                &input,
                &format!("natural-control-{seed}"),
                &candidate,
                None,
                Some(seed),
                None,
                false,
            )?);
        }
        let natural_nll = packed_arm(&mut model, &input, "natural-packed", &candidate, None, None)?;
        let natural_delta = (natural_nll - baseline_nll).abs();
        let rank = 1 + natural_nlls
            .iter()
            .filter(|&&x| (x - baseline_nll).abs() <= natural_delta)
            .count();
        let pass = natural_delta <= policy.nll_cap;
        write_json(
            &input,
            "natural-packed",
            "gate.json",
            &json!({"pass":pass,"reference_nll":baseline_nll,
            "control_nlls":natural_nlls,"control_seeds":policy.natural,"packed_nll":natural_nll,
            "absolute_nll_delta":natural_delta,"rank_among_nine_including_packed":rank,"nll_cap":policy.nll_cap}),
        )?;
        eprintln!("natural candidate absolute NLL delta {natural_delta}, rank {rank}/9");
        assert!(pass, "natural NLL gate failed");
        Ok(())
    })
}

#[test]
fn qwen4_stochastic_operand_rounding_is_adjacent_and_unbiased() -> TestResult<()> {
    // Quarter-ULP, negative, subnormal and exactly representable cases.
    let half = 2f32.powi(-10);
    let bfloat = 2f32.powi(-7);
    let tiny = 2f32.powi(-24);
    let cases = [
        (1.0 + half / 4.0, 1.0, 1.0 + half, 1.0, 1.0 + bfloat),
        (-1.0 - half / 4.0, -1.0 - half, -1.0, -1.0 - bfloat, -1.0),
        (tiny / 4.0, 0.0, tiny, tiny / 4.0, tiny / 4.0),
        (1.0, 1.0, 1.0, 1.0, 1.0),
        (
            1.0 + bfloat / 4.0,
            1.0 + bfloat / 4.0,
            1.0 + bfloat / 4.0,
            1.0,
            1.0 + bfloat,
        ),
    ];
    let repeats = 16384;
    let input = cases
        .iter()
        .flat_map(|c| std::iter::repeat_n(c.0, repeats))
        .collect::<Vec<_>>();
    let ctx = MetalContext::new()?;
    let n = input.len();
    let operand = MetalTensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&input),
        vec![n as u64],
        GgmlType::F32,
    )?;
    let f16 = MetalTensor::zeros_f32(&ctx, vec![n as u64])?;
    let bf16 = MetalTensor::zeros_f32(&ctx, vec![n as u64])?;
    let cmd = ctx.queue.commandBuffer().unwrap();
    let enc = KernelEncoder::begin(&cmd);
    let pipeline = ctx.pipeline("kernel_qwen4exp_rounding_fixture")?;
    enc.set_pipeline(&pipeline);
    enc.set_bytes(0, &(n as u32));
    enc.set_tensor(1, &operand);
    enc.set_tensor(2, &f16);
    enc.set_tensor(3, &bf16);
    enc.dispatch(
        MTLSize {
            width: n.div_ceil(256),
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    enc.end();
    cmd.commit();
    cmd.waitUntilCompleted();
    for (i, &(x, lo, hi, blo, bhi)) in cases.iter().enumerate() {
        for (bank, lo, hi) in [(&f16, lo, hi), (&bf16, blo, bhi)] {
            let row = &read::<f32>(bank)[i * repeats..(i + 1) * repeats];
            assert!(
                row.iter().all(|v| *v == lo || *v == hi),
                "not an adjacent value for {x}"
            );
            let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / repeats as f64;
            assert!(
                (mean - f64::from(x)).abs() <= 0.02 * f64::from(hi - lo),
                "biased rounding for {x}: mean {mean}, neighbors {lo}, {hi}"
            );
        }
    }
    Ok(())
}
