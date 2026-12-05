//! Real independent states, full-vocabulary distribution witness and step costs.
//! MODEL CODE PROSE DEPTH[,DEPTH,DEPTH,DEPTH] [STEPS=128] [WIDTHS=1,2,3,4] [FLAGS=profile,both,census,batch-loop-check].
//! Four explicit depths admit mixed histories spanning the QSA selection frontier.
//! `both` runs the listed widths ascending then descending; `profile` reports one
//! dispatch census after the width measurements; `census` profiles one B=1 and
//! one B=4 round and exits. Keep all heads/checkpoints in RAM.
use qwen_llm::{
    gguf::GgufFile,
    metal::MetalContext,
    qwen4exp::Qwen4ExpConfig,
    qwen4exp_runtime::{
        Qwen4ExpDecodeBatch, Qwen4ExpDecodeOptions, Qwen4ExpLoadedModel, Qwen4ExpSessionCapacity,
    },
    sampling::{Sampler, SamplingConfig},
    tokenizer::Tokenizer,
};
use std::{fs, time::Instant};
fn lz(v: &[f32]) -> f64 {
    let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    m + v.iter().map(|x| (*x as f64 - m).exp()).sum::<f64>().ln()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().collect();
    let depths: Vec<usize> = a[4].split(',').map(str::parse).collect::<Result<_, _>>()?;
    let depths = match depths.as_slice() {
        [depth] => std::array::from_fn(|i| depth + i * 17),
        [a, b, c, d] => [*a, *b, *c, *d],
        _ => return Err("provide one base depth or four explicit histories".into()),
    };
    let depth = depths[0];
    let max_depth = *depths.iter().max().unwrap();
    let steps: usize = a.get(5).map_or(Ok(128), |s| s.parse())?;
    assert!(steps > 8, "need eight warm rounds plus retained rounds");
    let widths: Vec<usize> = a
        .get(6)
        .map(|s| s.split(',').map(str::parse).collect())
        .transpose()?
        .unwrap_or(vec![2, 3, 4]);
    assert!(!widths.is_empty() && widths.iter().all(|b| (1..=4).contains(b)));
    let flags = a.get(7).map(String::as_str).unwrap_or("");
    let both = flags.split(',').any(|f| f == "both");
    let profile = flags.split(',').any(|f| f == "profile");
    let census = flags.split(',').any(|f| f == "census");
    let loop_mode = flags.split(',').any(|f| f == "loop");
    let loop_release = flags.split(',').any(|f| f == "release");
    let mut sequence = widths.clone();
    if both {
        sequence.extend(widths.iter().rev().copied());
    }
    let ctx = MetalContext::new()?;
    let gg = GgufFile::open(&a[1])?;
    let c = Qwen4ExpConfig::from_gguf(&gg)?;
    let tok = Tokenizer::from_gguf(&gg)?;
    let texts = [fs::read_to_string(&a[2])?, fs::read_to_string(&a[3])?];
    let mut docs = Vec::new();
    for i in 0..4 {
        let ids = tok.encode(&texts[i % 2], false)?;
        assert!(!ids.is_empty());
        docs.push(
            (0..max_depth + 512 + steps)
                .map(|j| ids[(j + i * 157) % ids.len()] as u32)
                .collect::<Vec<_>>(),
        );
    }
    let extent = max_depth + 4096 + steps;
    let mut loaded = Qwen4ExpLoadedModel::load_with_adaptive_prefill(
        &ctx,
        &gg,
        Qwen4ExpSessionCapacity::for_forward_limit(&c, extent)?,
        extent,
        Qwen4ExpDecodeOptions::default(),
    )?;
    let (factory, first) = loaded.session_factory(&ctx)?;
    let mut runners = vec![
        first,
        factory.create_runner(&ctx)?,
        factory.create_runner(&ctx)?,
        factory.create_runner(&ctx)?,
    ];
    let mut checkpoints = Vec::new();
    let mut checkpoint_logits = Vec::new();
    let mut histories = Vec::new();
    for (i, r) in runners.iter_mut().enumerate() {
        r.prefill(&docs[i][..depths[i]])?;
        // Leave cached GPU input/control banks on every independent owner,
        // then hand those live histories to native B>1 decode below.
        r.generate_gpu_tokens(
            &mut Sampler::new(SamplingConfig::default())?,
            3,
            &[],
            |_| true,
        )?;
        checkpoints.push(r.capture_snapshot()?);
        checkpoint_logits.push(r.logits()?.to_vec());
        histories.push(r.next_position());
    }
    let mut native = Qwen4ExpDecodeBatch::new(&runners[0], 4)?;
    println!(
        "{}",
        serde_json::json!({"kind":"histories","requested":depths,"actual":histories})
    );
    if flags.split(',').any(|f| f == "batch-loop-check") {
        let greedy = SamplingConfig {
            temperature: 0.,
            top_k: 0,
            top_p: 1.,
            min_p: 0.,
            seed: 1,
        };
        let n = steps.min(16);
        for width in widths.into_iter().filter(|&b| b >= 2) {
            let restore = |runners: &mut [_]| -> Result<(), Box<dyn std::error::Error>> {
                for i in 0..width {
                    let r: &mut qwen_llm::qwen4exp_runtime::Qwen4ExpTextRunner<'_, '_, '_> =
                        &mut runners[i];
                    r.reset()?;
                    r.restore_snapshot_with_logits(&checkpoints[i], &checkpoint_logits[i])?;
                }
                Ok(())
            };
            restore(&mut runners)?;
            let mut expected = Vec::with_capacity(n);
            for step in 0..n {
                let ids: Vec<_> = (0..width).map(|i| docs[i][depths[i] + step]).collect();
                let mut members: Vec<_> = runners[..width].iter_mut().collect();
                expected.push(native.step_cpu_inputs(&mut members, &ids)?);
            }
            restore(&mut runners)?;
            for (step, rows) in expected.iter().enumerate() {
                let ids: Vec<_> = (0..width).map(|i| docs[i][depths[i] + step]).collect();
                let mut members: Vec<_> = runners[..width].iter_mut().collect();
                let actual = native.step_gpu_inputs(&mut members, &ids)?;
                for i in 0..width {
                    assert_eq!(
                        bytemuck::cast_slice::<f32, u8>(&actual[i]),
                        bytemuck::cast_slice::<f32, u8>(&rows[i]),
                        "CPU vs GPU staging B={width} step={step} member={i}"
                    );
                }
            }
            restore(&mut runners)?;
            let mut samplers = (0..width)
                .map(|_| Sampler::new(greedy))
                .collect::<Result<Vec<_>, _>>()?;
            let mut loop_tokens = vec![Vec::new(); width];
            let mut loop_rows = vec![Vec::new(); width];
            let stats = native.generate_gpu_tokens(
                &mut runners[..width].iter_mut().collect::<Vec<_>>(),
                &mut samplers.iter_mut().collect::<Vec<_>>(),
                &vec![n; width],
                &vec![&[][..]; width],
                |member, token, logits| {
                    loop_tokens[member].push(token as u32);
                    loop_rows[member].push(logits.to_vec());
                    true
                },
            )?;
            restore(&mut runners)?;
            let mut samplers = (0..width)
                .map(|_| Sampler::new(greedy))
                .collect::<Result<Vec<_>, _>>()?;
            let mut tokens = (0..width)
                .map(|i| {
                    samplers[i]
                        .sample(&checkpoint_logits[i])
                        .map(|s| s.token as u32)
                })
                .collect::<Result<Vec<_>, _>>()?;
            for step in 0..n {
                for i in 0..width {
                    assert_eq!(loop_tokens[i].len(), n, "loop token extent");
                    assert_eq!(
                        loop_tokens[i][step], tokens[i],
                        "batch-loop vs step_tokens B={width} step={step} member={i}"
                    );
                    assert_eq!(
                        bytemuck::cast_slice::<f32, u8>(&loop_rows[i][step]),
                        bytemuck::cast_slice::<f32, u8>(runners[i].logits()?.as_slice()),
                        "batch-loop vs step_tokens logits B={width} step={step} member={i}"
                    );
                }
                if step + 1 < n {
                    tokens = native.step_tokens(
                        &mut runners[..width].iter_mut().collect::<Vec<_>>(),
                        &mut samplers.iter_mut().collect::<Vec<_>>(),
                        &tokens,
                    )?;
                }
            }
            println!(
                "{}",
                serde_json::json!({"kind":"native_batch_exact","width":width,
                "histories":&histories[..width],"cpu_gpu_exact_rows":n*width,"loop_step_tokens_exact_rows":n*width,
                "loop_stats":format!("{stats:?}")})
            );
        }
        return Ok(());
    }
    if loop_mode {
        // The checkpoint warm-up already left a healthy completed logits row;
        // snapshots carry causal state but not the GPU loop's logits-ready bit.
        let stats = runners[0].generate_gpu_tokens(
            &mut Sampler::new(if loop_release {
                SamplingConfig::qwen38_flash_next(1)
            } else {
                SamplingConfig::default()
            })?,
            32,
            &[],
            |_| true,
        )?;
        let tokens = stats.forwarded_tokens.max(1) as f64;
        println!(
            "{}",
            serde_json::json!({
                "kind": "gpu_token_loop",
                "depth": depth,
                "forwarded_tokens": stats.forwarded_tokens,
                "sampled_tokens": stats.sampled_tokens,
                "wall_ms": stats.wall_ms,
                "gpu_ms": stats.gpu_ms,
                "encode_cpu_ms": stats.encode_cpu_ms,
                "completion_wait_ms": stats.completion_wait_ms,
                "ms_per_token": stats.wall_ms / tokens,
            })
        );
        return Ok(());
    }
    if census {
        for width in [1, 4] {
            for (r, s) in runners.iter_mut().zip(&checkpoints) {
                r.reset()?;
                r.restore_snapshot(s)?;
            }
            for step in 0..8 {
                let tokens: Vec<_> = (0..width).map(|i| docs[i][depths[i] + step]).collect();
                let mut members: Vec<_> = runners[..width].iter_mut().collect();
                native.step(&mut members, &tokens)?;
            }
            let tokens: Vec<_> = (0..width).map(|i| docs[i][depths[i] + 8]).collect();
            qwen_llm::metal::dispatch_census_begin();
            let guard = qwen_llm::metal::dispatch_profile_begin(&ctx, 20_000)?;
            let mut members: Vec<_> = runners[..width].iter_mut().collect();
            native.step(&mut members, &tokens)?;
            let report = qwen_llm::metal::dispatch_profile_finish(&ctx, guard)?;
            let rows = qwen_llm::metal::dispatch_census_take();
            assert_eq!(report.overflow, 0, "census profile overflow");
            assert_eq!(
                report.rows.len(),
                rows.len(),
                "census/profile dispatch count mismatch"
            );
            for (ordinal, (profile, row)) in report.rows.iter().zip(&rows).enumerate() {
                println!(
                    "{}",
                    serde_json::json!({
                        "kind":"fn_census_dispatch",
                        "width":width,
                        "ordinal":ordinal,
                        "kernel":profile.kernel,
                        "tag":row.tag,
                        "family":row.family,
                        "grid":profile.grid,
                        "threads":profile.threads,
                        "encoder_ordinal":row.encoder_ordinal,
                        "encoder_concurrent":row.encoder_concurrent,
                        "dispatch_concurrent":profile.concurrent,
                        "gpu_ns":profile.gpu_ns,
                    })
                );
            }
        }
        return Ok(());
    }
    for (index, width) in sequence.iter().copied().enumerate() {
        let order = if !both {
            "single"
        } else if index < widths.len() {
            "asc"
        } else {
            "desc"
        };
        for (r, s) in runners.iter_mut().zip(&checkpoints) {
            r.reset()?;
            r.restore_snapshot(s)?;
        }
        let mut reference = vec![Vec::with_capacity(steps); width];
        let mut serial_ms = 0.;
        for step in 0..steps {
            let t = Instant::now();
            for i in 0..width {
                reference[i].push(
                    runners[i]
                        .forward_token(docs[i][depths[i] + step])?
                        .to_vec(),
                );
            }
            if step >= 8 {
                serial_ms += t.elapsed().as_secs_f64() * 1000.;
            }
        }
        for (r, s) in runners.iter_mut().zip(&checkpoints) {
            r.reset()?;
            r.restore_snapshot(s)?;
        }
        let mut noise_exact = 0;
        for step in 0..8.min(steps) {
            for i in 0..width {
                let v = runners[i].forward_token(docs[i][depths[i] + step])?;
                assert_eq!(
                    bytemuck::cast_slice::<f32, u8>(v.as_slice()),
                    bytemuck::cast_slice::<f32, u8>(&reference[i][step])
                );
                noise_exact += 1;
            }
        }
        for (r, s) in runners.iter_mut().zip(&checkpoints) {
            r.reset()?;
            r.restore_snapshot(s)?;
        }
        let (mut dnll, mut kl, mut max_abs, mut exact, mut native_ms) = (0., 0., 0f64, 0, 0.);
        let mut per_member = vec![(0., 0.); width];
        let mut exact_per_member = vec![0; width];
        let mut top1_per_member = vec![0; width];
        let top1 = |row: &[f32]| {
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        let mut hash = blake3::Hasher::new();
        for step in 0..steps {
            let tokens: Vec<_> = (0..width).map(|i| docs[i][depths[i] + step]).collect();
            let mut members: Vec<_> = runners[..width].iter_mut().collect();
            let t = Instant::now();
            let values = native.step(&mut members, &tokens)?;
            if step >= 8 {
                native_ms += t.elapsed().as_secs_f64() * 1000.;
            }
            for i in 0..width {
                let v = &values[i];
                let r = &reference[i][step];
                assert_eq!(v.len(), r.len());
                assert!(v.iter().chain(r).all(|x| x.is_finite()));
                top1_per_member[i] += usize::from(top1(v) == top1(r));
                let equal =
                    bytemuck::cast_slice::<f32, u8>(v) == bytemuck::cast_slice::<f32, u8>(r);
                exact += usize::from(equal);
                exact_per_member[i] += usize::from(equal);
                hash.update(bytemuck::cast_slice(v));
                if equal {
                    continue;
                }
                let (z, bz) = (lz(v), lz(r));
                let target = docs[i][depths[i] + step + 1] as usize;
                let delta = (z - v[target] as f64) - (bz - r[target] as f64);
                let divergence = r
                    .iter()
                    .zip(v)
                    .map(|(&p, &q)| (p as f64 - bz).exp() * ((p as f64 - bz) - (q as f64 - z)))
                    .sum::<f64>();
                dnll += delta;
                kl += divergence;
                per_member[i].0 += delta;
                per_member[i].1 += divergence;
                let error = qwen_llm::compare::report_max_abs_diff_f64(v, r);
                assert!(error.is_finite(), "nonfinite batch comparison");
                max_abs = max_abs.max(error);
            }
        }
        dnll /= (width * steps) as f64;
        kl /= (width * steps) as f64;
        println!(
            "{}",
            serde_json::json!({"kind":"native_distribution","width":width,"histories":&histories[..width],
            "steps":steps,"signed_dNLL":dnll,"mean_KL":kl,"bitwise_vectors":exact,
            "member_exact":exact_per_member,"member_top1":top1_per_member,
            "member_dNLL_KL":per_member.iter().map(|(d,k)|[d/steps as f64,k/steps as f64]).collect::<Vec<_>>()})
        );
        for (i, (delta, divergence)) in per_member.iter_mut().enumerate() {
            *delta /= steps as f64;
            *divergence /= steps as f64;
            assert!(
                delta.abs() <= 0.005 && *divergence <= 1e-2,
                "member {i} distribution failed dNLL={delta} KL={divergence}"
            );
        }
        assert!(
            dnll.abs() <= 0.005 && kl <= 1e-2,
            "distribution failed dNLL={dnll} KL={kl}"
        );
        let mut fork_exact = 0;
        if width == 4 {
            let entry = runners[0].capture_snapshot()?;
            runners[1].reset()?;
            runners[1].restore_snapshot(&entry)?;
            for step in 0..32 {
                let token = docs[0][depth + steps + step];
                let mut pair: Vec<_> = runners[..2].iter_mut().collect();
                if step % 2 == 1 {
                    pair.reverse();
                }
                let v = native.step(&mut pair, &[token, token])?;
                assert_eq!(
                    bytemuck::cast_slice::<f32, u8>(&v[0]),
                    bytemuck::cast_slice::<f32, u8>(&v[1])
                );
                fork_exact += 1;
            }
            let mut tokens = Vec::new();
            let mut rows = Vec::new();
            runners[0].generate_gpu_tokens_observed(
                &mut Sampler::new(SamplingConfig::default())?,
                4,
                &[],
                |t, row| {
                    tokens.push(t);
                    rows.push(row.to_vec());
                    true
                },
            )?;
            let mut maximum = 0f64;
            for (i, row) in rows.iter().enumerate() {
                if i > 0 {
                    runners[1].forward_token(tokens[i - 1] as u32)?;
                }
                let error = qwen_llm::compare::report_max_abs_diff_f64(
                    row,
                    runners[1].logits()?.as_slice(),
                );
                assert!(error.is_finite(), "invalid GPU/native comparison");
                maximum = maximum.max(error);
            }
            assert_eq!(
                maximum, 0.,
                "GPU -> native batch -> GPU history/control round trip"
            );
            println!(
                "{}",
                serde_json::json!({"kind":"gpu_native_roundtrip","depth":depth,"max_logit_error":maximum})
            );
        }
        println!(
            "{}",
            serde_json::json!({"depth":depth,"histories":&histories[..width],"width":width,"order":order,"steps":steps,"serial_step_ms":serial_ms/(steps-8) as f64,"native_step_ms":native_ms/(steps-8) as f64,"aggregate_speedup":serial_ms/native_ms,"signed_dNLL":dnll,"mean_KL":kl,"member_dNLL_KL":per_member,"max_logit_error":max_abs,"bitwise_vectors":exact,"noise_exact_vectors":noise_exact,"noise_dNLL":0.,"noise_KL":0.,"fork_exact":fork_exact,"stream_hash":hash.finalize().to_hex().to_string()})
        );
    }
    if profile {
        // Profile four independent histories, after the fork witness has
        // finished. Warm the restored states without including those dispatches.
        for (r, s) in runners.iter_mut().zip(&checkpoints) {
            r.reset()?;
            r.restore_snapshot(s)?;
        }
        for step in 0..8 {
            let tokens: Vec<_> = (0..4).map(|i| docs[i][depths[i] + step]).collect();
            native.step(&mut runners.iter_mut().collect::<Vec<_>>(), &tokens)?;
        }
        let tokens: Vec<_> = runners
            .iter()
            .enumerate()
            .map(|(i, r)| docs[i][r.next_position()])
            .collect();
        let guard = qwen_llm::metal::dispatch_profile_begin(&ctx, 10000)?;
        native.step(&mut runners.iter_mut().collect::<Vec<_>>(), &tokens)?;
        let report = qwen_llm::metal::dispatch_profile_finish(&ctx, guard)?;
        assert_eq!(
            report.overflow, 0,
            "dispatch profile exceeded its admitted rows"
        );
        let mut kernels = std::collections::BTreeMap::<String, (usize, u64)>::new();
        for row in report.rows {
            let e = kernels.entry(row.kernel).or_default();
            e.0 += 1;
            e.1 += row.gpu_ns.unwrap_or(0);
        }
        println!(
            "{}",
            serde_json::json!({"dispatch_kernels":kernels,"overflow":report.overflow})
        );
    }
    Ok(())
}
