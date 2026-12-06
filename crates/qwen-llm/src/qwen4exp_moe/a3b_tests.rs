//! Route equivalence for the A3B-kernel decode stages at the released Qwen4
//! geometry (hidden 2048, expert width 512, 256 experts, top-8).
//!
//! Precision class (declared before measurement): the routed products are
//! F32 sums over K <= 2048 whose order differs from `expert_native` and the
//! generic grouped kernels; against an F64 reference of the same quantized
//! weights the relative L2 error must stay <= 1e-4, the bound the repository's
//! whole-tensor decode check uses for the same dtypes and K. Candidate-vs-
//! incumbent differences are reported and held to the same bound.
//!
//! Banks are 8 distinct synthetic experts tiled over 256 so that an expert
//! stride or id bug shows up as a mismatch without a gigabyte of host data
//! per bank. Shared experts are zero, so the output is the routed sum alone.

use super::a3b_experts::{Stage, with_stages};
use super::*;
use objc2_metal::MTLCommandQueue;

const H: usize = 2048;
const F: usize = 512;
const E: usize = 256;
const TOP_K: usize = 8;
const PATTERN: usize = 8;
const REL_L2_BOUND: f64 = 1e-4;

fn geometry() -> Qwen4ExpMoeMetalGeometry {
    Qwen4ExpMoeMetalGeometry::new(H, E, TOP_K, F, F).unwrap()
}

fn hash(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

/// Deterministic value in [-1, 1).
fn unit(seed: u64, index: u64) -> f32 {
    (hash(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ index) >> 40) as f32 / (1u64 << 23) as f32
        - 1.0
}

fn quantize(values: &[f32], dtype: GgmlType, n_per_row: usize) -> Vec<u8> {
    let (block_elements, block_bytes) = dtype.storage_layout().unwrap();
    assert!((n_per_row as u64).is_multiple_of(block_elements));
    let expected = values.len() / block_elements as usize * block_bytes as usize;
    let mut bytes = vec![0_u8; expected];
    unsafe {
        llama_cpp_sys_2::ggml_quantize_init(dtype as u32);
        let written = llama_cpp_sys_2::ggml_quantize_chunk(
            dtype as u32,
            values.as_ptr(),
            bytes.as_mut_ptr().cast(),
            0,
            (values.len() / n_per_row) as i64,
            n_per_row as i64,
            std::ptr::null(),
        );
        assert_eq!(written, expected);
    }
    bytes
}

struct Bank {
    tensor: MetalTensor,
    /// Dequantized F32 weights of the PATTERN distinct experts, `n_out * n_in` each.
    experts: Vec<Vec<f32>>,
}

impl Bank {
    fn new(ctx: &MetalContext, dtype: GgmlType, n_in: usize, n_out: usize, seed: u64) -> Self {
        let mut pattern_bytes = Vec::new();
        let mut experts = Vec::new();
        for p in 0..PATTERN {
            let values: Vec<f32> = (0..n_in * n_out)
                .map(|i| unit(seed + p as u64, i as u64) * 0.08)
                .collect();
            let bytes = quantize(&values, dtype, n_in);
            let desc = crate::tensor::TensorDesc {
                name: "a3b_bank".into(),
                shape: vec![n_in as u64, n_out as u64],
                dtype,
                shard_idx: 0,
                data_offset: 0,
                n_bytes: bytes.len() as u64,
            };
            experts.push(crate::codec::dequant_to_f32(&desc, &bytes).unwrap());
            pattern_bytes.push(bytes);
        }
        let mut all = Vec::with_capacity(pattern_bytes[0].len() * E);
        for e in 0..E {
            all.extend_from_slice(&pattern_bytes[e % PATTERN]);
        }
        let mut tensor =
            MetalTensor::from_bytes(ctx, &all, vec![n_in as u64, n_out as u64, E as u64], dtype)
                .unwrap();
        tensor.provenance = MetalTensorProvenance::OwnedWeightReadOnly;
        Self { tensor, experts }
    }

    fn expert(&self, e: usize) -> &[f32] {
        &self.experts[e % PATTERN]
    }
}

struct Fixture {
    ctx: MetalContext,
    router: MetalTensor,
    shared_router: MetalTensor,
    shared: [MetalTensor; 3],
}

fn weight_f32(ctx: &MetalContext, values: &[f32], shape: Vec<u64>) -> MetalTensor {
    let mut tensor =
        MetalTensor::from_bytes(ctx, bytemuck::cast_slice(values), shape, GgmlType::F32).unwrap();
    tensor.provenance = MetalTensorProvenance::OwnedWeightReadOnly;
    tensor
}

fn tensor_f32(ctx: &MetalContext, values: &[f32], shape: Vec<u64>) -> MetalTensor {
    MetalTensor::from_bytes(ctx, bytemuck::cast_slice(values), shape, GgmlType::F32).unwrap()
}

fn read_f32(tensor: &MetalTensor) -> Vec<f32> {
    unsafe {
        let source = tensor
            .buffer
            .contents()
            .as_ptr()
            .cast::<u8>()
            .add(tensor.offset as usize)
            .cast::<f32>();
        std::slice::from_raw_parts(source, tensor.n_elements() as usize).to_vec()
    }
}

fn read_i32(tensor: &MetalTensor) -> Vec<i32> {
    unsafe {
        let source = tensor
            .buffer
            .contents()
            .as_ptr()
            .cast::<u8>()
            .add(tensor.offset as usize)
            .cast::<i32>();
        std::slice::from_raw_parts(source, tensor.n_elements() as usize).to_vec()
    }
}

impl Fixture {
    fn new(ctx: MetalContext, router: &[f32]) -> Self {
        let zero_q8 = |n_in: usize, n_out: usize| {
            let bytes = quantize(&vec![0.0; n_in * n_out], GgmlType::Q8_0, n_in);
            let mut t = MetalTensor::from_bytes(
                &ctx,
                &bytes,
                vec![n_in as u64, n_out as u64],
                GgmlType::Q8_0,
            )
            .unwrap();
            t.provenance = MetalTensorProvenance::OwnedWeightReadOnly;
            t
        };
        Self {
            router: weight_f32(&ctx, router, vec![H as u64, E as u64]),
            shared_router: weight_f32(&ctx, &vec![0.0; H], vec![H as u64]),
            shared: [zero_q8(H, F), zero_q8(H, F), zero_q8(F, H)],
            ctx,
        }
    }

    fn weights<'a>(
        &'a self,
        gate: &'a Bank,
        up: &'a Bank,
        down: &'a Bank,
    ) -> Qwen4ExpMoeMetalWeights<'a> {
        Qwen4ExpMoeMetalWeights {
            geometry: geometry(),
            router: &self.router,
            routed_gate: &gate.tensor,
            routed_up: &up.tensor,
            routed_down: &down.tensor,
            shared_router: &self.shared_router,
            shared_gate: &self.shared[0],
            shared_up: &self.shared[1],
            shared_down: &self.shared[2],
        }
    }
}

/// Run `f` under the dispatch census and return the set of kernel names.
fn census<R>(f: impl FnOnce() -> R) -> (std::collections::BTreeSet<String>, R) {
    crate::metal::dispatch_census_begin();
    let result = f();
    let kernels = crate::metal::dispatch_census_take()
        .into_iter()
        .map(|d| d.kernel.to_string())
        .collect();
    (kernels, result)
}

fn rel_l2(label: &str, actual: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    let (mut num, mut den) = (0.0_f64, 0.0_f64);
    for (&a, &e) in actual.iter().zip(expected) {
        assert!(a.is_finite(), "{label}: non-finite actual");
        num += (f64::from(a) - e).powi(2);
        den += e * e;
    }
    assert!(den > 0.0, "{label}: zero reference");
    (num / den).sqrt()
}

fn rel_l2_f32(label: &str, actual: &[f32], reference: &[f32]) -> f64 {
    let expected: Vec<f64> = reference.iter().map(|&v| f64::from(v)).collect();
    rel_l2(label, actual, &expected)
}

fn dot(row: &[f32], x: &[f32]) -> f64 {
    row.iter()
        .zip(x)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum()
}

/// F64 reference for one token's routed experts: inner per slot and the
/// weighted down sum.
fn cpu_token(
    x: &[f32],
    ids: &[i32],
    weights: &[f32],
    gate: &Bank,
    up: &Bank,
    down: &Bank,
) -> (Vec<f64>, Vec<f64>) {
    let mut inner = vec![0.0; ids.len() * F];
    let mut output = vec![0.0; H];
    for (slot, (&id, &w)) in ids.iter().zip(weights).enumerate() {
        let e = id as usize;
        let mut slot_inner = vec![0.0f64; F];
        for r in 0..F {
            let g = dot(&gate.expert(e)[r * H..(r + 1) * H], x);
            let u = dot(&up.expert(e)[r * H..(r + 1) * H], x);
            slot_inner[r] = g / (1.0 + (-g).exp()) * u;
        }
        let inner32: Vec<f32> = slot_inner.iter().map(|&v| v as f32).collect();
        for (r, out) in output.iter_mut().enumerate() {
            *out += f64::from(w) * dot(&down.expert(e)[r * F..(r + 1) * F], &inner32);
        }
        inner[slot * F..(slot + 1) * F].copy_from_slice(&slot_inner);
    }
    (inner, output)
}

/// Router whose top-8 for a token equal to `x` is `hot` exactly, with
/// distinct decreasing logits; other experts get small distinct logits.
fn pinned_router(x: &[f32], hot: &[usize]) -> Vec<f32> {
    let norm: f64 = x.iter().map(|&v| f64::from(v).powi(2)).sum();
    let mut router = vec![0.0; E * H];
    for e in 0..E {
        let logit = match hot.iter().position(|&h| h == e) {
            Some(rank) => 6.0 - rank as f64 * 0.5,
            None => unit(7, e as u64) as f64 * 0.5,
        };
        for k in 0..H {
            router[e * H + k] = (logit * f64::from(x[k]) / norm) as f32;
        }
    }
    router
}

fn run_singleton(
    fixture: &Fixture,
    weights: Qwen4ExpMoeMetalWeights<'_>,
    x: &MetalTensor,
) -> (Vec<i32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let ctx = &fixture.ctx;
    let mut workspace = Qwen4ExpMoeMetalWorkspace::new(ctx, geometry()).unwrap();
    let command = ctx.queue.commandBuffer().unwrap();
    let enc = KernelEncoder::begin(&command);
    drop(encode_qwen4exp_moe(ctx, &enc, x, weights, &mut workspace).unwrap());
    enc.end();
    command.commit();
    // A rejected route status fails here: the A3B kernels do not read it.
    workspace.release_after().unwrap();
    (
        read_i32(&workspace.topk_ids),
        read_f32(&workspace.topk_weights),
        read_f32(&workspace.routed_inner),
        read_f32(&workspace.output),
    )
}

#[test]
fn a3b_decode_q6k_down_matches_expert_native_and_f64_reference() {
    use GgmlType::{Q4_K, Q5_K, Q6_K};
    let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
        return;
    };
    let x: Vec<f32> = (0..H).map(|k| unit(1, k as u64)).collect();
    // Includes the first and last expert and a duplicate-free spread.
    let hot = [0, 255, 128, 17, 100, 254, 1, 200];
    let fixture = Fixture::new(ctx, &pinned_router(&x, &hot));
    let x_gpu = tensor_f32(&fixture.ctx, &x, vec![H as u64]);
    let q4 = (
        Bank::new(&fixture.ctx, Q4_K, H, F, 100),
        Bank::new(&fixture.ctx, Q4_K, H, F, 200),
    );
    let q5 = (
        Bank::new(&fixture.ctx, Q5_K, H, F, 300),
        Bank::new(&fixture.ctx, Q5_K, H, F, 400),
    );
    let down6 = Bank::new(&fixture.ctx, Q6_K, F, H, 600);

    let cases: [(&str, &Bank, &Bank, &Bank, &[Stage]); 2] = [
        (
            "Q4_K gate/up + Q6_K down",
            &q4.0,
            &q4.1,
            &down6,
            &[Stage::DecodeDownQ6k],
        ),
        (
            "Q5_K gate/up + Q6_K down",
            &q5.0,
            &q5.1,
            &down6,
            &[Stage::DecodeDownQ6k],
        ),
    ];
    for (label, gate, up, down, stages) in cases {
        let weights = fixture.weights(gate, up, down);
        let (native_kernels, (ids, w, native_inner, native_out)) =
            census(|| with_stages(&[], || run_singleton(&fixture, weights, &x_gpu)));
        let (kernels, (ids2, w2, inner, out)) =
            census(|| with_stages(stages, || run_singleton(&fixture, weights, &x_gpu)));
        assert_ne!(
            kernels, native_kernels,
            "{label}: the stage must change the dispatched kernels"
        );
        assert_eq!(ids, ids2);
        assert_eq!(
            ids.iter().map(|&i| i as usize).collect::<Vec<_>>(),
            hot.to_vec(),
            "router pins the intended experts"
        );
        assert_eq!(
            bytemuck::cast_slice::<f32, u8>(&w),
            bytemuck::cast_slice::<f32, u8>(&w2)
        );
        let (cpu_inner, cpu_out) = cpu_token(&x, &ids, &w, gate, up, down);
        let native_vs_cpu = rel_l2("native output", &native_out, &cpu_out);
        let out_vs_cpu = rel_l2("candidate output", &out, &cpu_out);
        let inner_vs_cpu = rel_l2("candidate inner", &inner, &cpu_inner);
        let native_inner_vs_cpu = rel_l2("native inner", &native_inner, &cpu_inner);
        let out_vs_native = rel_l2_f32("candidate vs native output", &out, &native_out);
        let max_abs = crate::compare::report_max_abs_diff_f32(&out, &native_out);
        eprintln!(
            "a3b decode {label}: kernels {:?}; inner vs f64 {inner_vs_cpu:.3e} (native {native_inner_vs_cpu:.3e}); output vs f64 {out_vs_cpu:.3e} (native {native_vs_cpu:.3e}); vs native {out_vs_native:.3e} max_abs {max_abs:.3e}",
            kernels.difference(&native_kernels).collect::<Vec<_>>()
        );
        assert!(max_abs.is_finite());
        for (what, value) in [
            ("inner vs f64", inner_vs_cpu),
            ("output vs f64", out_vs_cpu),
            ("output vs native", out_vs_native),
        ] {
            assert!(
                value <= REL_L2_BOUND,
                "{label}: {what} {value:.3e} > {REL_L2_BOUND:.0e}"
            );
        }
    }
}

#[test]
fn a3b_stage_is_inert_outside_the_released_geometry_and_other_dtypes() {
    use super::a3b_experts::{decode_down_recipe, prefill_tensor_roles};
    let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
        return;
    };
    let other = Qwen4ExpMoeMetalGeometry::new(2560, 512, 10, 512, 512).unwrap();
    with_stages(&Stage::ALL, || {
        assert!(decode_down_recipe(other, GgmlType::Q6_K).is_none());
        assert!(decode_down_recipe(geometry(), GgmlType::Q6_K).is_some());
        // Q5_K down was rejected at the v4 bound and is not routed.
        assert!(decode_down_recipe(geometry(), GgmlType::Q5_K).is_none());
    });
    with_stages(&[], || {
        assert!(decode_down_recipe(geometry(), GgmlType::Q6_K).is_none());
    });

    let q4 = Bank::new(&ctx, GgmlType::Q4_K, H, F, 11);
    let q5_g = Bank::new(&ctx, GgmlType::Q5_K, H, F, 12);
    let q6_d = Bank::new(&ctx, GgmlType::Q6_K, F, H, 13);
    let q8_d = Bank::new(&ctx, GgmlType::Q8_0, F, H, 14);
    let shared = [
        weight_f32(&ctx, &vec![0.0; H * F], vec![H as u64, F as u64]),
        weight_f32(&ctx, &vec![0.0; H * F], vec![H as u64, F as u64]),
        weight_f32(&ctx, &vec![0.0; F * H], vec![F as u64, H as u64]),
    ];
    let router_ok = weight_f32(&ctx, &vec![0.0; H * E], vec![H as u64, E as u64]);
    let router_other = weight_f32(&ctx, &vec![0.0; 2560 * 512], vec![2560, 512]);
    let shared_router_ok = weight_f32(&ctx, &vec![0.0; H], vec![H as u64]);
    let shared_router_other = weight_f32(&ctx, &vec![0.0; 2560], vec![2560]);
    let w_ok = Qwen4ExpMoeMetalWeights {
        geometry: geometry(),
        router: &router_ok,
        shared_router: &shared_router_ok,
        routed_gate: &q4.tensor,
        routed_up: &q4.tensor,
        routed_down: &q6_d.tensor,
        shared_gate: &shared[0],
        shared_up: &shared[1],
        shared_down: &shared[2],
    };
    let w_other_geom = Qwen4ExpMoeMetalWeights {
        geometry: other,
        router: &router_other,
        shared_router: &shared_router_other,
        ..w_ok
    };
    let w_q5_gate = Qwen4ExpMoeMetalWeights {
        routed_gate: &q5_g.tensor,
        ..w_ok
    };
    let w_q8_down = Qwen4ExpMoeMetalWeights {
        routed_down: &q8_d.tensor,
        ..w_ok
    };
    let tensor_expected = ctx.tensor_ops_status().is_available()
        && crate::metal::moe_grouped_tensor_selected(&ctx)
        && crate::env_flag::read_default_on("QWEN_A3B_EXPERT_PREFILL_TENSOR");
    with_stages(&Stage::ALL, || {
        assert_eq!(
            prefill_tensor_roles(&ctx, w_ok, 2048),
            [tensor_expected, tensor_expected]
        );
        assert_eq!(
            prefill_tensor_roles(&ctx, w_other_geom, 2048),
            [false, false]
        );
        assert_eq!(prefill_tensor_roles(&ctx, w_q5_gate, 2048), [false, false]);
        assert_eq!(prefill_tensor_roles(&ctx, w_q8_down, 2048), [false, false]);
        assert_eq!(prefill_tensor_roles(&ctx, w_ok, 511), [false, false]);
        assert_eq!(prefill_tensor_roles(&ctx, w_ok, 2049), [false, false]);
    });
    with_stages(&[Stage::DecodeDownQ6k], || {
        assert_eq!(prefill_tensor_roles(&ctx, w_ok, 2048), [false, false]);
    });
}

#[test]
fn a3b_prefill_tensor_matches_generic_at_released_geometry() {
    use GgmlType::{Q4_K, Q5_K, Q6_K};
    let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
        return;
    };
    if !ctx.tensor_ops_status().is_available()
        || !crate::metal::moe_grouped_tensor_selected(&ctx)
        || !crate::env_flag::read_default_on("QWEN_A3B_EXPERT_PREFILL_TENSOR")
    {
        return;
    }
    const TOKENS: usize = 512;
    let router: Vec<f32> = (0..H * E).map(|i| unit(199, i as u64) * 0.05).collect();
    let fixture = Fixture::new(ctx, &router);
    let ctx = &fixture.ctx;
    let q4 = (
        Bank::new(ctx, Q4_K, H, F, 201),
        Bank::new(ctx, Q4_K, H, F, 202),
    );
    let down5 = Bank::new(ctx, Q5_K, F, H, 203);
    let down6 = Bank::new(ctx, Q6_K, F, H, 204);
    let x: Vec<f32> = (0..TOKENS * H).map(|i| unit(299, i as u64) * 0.5).collect();
    let x_gpu = MetalTensor::from_bytes(
        ctx,
        bytemuck::cast_slice(&x),
        vec![H as u64, TOKENS as u64],
        GgmlType::F32,
    )
    .unwrap();
    let scratch = Qwen4ExpMoePackedMotorScratch::new(ctx, geometry(), TOKENS).unwrap();
    let run_packed = |weights,
                      stages: &[Stage]|
     -> (std::collections::BTreeSet<String>, Vec<f32>) {
        with_stages(stages, || {
            let command = ctx.queue.commandBuffer().unwrap();
            let encoder = KernelEncoder::begin(&command);
            crate::metal::dispatch_census_begin();
            let output = unsafe {
                encode_qwen4exp_moe_packed_motor(ctx, &encoder, &x_gpu, weights, &scratch, TOKENS)
                    .unwrap()
            };
            let census = crate::metal::dispatch_census_take();
            encoder.end();
            command.commit();
            crate::metal::wait_completed(&command).unwrap();
            let kernels = census.into_iter().map(|r| r.kernel).collect();
            (kernels, read_f32(&output))
        })
    };
    for (label, down) in [
        ("Q4_K gate/up + Q5_K down", &down5),
        ("Q4_K gate/up + Q6_K down", &down6),
    ] {
        let weights = fixture.weights(&q4.0, &q4.1, down);
        let (generic_kernels, generic_out) = run_packed(weights, &[]);
        let (tensor_kernels, tensor_out) = run_packed(weights, &[Stage::PrefillTensor]);
        assert_ne!(
            tensor_kernels, generic_kernels,
            "{label}: tensor tile must change dispatched prefill kernels"
        );
        let diff = rel_l2_f32(label, &tensor_out, &generic_out);
        let max_abs = crate::compare::report_max_abs_diff_f32(&tensor_out, &generic_out);
        assert!(max_abs.is_finite());
        assert!(
            diff <= 5e-3,
            "{label}: tensor vs generic rel_l2 {diff:.3e} > 5e-3 (max_abs {max_abs:.3e})"
        );
    }
}

#[test]
fn exact_expert_routes_are_inert_outside_the_released_geometry() {
    let other = Qwen4ExpMoeMetalGeometry::new(2560, 512, 10, 512, 512).unwrap();
    for on in [true, false] {
        assert!(!with_exact_experts(on, || exact_route(other, true)));
    }
    assert!(with_exact_experts(true, || exact_route(geometry(), false)));
    assert!(!with_exact_experts(false, || exact_route(geometry(), true)));
}
