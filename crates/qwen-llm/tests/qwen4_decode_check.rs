//! Whole-tensor decode check for Qwen4-35B-A3B against an independent
//! `gguf-py` dequantization reference.
//!
//! Covers:
//! - Every routed expert (0..256) in every trunk layer (0..40, excluding MTP
//!   layer 40) for `ffn_gate_exps`, `ffn_up_exps`, and `ffn_down_exps` across
//!   both dense Gaussian and sparse large-entry probes, covering all three
//!   storage dtypes (Q4_K, Q5_K, Q6_K) and both gate/up pairings (Q4_K/Q4_K and
//!   Q5_K/Q5_K).
//! - Both individual linear projections via `expert_native`'s single-route
//!   kernels and the SwiGLU gate/up paths (`encode_all_slots_gate_up_swiglu_native`
//!   and `encode_all_slots_gate_up_swiglu_native_fused`).
//! - `token_embd` (IQ4_NL) row gather via `kernel_get_rows_iq4_nl_f32` on
//!   sampled vocabulary ids (including 0, 1, 248043, 248044..=248319, every
//!   4,096th row, and random samples).
//!
//! Declared precision classes and tolerances (fixed before measurement):
//! 1. `token_embd` (`kernel_get_rows_iq4_nl_f32`):
//!    Expected precision class: bitwise exact against `gguf-py` IQ4_NL
//!    dequantization (both perform a single F16->F32 scale * kvalue F32
//!    multiply with no accumulation). Tolerance: `max_abs <= 0.0` (0 ULP).
//! 2. Routed-expert projections (`kernel_expert_native_{q4_K,q5_K_split,q6_K}_f32`):
//!    Expected precision class: identical decoded F32 weights up to FMA/scale
//!    factoring, differing in F32 reduction order vs F64 accumulation in the
//!    reference. With IEEE-754 F32 machine epsilon u = 2^-24 (~5.96e-8) and
//!    K_max = 2048, the deterministic worst-case dot-product bound is
//!    K_max * u = 1.22e-4 (typical random-walk sqrt(K_max) * u ~ 2.7e-6).
//!    Declared tolerance: vector relative L2 error `<= 1.0e-4`.
//! 3. Routed-expert SwiGLU (`encode_all_slots_gate_up_swiglu_native{,_fused}`):
//!    Expected precision class: same F32 accumulation order plus `expf` in
//!    `silu(g) * u` (|d(silu)/dg| <= 1.1). Declared tolerance: vector relative
//!    L2 error `<= 1.0e-4`.

use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandQueue};
use qwen_llm::gguf::GgufFile;
use qwen_llm::metal::{
    KernelEncoder, MetalContext, MetalTensor, ROUTE_STATUS_READY, dispatch_census_begin,
    dispatch_census_take, encode_all_slots_down_native, encode_all_slots_gate_up_swiglu_native,
    encode_all_slots_gate_up_swiglu_native_fused, encode_get_rows_f32, wait_completed,
};
use qwen_llm::qwen4exp_loader::Qwen4ExpModel;
use qwen_llm::tensor::{GgmlType, TensorDesc};
use qwen_llm::test_fixtures::Fixture;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

const TRUNK_LAYERS: usize = 40;
const EXPERTS_PER_LAYER: usize = 256;
const HIDDEN_SIZE: usize = 2048;
const ROUTED_INTERMEDIATE: usize = 512;
const VOCAB_SIZE: usize = 248_320;
const LAST_ORDINARY_ID: i32 = 248_043;
const SPECIAL_ID_START: i32 = 248_044;
const SPECIAL_ID_END: i32 = 248_319;
const STRIDE_STEP: i32 = 4096;

/// Declared before measurement: exact IQ4_NL row dequantization (0 ULP).
const TOKEN_EMBD_MAX_ABS_TOL: f64 = 0.0;
/// Declared before measurement: F32 accumulation order (K_max=2048, u=5.96e-8).
const EXPERT_REL_L2_TOL: f64 = 1.0e-4;

const QWEN4_UD_Q4_K_XL: Fixture = Fixture {
    id: "qwen4-35b-a3b-ud-q4_k_xl",
    env: &["QWEN4_UD_Q4_K_XL_GGUF", "QWEN4_DECODE_CHECK_GGUF"],
    filename: "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
};

#[derive(Debug, Deserialize)]
struct RefManifest {
    schema_version: u32,
    architecture: String,
    trunk_layers: usize,
    experts_per_layer: usize,
    hidden_size: usize,
    routed_intermediate_size: usize,
    probes: RefProbes,
    layers: Vec<RefLayerSpec>,
    token_embd: RefTokenEmbd,
}

#[derive(Debug, Deserialize)]
struct RefProbes {
    gate_up_dense: RefProbeFile,
    gate_up_sparse: RefProbeFile,
    down_dense: RefProbeFile,
    down_sparse: RefProbeFile,
}

#[derive(Debug, Deserialize)]
struct RefProbeFile {
    dim: usize,
    file: String,
    sha256: String,
}

#[derive(Debug, Deserialize)]
struct RefLayerSpec {
    layer: usize,
    gate_dtype: String,
    up_dtype: String,
    down_dtype: String,
    gate_file: String,
    gate_sha256: String,
    up_file: String,
    up_sha256: String,
    down_file: String,
    down_sha256: String,
}

#[derive(Debug, Deserialize)]
struct RefTokenEmbd {
    dtype: String,
    vocab_size: usize,
    hidden_size: usize,
    count: usize,
    ids_file: String,
    ids_sha256: String,
    rows_file: String,
    rows_sha256: String,
}

#[derive(Debug, Clone, Serialize)]
struct WorstExpertRecord {
    layer: usize,
    tensor: String,
    dtype: String,
    probe: String,
    expert: usize,
    rel_l2: f64,
    max_abs: f64,
    ref_l2: f64,
}

#[derive(Debug, Clone, Serialize)]
struct OutlierRecord {
    kind: String,
    location: String,
    rel_l2: f64,
    max_abs: f64,
    tolerance: f64,
}

#[derive(Debug, Serialize)]
struct DecodeCheckReport {
    declared_tolerances: DeclaredTolerances,
    total_routed_experts_checked: usize,
    total_expert_probe_vectors_checked: usize,
    token_embd_rows_checked: usize,
    token_embd_bitwise_mismatches: usize,
    token_embd_worst_row_id: i32,
    token_embd_worst_max_abs: f64,
    token_embd_worst_rel_l2: f64,
    worst_per_tensor_dtype: BTreeMap<String, WorstExpertRecord>,
    worst_per_layer_tensor: Vec<WorstExpertRecord>,
    outliers: Vec<OutlierRecord>,
}

#[derive(Debug, Serialize)]
struct DeclaredTolerances {
    token_embd_max_abs: f64,
    expert_matvec_rel_l2: f64,
    expert_swiglu_rel_l2: f64,
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_verified_bytes(path: &Path, expected_sha256: &str) -> Vec<u8> {
    let bytes = std::fs::read(path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));
    let actual = sha256_hex(&bytes);
    assert_eq!(
        actual,
        expected_sha256,
        "sha256 mismatch for {}",
        path.display()
    );
    bytes
}

fn read_f32_le_verified(path: &Path, expected_sha256: &str, expected_count: usize) -> Vec<f32> {
    let bytes = read_verified_bytes(path, expected_sha256);
    assert_eq!(
        bytes.len(),
        expected_count * 4,
        "byte length mismatch for {}: got {}, expected {}",
        path.display(),
        bytes.len(),
        expected_count * 4
    );
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_i32_le_verified(path: &Path, expected_sha256: &str, expected_count: usize) -> Vec<i32> {
    let bytes = read_verified_bytes(path, expected_sha256);
    assert_eq!(
        bytes.len(),
        expected_count * 4,
        "byte length mismatch for {}: got {}, expected {}",
        path.display(),
        bytes.len(),
        expected_count * 4
    );
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn tensor_read_f32(tensor: &MetalTensor, count: usize) -> Vec<f32> {
    assert_eq!(tensor.dtype, GgmlType::F32);
    assert!(tensor.n_elements() as usize >= count);
    let ptr = unsafe {
        (tensor.buffer.contents().as_ptr() as *const u8).add(tensor.offset as usize) as *const f32
    };
    let slice = unsafe { std::slice::from_raw_parts(ptr, count) };
    slice.to_vec()
}

fn run_cmd<F>(ctx: &MetalContext, build: F)
where
    F: FnOnce(&KernelEncoder),
{
    let cmd = ctx.queue.commandBuffer().expect("create command buffer");
    let enc = KernelEncoder::begin(&cmd);
    build(&enc);
    enc.end();
    cmd.commit();
    wait_completed(&cmd).expect("Metal command buffer failed");
}

fn ggml_dtype_name(dtype: GgmlType) -> &'static str {
    match dtype {
        GgmlType::Q4_K => "Q4_K",
        GgmlType::Q5_K => "Q5_K",
        GgmlType::Q6_K => "Q6_K",
        GgmlType::IQ4_NL => "IQ4_NL",
        other => panic!("unexpected dtype in decode check: {other:?}"),
    }
}

fn vec_metrics(native: &[f32], reference: &[f32]) -> (f64, f64, f64, usize) {
    assert_eq!(native.len(), reference.len());
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut bit_mismatches = 0usize;
    for (&n, &r) in native.iter().zip(reference.iter()) {
        assert!(
            n.is_finite() && r.is_finite(),
            "non-finite value encountered: native={n}, reference={r}"
        );
        if n.to_bits() != r.to_bits() {
            bit_mismatches += 1;
        }
        let d = (n as f64) - (r as f64);
        diff_sq += d * d;
        ref_sq += (r as f64) * (r as f64);
        max_abs = max_abs.max(d.abs());
    }
    let ref_l2 = ref_sq.sqrt();
    let rel_l2 = if ref_l2 > 0.0 {
        diff_sq.sqrt() / ref_l2
    } else {
        diff_sq.sqrt()
    };
    (rel_l2, max_abs, ref_l2, bit_mismatches)
}

fn silu_mul_f64(g: f32, u: f32) -> f32 {
    let g64 = g as f64;
    let u64 = u as f64;
    let silu = g64 / (1.0 + (-g64).exp());
    (silu * u64) as f32
}

fn run_expert_linear_bank(
    ctx: &MetalContext,
    bank: &MetalTensor,
    probe: &MetalTensor,
    ids_all: &MetalTensor,
    status_ready: &MetalTensor,
    out_bank: &MetalTensor,
    n_in: usize,
    n_out: usize,
) {
    run_cmd(ctx, |enc| {
        for expert in 0..EXPERTS_PER_LAYER {
            let id_view = ids_all.view_subrange(expert as u64, vec![1]);
            let out_view = out_bank.view_subrange((expert * n_out) as u64, vec![n_out as u64, 1]);
            encode_all_slots_down_native(
                ctx,
                enc,
                bank,
                probe,
                &id_view,
                status_ready,
                &out_view,
                n_in,
                n_out,
                EXPERTS_PER_LAYER,
                1,
            )
            .expect("encode single-route expert matvec");
        }
    });
}

fn run_expert_swiglu_bank(
    ctx: &MetalContext,
    gate_bank: &MetalTensor,
    up_bank: &MetalTensor,
    probe: &MetalTensor,
    ids_all: &MetalTensor,
    status_ready: &MetalTensor,
    out_bank: &MetalTensor,
    fused: bool,
) {
    run_cmd(ctx, |enc| {
        for expert in 0..EXPERTS_PER_LAYER {
            let id_view = ids_all.view_subrange(expert as u64, vec![1]);
            let out_view = out_bank.view_subrange(
                (expert * ROUTED_INTERMEDIATE) as u64,
                vec![ROUTED_INTERMEDIATE as u64, 1],
            );
            let res = if fused {
                encode_all_slots_gate_up_swiglu_native_fused(
                    ctx,
                    enc,
                    gate_bank,
                    up_bank,
                    probe,
                    &id_view,
                    status_ready,
                    &out_view,
                    HIDDEN_SIZE,
                    ROUTED_INTERMEDIATE,
                    EXPERTS_PER_LAYER,
                    1,
                    f32::MAX,
                )
            } else {
                encode_all_slots_gate_up_swiglu_native(
                    ctx,
                    enc,
                    gate_bank,
                    up_bank,
                    probe,
                    &id_view,
                    status_ready,
                    &out_view,
                    HIDDEN_SIZE,
                    ROUTED_INTERMEDIATE,
                    EXPERTS_PER_LAYER,
                    1,
                    f32::MAX,
                )
            };
            res.expect("encode single-route expert gate/up SwiGLU");
        }
    });
}

fn load_gguf_weight(ctx: &MetalContext, gguf: &GgufFile, desc: &TensorDesc) -> MetalTensor {
    let bytes = gguf
        .try_slice(desc)
        .unwrap_or_else(|err| panic!("failed to slice {}: {err}", desc.name));
    MetalTensor::from_gguf_tensor(ctx, desc, bytes)
        .unwrap_or_else(|err| panic!("failed to upload {}: {err}", desc.name))
}

fn update_worst(
    map: &mut BTreeMap<String, WorstExpertRecord>,
    key: &str,
    cand: &WorstExpertRecord,
) {
    let replace = map.get(key).is_none_or(|prev| cand.rel_l2 > prev.rel_l2);
    if replace {
        map.insert(key.to_string(), cand.clone());
    }
}

#[test]
#[ignore = "model witness: qwen4-35b-a3b-ud-q4_k_xl (requires QWEN4_DECODE_CHECK_REF_DIR and QWEN_MODEL_SEARCH_PATH or QWEN4_UD_Q4_K_XL_GGUF)"]
fn qwen4_ud_q4_k_xl_every_routed_expert_and_token_embd_match_gguf_py() {
    let ref_dir = PathBuf::from(
        std::env::var("QWEN4_DECODE_CHECK_REF_DIR")
            .expect("set QWEN4_DECODE_CHECK_REF_DIR to the gguf-py reference output directory"),
    );
    let manifest_path = ref_dir.join("manifest.json");
    let manifest: RefManifest = serde_json::from_str(
        &std::fs::read_to_string(&manifest_path)
            .unwrap_or_else(|e| panic!("read {}: {e}", manifest_path.display())),
    )
    .expect("parse manifest.json");

    assert_eq!(manifest.schema_version, 1);
    assert_eq!(manifest.architecture, "qwen4exp");
    assert_eq!(manifest.trunk_layers, TRUNK_LAYERS);
    assert_eq!(manifest.experts_per_layer, EXPERTS_PER_LAYER);
    assert_eq!(manifest.hidden_size, HIDDEN_SIZE);
    assert_eq!(manifest.routed_intermediate_size, ROUTED_INTERMEDIATE);
    assert_eq!(manifest.layers.len(), TRUNK_LAYERS);

    let gguf_path = QWEN4_UD_Q4_K_XL.required();
    let gguf = GgufFile::open(&gguf_path)
        .unwrap_or_else(|e| panic!("open GGUF {}: {e}", gguf_path.display()));
    let model = Qwen4ExpModel::from_gguf(&gguf).expect("bind Qwen4ExpModel");
    assert_eq!(model.blocks.len(), TRUNK_LAYERS);
    assert_eq!(model.ignored_mtp.len(), 30);
    assert!(
        model.repacks.is_empty(),
        "UD-Q4_K_XL routed experts must not require repacking"
    );

    let ctx = MetalContext::new().expect("initialize Metal context");

    let p2048_dense = read_f32_le_verified(
        &ref_dir.join(&manifest.probes.gate_up_dense.file),
        &manifest.probes.gate_up_dense.sha256,
        manifest.probes.gate_up_dense.dim,
    );
    let p2048_sparse = read_f32_le_verified(
        &ref_dir.join(&manifest.probes.gate_up_sparse.file),
        &manifest.probes.gate_up_sparse.sha256,
        manifest.probes.gate_up_sparse.dim,
    );
    let p512_dense = read_f32_le_verified(
        &ref_dir.join(&manifest.probes.down_dense.file),
        &manifest.probes.down_dense.sha256,
        manifest.probes.down_dense.dim,
    );
    let p512_sparse = read_f32_le_verified(
        &ref_dir.join(&manifest.probes.down_sparse.file),
        &manifest.probes.down_sparse.sha256,
        manifest.probes.down_sparse.dim,
    );

    let p2048_dense_t = MetalTensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&p2048_dense),
        vec![HIDDEN_SIZE as u64],
        GgmlType::F32,
    )
    .unwrap();
    let p2048_sparse_t = MetalTensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&p2048_sparse),
        vec![HIDDEN_SIZE as u64],
        GgmlType::F32,
    )
    .unwrap();
    let p2048_dense_down_t = MetalTensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&p2048_dense),
        vec![HIDDEN_SIZE as u64, 1],
        GgmlType::F32,
    )
    .unwrap();
    let p2048_sparse_down_t = MetalTensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&p2048_sparse),
        vec![HIDDEN_SIZE as u64, 1],
        GgmlType::F32,
    )
    .unwrap();
    let p512_dense_down_t = MetalTensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&p512_dense),
        vec![ROUTED_INTERMEDIATE as u64, 1],
        GgmlType::F32,
    )
    .unwrap();
    let p512_sparse_down_t = MetalTensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&p512_sparse),
        vec![ROUTED_INTERMEDIATE as u64, 1],
        GgmlType::F32,
    )
    .unwrap();

    let all_ids_host: Vec<i32> = (0..EXPERTS_PER_LAYER as i32).collect();
    let ids_all = MetalTensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&all_ids_host),
        vec![EXPERTS_PER_LAYER as u64],
        GgmlType::I32,
    )
    .unwrap();
    let status_ready = MetalTensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&[ROUTE_STATUS_READY]),
        vec![1],
        GgmlType::I32,
    )
    .unwrap();

    let out_512_bank = MetalTensor::zeros_f32(
        &ctx,
        vec![ROUTED_INTERMEDIATE as u64, EXPERTS_PER_LAYER as u64],
    )
    .unwrap();
    let out_2048_bank =
        MetalTensor::zeros_f32(&ctx, vec![HIDDEN_SIZE as u64, EXPERTS_PER_LAYER as u64]).unwrap();

    let mut worst_per_tensor_dtype: BTreeMap<String, WorstExpertRecord> = BTreeMap::new();
    let mut worst_per_layer_tensor: Vec<WorstExpertRecord> = Vec::with_capacity(TRUNK_LAYERS * 4);
    let mut outliers: Vec<OutlierRecord> = Vec::new();
    let mut observed_dtypes: BTreeSet<String> = BTreeSet::new();
    let mut observed_gate_up_pairs: BTreeSet<(String, String)> = BTreeSet::new();
    let mut total_vectors_checked = 0usize;

    for layer in 0..TRUNK_LAYERS {
        let spec = &manifest.layers[layer];
        assert_eq!(spec.layer, layer);
        let moe = &model.blocks[layer].moe;

        let gate_dtype = ggml_dtype_name(moe.routed_gate.dtype);
        let up_dtype = ggml_dtype_name(moe.routed_up.dtype);
        let down_dtype = ggml_dtype_name(moe.routed_down.dtype);
        assert_eq!(gate_dtype, spec.gate_dtype);
        assert_eq!(up_dtype, spec.up_dtype);
        assert_eq!(down_dtype, spec.down_dtype);

        observed_dtypes.insert(gate_dtype.to_string());
        observed_dtypes.insert(up_dtype.to_string());
        observed_dtypes.insert(down_dtype.to_string());
        observed_gate_up_pairs.insert((gate_dtype.to_string(), up_dtype.to_string()));

        let gate_bank = load_gguf_weight(&ctx, &gguf, &moe.routed_gate);
        let up_bank = load_gguf_weight(&ctx, &gguf, &moe.routed_up);
        let down_bank = load_gguf_weight(&ctx, &gguf, &moe.routed_down);

        let gate_ref = read_f32_le_verified(
            &ref_dir.join(&spec.gate_file),
            &spec.gate_sha256,
            2 * EXPERTS_PER_LAYER * ROUTED_INTERMEDIATE,
        );
        let up_ref = read_f32_le_verified(
            &ref_dir.join(&spec.up_file),
            &spec.up_sha256,
            2 * EXPERTS_PER_LAYER * ROUTED_INTERMEDIATE,
        );
        let down_ref = read_f32_le_verified(
            &ref_dir.join(&spec.down_file),
            &spec.down_sha256,
            2 * EXPERTS_PER_LAYER * HIDDEN_SIZE,
        );

        let probe_names = ["dense", "sparse"];
        let probes_2048_down = [&p2048_dense_down_t, &p2048_sparse_down_t];
        let probes_2048_gu = [&p2048_dense_t, &p2048_sparse_t];
        let probes_512_down = [&p512_dense_down_t, &p512_sparse_down_t];

        // Verify exact Metal kernel names via dispatch_census on representative layers (0: Q4_K/Q5_K, 24: Q5_K/Q6_K).
        let check_census = layer == 0 || layer == 24;

        for (tensor_label, bank, dtype_name, ref_buf, probes, n_in, n_out) in [
            (
                "ffn_gate_exps",
                &gate_bank,
                gate_dtype,
                &gate_ref,
                probes_2048_down,
                HIDDEN_SIZE,
                ROUTED_INTERMEDIATE,
            ),
            (
                "ffn_up_exps",
                &up_bank,
                up_dtype,
                &up_ref,
                probes_2048_down,
                HIDDEN_SIZE,
                ROUTED_INTERMEDIATE,
            ),
            (
                "ffn_down_exps",
                &down_bank,
                down_dtype,
                &down_ref,
                probes_512_down,
                ROUTED_INTERMEDIATE,
                HIDDEN_SIZE,
            ),
        ] {
            let mut layer_worst: Option<WorstExpertRecord> = None;
            let out_bank = if n_out == ROUTED_INTERMEDIATE {
                &out_512_bank
            } else {
                &out_2048_bank
            };
            for (p_idx, &probe_t) in probes.iter().enumerate() {
                if check_census && p_idx == 0 {
                    dispatch_census_begin();
                }
                run_expert_linear_bank(
                    &ctx,
                    bank,
                    probe_t,
                    &ids_all,
                    &status_ready,
                    out_bank,
                    n_in,
                    n_out,
                );
                if check_census && p_idx == 0 {
                    let census = dispatch_census_take();
                    assert_eq!(census.len(), EXPERTS_PER_LAYER);
                    let expected_kernel = match dtype_name {
                        "Q4_K" => "kernel_expert_native_q4_K_f32",
                        "Q5_K" => "kernel_expert_native_q5_K_f32_split",
                        "Q6_K" => "kernel_expert_native_q6_K_f32",
                        other => unreachable!("{other}"),
                    };
                    assert!(
                        census.iter().all(|r| r.kernel == expected_kernel),
                        "layer {layer} {tensor_label}: expected {expected_kernel}, got {:?}",
                        census[0].kernel
                    );
                }
                let actual = tensor_read_f32(out_bank, EXPERTS_PER_LAYER * n_out);
                let ref_slice = &ref_buf
                    [p_idx * EXPERTS_PER_LAYER * n_out..(p_idx + 1) * EXPERTS_PER_LAYER * n_out];
                for expert in 0..EXPERTS_PER_LAYER {
                    let a_vec = &actual[expert * n_out..(expert + 1) * n_out];
                    let r_vec = &ref_slice[expert * n_out..(expert + 1) * n_out];
                    let (rel_l2, max_abs, ref_l2, _) = vec_metrics(a_vec, r_vec);
                    total_vectors_checked += 1;
                    if rel_l2 > EXPERT_REL_L2_TOL {
                        outliers.push(OutlierRecord {
                            kind: "expert_matvec".to_string(),
                            location: format!(
                                "layer={layer} tensor={tensor_label} dtype={dtype_name} probe={} expert={expert}",
                                probe_names[p_idx]
                            ),
                            rel_l2,
                            max_abs,
                            tolerance: EXPERT_REL_L2_TOL,
                        });
                    }
                    let rec = WorstExpertRecord {
                        layer,
                        tensor: tensor_label.to_string(),
                        dtype: dtype_name.to_string(),
                        probe: probe_names[p_idx].to_string(),
                        expert,
                        rel_l2,
                        max_abs,
                        ref_l2,
                    };
                    if layer_worst
                        .as_ref()
                        .is_none_or(|prev| rec.rel_l2 > prev.rel_l2)
                    {
                        layer_worst = Some(rec);
                    }
                }
            }
            let lw = layer_worst.unwrap();
            update_worst(
                &mut worst_per_tensor_dtype,
                &format!("{tensor_label}:{dtype_name}"),
                &lw,
            );
            worst_per_layer_tensor.push(lw);
        }

        // Also exercise SwiGLU fused (and two-pass on representative Q4_K layer 0) for gate+up.
        let swiglu_modes: &[bool] = if layer == 0 { &[true, false] } else { &[true] };
        for &fused in swiglu_modes {
            let mode_label = if fused {
                "ffn_gate_up_swiglu_fused"
            } else {
                "ffn_gate_up_swiglu_twopass"
            };
            let mut layer_worst: Option<WorstExpertRecord> = None;
            for (p_idx, &probe_t) in probes_2048_gu.iter().enumerate() {
                if check_census && p_idx == 0 {
                    dispatch_census_begin();
                }
                run_expert_swiglu_bank(
                    &ctx,
                    &gate_bank,
                    &up_bank,
                    probe_t,
                    &ids_all,
                    &status_ready,
                    &out_512_bank,
                    fused,
                );
                if check_census && p_idx == 0 {
                    let census = dispatch_census_take();
                    if fused && gate_dtype == "Q4_K" {
                        assert_eq!(census.len(), EXPERTS_PER_LAYER);
                        assert!(
                            census
                                .iter()
                                .all(|r| r.kernel == "kernel_expert_native_gate_up_q4_K_f32")
                        );
                    } else if gate_dtype == "Q4_K" {
                        assert_eq!(census.len(), 2 * EXPERTS_PER_LAYER);
                        assert!(
                            census
                                .iter()
                                .all(|r| r.kernel == "kernel_expert_native_q4_K_f32")
                        );
                    } else {
                        assert_eq!(census.len(), 2 * EXPERTS_PER_LAYER);
                        assert!(
                            census
                                .iter()
                                .all(|r| r.kernel == "kernel_expert_native_q5_K_f32_split")
                        );
                    }
                }
                let actual =
                    tensor_read_f32(&out_512_bank, EXPERTS_PER_LAYER * ROUTED_INTERMEDIATE);
                let g_slice = &gate_ref[p_idx * EXPERTS_PER_LAYER * ROUTED_INTERMEDIATE
                    ..(p_idx + 1) * EXPERTS_PER_LAYER * ROUTED_INTERMEDIATE];
                let u_slice = &up_ref[p_idx * EXPERTS_PER_LAYER * ROUTED_INTERMEDIATE
                    ..(p_idx + 1) * EXPERTS_PER_LAYER * ROUTED_INTERMEDIATE];
                let mut expected_vec = vec![0.0f32; ROUTED_INTERMEDIATE];
                for expert in 0..EXPERTS_PER_LAYER {
                    let a_vec =
                        &actual[expert * ROUTED_INTERMEDIATE..(expert + 1) * ROUTED_INTERMEDIATE];
                    let g_vec =
                        &g_slice[expert * ROUTED_INTERMEDIATE..(expert + 1) * ROUTED_INTERMEDIATE];
                    let u_vec =
                        &u_slice[expert * ROUTED_INTERMEDIATE..(expert + 1) * ROUTED_INTERMEDIATE];
                    for i in 0..ROUTED_INTERMEDIATE {
                        expected_vec[i] = silu_mul_f64(g_vec[i], u_vec[i]);
                    }
                    let (rel_l2, max_abs, ref_l2, _) = vec_metrics(a_vec, &expected_vec);
                    total_vectors_checked += 1;
                    if rel_l2 > EXPERT_REL_L2_TOL {
                        outliers.push(OutlierRecord {
                            kind: mode_label.to_string(),
                            location: format!(
                                "layer={layer} tensor={mode_label} dtype={gate_dtype}/{up_dtype} probe={} expert={expert}",
                                probe_names[p_idx]
                            ),
                            rel_l2,
                            max_abs,
                            tolerance: EXPERT_REL_L2_TOL,
                        });
                    }
                    let rec = WorstExpertRecord {
                        layer,
                        tensor: mode_label.to_string(),
                        dtype: format!("{gate_dtype}/{up_dtype}"),
                        probe: probe_names[p_idx].to_string(),
                        expert,
                        rel_l2,
                        max_abs,
                        ref_l2,
                    };
                    if layer_worst
                        .as_ref()
                        .is_none_or(|prev| rec.rel_l2 > prev.rel_l2)
                    {
                        layer_worst = Some(rec);
                    }
                }
            }
            let lw = layer_worst.unwrap();
            update_worst(
                &mut worst_per_tensor_dtype,
                &format!("{mode_label}:{gate_dtype}/{up_dtype}"),
                &lw,
            );
            if fused {
                worst_per_layer_tensor.push(lw);
            }
        }
    }

    assert_eq!(
        observed_dtypes,
        ["Q4_K", "Q5_K", "Q6_K"]
            .into_iter()
            .map(str::to_string)
            .collect()
    );
    assert_eq!(
        observed_gate_up_pairs,
        [
            ("Q4_K".to_string(), "Q4_K".to_string()),
            ("Q5_K".to_string(), "Q5_K".to_string()),
        ]
        .into_iter()
        .collect()
    );

    // Check token_embd gather (IQ4_NL via kernel_get_rows_iq4_nl_f32).
    assert_eq!(model.token_embedding.dtype, GgmlType::IQ4_NL);
    assert_eq!(manifest.token_embd.dtype, "IQ4_NL");
    assert_eq!(manifest.token_embd.vocab_size, VOCAB_SIZE);
    assert_eq!(manifest.token_embd.hidden_size, HIDDEN_SIZE);

    let sampled_ids = read_i32_le_verified(
        &ref_dir.join(&manifest.token_embd.ids_file),
        &manifest.token_embd.ids_sha256,
        manifest.token_embd.count,
    );
    let id_set: BTreeSet<i32> = sampled_ids.iter().copied().collect();
    assert!(id_set.contains(&0));
    assert!(id_set.contains(&1));
    assert!(id_set.contains(&LAST_ORDINARY_ID));
    for special in SPECIAL_ID_START..=SPECIAL_ID_END {
        assert!(id_set.contains(&special), "missing special id {special}");
    }
    for stride_id in (0..VOCAB_SIZE as i32).step_by(STRIDE_STEP as usize) {
        assert!(id_set.contains(&stride_id), "missing stride id {stride_id}");
    }
    assert!(sampled_ids.len() >= 4000);

    let expected_rows = read_f32_le_verified(
        &ref_dir.join(&manifest.token_embd.rows_file),
        &manifest.token_embd.rows_sha256,
        manifest.token_embd.count * HIDDEN_SIZE,
    );

    let emb_tensor = load_gguf_weight(&ctx, &gguf, &model.token_embedding);
    let ids_tensor = MetalTensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&sampled_ids),
        vec![sampled_ids.len() as u64],
        GgmlType::I32,
    )
    .unwrap();
    let emb_out =
        MetalTensor::zeros_f32(&ctx, vec![HIDDEN_SIZE as u64, sampled_ids.len() as u64]).unwrap();

    dispatch_census_begin();
    run_cmd(&ctx, |enc| {
        encode_get_rows_f32(
            &ctx,
            enc,
            &emb_tensor,
            &ids_tensor,
            &emb_out,
            sampled_ids.len(),
            HIDDEN_SIZE,
        )
        .expect("encode IQ4_NL get_rows");
    });
    let emb_census = dispatch_census_take();
    assert_eq!(emb_census.len(), 1);
    assert_eq!(emb_census[0].kernel, "kernel_get_rows_iq4_nl_f32");

    let actual_rows = tensor_read_f32(&emb_out, sampled_ids.len() * HIDDEN_SIZE);
    let mut emb_bitwise_mismatches = 0usize;
    let mut emb_worst_id = sampled_ids[0];
    let mut emb_worst_max_abs = -1.0f64;
    let mut emb_worst_rel_l2 = 0.0f64;

    for (row_idx, &tok_id) in sampled_ids.iter().enumerate() {
        let a_row = &actual_rows[row_idx * HIDDEN_SIZE..(row_idx + 1) * HIDDEN_SIZE];
        let r_row = &expected_rows[row_idx * HIDDEN_SIZE..(row_idx + 1) * HIDDEN_SIZE];
        let (rel_l2, max_abs, _ref_l2, bit_diff) = vec_metrics(a_row, r_row);
        emb_bitwise_mismatches += bit_diff;
        if max_abs > emb_worst_max_abs {
            emb_worst_max_abs = max_abs;
            emb_worst_rel_l2 = rel_l2;
            emb_worst_id = tok_id;
        }
        if max_abs > TOKEN_EMBD_MAX_ABS_TOL {
            outliers.push(OutlierRecord {
                kind: "token_embd".to_string(),
                location: format!("token_id={tok_id} (sample_idx={row_idx})"),
                rel_l2,
                max_abs,
                tolerance: TOKEN_EMBD_MAX_ABS_TOL,
            });
        }
    }

    eprintln!(
        "[qwen4-decode-check] checked {} experts across {} layers ({} output vectors), {} token_embd rows",
        TRUNK_LAYERS * EXPERTS_PER_LAYER,
        TRUNK_LAYERS,
        total_vectors_checked,
        sampled_ids.len()
    );
    eprintln!(
        "[qwen4-decode-check] token_embd IQ4_NL: worst_id={emb_worst_id} max_abs={emb_worst_max_abs:.3e} rel_l2={emb_worst_rel_l2:.3e} bitwise_mismatches={emb_bitwise_mismatches}"
    );
    eprintln!("[qwen4-decode-check] worst per (tensor, dtype):");
    for (k, v) in &worst_per_tensor_dtype {
        eprintln!(
            "  {k:34} layer={:02} expert={:3} probe={:6} rel_l2={:.3e} max_abs={:.3e}",
            v.layer, v.expert, v.probe, v.rel_l2, v.max_abs
        );
    }
    eprintln!("[qwen4-decode-check] worst per (layer, tensor, dtype):");
    for v in &worst_per_layer_tensor {
        eprintln!(
            "  L{:02} {:24} {:9} expert={:3} probe={:6} rel_l2={:.3e} max_abs={:.3e}",
            v.layer, v.tensor, v.dtype, v.expert, v.probe, v.rel_l2, v.max_abs
        );
    }

    let report = DecodeCheckReport {
        declared_tolerances: DeclaredTolerances {
            token_embd_max_abs: TOKEN_EMBD_MAX_ABS_TOL,
            expert_matvec_rel_l2: EXPERT_REL_L2_TOL,
            expert_swiglu_rel_l2: EXPERT_REL_L2_TOL,
        },
        total_routed_experts_checked: TRUNK_LAYERS * EXPERTS_PER_LAYER,
        total_expert_probe_vectors_checked: total_vectors_checked,
        token_embd_rows_checked: sampled_ids.len(),
        token_embd_bitwise_mismatches: emb_bitwise_mismatches,
        token_embd_worst_row_id: emb_worst_id,
        token_embd_worst_max_abs: emb_worst_max_abs,
        token_embd_worst_rel_l2: emb_worst_rel_l2,
        worst_per_tensor_dtype,
        worst_per_layer_tensor,
        outliers: outliers.clone(),
    };
    if let Ok(out_path) = std::env::var("QWEN4_DECODE_CHECK_REPORT_JSON") {
        let json = serde_json::to_string_pretty(&report).expect("serialize report");
        std::fs::write(&out_path, json).unwrap_or_else(|e| panic!("write report {out_path}: {e}"));
    }

    assert!(
        outliers.is_empty(),
        "found {} outliers exceeding declared tolerances: {outliers:#?}",
        outliers.len()
    );
}
