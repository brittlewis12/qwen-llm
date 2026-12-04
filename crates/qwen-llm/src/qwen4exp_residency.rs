//! Zero-allocation Metal weight planning for Qwen3.8-Flash-Next.
//!
//! The released PLE table remains CPU row-addressed. Other weights use
//! retained, read-only GGUF views where page geometry permits; copied
//! final-partial-page fallbacks are explicit in the report. Native admission
//! additionally prices owned F32 normalization for fixed auxiliary roles while
//! retaining their original storage. No Metal buffers are created until a
//! later admitted realization step.
//! Backing GGUF files must remain immutable while a plan, PLE binding, or
//! realized mmap view is in use.

use crate::gguf::{GgufError, GgufFile, GgufShardStamp};
use crate::metal::{
    MetalContext, MetalError, MetalGgufBacking, MetalMemoryAdmission, MetalMemorySignals,
    MetalTensor, MetalTensorProvenance, RetainedStorageDisposition, RetainedStorageFallback,
    RetainedStoragePlan, RetainedStorageWindow, evaluate_metal_memory_admission,
    host_page_size_bytes, plan_retained_storage, realize_retained_storage_views,
};
use crate::qwen4exp::Qwen4ExpConfig;
use crate::qwen4exp_loader::{Qwen4ExpLoadError, Qwen4ExpModel};
use crate::qwen4exp_ple::{PleGatherError, PleIq4NlTable};
use crate::tensor::{GgmlType, TensorDesc};
use objc2_metal::{MTLBuffer, MTLDevice};
use std::collections::BTreeMap;

pub const QWEN4EXP_RELEASE_TENSOR_COUNT: usize = 1_224;
pub const QWEN4EXP_METAL_TENSOR_COUNT: usize = QWEN4EXP_RELEASE_TENSOR_COUNT - 1;
pub const QWEN4EXP_GGUF_BINDING_ALIGNMENT: usize = 32;
pub const QWEN4EXP_RETAINED_WINDOW_CEILING_BYTES: usize = 8 * 1024 * 1024 * 1024;

#[derive(Debug, thiserror::Error)]
pub enum Qwen4ExpResidencyError {
    #[error(transparent)]
    Load(#[from] Qwen4ExpLoadError),
    #[error(transparent)]
    Metal(#[from] MetalError),
    #[error(transparent)]
    Gguf(#[from] GgufError),
    #[error(transparent)]
    HalfRange(#[from] crate::half_range::HalfRangeError),
    #[error(transparent)]
    Ple(#[from] PleGatherError),
    #[error("invalid Qwen3.8-Flash-Next residency contract: {0}")]
    Invalid(String),
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Qwen4ExpDtypeCensus {
    pub f32: usize,
    pub f16: usize,
    pub iq2_s: usize,
    pub iq3_s: usize,
    pub q4_k: usize,
    pub q5_k: usize,
    pub q2_0: usize,
    pub q8_0: usize,
    pub iq3_xxs: usize,
    pub iq4_nl: usize,
    pub bf16: usize,
    pub iq4_xs: usize,
    pub q6_k: usize,
}

impl Qwen4ExpDtypeCensus {
    pub const UD_Q3_K_XL: Self = Self {
        f32: 557,
        q8_0: 502,
        iq3_xxs: 94,
        iq4_nl: 44,
        bf16: 24,
        iq4_xs: 2,
        q6_k: 1,
        f16: 0,
        iq2_s: 0,
        iq3_s: 0,
        q4_k: 0,
        q5_k: 0,
        q2_0: 0,
    };

    pub fn total(self) -> usize {
        self.f32
            + self.q8_0
            + self.iq3_xxs
            + self.iq4_nl
            + self.bf16
            + self.iq4_xs
            + self.q6_k
            + self.f16
            + self.iq2_s
            + self.iq3_s
            + self.q4_k
            + self.q5_k
            + self.q2_0
    }

    fn record(&mut self, dtype: GgmlType) -> Result<(), Qwen4ExpResidencyError> {
        let count = match dtype {
            GgmlType::F32 => &mut self.f32,
            GgmlType::F16 => &mut self.f16,
            GgmlType::IQ2_S => &mut self.iq2_s,
            GgmlType::IQ3_S => &mut self.iq3_s,
            GgmlType::Q4_K => &mut self.q4_k,
            GgmlType::Q5_K => &mut self.q5_k,
            GgmlType::Q2_0 => &mut self.q2_0,
            GgmlType::Q8_0 => &mut self.q8_0,
            GgmlType::IQ3_XXS => &mut self.iq3_xxs,
            GgmlType::IQ4_NL => &mut self.iq4_nl,
            GgmlType::BF16 => &mut self.bf16,
            GgmlType::IQ4_XS => &mut self.iq4_xs,
            GgmlType::Q6_K => &mut self.q6_k,
            _ => {
                return invalid(format!(
                    "Flash-Next census cannot record unsupported dtype {dtype:?}"
                ));
            }
        };
        *count = count
            .checked_add(1)
            .ok_or_else(|| Qwen4ExpResidencyError::Invalid("dtype census overflow".into()))?;
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Qwen4ExpMetalWeightPlanReport {
    /// Bound canonical trunk descriptors, excluding ignored MTP tensors.
    /// Canonical trunk tensor count after splitting merged projections.
    pub source_tensor_count: usize,
    pub metal_tensor_count: usize,
    pub cpu_ple_tensor_count: usize,
    pub source_bytes: u64,
    pub metal_source_bytes: u64,
    pub cpu_ple_source_bytes: u64,
    pub planned_window_count: usize,
    pub planned_window_bytes: u64,
    pub view_count: usize,
    pub fallback_count: usize,
    pub fallback_bytes: u64,
    /// Additional owned F32 buffers; original source windows/fallbacks remain priced.
    pub normalized_buffer_count: usize,
    pub normalized_bytes: u64,
    pub normalized_priced_upper_bytes: u64,
    pub repacked_buffer_count: usize,
    pub repacked_bytes: u64,
    pub repacked_priced_upper_bytes: u64,
    /// GGUF host bytes read once for repacking; never Metal-resident.
    pub repacked_source_bytes: u64,
    /// Physical tensors in the GGUF, including merged sources and MTP heads.
    pub physical_source_tensor_count: usize,
    /// Recognized MTP tensors excluded from trunk execution.
    pub ignored_mtp_tensor_count: usize,
    pub ple_boundary_overlap_bytes: u64,
    pub page_size: usize,
    pub device_max_buffer_length: usize,
    pub planning_max_buffer_length: usize,
    /// Serialized source dtypes, before auxiliary normalization.
    pub dtype_census: Qwen4ExpDtypeCensus,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Qwen4ExpMetalWeightMemoryPlan {
    buffer_count: usize,
    logical_bytes: u64,
    priced_upper_bytes: u64,
}

impl Qwen4ExpMetalWeightMemoryPlan {
    pub fn buffer_count(&self) -> usize {
        self.buffer_count
    }

    pub fn logical_bytes(&self) -> u64 {
        self.logical_bytes
    }

    pub fn priced_upper_bytes(&self) -> u64 {
        self.priced_upper_bytes
    }

    pub fn admission(&self, signals: MetalMemorySignals) -> MetalMemoryAdmission {
        evaluate_metal_memory_admission(self.priced_upper_bytes, 0, signals, true)
    }

    pub fn reconcile(
        &self,
        allocated_before: u64,
        allocated_after: u64,
    ) -> Result<u64, Qwen4ExpResidencyError> {
        let observed = allocated_after.saturating_sub(allocated_before);
        if observed > self.priced_upper_bytes {
            return invalid(format!(
                "observed Metal weight allocation {observed} exceeds priced upper bound {}",
                self.priced_upper_bytes
            ));
        }
        Ok(observed)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct DescriptorFingerprint {
    name: String,
    shape: Vec<u64>,
    dtype: GgmlType,
    shard_idx: usize,
    data_offset: u64,
    n_bytes: u64,
}

impl From<&TensorDesc> for DescriptorFingerprint {
    fn from(desc: &TensorDesc) -> Self {
        Self {
            name: desc.name.clone(),
            shape: desc.shape.clone(),
            dtype: desc.dtype,
            shard_idx: desc.shard_idx,
            data_offset: desc.data_offset,
            n_bytes: desc.n_bytes,
        }
    }
}

impl DescriptorFingerprint {
    fn matches(&self, desc: &TensorDesc) -> bool {
        self.name == desc.name
            && self.shape == desc.shape
            && self.dtype == desc.dtype
            && self.shard_idx == desc.shard_idx
            && self.data_offset == desc.data_offset
            && self.n_bytes == desc.n_bytes
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Qwen4ExpPleSourcePlan {
    descriptor: DescriptorFingerprint,
    logical_row_count: u64,
    shard_stamp: GgufShardStamp,
}

impl Qwen4ExpPleSourcePlan {
    pub fn descriptor_name(&self) -> &str {
        &self.descriptor.name
    }

    pub fn shape(&self) -> &[u64] {
        &self.descriptor.shape
    }

    pub fn dtype(&self) -> GgmlType {
        self.descriptor.dtype
    }

    pub fn shard_idx(&self) -> usize {
        self.descriptor.shard_idx
    }

    pub fn data_offset(&self) -> u64 {
        self.descriptor.data_offset
    }

    pub fn n_bytes(&self) -> u64 {
        self.descriptor.n_bytes
    }

    pub fn logical_row_count(&self) -> u64 {
        self.logical_row_count
    }

    pub fn bind<'a>(
        &self,
        gguf: &'a GgufFile,
    ) -> Result<PleIq4NlTable<'a>, Qwen4ExpResidencyError> {
        let stamps = gguf.revalidate_retained_shard_stamps()?;
        if stamps.get(self.descriptor.shard_idx) != Some(&self.shard_stamp) {
            return invalid("PLE source shard identity changed after weight planning");
        }
        let desc = gguf.find(&self.descriptor.name).ok_or_else(|| {
            Qwen4ExpResidencyError::Invalid(format!(
                "planned PLE tensor {:?} is missing",
                self.descriptor.name
            ))
        })?;
        if !self.descriptor.matches(desc) {
            return invalid("PLE descriptor changed after weight planning");
        }
        let table = PleIq4NlTable::new(desc, gguf.try_slice(desc)?, self.logical_row_count)?;
        let mmap = gguf
            .shard_mmap_ref(desc.shard_idx)
            .ok_or_else(|| Qwen4ExpResidencyError::Invalid("PLE mapping is missing".into()))?;
        Ok(table.with_backing(mmap, desc.shard_idx, desc.data_offset as usize))
    }
}

pub struct Qwen4ExpMetalWeightPlan {
    qualification: WeightQualification,
    config: Qwen4ExpConfig,
    retained: RetainedStoragePlan,
    descriptors: Vec<DescriptorFingerprint>,
    ple_source: Qwen4ExpPleSourcePlan,
    report: Qwen4ExpMetalWeightPlanReport,
    memory: Qwen4ExpMetalWeightMemoryPlan,
    device_registry_id: u64,
    shard_stamps: Vec<GgufShardStamp>,
}

pub struct Qwen4ExpAdmittedMetalWeightPlan {
    plan: Qwen4ExpMetalWeightPlan,
    admission: MetalMemoryAdmission,
}

impl Qwen4ExpAdmittedMetalWeightPlan {
    pub fn admission(&self) -> MetalMemoryAdmission {
        self.admission
    }

    pub fn memory_plan(&self) -> &Qwen4ExpMetalWeightMemoryPlan {
        &self.plan.memory
    }

    pub fn report(&self) -> &Qwen4ExpMetalWeightPlanReport {
        &self.plan.report
    }
}

/// Immutable lookup surface over weights realized with read-only provenance.
/// `MetalTensor::buffer` remains a low-level public handle, so this is not a
/// tamper-proof capability boundary.
pub struct Qwen4ExpMetalWeights {
    config: Qwen4ExpConfig,
    tensors: BTreeMap<String, MetalTensor>,
    ple_source: Qwen4ExpPleSourcePlan,
    report: Qwen4ExpMetalWeightPlanReport,
    memory: Qwen4ExpMetalWeightMemoryPlan,
    device_registry_id: u64,
    // Keep every priced source window, including windows used only by normalized weights.
    _retained_windows: Vec<MetalGgufBacking>,
    _normalization_sources: Vec<MetalTensor>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WeightQualification {
    UdQ3KXl,
    Native,
}

// Metal resources are device-wide and safe to encode from multiple host
// threads. The map and its tensor views are immutable after construction.
unsafe impl Send for Qwen4ExpMetalWeights {}
unsafe impl Sync for Qwen4ExpMetalWeights {}

pub struct Qwen4ExpRealizedMetalWeights {
    weights: Qwen4ExpMetalWeights,
    admission: MetalMemoryAdmission,
    allocated_before: u64,
    allocated_after: u64,
    observed_allocation_delta: u64,
}

impl Qwen4ExpRealizedMetalWeights {
    pub fn admission(&self) -> MetalMemoryAdmission {
        self.admission
    }

    pub fn allocated_before(&self) -> u64 {
        self.allocated_before
    }

    pub fn allocated_after(&self) -> u64 {
        self.allocated_after
    }

    pub fn observed_allocation_delta(&self) -> u64 {
        self.observed_allocation_delta
    }

    pub fn weights(&self) -> &Qwen4ExpMetalWeights {
        &self.weights
    }

    pub fn into_weights(self) -> Qwen4ExpMetalWeights {
        self.weights
    }
}

impl Qwen4ExpMetalWeightPlan {
    pub fn for_ud_q3_k_xl(
        ctx: &MetalContext,
        gguf: &GgufFile,
    ) -> Result<Self, Qwen4ExpResidencyError> {
        Self::for_qualification(ctx, gguf, WeightQualification::UdQ3KXl)
    }

    /// Native role admission against validated architecture rules and a bound inventory.
    /// Fixed F32 auxiliaries are normalized during realization, including the
    /// inject rows of merged quantized HC projections.
    pub fn for_native(ctx: &MetalContext, gguf: &GgufFile) -> Result<Self, Qwen4ExpResidencyError> {
        Self::for_qualification(ctx, gguf, WeightQualification::Native)
    }

    fn for_qualification(
        ctx: &MetalContext,
        gguf: &GgufFile,
        qualification: WeightQualification,
    ) -> Result<Self, Qwen4ExpResidencyError> {
        let shard_stamps = gguf.revalidate_retained_shard_stamps()?;
        let model = Qwen4ExpModel::from_gguf(gguf)?;
        model
            .config
            .validate_artifact()
            .map_err(Qwen4ExpLoadError::from)?;
        let inventory = &model.tensors;
        let ple_desc = model.ple_embedding.as_ref().ok_or_else(|| {
            Qwen4ExpResidencyError::Invalid("released PLE table is missing".into())
        })?;
        validate_ple_geometry(
            ple_desc,
            model.config.ple.as_ref().unwrap().embedding_head_dim,
        )?;
        let ple_shard_stamp = shard_stamps
            .get(ple_desc.shard_idx)
            .cloned()
            .ok_or_else(|| {
                Qwen4ExpResidencyError::Invalid(format!(
                    "PLE tensor references missing shard stamp {}",
                    ple_desc.shard_idx
                ))
            })?;
        let logical_row_count = model
            .config
            .ple
            .as_ref()
            .expect("reference configuration has PLE")
            .logical_row_count()
            .map_err(Qwen4ExpLoadError::from)?;
        let dtype_census = match qualification {
            WeightQualification::UdQ3KXl => validate_ud_q3_k_xl_dtypes(inventory)?,
            WeightQualification::Native => validate_native_dtypes(inventory)?,
        };
        let normalized = normalization_descriptors(inventory)?;

        let page_size = host_page_size_bytes()?;
        let device_max_buffer_length = ctx.max_buffer_length();
        let planning_max_buffer_length =
            device_max_buffer_length.min(QWEN4EXP_RETAINED_WINDOW_CEILING_BYTES);
        let requests = model.residency_sources();
        let mut retained = plan_retained_storage(
            &gguf.shard_mapped_lengths(),
            &requests,
            page_size,
            planning_max_buffer_length,
            QWEN4EXP_GGUF_BINDING_ALIGNMENT,
        )?;
        let mut nonresident: Vec<_> = model.repacks.iter().map(|r| &r.source).collect();
        nonresident.extend(
            gguf.tensors
                .iter()
                .filter(|d| model.ignored_mtp.contains(&d.name)),
        );
        nonresident.push(ple_desc);
        exclude_nonresident_pages(&mut retained, &nonresident)?;
        validate_retained_policy(&retained)?;
        if retained.entries.len() != requests.len() {
            return invalid("retained planner count differs from the bound inventory");
        }
        let ple_boundary_overlap_bytes =
            validate_ple_window_isolation(&retained.windows, ple_desc, retained.page_size)?;
        let retained_inventory: Vec<_> = inventory
            .iter()
            .filter(|d| {
                !model
                    .repacks
                    .iter()
                    .any(|r| r.targets.iter().any(|t| t.name == d.name))
            })
            .cloned()
            .collect();
        let mut report = report_for_plan(
            &retained_inventory,
            &retained,
            ple_desc,
            ple_boundary_overlap_bytes,
            device_max_buffer_length,
            dtype_census,
        )?;
        report.normalized_buffer_count = normalized.len();
        report.normalized_bytes =
            checked_sum(normalized.iter().map(|d| d.n_bytes), "normalized bytes")?;
        report.normalized_priced_upper_bytes = checked_sum(
            normalized
                .iter()
                .map(|d| price_shared_buffer(ctx, d.n_bytes, &d.name))
                .collect::<Result<Vec<_>, _>>()?,
            "normalized priced bytes",
        )?;
        let repacked: Vec<_> = model.repacks.iter().flat_map(|r| &r.targets).collect();
        report.source_tensor_count = inventory.len();
        report.source_bytes = checked_sum(inventory.iter().map(|d| d.n_bytes), "canonical bytes")?;
        report.metal_tensor_count = inventory.len() - 1;
        report.repacked_buffer_count = repacked.len();
        report.repacked_bytes = checked_sum(repacked.iter().map(|d| d.n_bytes), "repacked bytes")?;
        report.repacked_priced_upper_bytes = checked_sum(
            repacked
                .iter()
                .map(|d| price_shared_buffer(ctx, d.n_bytes, &d.name))
                .collect::<Result<Vec<_>, _>>()?,
            "repacked priced bytes",
        )?;
        report.repacked_source_bytes = model.repacked_source_bytes();
        report.physical_source_tensor_count = gguf.tensors.len();
        report.ignored_mtp_tensor_count = model.ignored_mtp.len();
        let memory = build_weight_memory_plan(ctx, &retained, &report)?;
        let descriptors = gguf
            .tensors
            .iter()
            .map(DescriptorFingerprint::from)
            .collect();

        Ok(Self {
            qualification,
            config: model.config,
            retained,
            descriptors,
            ple_source: Qwen4ExpPleSourcePlan {
                descriptor: DescriptorFingerprint::from(ple_desc),
                logical_row_count,
                shard_stamp: ple_shard_stamp,
            },
            report,
            memory,
            device_registry_id: ctx.device.registryID(),
            shard_stamps,
        })
    }

    pub fn config(&self) -> &Qwen4ExpConfig {
        &self.config
    }

    pub fn report(&self) -> &Qwen4ExpMetalWeightPlanReport {
        &self.report
    }

    pub fn memory_plan(&self) -> &Qwen4ExpMetalWeightMemoryPlan {
        &self.memory
    }

    pub fn ple_source(&self) -> &Qwen4ExpPleSourcePlan {
        &self.ple_source
    }

    pub fn device_registry_id(&self) -> u64 {
        self.device_registry_id
    }

    pub fn admit(
        self,
        signals: MetalMemorySignals,
    ) -> Result<Qwen4ExpAdmittedMetalWeightPlan, Qwen4ExpResidencyError> {
        let admission = self.memory.admission(signals);
        if !admission.is_admitted() {
            return invalid(format!(
                "Metal weight admission denied: reason={} required={:?} working_set_headroom={:?} process_remaining={:?}",
                admission.reason.as_str(),
                admission.required_bytes,
                admission.working_set_headroom_bytes,
                admission.signals.process_limit_remaining_bytes
            ));
        }
        Ok(Qwen4ExpAdmittedMetalWeightPlan {
            plan: self,
            admission,
        })
    }

    pub fn revalidate(
        &self,
        ctx: &MetalContext,
        gguf: &GgufFile,
    ) -> Result<(), Qwen4ExpResidencyError> {
        let rebuilt = Self::for_qualification(ctx, gguf, self.qualification)?;
        if self.device_registry_id != rebuilt.device_registry_id
            || self.config != rebuilt.config
            || self.retained != rebuilt.retained
            || self.descriptors != rebuilt.descriptors
            || self.ple_source != rebuilt.ple_source
            || self.report != rebuilt.report
            || self.memory != rebuilt.memory
            || self.shard_stamps != rebuilt.shard_stamps
        {
            return invalid("weight plan changed before realization");
        }
        Ok(())
    }
}

impl Qwen4ExpMetalWeights {
    pub fn realize(
        ctx: &MetalContext,
        gguf: &GgufFile,
        admitted: Qwen4ExpAdmittedMetalWeightPlan,
    ) -> Result<Qwen4ExpRealizedMetalWeights, Qwen4ExpResidencyError> {
        let plan = admitted.plan;
        if plan.device_registry_id != ctx.device.registryID() {
            return invalid(format!(
                "weight plan belongs to Metal device registry {}, realization context is {}",
                plan.device_registry_id,
                ctx.device.registryID()
            ));
        }
        plan.revalidate(ctx, gguf)?;
        crate::half_range::audit_or_refuse(gguf, crate::half_range::HalfRangeScope::Generic)?;
        let _allocation_transaction = ctx.begin_allocation_transaction();
        let refreshed_admission = plan.memory.admission(ctx.memory_signals());
        if !refreshed_admission.is_admitted() {
            return invalid(format!(
                "Metal weight admission changed before realization: reason={} required={:?} working_set_headroom={:?} process_remaining={:?}",
                refreshed_admission.reason.as_str(),
                refreshed_admission.required_bytes,
                refreshed_admission.working_set_headroom_bytes,
                refreshed_admission.signals.process_limit_remaining_bytes
            ));
        }

        let allocated_before = refreshed_admission.signals.current_allocated_bytes;
        let (windows, tensors, normalization_sources) =
            realize_retained(ctx, gguf, &plan.retained)?;
        let final_stamps = gguf.revalidate_retained_shard_stamps()?;
        if final_stamps != plan.shard_stamps {
            return invalid("GGUF shard identity changed during weight realization");
        }
        validate_realized_weights(gguf, &tensors)?;
        let allocated_after = ctx.current_allocated_size();
        let observed_allocation_delta = plan.memory.reconcile(allocated_before, allocated_after)?;

        Ok(Qwen4ExpRealizedMetalWeights {
            weights: Self {
                config: plan.config,
                tensors,
                ple_source: plan.ple_source,
                report: plan.report,
                memory: plan.memory,
                device_registry_id: plan.device_registry_id,
                _retained_windows: windows,
                _normalization_sources: normalization_sources,
            },
            admission: refreshed_admission,
            allocated_before,
            allocated_after,
            observed_allocation_delta,
        })
    }

    pub fn validate_context(&self, ctx: &MetalContext) -> Result<(), Qwen4ExpResidencyError> {
        if self.device_registry_id != ctx.device.registryID() {
            return invalid(format!(
                "Metal weights belong to device registry {}, context is {}",
                self.device_registry_id,
                ctx.device.registryID()
            ));
        }
        Ok(())
    }

    pub fn config(&self) -> &Qwen4ExpConfig {
        &self.config
    }

    pub fn tensor(&self, name: &str) -> Option<&MetalTensor> {
        self.tensors.get(name).or_else(|| {
            (name == "output.weight")
                .then(|| self.tensors.get("token_embd.weight"))
                .flatten()
        })
    }

    pub fn require_tensor(&self, name: &str) -> Result<&MetalTensor, Qwen4ExpResidencyError> {
        self.tensor(name).ok_or_else(|| {
            Qwen4ExpResidencyError::Invalid(format!(
                "realized Flash-Next weights are missing tensor {name:?}"
            ))
        })
    }

    pub fn tensors(&self) -> impl ExactSizeIterator<Item = (&str, &MetalTensor)> {
        self.tensors
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor))
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn ple_source(&self) -> &Qwen4ExpPleSourcePlan {
        &self.ple_source
    }

    pub fn report(&self) -> &Qwen4ExpMetalWeightPlanReport {
        &self.report
    }

    pub fn memory_plan(&self) -> &Qwen4ExpMetalWeightMemoryPlan {
        &self.memory
    }

    pub fn device_registry_id(&self) -> u64 {
        self.device_registry_id
    }
}

fn validate_ple_geometry(desc: &TensorDesc, width: u32) -> Result<(), Qwen4ExpResidencyError> {
    if desc.shape.len() != 2 || desc.shape[0] != u64::from(width) || desc.shape[1] == 0 {
        return invalid(format!(
            "PLE storage must have {width} columns and nonzero physical rows, got {:?}",
            desc.shape
        ));
    }
    Ok(())
}

fn validate_ud_q3_k_xl_dtypes(
    tensors: &[TensorDesc],
) -> Result<Qwen4ExpDtypeCensus, Qwen4ExpResidencyError> {
    let mut census = Qwen4ExpDtypeCensus::default();
    for desc in tensors {
        let expected = expected_ud_q3_k_xl_dtype(&desc.name).ok_or_else(|| {
            Qwen4ExpResidencyError::Invalid(format!(
                "tensor {:?} has no released UD-Q3_K_XL dtype role",
                desc.name
            ))
        })?;
        if desc.dtype != expected {
            return invalid(format!(
                "tensor {:?} must use {expected:?} in UD-Q3_K_XL, got {:?}",
                desc.name, desc.dtype
            ));
        }
        census.record(desc.dtype)?;
    }
    if census != Qwen4ExpDtypeCensus::UD_Q3_K_XL {
        return invalid(format!(
            "UD-Q3_K_XL dtype census mismatch: expected {:?}, got {census:?}",
            Qwen4ExpDtypeCensus::UD_Q3_K_XL
        ));
    }
    Ok(census)
}

fn expected_ud_q3_k_xl_dtype(name: &str) -> Option<GgmlType> {
    match name {
        "token_embd.weight" => return Some(GgmlType::Q8_0),
        "output.weight" => return Some(GgmlType::Q6_K),
        "output_hc_norm.weight" => return Some(GgmlType::F32),
        "output_hc_down.weight" | "output_hc_up.weight" => return Some(GgmlType::Q8_0),
        "per_layer_token_embd.weight" => return Some(GgmlType::IQ4_NL),
        _ => {}
    }

    let (layer, suffix) = name.strip_prefix("blk.")?.split_once('.')?;
    let layer = layer.parse::<u32>().ok()?;
    if layer >= 48 {
        return None;
    }
    match suffix {
        "hc_attn_norm.weight"
        | "hc_attn_inject.weight"
        | "hc_ffn_norm.weight"
        | "hc_ffn_inject.weight" => Some(GgmlType::F32),
        "hc_attn_down.weight" | "hc_attn_up.weight" | "hc_ffn_down.weight" | "hc_ffn_up.weight" => {
            Some(GgmlType::Q8_0)
        }
        "attn_qkv.weight" | "attn_gate.weight" | "ssm_out.weight" => Some(GgmlType::Q8_0),
        "ssm_beta.weight" | "ssm_alpha.weight" | "ssm_a" | "ssm_dt.bias" | "ssm_conv1d.weight"
        | "ssm_norm.weight" => Some(GgmlType::F32),
        "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_output.weight" => {
            Some(GgmlType::Q8_0)
        }
        "attn_q_norm.weight"
        | "attn_k_norm.weight"
        | "indexer.q_norm.weight"
        | "indexer.k_norm.weight" => Some(GgmlType::F32),
        "indexer.q_proj.weight" | "indexer.k_proj.weight" => Some(GgmlType::BF16),
        "ffn_gate_inp.weight" | "ffn_gate_inp_shexp.weight" => Some(GgmlType::F32),
        "ffn_gate_exps.weight" | "ffn_up_exps.weight" if layer == 2 => Some(GgmlType::IQ4_XS),
        "ffn_gate_exps.weight" | "ffn_up_exps.weight" => Some(GgmlType::IQ3_XXS),
        "ffn_down_exps.weight" if matches!(layer, 2 | 4 | 30 | 46 | 47) => Some(GgmlType::Q8_0),
        "ffn_down_exps.weight" => Some(GgmlType::IQ4_NL),
        "ffn_gate_shexp.weight"
        | "ffn_up_shexp.weight"
        | "ffn_down_shexp.weight"
        | "ple_key.weight"
        | "ple_value.weight" => Some(GgmlType::Q8_0),
        "ple_norm_key.weight"
        | "ple_norm_query.weight"
        | "ple_norm_conv.weight"
        | "ple_conv1d.weight" => Some(GgmlType::F32),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NativeRole {
    Dense,
    Embedding,
    ExpertGateUp,
    ExpertDown,
    SharedGateUp,
    SharedDown,
    F32Auxiliary,
    Fixed(GgmlType),
}

fn native_role(name: &str) -> Option<NativeRole> {
    // Reuse the closed name vocabulary, never infer a role from an arbitrary suffix.
    let vocabulary_name =
        if let Some((layer, suffix)) = name.strip_prefix("blk.").and_then(|s| s.split_once('.')) {
            layer.parse::<u32>().ok()?;
            format!("blk.0.{suffix}")
        } else {
            name.to_string()
        };
    let existing = expected_ud_q3_k_xl_dtype(&vocabulary_name)?;
    match name {
        "token_embd.weight" => return Some(NativeRole::Embedding),
        "output.weight" | "output_hc_down.weight" | "output_hc_up.weight" => {
            return Some(NativeRole::Dense);
        }
        "output_hc_norm.weight" | "per_layer_token_embd.weight" => {
            return Some(NativeRole::Fixed(existing));
        }
        _ => {}
    }
    let (_, suffix) = name.strip_prefix("blk.")?.split_once('.')?;
    Some(match suffix {
        "ffn_gate_inp.weight"
        | "ffn_gate_inp_shexp.weight"
        | "hc_attn_inject.weight"
        | "hc_ffn_inject.weight"
        | "ssm_alpha.weight"
        | "ssm_beta.weight"
        | "ple_conv1d.weight" => NativeRole::F32Auxiliary,
        "ffn_gate_exps.weight" | "ffn_up_exps.weight" => NativeRole::ExpertGateUp,
        "ffn_down_exps.weight" => NativeRole::ExpertDown,
        "ffn_gate_shexp.weight" | "ffn_up_shexp.weight" => NativeRole::SharedGateUp,
        "ffn_down_shexp.weight" => NativeRole::SharedDown,
        "hc_attn_down.weight"
        | "hc_attn_up.weight"
        | "hc_ffn_down.weight"
        | "hc_ffn_up.weight"
        | "attn_qkv.weight"
        | "attn_gate.weight"
        | "ssm_out.weight"
        | "attn_q.weight"
        | "attn_k.weight"
        | "attn_v.weight"
        | "attn_output.weight"
        | "ple_key.weight"
        | "ple_value.weight" => NativeRole::Dense,
        _ => NativeRole::Fixed(existing),
    })
}

fn native_dtype_allowed(role: NativeRole, dtype: GgmlType) -> bool {
    use GgmlType::*;
    match role {
        NativeRole::Dense => matches!(
            dtype,
            F32 | BF16 | Q8_0 | Q4_K | Q5_K | Q6_K | IQ4_XS | IQ4_NL
        ),
        NativeRole::Embedding => crate::qwen4exp_metal::TOKEN_EMBEDDING_DTYPES.contains(&dtype),
        NativeRole::ExpertGateUp => crate::qwen4exp_moe::ROUTED_GATE_UP_DTYPES.contains(&dtype),
        NativeRole::ExpertDown => crate::qwen4exp_moe::ROUTED_DOWN_DTYPES.contains(&dtype),
        NativeRole::SharedGateUp => crate::qwen4exp_moe::SHARED_GATE_UP_DTYPES.contains(&dtype),
        NativeRole::SharedDown => crate::qwen4exp_moe::SHARED_DOWN_DTYPES.contains(&dtype),
        NativeRole::F32Auxiliary => matches!(dtype, F32 | BF16 | F16),
        NativeRole::Fixed(expected) => dtype == expected,
    }
}

pub(crate) fn validate_native_dtypes(
    tensors: &[TensorDesc],
) -> Result<Qwen4ExpDtypeCensus, Qwen4ExpResidencyError> {
    let mut census = Qwen4ExpDtypeCensus::default();
    for desc in tensors {
        let role = native_role(&desc.name).ok_or_else(|| {
            Qwen4ExpResidencyError::Invalid(format!(
                "tensor {:?} has no native dtype role",
                desc.name
            ))
        })?;
        if !native_dtype_allowed(role, desc.dtype) && !quantized_auxiliary(desc) {
            return invalid(format!(
                "tensor {:?} cannot use {:?} for native role {role:?}",
                desc.name, desc.dtype
            ));
        }
        census.record(desc.dtype)?;
        if let Some(prefix) = desc.name.strip_suffix(".ffn_gate_exps.weight") {
            let up_name = format!("{prefix}.ffn_up_exps.weight");
            if !tensors
                .iter()
                .any(|up| up.name == up_name && up.dtype == desc.dtype)
            {
                return invalid(format!(
                    "native expert gate/up banks must have matching dtypes: {:?}",
                    desc.name
                ));
            }
        }
    }
    Ok(census)
}

// Merged HC down/inject and SSM beta/alpha matrices have one dtype. Their
// auxiliary views must reach the existing kernels as F32; retain and price
// the immutable quantized sources as well as the normalized destinations.
fn quantized_auxiliary(desc: &TensorDesc) -> bool {
    (desc.name.ends_with(".hc_attn_inject.weight")
        || desc.name.ends_with(".hc_ffn_inject.weight")
        || desc.name.ends_with(".ssm_beta.weight")
        || desc.name.ends_with(".ssm_alpha.weight"))
        && desc.dtype != GgmlType::F32
        && native_dtype_allowed(NativeRole::Dense, desc.dtype)
}

/// Describe the owned destination without changing the immutable source fingerprint.
fn normalized_descriptor(desc: &TensorDesc) -> Result<Option<TensorDesc>, Qwen4ExpResidencyError> {
    if !quantized_auxiliary(desc)
        && (native_role(&desc.name) != Some(NativeRole::F32Auxiliary)
            || !matches!(desc.dtype, GgmlType::BF16 | GgmlType::F16))
    {
        return Ok(None);
    }
    let elements = desc
        .checked_n_elements()
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            Qwen4ExpResidencyError::Invalid(format!(
                "invalid normalization shape for {:?}",
                desc.name
            ))
        })?;
    let (block, bytes) = desc
        .dtype
        .storage_layout()
        .ok_or_else(|| Qwen4ExpResidencyError::Invalid("unknown normalization storage".into()))?;
    if desc
        .shape
        .first()
        .is_none_or(|width| !width.is_multiple_of(block))
        || elements
            .checked_div(block)
            .and_then(|n| n.checked_mul(bytes))
            != Some(desc.n_bytes)
    {
        return invalid(format!(
            "normalization source byte count differs from shape for {:?}",
            desc.name
        ));
    }
    let n_bytes = elements.checked_mul(4).ok_or_else(|| {
        Qwen4ExpResidencyError::Invalid("normalized F32 byte count overflow".into())
    })?;
    let mut output = desc.clone();
    output.dtype = GgmlType::F32;
    output.n_bytes = n_bytes;
    output.data_offset = 0;
    Ok(Some(output))
}

fn normalization_descriptors(
    tensors: &[TensorDesc],
) -> Result<Vec<TensorDesc>, Qwen4ExpResidencyError> {
    tensors
        .iter()
        .filter_map(|desc| normalized_descriptor(desc).transpose())
        .collect()
}

fn initialize_normalized_auxiliary(
    desc: &TensorDesc,
    source: &[u8],
    output: &mut [std::mem::MaybeUninit<f32>],
) -> Result<(), Qwen4ExpResidencyError> {
    if matches!(desc.dtype, GgmlType::BF16 | GgmlType::F16) {
        initialize_f32_auxiliary(desc.dtype, source, output)
    } else {
        crate::codec::dequant_to_f32_into(desc, source, output)
            .map_err(|error| Qwen4ExpResidencyError::Invalid(error.to_string()))
    }
}

/// Validate all spans before initializing even one destination element.
fn initialize_f32_auxiliary(
    dtype: GgmlType,
    source: &[u8],
    output: &mut [std::mem::MaybeUninit<f32>],
) -> Result<(), Qwen4ExpResidencyError> {
    if !matches!(dtype, GgmlType::BF16 | GgmlType::F16)
        || output.len().checked_mul(2) != Some(source.len())
    {
        return invalid("invalid auxiliary normalization dtype or byte span");
    }
    for (bytes, destination) in source.as_chunks::<2>().0.iter().zip(output) {
        let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
        destination.write(match dtype {
            GgmlType::BF16 => f32::from_bits(u32::from(bits) << 16),
            GgmlType::F16 => half::f16::from_bits(bits).to_f32(),
            _ => unreachable!(),
        });
    }
    Ok(())
}

fn validate_retained_policy(plan: &RetainedStoragePlan) -> Result<(), Qwen4ExpResidencyError> {
    for entry in &plan.entries {
        match entry.disposition {
            RetainedStorageDisposition::View { .. } => {}
            RetainedStorageDisposition::CopyFallback {
                reason: RetainedStorageFallback::FinalPartialPage,
            } => {}
            RetainedStorageDisposition::CopyFallback { reason } => {
                return invalid(format!(
                    "tensor {:?} requires disallowed {reason:?} copy fallback",
                    entry.name
                ));
            }
            RetainedStorageDisposition::Alias {
                source_request_index,
            } => {
                return invalid(format!(
                    "tensor {:?} unexpectedly aliases request {source_request_index}",
                    entry.name
                ));
            }
        }
    }
    Ok(())
}

fn price_shared_buffer(
    ctx: &MetalContext,
    logical_bytes: u64,
    name: &str,
) -> Result<u64, Qwen4ExpResidencyError> {
    ctx.price_shared_buffer_upper(logical_bytes)
        .map(|priced| priced.priced_upper_bytes)
        .map_err(|error| {
            Qwen4ExpResidencyError::Invalid(format!("planned Metal buffer {name:?} {error}"))
        })
}

fn build_weight_memory_plan(
    ctx: &MetalContext,
    retained: &RetainedStoragePlan,
    report: &Qwen4ExpMetalWeightPlanReport,
) -> Result<Qwen4ExpMetalWeightMemoryPlan, Qwen4ExpResidencyError> {
    build_weight_memory_plan_with_pricer(retained, report, |bytes, name| {
        price_shared_buffer(ctx, bytes, name)
    })
}

fn build_weight_memory_plan_with_pricer(
    retained: &RetainedStoragePlan,
    report: &Qwen4ExpMetalWeightPlanReport,
    mut price: impl FnMut(u64, &str) -> Result<u64, Qwen4ExpResidencyError>,
) -> Result<Qwen4ExpMetalWeightMemoryPlan, Qwen4ExpResidencyError> {
    let mut buffer_count = 0_usize;
    let mut logical_bytes = 0_u64;
    let mut priced_upper_bytes = 0_u64;
    for (index, window) in retained.windows.iter().enumerate() {
        let logical = u64::try_from(window.length).map_err(|_| {
            Qwen4ExpResidencyError::Invalid("retained window length exceeds u64".into())
        })?;
        let priced = price(logical, &format!("weight_window[{index}]"))?;
        buffer_count = buffer_count.checked_add(1).ok_or_else(|| {
            Qwen4ExpResidencyError::Invalid("weight buffer count overflow".into())
        })?;
        logical_bytes = logical_bytes.checked_add(logical).ok_or_else(|| {
            Qwen4ExpResidencyError::Invalid("logical weight byte count overflow".into())
        })?;
        priced_upper_bytes = priced_upper_bytes.checked_add(priced).ok_or_else(|| {
            Qwen4ExpResidencyError::Invalid("priced weight byte count overflow".into())
        })?;
    }
    for entry in &retained.entries {
        if matches!(
            entry.disposition,
            RetainedStorageDisposition::CopyFallback { .. }
        ) {
            let priced = price(entry.n_bytes, &entry.name)?;
            buffer_count = buffer_count.checked_add(1).ok_or_else(|| {
                Qwen4ExpResidencyError::Invalid("weight buffer count overflow".into())
            })?;
            logical_bytes = logical_bytes.checked_add(entry.n_bytes).ok_or_else(|| {
                Qwen4ExpResidencyError::Invalid("logical fallback byte count overflow".into())
            })?;
            priced_upper_bytes = priced_upper_bytes.checked_add(priced).ok_or_else(|| {
                Qwen4ExpResidencyError::Invalid("priced fallback byte count overflow".into())
            })?;
        }
    }

    buffer_count = buffer_count
        .checked_add(report.normalized_buffer_count)
        .and_then(|n| n.checked_add(report.repacked_buffer_count))
        .ok_or_else(|| {
            Qwen4ExpResidencyError::Invalid("normalized buffer count overflow".into())
        })?;
    logical_bytes = checked_sum(
        [
            logical_bytes,
            report.normalized_bytes,
            report.repacked_bytes,
        ],
        "logical weight bytes",
    )?;
    priced_upper_bytes = checked_sum(
        [
            priced_upper_bytes,
            report.normalized_priced_upper_bytes,
            report.repacked_priced_upper_bytes,
        ],
        "priced weight bytes",
    )?;
    let expected_buffers = report
        .planned_window_count
        .checked_add(report.fallback_count)
        .and_then(|n| n.checked_add(report.normalized_buffer_count))
        .and_then(|n| n.checked_add(report.repacked_buffer_count))
        .ok_or_else(|| Qwen4ExpResidencyError::Invalid("report buffer count overflow".into()))?;
    let expected_logical = report
        .planned_window_bytes
        .checked_add(report.fallback_bytes)
        .and_then(|n| n.checked_add(report.normalized_bytes))
        .and_then(|n| n.checked_add(report.repacked_bytes))
        .ok_or_else(|| Qwen4ExpResidencyError::Invalid("report weight bytes overflow".into()))?;
    if buffer_count != expected_buffers || logical_bytes != expected_logical {
        return invalid(format!(
            "weight memory plan differs from report: buffers={buffer_count}/{expected_buffers} logical={logical_bytes}/{expected_logical}"
        ));
    }
    if priced_upper_bytes < logical_bytes {
        return invalid("priced Metal weight bytes are below logical bytes");
    }
    Ok(Qwen4ExpMetalWeightMemoryPlan {
        buffer_count,
        logical_bytes,
        priced_upper_bytes,
    })
}

type RealizedQwen4ExpStorage = (
    Vec<MetalGgufBacking>,
    BTreeMap<String, MetalTensor>,
    Vec<MetalTensor>,
);

fn realize_retained(
    ctx: &MetalContext,
    gguf: &GgufFile,
    plan: &RetainedStoragePlan,
) -> Result<RealizedQwen4ExpStorage, Qwen4ExpResidencyError> {
    let model = Qwen4ExpModel::from_gguf(gguf)?;
    let descriptors = model.residency_sources();
    let (windows, realized) = realize_retained_storage_views(
        ctx,
        gguf,
        plan,
        &descriptors,
        QWEN4EXP_GGUF_BINDING_ALIGNMENT,
        Qwen4ExpResidencyError::Invalid,
        |ctx, gguf, desc, reason| {
            if reason != RetainedStorageFallback::FinalPartialPage {
                return invalid(format!(
                    "disallowed {reason:?} fallback reached realization for {:?}",
                    desc.name
                ));
            }
            Ok(MetalTensor::copied_gguf_weight(
                ctx,
                desc,
                gguf.try_slice(desc)?,
            )?)
        },
    )?;
    let mut tensors = BTreeMap::new();
    let mut normalization_sources = Vec::new();
    for (desc, tensor) in descriptors.into_iter().zip(realized) {
        let tensor = if let Some(normalized) = normalized_descriptor(desc)? {
            let n_bytes = usize::try_from(normalized.n_bytes).map_err(|_| {
                Qwen4ExpResidencyError::Invalid("normalized size exceeds usize".into())
            })?;
            let source = gguf.try_slice(desc)?;
            let buffer = ctx.buffer_uninit(n_bytes)?;
            // SAFETY: this fresh shared buffer is private to the allocation transaction,
            // contains n_bytes writable bytes aligned for f32, and has not been published.
            // The initializer writes every element before the read-only weight is exposed.
            let output = unsafe {
                std::slice::from_raw_parts_mut(
                    buffer
                        .contents()
                        .as_ptr()
                        .cast::<std::mem::MaybeUninit<f32>>(),
                    n_bytes / size_of::<f32>(),
                )
            };
            initialize_normalized_auxiliary(desc, source, output)?;
            let converted = MetalTensor::owned_weight_view(
                buffer,
                0,
                normalized.shape.clone(),
                normalized.dtype,
                QWEN4EXP_GGUF_BINDING_ALIGNMENT,
            )?;
            validate_realized_tensor(
                &normalized,
                &converted,
                MetalTensorProvenance::OwnedWeightReadOnly,
            )?;
            normalization_sources.push(tensor);
            converted
        } else {
            tensor
        };
        if tensors.insert(desc.name.clone(), tensor).is_some() {
            return invalid(format!("duplicate realized tensor {:?}", desc.name));
        }
    }
    for repack in &model.repacks {
        let source = gguf.try_slice(&repack.source)?;
        for (bank, desc) in repack.targets.iter().enumerate() {
            let n_bytes = usize::try_from(desc.n_bytes).map_err(|_| {
                Qwen4ExpResidencyError::Invalid("repacked size exceeds usize".into())
            })?;
            let buffer = ctx.buffer_uninit(n_bytes)?;
            // SAFETY: the fresh private buffer has n_bytes writable bytes; copy_bank
            // validates all spans before initializing every output byte.
            let output = unsafe {
                std::slice::from_raw_parts_mut(
                    buffer
                        .contents()
                        .as_ptr()
                        .cast::<std::mem::MaybeUninit<u8>>(),
                    n_bytes,
                )
            };
            repack.copy_bank(bank, source, output)?;
            let tensor = MetalTensor::owned_weight_view(
                buffer,
                0,
                desc.shape.clone(),
                desc.dtype,
                QWEN4EXP_GGUF_BINDING_ALIGNMENT,
            )?;
            validate_realized_tensor(desc, &tensor, MetalTensorProvenance::OwnedWeightReadOnly)?;
            if tensors.insert(desc.name.clone(), tensor).is_some() {
                return invalid("duplicate repacked bank");
            }
        }
    }
    Ok((windows, tensors, normalization_sources))
}

fn validate_realized_tensor(
    desc: &TensorDesc,
    tensor: &MetalTensor,
    expected_provenance: MetalTensorProvenance,
) -> Result<(), Qwen4ExpResidencyError> {
    if tensor.shape != desc.shape
        || tensor.dtype != desc.dtype
        || tensor.n_bytes() != desc.n_bytes
        || tensor.provenance() != expected_provenance
        || tensor.is_writable()
    {
        return invalid(format!(
            "realized tensor metadata drift for {:?}",
            desc.name
        ));
    }
    let end = tensor.offset.checked_add(desc.n_bytes).ok_or_else(|| {
        Qwen4ExpResidencyError::Invalid(format!(
            "realized tensor {:?} buffer range overflow",
            desc.name
        ))
    })?;
    if end > tensor.buffer.length() as u64 {
        return invalid(format!(
            "realized tensor {:?} ends at {end}, beyond buffer length {}",
            desc.name,
            tensor.buffer.length()
        ));
    }
    Ok(())
}

fn validate_realized_weights(
    gguf: &GgufFile,
    tensors: &BTreeMap<String, MetalTensor>,
) -> Result<(), Qwen4ExpResidencyError> {
    let model = Qwen4ExpModel::from_gguf(gguf)?;
    if tensors.len() != model.tensors.len() - usize::from(model.ple_embedding.is_some())
        || tensors.contains_key("per_layer_token_embd.weight")
    {
        return invalid("realized map differs from the bound non-PLE inventory");
    }
    for desc in model
        .tensors
        .iter()
        .filter(|desc| desc.name != "per_layer_token_embd.weight")
    {
        let tensor = tensors.get(&desc.name).ok_or_else(|| {
            Qwen4ExpResidencyError::Invalid(format!(
                "realized map is missing tensor {:?}",
                desc.name
            ))
        })?;
        if !matches!(
            tensor.provenance(),
            MetalTensorProvenance::RetainedGgufReadOnly
                | MetalTensorProvenance::OwnedWeightReadOnly
        ) {
            return invalid(format!(
                "realized tensor {:?} is not read-only by provenance",
                desc.name
            ));
        }
        let normalized = normalized_descriptor(desc)?;
        let expected = normalized.as_ref().unwrap_or(desc);
        let provenance = if normalized.is_some() {
            MetalTensorProvenance::OwnedWeightReadOnly
        } else {
            tensor.provenance()
        };
        validate_realized_tensor(expected, tensor, provenance)?;
    }
    Ok(())
}

// Coalesced windows can bridge an unrequested tensor. Remove its complete
// pages as well as its descriptor; only shared boundary pages may remain.
fn exclude_nonresident_pages(
    plan: &mut RetainedStoragePlan,
    excluded: &[&TensorDesc],
) -> Result<(), Qwen4ExpResidencyError> {
    let page = plan.page_size as u64;
    for desc in excluded {
        let start = desc
            .data_offset
            .checked_add(page - 1)
            .map(|n| n / page * page)
            .ok_or_else(|| {
                Qwen4ExpResidencyError::Invalid("excluded page start overflow".into())
            })?;
        let end = desc
            .data_offset
            .checked_add(desc.n_bytes)
            .map(|n| n / page * page)
            .ok_or_else(|| Qwen4ExpResidencyError::Invalid("excluded page end overflow".into()))?;
        if start >= end {
            continue;
        }
        let mut windows = Vec::new();
        for window in std::mem::take(&mut plan.windows) {
            let window_end = window
                .mmap_offset
                .checked_add(window.length as u64)
                .ok_or_else(|| Qwen4ExpResidencyError::Invalid("window end overflow".into()))?;
            if window.shard_idx != desc.shard_idx
                || window_end <= start
                || window.mmap_offset >= end
            {
                windows.push(window);
                continue;
            }
            if window.mmap_offset < start {
                windows.push(RetainedStorageWindow {
                    length: (start - window.mmap_offset) as usize,
                    ..window.clone()
                });
            }
            if window_end > end {
                windows.push(RetainedStorageWindow {
                    mmap_offset: end,
                    length: (window_end - end) as usize,
                    ..window
                });
            }
        }
        plan.windows = windows;
    }
    for entry in &mut plan.entries {
        if !matches!(entry.disposition, RetainedStorageDisposition::View { .. }) {
            continue;
        }
        let entry_end = entry
            .data_offset
            .checked_add(entry.n_bytes)
            .ok_or_else(|| Qwen4ExpResidencyError::Invalid("view end overflow".into()))?;
        let index = plan
            .windows
            .iter()
            .position(|window| {
                window.shard_idx == entry.shard_idx
                    && window.mmap_offset <= entry.data_offset
                    && window.mmap_offset + window.length as u64 >= entry_end
            })
            .ok_or_else(|| {
                Qwen4ExpResidencyError::Invalid(format!(
                    "resident view {:?} overlaps excluded pages",
                    entry.name
                ))
            })?;
        entry.disposition = RetainedStorageDisposition::View {
            window_index: index,
            buffer_offset: entry.data_offset - plan.windows[index].mmap_offset,
        };
    }
    Ok(())
}

fn validate_ple_window_isolation(
    windows: &[RetainedStorageWindow],
    ple: &TensorDesc,
    page_size: usize,
) -> Result<u64, Qwen4ExpResidencyError> {
    let ple_end = ple
        .data_offset
        .checked_add(ple.n_bytes)
        .ok_or_else(|| Qwen4ExpResidencyError::Invalid("PLE source range overflow".into()))?;
    let mut total = 0_u64;
    for (index, window) in windows.iter().enumerate() {
        if window.shard_idx != ple.shard_idx {
            continue;
        }
        let window_len = u64::try_from(window.length).map_err(|_| {
            Qwen4ExpResidencyError::Invalid(format!(
                "retained window {index} length does not fit u64"
            ))
        })?;
        let window_end = window.mmap_offset.checked_add(window_len).ok_or_else(|| {
            Qwen4ExpResidencyError::Invalid(format!(
                "retained window {index} source range overflow"
            ))
        })?;
        let overlap = window_end
            .min(ple_end)
            .saturating_sub(window.mmap_offset.max(ple.data_offset));
        if overlap >= page_size as u64 {
            return invalid(format!(
                "retained window {index} crosses {overlap} PLE bytes instead of stopping at its page boundary"
            ));
        }
        total = total.checked_add(overlap).ok_or_else(|| {
            Qwen4ExpResidencyError::Invalid("PLE boundary overlap accounting overflow".into())
        })?;
    }
    Ok(total)
}

fn report_for_plan(
    inventory: &[TensorDesc],
    plan: &RetainedStoragePlan,
    ple: &TensorDesc,
    ple_boundary_overlap_bytes: u64,
    device_max_buffer_length: usize,
    dtype_census: Qwen4ExpDtypeCensus,
) -> Result<Qwen4ExpMetalWeightPlanReport, Qwen4ExpResidencyError> {
    let source_bytes = checked_sum(
        inventory.iter().map(|desc| desc.n_bytes),
        "source byte count",
    )?;
    let metal_source_bytes = checked_sum(
        plan.entries.iter().map(|entry| entry.n_bytes),
        "Metal source byte count",
    )?;
    if source_bytes.checked_sub(ple.n_bytes) != Some(metal_source_bytes) {
        return invalid("non-PLE source byte accounting differs from retained plan");
    }
    let planned_window_bytes = checked_sum(
        plan.windows.iter().map(|window| window.length as u64),
        "planned window byte count",
    )?;
    let view_count = plan
        .entries
        .iter()
        .filter(|entry| matches!(entry.disposition, RetainedStorageDisposition::View { .. }))
        .count();
    let fallback_count = plan
        .entries
        .iter()
        .filter(|entry| {
            matches!(
                entry.disposition,
                RetainedStorageDisposition::CopyFallback { .. }
            )
        })
        .count();

    Ok(Qwen4ExpMetalWeightPlanReport {
        source_tensor_count: inventory.len(),
        metal_tensor_count: plan.entries.len(),
        cpu_ple_tensor_count: 1,
        source_bytes,
        metal_source_bytes,
        cpu_ple_source_bytes: ple.n_bytes,
        planned_window_count: plan.windows.len(),
        planned_window_bytes,
        view_count,
        fallback_count,
        fallback_bytes: plan.unique_fallback_bytes,
        normalized_buffer_count: 0,
        normalized_bytes: 0,
        normalized_priced_upper_bytes: 0,
        repacked_buffer_count: 0,
        repacked_bytes: 0,
        repacked_priced_upper_bytes: 0,
        repacked_source_bytes: 0,
        physical_source_tensor_count: inventory.len(),
        ignored_mtp_tensor_count: 0,
        ple_boundary_overlap_bytes,
        page_size: plan.page_size,
        device_max_buffer_length,
        planning_max_buffer_length: plan.max_buffer_length,
        dtype_census,
    })
}

fn checked_sum(
    values: impl IntoIterator<Item = u64>,
    label: &str,
) -> Result<u64, Qwen4ExpResidencyError> {
    values.into_iter().try_fold(0_u64, |total, value| {
        total
            .checked_add(value)
            .ok_or_else(|| Qwen4ExpResidencyError::Invalid(format!("{label} overflow")))
    })
}

fn invalid<T>(detail: impl Into<String>) -> Result<T, Qwen4ExpResidencyError> {
    Err(Qwen4ExpResidencyError::Invalid(detail.into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn release_tensor_names() -> Vec<String> {
        let mut names = vec![
            "token_embd.weight".into(),
            "output.weight".into(),
            "output_hc_norm.weight".into(),
            "output_hc_down.weight".into(),
            "output_hc_up.weight".into(),
            "per_layer_token_embd.weight".into(),
        ];
        for layer in 0..48 {
            for role in ["attn", "ffn"] {
                for parameter in ["norm", "down", "up", "inject"] {
                    names.push(format!("blk.{layer}.hc_{role}_{parameter}.weight"));
                }
            }
            if layer % 4 == 3 {
                for suffix in [
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "attn_output.weight",
                    "attn_q_norm.weight",
                    "attn_k_norm.weight",
                    "indexer.q_proj.weight",
                    "indexer.k_proj.weight",
                    "indexer.q_norm.weight",
                    "indexer.k_norm.weight",
                ] {
                    names.push(format!("blk.{layer}.{suffix}"));
                }
            } else {
                for suffix in [
                    "attn_qkv.weight",
                    "attn_gate.weight",
                    "ssm_beta.weight",
                    "ssm_alpha.weight",
                    "ssm_a",
                    "ssm_dt.bias",
                    "ssm_conv1d.weight",
                    "ssm_norm.weight",
                    "ssm_out.weight",
                ] {
                    names.push(format!("blk.{layer}.{suffix}"));
                }
            }
            for suffix in [
                "ffn_gate_inp.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
                "ffn_gate_inp_shexp.weight",
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
            ] {
                names.push(format!("blk.{layer}.{suffix}"));
            }
            if layer == 1 {
                for suffix in [
                    "ple_key.weight",
                    "ple_value.weight",
                    "ple_norm_key.weight",
                    "ple_norm_query.weight",
                    "ple_norm_conv.weight",
                    "ple_conv1d.weight",
                ] {
                    names.push(format!("blk.{layer}.{suffix}"));
                }
            }
        }
        names
    }

    fn auxiliary(name: &str, dtype: GgmlType) -> TensorDesc {
        TensorDesc {
            name: name.into(),
            shape: vec![2],
            dtype,
            shard_idx: 0,
            data_offset: 32,
            n_bytes: 4,
        }
    }

    #[test]
    fn alternate_native_inventory_has_no_release_layer_ceiling_and_prices_merged_inject() {
        let mut c = Qwen4ExpConfig::flash_next_reference();
        c.layer_count = 52;
        c.compress_ratios = (0..52).map(|i| if i % 4 == 3 { 4 } else { 0 }).collect();
        let source: Vec<_> = crate::qwen4exp_loader::expected_tensor_inventory(&c)
            .unwrap()
            .into_iter()
            .map(|(name, shape)| {
                let dtype = expected_ud_q3_k_xl_dtype(&name).unwrap_or_else(|| {
                    expected_ud_q3_k_xl_dtype(
                        &name
                            .replacen("blk.48.", "blk.0.", 1)
                            .replacen("blk.49.", "blk.1.", 1)
                            .replacen("blk.50.", "blk.2.", 1)
                            .replacen("blk.51.", "blk.3.", 1),
                    )
                    .unwrap()
                });
                let (block, bytes) = dtype.storage_layout().unwrap();
                let n_bytes = shape.iter().product::<u64>() / block * bytes;
                TensorDesc {
                    name,
                    shape,
                    dtype,
                    shard_idx: 0,
                    data_offset: 0,
                    n_bytes,
                }
            })
            .collect();
        assert_eq!(
            validate_native_dtypes(&source).unwrap().total(),
            source.len()
        );
        let mut inject = TensorDesc {
            name: "blk.51.hc_attn_inject.weight".into(),
            shape: vec![256, 4],
            dtype: GgmlType::Q8_0,
            shard_idx: 0,
            data_offset: 0,
            n_bytes: 1088,
        };
        let normalized = normalized_descriptor(&inject).unwrap().unwrap();
        assert_eq!(normalized.n_bytes, 4096);
        assert_eq!(normalized.dtype, GgmlType::F32);
        assert!(validate_native_dtypes(&[inject.clone()]).is_ok());
        // Every Q8 block stores an exactly representable scale and signed bytes.
        let mut bytes = vec![0u8; inject.n_bytes as usize];
        for block in bytes.chunks_exact_mut(34) {
            block[..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
            for (i, value) in block[2..].iter_mut().enumerate() {
                *value = (i as i8 - 16) as u8;
            }
        }
        let decoded = crate::codec::dequant_to_f32(&inject, &bytes).unwrap();
        for (i, value) in decoded.iter().enumerate() {
            assert_eq!(*value, (i % 32) as f32 * 0.5 - 8.0);
        }
        inject.n_bytes -= 1;
        assert!(normalized_descriptor(&inject).is_err());
    }

    fn quantized_inventory(config: &Qwen4ExpConfig) -> Vec<TensorDesc> {
        let mut offset = 0_u64;
        crate::qwen4exp_loader::expected_tensor_inventory(config)
            .unwrap()
            .into_iter()
            .map(|(name, shape)| {
                let dtype = expected_ud_q3_k_xl_dtype(&name).unwrap();
                let (block, bytes) = dtype.storage_layout().unwrap();
                assert!(
                    shape[0].is_multiple_of(block),
                    "{name} row width {} is not aligned to {block}",
                    shape[0]
                );
                offset = offset.next_multiple_of(32);
                let n_bytes = shape.iter().product::<u64>() / block * bytes;
                let desc = TensorDesc {
                    name,
                    shape,
                    dtype,
                    shard_idx: 0,
                    data_offset: offset,
                    n_bytes,
                };
                offset += n_bytes;
                desc
            })
            .collect()
    }

    #[test]
    fn repack_and_mtp_pages_cannot_hide_inside_coalesced_windows() {
        let page = 4096u64;
        let weight = |name: &str, offset| TensorDesc {
            name: name.into(),
            shape: vec![1024],
            dtype: GgmlType::F32,
            shard_idx: 0,
            data_offset: offset,
            n_bytes: page,
        };
        let a = weight("a", page);
        let b = weight("b", page * 100);
        let mut plan = plan_retained_storage(
            &[(page * 128) as usize],
            &[&a, &b],
            page as usize,
            (page * 128) as usize,
            32,
        )
        .unwrap();
        assert_eq!(
            plan.windows.len(),
            1,
            "the generic planner spans unrequested gaps"
        );
        let bank = TensorDesc {
            name: "merged-bank".into(),
            data_offset: page * 2 + 32,
            n_bytes: page * 96,
            ..a.clone()
        };
        exclude_nonresident_pages(&mut plan, &[&bank]).unwrap();
        assert_eq!(plan.windows.len(), 2);
        let overlap: u64 = plan
            .windows
            .iter()
            .map(|w| {
                (w.mmap_offset + w.length as u64)
                    .min(bank.data_offset + bank.n_bytes)
                    .saturating_sub(w.mmap_offset.max(bank.data_offset))
            })
            .sum();
        assert!(overlap < 2 * page);
        assert!(plan.windows.iter().all(|w| w.length as u64 <= 3 * page));
        for (i, desc) in [&a, &b].iter().enumerate() {
            assert!(
                matches!(plan.entries[i].disposition, RetainedStorageDisposition::View { window_index, buffer_offset }
                if plan.windows[window_index].mmap_offset + buffer_offset == desc.data_offset)
            );
        }
        assert!(exclude_nonresident_pages(&mut plan, &[&a]).is_err());
    }

    #[test]
    fn reference_quantized_inventory_is_canonical_and_plans_in_source_order() {
        let config = Qwen4ExpConfig::flash_next_reference();
        let source = quantized_inventory(&config);
        assert_eq!(source.len(), QWEN4EXP_RELEASE_TENSOR_COUNT);
        assert!(
            source
                .iter()
                .all(|desc| desc.data_offset.is_multiple_of(32))
        );
        assert!(validate_native_dtypes(&source).is_ok());

        let model =
            crate::qwen4exp_loader::Qwen4ExpModel::from_inventory(config.clone(), &source, 0)
                .unwrap();
        assert_eq!(model.tensors.len(), source.len());
        for (canonical, original) in model.tensors.iter().zip(&source) {
            assert_eq!(canonical.name, original.name);
            assert_eq!(canonical.shape, original.shape);
            assert_eq!(canonical.dtype, original.dtype);
            assert_eq!(canonical.data_offset, original.data_offset);
            assert_eq!(canonical.n_bytes, original.n_bytes);
        }
        let requests = model.residency_sources();
        assert_eq!(requests.len(), source.len() - 1);
        assert_eq!(
            requests.iter().map(|d| d.name.as_str()).collect::<Vec<_>>(),
            source
                .iter()
                .filter(|d| d.name != "per_layer_token_embd.weight")
                .map(|d| d.name.as_str())
                .collect::<Vec<_>>()
        );

        let shard_len = source
            .iter()
            .map(|d| d.data_offset + d.n_bytes)
            .max()
            .unwrap()
            + 4096;
        let mut plan = plan_retained_storage(
            &[shard_len as usize],
            &requests,
            4096,
            8 * 1024 * 1024 * 1024,
            32,
        )
        .unwrap();
        let original_plan = plan.clone();
        let ple = source
            .iter()
            .find(|d| d.name == "per_layer_token_embd.weight")
            .unwrap();
        exclude_nonresident_pages(&mut plan, &[ple]).unwrap();
        assert_eq!(
            plan, original_plan,
            "reference windows and planned views remain exact"
        );
        assert_eq!(plan.entries.len(), requests.len());
        for (entry, desc) in plan.entries.iter().zip(&requests) {
            assert_eq!(entry.name, desc.name);
            assert_eq!(entry.shard_idx, desc.shard_idx);
            assert_eq!(entry.data_offset, desc.data_offset);
            assert_eq!(entry.n_bytes, desc.n_bytes);
            assert!(matches!(
                entry.disposition,
                crate::metal::RetainedStorageDisposition::View { .. }
                    | crate::metal::RetainedStorageDisposition::CopyFallback { .. }
            ));
        }
    }

    #[test]
    fn native_roles_cover_release_and_match_dense_adapter() {
        for name in release_tensor_names() {
            let role = native_role(&name).unwrap();
            assert!(
                native_dtype_allowed(role, expected_ud_q3_k_xl_dtype(&name).unwrap()),
                "{name}"
            );
        }
        for raw in 0..=43 {
            let dtype = GgmlType::from_raw(raw);
            assert_eq!(
                native_dtype_allowed(NativeRole::Dense, dtype),
                crate::qwen4exp_metal::projection_dtype_supported(dtype)
            );
        }
        for name in ["blk.1.unknown.weight", "ffn_gate_inp.weight"] {
            assert_eq!(native_role(name), None);
        }
        // Layer bounds are checked against the artifact inventory, not a release constant.
        assert!(native_role("blk.48.ffn_gate_inp.weight").is_some());
        for name in [
            "blk.1.hc_attn_norm.weight",
            "blk.3.indexer.q_norm.weight",
            "blk.1.ssm_conv1d.weight",
        ] {
            assert!(!native_dtype_allowed(
                native_role(name).unwrap(),
                GgmlType::BF16
            ));
        }
        assert!(!native_dtype_allowed(
            native_role("blk.3.indexer.q_proj.weight").unwrap(),
            GgmlType::F32
        ));
        assert!(!native_dtype_allowed(NativeRole::Embedding, GgmlType::F32));
        assert!(!native_dtype_allowed(
            NativeRole::ExpertGateUp,
            GgmlType::Q2_0
        ));
        assert!(!native_dtype_allowed(
            NativeRole::ExpertDown,
            GgmlType::IQ3_S
        ));
    }

    #[test]
    fn normalization_is_limited_to_fixed_f32_auxiliaries() {
        for suffix in [
            "ffn_gate_inp",
            "ffn_gate_inp_shexp",
            "hc_attn_inject",
            "hc_ffn_inject",
            "ssm_alpha",
            "ssm_beta",
            "ple_conv1d",
        ] {
            let name = format!("blk.1.{suffix}.weight");
            for dtype in [GgmlType::BF16, GgmlType::F16] {
                let source = auxiliary(&name, dtype);
                let fingerprint = DescriptorFingerprint::from(&source);
                let normalized = normalized_descriptor(&source).unwrap().unwrap();
                assert!(fingerprint.matches(&source));
                assert_eq!(normalized.shape, source.shape);
                assert_eq!(normalized.dtype, GgmlType::F32);
                assert_eq!(normalized.n_bytes, 8);
                assert_eq!(normalized.data_offset, 0);
            }
            assert!(
                normalized_descriptor(&auxiliary(&name, GgmlType::F32))
                    .unwrap()
                    .is_none()
            );
        }
        for name in [
            "blk.1.hc_attn_down.weight",
            "blk.1.hc_ffn_up.weight",
            "output_hc_up.weight",
            "blk.1.ple_key.weight",
            "blk.1.ple_value.weight",
        ] {
            assert!(native_dtype_allowed(
                native_role(name).unwrap(),
                GgmlType::BF16
            ));
            assert!(
                normalized_descriptor(&auxiliary(name, GgmlType::BF16))
                    .unwrap()
                    .is_none()
            );
            assert!(!native_dtype_allowed(
                native_role(name).unwrap(),
                GgmlType::F16
            ));
        }
        let mut bad = auxiliary("blk.1.ssm_alpha.weight", GgmlType::BF16);
        bad.n_bytes = 3;
        assert!(normalized_descriptor(&bad).is_err());
        bad.shape = vec![u64::MAX, 2];
        assert!(normalized_descriptor(&bad).is_err());
        bad.shape = vec![1_u64 << 62];
        bad.n_bytes = 1_u64 << 63;
        assert!(normalized_descriptor(&bad).is_err());
    }

    #[test]
    fn merged_quantized_ssm_views_normalize_to_cpu_dequantization() {
        // v0.9.0 llama-quant assigns the default matrix type to
        // ssm_beta_alpha: Q4_K for Q4_K_M, Q8_0 for Q8_0 (2280f0fd1, #31028).
        for dtype in [GgmlType::Q4_K, GgmlType::Q8_0] {
            const WIDTH: usize = 256;
            const ROWS: usize = 4;
            let input: Vec<_> = (0..WIDTH * ROWS)
                .map(|i| ((i * 17 % 97) as f32 - 48.0) * 0.125)
                .collect();
            let (block, bytes) = dtype.storage_layout().unwrap();
            let mut source = vec![0u8; input.len() / block as usize * bytes as usize];
            // SAFETY: the codec is initialized and every row/output span is exact.
            unsafe {
                llama_cpp_sys_2::ggml_quantize_init(dtype as u32);
                assert_eq!(
                    llama_cpp_sys_2::ggml_quantize_chunk(
                        dtype as u32,
                        input.as_ptr(),
                        source.as_mut_ptr().cast(),
                        0,
                        ROWS as i64,
                        WIDTH as i64,
                        std::ptr::null()
                    ),
                    source.len()
                );
            }
            let merged = TensorDesc {
                name: "blk.0.ssm_beta_alpha.weight".into(),
                shape: vec![WIDTH as u64, ROWS as u64],
                dtype,
                shard_idx: 1,
                data_offset: 4096,
                n_bytes: source.len() as u64,
            };
            let expected = crate::codec::dequant_to_f32(&merged, &source).unwrap();
            for (bank, role) in ["beta", "alpha"].iter().enumerate() {
                let view = TensorDesc {
                    name: format!("blk.0.ssm_{role}.weight"),
                    shape: vec![WIDTH as u64, (ROWS / 2) as u64],
                    data_offset: 4096 + bank as u64 * merged.n_bytes / 2,
                    n_bytes: merged.n_bytes / 2,
                    ..merged.clone()
                };
                validate_native_dtypes(std::slice::from_ref(&view)).unwrap();
                let normalized = normalized_descriptor(&view).unwrap().unwrap();
                assert_eq!(normalized.dtype, GgmlType::F32);
                assert_eq!(normalized.n_bytes, (WIDTH * ROWS / 2 * 4) as u64);
                let start = bank * source.len() / 2;
                let mut output = vec![std::mem::MaybeUninit::new(f32::NAN); WIDTH * ROWS / 2];
                initialize_normalized_auxiliary(
                    &view,
                    &source[start..start + source.len() / 2],
                    &mut output,
                )
                .unwrap();
                let output: Vec<_> = output
                    .into_iter()
                    .map(|v| unsafe { v.assume_init() })
                    .collect();
                assert_eq!(
                    output,
                    &expected[bank * WIDTH * ROWS / 2..(bank + 1) * WIDTH * ROWS / 2]
                );
            }
        }
    }

    #[test]
    fn tied_q6_output_and_quantized_ssm_realization_keep_read_only_views() {
        let Some(ctx) = crate::test_fixtures::metal_context_or_skip() else {
            return;
        };
        let tiny = |c: &mut Qwen4ExpConfig| {
            c.layer_count = 4;
            c.hidden_size = 256;
            c.vocab_size = 32;
            c.hyper_connection.count = 2;
            c.hyper_connection.low_rank = 32;
            c.attention.query_heads = 4;
            c.attention.kv_heads = 1;
            c.gated_delta_net.key_heads = 1;
            c.gated_delta_net.value_heads = 2;
            c.gated_delta_net.inner_size = 256;
            c.moe.expert_count = 2;
            c.moe.experts_per_token = 1;
            c.moe.expert_intermediate_size = 32;
            c.moe.shared_expert_intermediate_size = 32;
            c.qsa.token_budget = 8;
            c.compress_ratios = vec![0, 0, 0, 4];
            let p = c.ple.as_mut().unwrap();
            p.token_vocab_size = 32;
            p.heads_per_ngram = 4;
            p.embedding_head_dim = 32;
            p.eos_token_id = 1;
            p.image_token_id = Some(2);
            p.head_vocab_sizes = vec![8; 8];
            p.head_offsets = (0..8).map(|i| i * 8).collect();
        };
        let mut config = Qwen4ExpConfig::flash_next_reference();
        tiny(&mut config);
        config.validate_artifact().unwrap();
        let mut offset = 0u64;
        let source: Vec<_> = crate::qwen4exp_loader::expected_tensor_inventory(&config)
            .unwrap()
            .into_iter()
            .filter(|(name, _)| name != "output.weight")
            .map(|(name, shape)| {
                let dtype = if name == "token_embd.weight" {
                    GgmlType::Q6_K
                } else if name.ends_with(".ssm_beta.weight") || name.ends_with(".ssm_alpha.weight")
                {
                    GgmlType::Q4_K
                } else {
                    expected_ud_q3_k_xl_dtype(&name).unwrap()
                };
                let (block, bytes) = dtype.storage_layout().unwrap();
                let n_bytes = shape.iter().product::<u64>() / block * bytes;
                offset = offset.next_multiple_of(32);
                let d = TensorDesc {
                    name,
                    shape,
                    dtype,
                    shard_idx: 0,
                    data_offset: offset,
                    n_bytes,
                };
                offset += n_bytes;
                d
            })
            .collect();
        let gguf = crate::qwen4exp::tests::metadata_fixture_with_inventory(
            "qwen4exp", false, None, tiny, &source,
        );
        let plan = Qwen4ExpMetalWeightPlan::for_native(&ctx, &gguf).unwrap();
        assert_eq!(plan.report.normalized_buffer_count, 6);
        let admitted = plan.admit(ctx.memory_signals()).unwrap();
        let realized = Qwen4ExpMetalWeights::realize(&ctx, &gguf, admitted).unwrap();
        let weights = realized.weights();
        assert_eq!(weights.len(), source.len() - 1);
        assert!(!weights.tensors().any(|(name, _)| name == "output.weight"));
        assert!(std::ptr::eq(
            weights.require_tensor("output.weight").unwrap(),
            weights.require_tensor("token_embd.weight").unwrap()
        ));
        for role in ["beta", "alpha"] {
            let name = format!("blk.0.ssm_{role}.weight");
            assert_eq!(gguf.find(&name).unwrap().dtype, GgmlType::Q4_K);
            let tensor = weights.require_tensor(&name).unwrap();
            assert_eq!(tensor.dtype, GgmlType::F32);
            assert_eq!(
                tensor.provenance(),
                MetalTensorProvenance::OwnedWeightReadOnly
            );
            assert!(!tensor.is_writable());
        }
        let bound = crate::qwen4exp_text_session::Qwen4ExpTextSessionMetalWeights::bind(weights, 8)
            .unwrap();
        assert!(std::ptr::eq(
            bound.output,
            bound.zero_one.layer_zero.token_embedding
        ));
    }

    #[test]
    fn native_census_keeps_source_types_and_requires_matching_experts() {
        let mut tensors = vec![
            auxiliary("blk.1.ffn_gate_exps.weight", GgmlType::IQ2_S),
            auxiliary("blk.1.ffn_up_exps.weight", GgmlType::IQ3_S),
            auxiliary("blk.1.ffn_down_exps.weight", GgmlType::Q2_0),
            auxiliary("blk.1.ffn_gate_inp.weight", GgmlType::BF16),
        ];
        assert!(validate_native_dtypes(&tensors).is_err());
        tensors[1].dtype = GgmlType::IQ2_S;
        let census = validate_native_dtypes(&tensors).unwrap();
        assert_eq!(
            (
                census.total(),
                census.iq2_s,
                census.q2_0,
                census.bf16,
                census.f32
            ),
            (4, 2, 1, 1, 0)
        );
        assert_eq!(normalization_descriptors(&tensors).unwrap().len(), 1);
        assert!(validate_ud_q3_k_xl_dtypes(&tensors).is_err());
    }

    #[test]
    fn shared_role_admission_rejects_unsupported_dense_substitutions() {
        for name in ["blk.1.ffn_gate_shexp.weight", "blk.1.ffn_up_shexp.weight"] {
            assert!(validate_native_dtypes(&[auxiliary(name, GgmlType::BF16)]).is_err());
            for &dtype in crate::qwen4exp_moe::SHARED_GATE_UP_DTYPES {
                assert!(validate_native_dtypes(&[auxiliary(name, dtype)]).is_ok());
            }
        }
        let name = "blk.1.ffn_down_shexp.weight";
        assert!(validate_native_dtypes(&[auxiliary(name, GgmlType::F32)]).is_err());
        for &dtype in crate::qwen4exp_moe::SHARED_DOWN_DTYPES {
            assert!(validate_native_dtypes(&[auxiliary(name, dtype)]).is_ok());
        }
    }

    #[test]
    fn auxiliary_initialization_decodes_le_bits_without_partial_errors() {
        use std::mem::MaybeUninit;
        for (dtype, bits, expected) in [
            (
                GgmlType::BF16,
                [0x3f80u16, 0xc000, 0x8000, 0x0001],
                [1.0, -2.0, -0.0, f32::from_bits(1 << 16)],
            ),
            (
                GgmlType::F16,
                [0x3c00u16, 0xc000, 0x8000, 0x0001],
                [1.0, -2.0, -0.0, 2.0f32.powi(-24)],
            ),
        ] {
            let mut bytes = vec![0xff];
            bytes.extend(bits.into_iter().flat_map(u16::to_le_bytes));
            let mut output = [MaybeUninit::uninit(); 4];
            initialize_f32_auxiliary(dtype, &bytes[1..], &mut output).unwrap();
            for (actual, expected) in output.iter().zip(expected) {
                assert_eq!(
                    unsafe { actual.assume_init() }.to_bits(),
                    expected.to_bits()
                );
            }
            let mut sentinel = [MaybeUninit::new(7.0f32); 4];
            assert!(initialize_f32_auxiliary(dtype, &bytes[2..], &mut sentinel).is_err());
            assert!(initialize_f32_auxiliary(GgmlType::Q8_0, &bytes[1..], &mut sentinel).is_err());
            assert!(sentinel.iter().all(|v| unsafe { v.assume_init() } == 7.0));
        }
    }

    #[test]
    fn normalized_memory_keeps_original_windows_and_fallbacks_priced() {
        let first = auxiliary("blk.1.ssm_alpha.weight", GgmlType::BF16);
        let mut second = auxiliary("blk.1.ssm_beta.weight", GgmlType::F16);
        second.data_offset = 4096;
        let retained = plan_retained_storage(&[4100], &[&first, &second], 4096, 8192, 32).unwrap();
        assert_eq!(retained.windows.len(), 1);
        assert_eq!(retained.unique_fallback_bytes, 4);
        let normalized = normalization_descriptors(&[first, second]).unwrap();
        let report = Qwen4ExpMetalWeightPlanReport {
            source_tensor_count: 2,
            metal_tensor_count: 2,
            cpu_ple_tensor_count: 0,
            source_bytes: 8,
            metal_source_bytes: 8,
            cpu_ple_source_bytes: 0,
            planned_window_count: 1,
            planned_window_bytes: 4096,
            view_count: 1,
            fallback_count: 1,
            fallback_bytes: 4,
            normalized_buffer_count: normalized.len(),
            normalized_bytes: normalized.iter().map(|d| d.n_bytes).sum(),
            normalized_priced_upper_bytes: 8192,
            repacked_buffer_count: 0,
            repacked_bytes: 0,
            repacked_priced_upper_bytes: 0,
            repacked_source_bytes: 0,
            physical_source_tensor_count: 1,
            ignored_mtp_tensor_count: 0,
            ple_boundary_overlap_bytes: 0,
            page_size: 4096,
            device_max_buffer_length: 8192,
            planning_max_buffer_length: 8192,
            dtype_census: Qwen4ExpDtypeCensus::default(),
        };
        let memory = build_weight_memory_plan_with_pricer(&retained, &report, |bytes, _| {
            Ok(bytes.div_ceil(4096) * 4096)
        })
        .unwrap();
        assert_eq!(memory.buffer_count(), 4);
        assert_eq!(memory.logical_bytes(), 4096 + 4 + 16);
        assert_eq!(memory.priced_upper_bytes(), 16384);
        let mut overflow = report.clone();
        overflow.normalized_bytes = u64::MAX;
        assert!(
            build_weight_memory_plan_with_pricer(&retained, &overflow, |bytes, _| Ok(bytes))
                .is_err()
        );
        let mut repacked = report.clone();
        repacked.repacked_buffer_count = 2;
        repacked.repacked_bytes = 512;
        repacked.repacked_priced_upper_bytes = 8192;
        let expanded = build_weight_memory_plan_with_pricer(&retained, &repacked, |bytes, _| {
            Ok(bytes.next_multiple_of(4096))
        })
        .unwrap();
        assert_eq!(expanded.buffer_count, memory.buffer_count + 2);
        assert_eq!(expanded.logical_bytes, memory.logical_bytes + 512);
        assert_eq!(
            expanded.priced_upper_bytes,
            memory.priced_upper_bytes + 8192
        );
    }

    #[test]
    fn ud_q3_k_xl_policy_covers_exact_release_schema_and_census() {
        let names = release_tensor_names();
        assert_eq!(names.len(), QWEN4EXP_RELEASE_TENSOR_COUNT);
        assert_eq!(names.iter().collect::<HashSet<_>>().len(), names.len());
        let mut census = Qwen4ExpDtypeCensus::default();
        for name in names {
            census
                .record(
                    expected_ud_q3_k_xl_dtype(&name)
                        .unwrap_or_else(|| panic!("missing released dtype policy for {name}")),
                )
                .unwrap();
        }
        assert_eq!(census, Qwen4ExpDtypeCensus::UD_Q3_K_XL);
        assert_eq!(census.total(), QWEN4EXP_RELEASE_TENSOR_COUNT);
    }

    #[test]
    fn ud_q3_k_xl_exceptions_are_layer_exact() {
        assert_eq!(
            expected_ud_q3_k_xl_dtype("blk.2.ffn_gate_exps.weight"),
            Some(GgmlType::IQ4_XS)
        );
        assert_eq!(
            expected_ud_q3_k_xl_dtype("blk.1.ffn_gate_exps.weight"),
            Some(GgmlType::IQ3_XXS)
        );
        for layer in [2, 4, 30, 46, 47] {
            assert_eq!(
                expected_ud_q3_k_xl_dtype(&format!("blk.{layer}.ffn_down_exps.weight")),
                Some(GgmlType::Q8_0)
            );
        }
        assert_eq!(
            expected_ud_q3_k_xl_dtype("blk.45.ffn_down_exps.weight"),
            Some(GgmlType::IQ4_NL)
        );
        assert_eq!(expected_ud_q3_k_xl_dtype("blk.48.ssm_a"), None);
        assert_eq!(expected_ud_q3_k_xl_dtype("blk.0.unknown.weight"), None);
    }

    #[test]
    fn ud_q3_k_xl_policy_rejects_role_dtype_substitution() {
        let tensors = [TensorDesc {
            name: "output.weight".into(),
            shape: vec![2_560, 248_320],
            dtype: GgmlType::Q8_0,
            shard_idx: 0,
            data_offset: 0,
            n_bytes: 0,
        }];
        let error = validate_ud_q3_k_xl_dtypes(&tensors)
            .unwrap_err()
            .to_string();
        assert!(error.contains("must use Q6_K"));
    }

    #[test]
    fn release_profile_accepts_physical_ple_rows_beyond_logical_rows() {
        let desc = TensorDesc {
            name: "per_layer_token_embd.weight".into(),
            shape: vec![160, 2],
            dtype: GgmlType::IQ4_NL,
            shard_idx: 1,
            data_offset: 0,
            n_bytes: 360,
        };
        validate_ple_geometry(&desc, 160).unwrap();
    }

    #[test]
    fn weight_memory_admission_and_reconciliation_fail_closed() {
        let memory = Qwen4ExpMetalWeightMemoryPlan {
            buffer_count: 3,
            logical_bytes: 900,
            priced_upper_bytes: 1_000,
        };
        let exact = MetalMemorySignals {
            host_budget: Some(crate::metal::HostMemoryBudget {
                physical_bytes: 1024 << 30,
                conservative_available_bytes: 1024 << 30,
                external_gap_bytes: 0,
                private_shadow_bytes: 0,
            }),
            recommended_max_bytes: 1_100,
            current_allocated_bytes: 100,
            process_limit_remaining_bytes: Some(1_000),
        };
        assert!(memory.admission(exact).is_admitted());

        let working_set_short = MetalMemorySignals {
            host_budget: Some(crate::metal::HostMemoryBudget {
                physical_bytes: 1024 << 30,
                conservative_available_bytes: 1024 << 30,
                external_gap_bytes: 0,
                private_shadow_bytes: 0,
            }),
            recommended_max_bytes: 1_099,
            ..exact
        };
        assert!(!memory.admission(working_set_short).is_admitted());
        let process_short = MetalMemorySignals {
            process_limit_remaining_bytes: Some(999),
            ..exact
        };
        assert!(!memory.admission(process_short).is_admitted());

        assert_eq!(memory.reconcile(100, 1_100).unwrap(), 1_000);
        assert_eq!(memory.reconcile(101, 100).unwrap(), 0);
        assert!(memory.reconcile(100, 1_101).is_err());
    }

    #[test]
    fn retained_windows_cannot_bridge_the_ple_table() {
        let ple = TensorDesc {
            name: "per_layer_token_embd.weight".into(),
            shape: vec![160, 320_001_536],
            dtype: GgmlType::IQ4_NL,
            shard_idx: 1,
            data_offset: 40_960,
            n_bytes: 28_800_138_240,
        };
        let page_size = 16_384;
        let boundary_windows = [
            RetainedStorageWindow {
                shard_idx: 1,
                mmap_offset: 16_384,
                length: 32_768,
            },
            RetainedStorageWindow {
                shard_idx: 1,
                mmap_offset: ple.data_offset + ple.n_bytes - 8_192,
                length: 16_384,
            },
        ];
        assert_eq!(
            validate_ple_window_isolation(&boundary_windows, &ple, page_size).unwrap(),
            16_384
        );

        let bridging = [RetainedStorageWindow {
            shard_idx: 1,
            mmap_offset: 16_384,
            length: usize::try_from(ple.n_bytes + 32_768).unwrap(),
        }];
        assert!(validate_ple_window_isolation(&bridging, &ple, page_size).is_err());
    }
}

#[cfg(test)]
#[path = "qwen4exp_reference_manifest_tests.rs"]
mod reference_manifest_tests;
