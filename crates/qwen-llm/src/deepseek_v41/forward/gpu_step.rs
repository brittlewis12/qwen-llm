//! One decode step per token (one serial command, or up to three in commit
//! order with split submission), including device-side Engram injection.
use super::*;
use objc2_metal::MTLSize;

pub(super) mod batch;
pub(super) mod ced;
mod prefill_overlap;

#[cfg(test)]
mod tests;

pub(super) struct Workspace {
    attention: attention_gpu::Workspace,
    ffn: ffn_gpu::Workspace,
    x: MetalTensor,
    half: MetalTensor,
    initial_pre: MetalTensor,
    raw: MetalTensor,
    pre: MetalTensor,
    post: MetalTensor,
    comb: MetalTensor,
    collapsed: MetalTensor,
    normalized: MetalTensor,
    constants: Vec<[MetalTensor; 3]>,
    norm: MetalTensor,
    logits: MetalTensor,
    commands: usize,
    trace_copies: usize,
    engrams: Vec<EngramWorkspace>,
}

struct EngramWorkspace {
    layer: usize,
    input: MetalTensor,
    projected: MetalTensor,
    gate: engram_gpu::BoundGate,
}

/// Decode stages sampled under `profile::stages()`: the Engram projections,
/// then per layer HC pre (with any Engram gate), attention, HC post and the
/// FFN, then the head. Each stage is its own sampled encoder; splitting adds
/// encoder overhead, so read stage shares rather than absolute sums. Near the
/// memory ceiling the splits are not cheap: IQ3_XXS (~217 of 240 GiB) took
/// seconds per token with ~36 ms of sampled stage time and no disk I/O, so
/// profile artifacts with headroom (GSQ at ~145 GiB stays within 1%).
const DECODE_LAYER_STAGES: [&str; 4] = [
    "decode_hc_pre",
    "decode_attention",
    "decode_hc_post",
    "decode_ffn",
];

fn decode_stage_count(layers: usize) -> usize {
    DECODE_LAYER_STAGES.len() * layers + 2
}

/// Per-dispatch profile capacity for one decode command (GSQ uses ~1,317).
const DECODE_DISPATCH_PROFILE_CAPACITY: usize = 4096;

/// The decode step's encoder. Without samples every boundary is a no-op and
/// the whole step stays in one serial encoder, exactly as before. A borrowed
/// encoder (callers that own their encoder, such as the CED scalar path) never
/// samples.
pub(super) struct StageEncoder<'a> {
    command: Option<
        &'a objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLCommandBuffer>>,
    >,
    samples: Option<&'a metal::MetalTimestampSampleBuffer>,
    enc: StageInner<'a>,
    stage: usize,
}

enum StageInner<'a> {
    Owned(KernelEncoder),
    Borrowed(&'a KernelEncoder),
}

impl<'a> StageEncoder<'a> {
    fn begin(
        command: &'a objc2::rc::Retained<
            objc2::runtime::ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
        >,
        samples: Option<&'a metal::MetalTimestampSampleBuffer>,
    ) -> Self {
        let enc = match samples {
            Some(samples) => KernelEncoder::begin_sampled(command, samples, 0, 1, false),
            None => KernelEncoder::begin(command),
        };
        Self {
            command: Some(command),
            samples,
            enc: StageInner::Owned(enc),
            stage: 0,
        }
    }

    fn begin_causal(
        command: &'a objc2::rc::Retained<
            objc2::runtime::ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
        >,
    ) -> Self {
        Self {
            command: Some(command),
            samples: None,
            enc: StageInner::Owned(KernelEncoder::begin_causal(command)),
            stage: 0,
        }
    }

    fn causal_boundary(&self, ctx: &MetalContext) -> std::result::Result<(), metal::MetalError> {
        if self.enc().causal_mode {
            self.enc().finish_causal_scope(ctx, false)?;
            self.enc().begin_causal_scope();
        }
        Ok(())
    }

    fn finish_causal(&self, ctx: &MetalContext) -> std::result::Result<(), metal::MetalError> {
        if self.enc().causal_mode {
            self.enc().finish_causal_scope(ctx, false)?;
        }
        Ok(())
    }

    fn cancel_causal(&self) {
        if self.enc().causal_mode {
            self.enc().cancel_causal_scope();
        }
    }

    fn borrowed(enc: &'a KernelEncoder) -> Self {
        Self {
            command: None,
            samples: None,
            enc: StageInner::Borrowed(enc),
            stage: 0,
        }
    }

    pub(super) fn enc(&self) -> &KernelEncoder {
        match &self.enc {
            StageInner::Owned(enc) => enc,
            StageInner::Borrowed(enc) => enc,
        }
    }

    /// Close the current stage and open the next one (sampled builds only).
    fn boundary(&mut self) {
        let (Some(samples), Some(command)) = (self.samples, self.command) else {
            return;
        };
        if let StageInner::Owned(enc) = &mut self.enc {
            enc.finish();
        }
        self.stage += 1;
        self.enc = StageInner::Owned(KernelEncoder::begin_sampled(
            command,
            samples,
            2 * self.stage,
            2 * self.stage + 1,
            false,
        ));
    }

    /// End the current plain encoder and begin another on the same command,
    /// so Metal's resource tracking may overlap independent work across the
    /// boundary. Causal scopes collect these chains until the layer boundary.
    /// No-op for borrowed or sampled encoders.
    fn split(&mut self) {
        if self.enc().causal_mode {
            return;
        }
        let (None, Some(command)) = (self.samples, self.command) else {
            return;
        };
        if let StageInner::Owned(enc) = &mut self.enc {
            enc.finish();
            self.enc = StageInner::Owned(KernelEncoder::begin(command));
        }
    }

    fn end(self) {
        if let StageInner::Owned(enc) = self.enc {
            enc.end();
        }
    }
}

#[cfg(test)]
thread_local! {
    static FFN_SPLIT_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The decode FFN encodes its shared expert and its router plus routed
/// experts on separate encoders, which Metal's resource tracking overlaps:
/// GSQ tg64 59.0 -> 61.8 tok/s at d0, 52.7 -> 54.9 at d2048 (GPU 16.67 ->
/// 15.82 ms/token). The same split for attention (query | KV | core) lost
/// (60.3 / 53.8): its chains are too short to pay for two more encoders.
/// `QWEN_V41_FFN_ENCODERS=one` keeps one encoder (A/B).
fn ffn_split_encoders() -> bool {
    #[cfg(test)]
    if let Some(split) = FFN_SPLIT_OVERRIDE.with(|o| o.get()) {
        return split;
    }
    static SPLIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SPLIT.get_or_init(|| std::env::var("QWEN_V41_FFN_ENCODERS").as_deref() != Ok("one"))
}

/// `separate` keeps the decode attention output's finite check as its own
/// dispatch; otherwise it is folded into the wide mHC post that reads the
/// output (same status bit, same values; one dispatch fewer per layer). A/B
/// lever.
const FINITE_FOLD_ENV: &str = "QWEN_V41_FINITE_FOLD";

#[cfg(test)]
thread_local! {
    pub(super) static FINITE_FOLD_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

fn fold_finite() -> bool {
    #[cfg(test)]
    if let Some(fold) = FINITE_FOLD_OVERRIDE.with(|o| o.get()) {
        return fold;
    }
    static FOLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FOLD.get_or_init(|| std::env::var(FINITE_FOLD_ENV).as_deref() != Ok("separate"))
}

/// `one` submits each decode step as one command buffer instead of starting
/// the GPU on the layers before the first Engram layer while the host reads
/// Engram rows and encodes the rest (A/B lever).
const DECODE_SUBMIT_ENV: &str = "QWEN_V41_DECODE_SUBMIT";

#[cfg(test)]
thread_local! {
    pub(super) static SPLIT_SUBMIT_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Production decode steps submit up to three command buffers: the layers
/// before the first Engram layer start on the GPU while the host reads that
/// token's Engram rows and encodes the rest (GSQ: ~0.3 ms rows + ~0.5 ms
/// encoding per token were serial before the GPU started). Same dispatches in
/// the same order; Metal runs command buffers of one queue in commit order.
/// `QWEN_V41_DECODE_SUBMIT=one` keeps one command buffer (A/B). Unit tests
/// default to one unless they opt in.
fn split_submission() -> bool {
    #[cfg(test)]
    {
        let _ = DECODE_SUBMIT_ENV;
        SPLIT_SUBMIT_OVERRIDE.with(|o| o.get()).unwrap_or(false)
    }
    #[cfg(not(test))]
    {
        static SPLIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *SPLIT.get_or_init(|| std::env::var(DECODE_SUBMIT_ENV).as_deref() != Ok("one"))
    }
}

/// Layers in the second command buffer of a split step: enough GPU work to
/// cover encoding the remaining layers on the host.
const SPLIT_SUBMIT_MIDDLE_LAYERS: usize = 3;

/// Default-on solo M5 causal waves with split submission; 0 keeps native encoders.
const SOLO_CAUSAL_ENV: &str = "QWEN_V41_CAUSAL_EXECUTOR";
#[cfg(test)]
thread_local! { static SOLO_CAUSAL_OVERRIDE: std::cell::Cell<Option<bool>> = const {std::cell::Cell::new(None)}; }
fn solo_causal_enabled(ctx: &MetalContext) -> bool {
    if !ctx.device_facts().gpu_families.apple10
        || metal::dispatch_census_is_active()
        || metal::dispatch_profile_records()
    {
        return false;
    }
    #[cfg(test)]
    if let Some(enabled) = SOLO_CAUSAL_OVERRIDE.with(std::cell::Cell::get) {
        return enabled;
    }
    #[cfg(feature = "perf-ablations")]
    if let Some(enabled) = metal::decode_bounds::batch_causal_override() {
        return enabled;
    }
    #[cfg(feature = "perf-ablations")]
    if metal::decode_bounds::is_active() {
        return false;
    }
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| crate::env_flag::read_default_on(SOLO_CAUSAL_ENV))
}

crate::env_flag!(
    /// On measured M5 Ultra V4.1 decode layouts, encode the router after mHC
    /// pre, before the shared expert. Top-k and experts follow in their existing
    /// encoder. Same kernels, buffers, dependencies and arithmetic. Set to 0
    /// to restore shared-first ordering. The single-encoder FFN rollback and
    /// batched decode retain their existing ordering.
    default_on router_first_enabled,
    "QWEN_V41_ROUTER_FIRST"
);

#[cfg(test)]
thread_local! {
    static ROUTER_FIRST_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn router_first_geometry(
    m5_ultra: bool,
    dims: [usize; 4],
    router: GgmlType,
    shared: [GgmlType; 3],
    routed: [GgmlType; 3],
) -> bool {
    m5_ultra
        && dims == [5120, 2304, 384, 6]
        && router == GgmlType::BF16
        && shared == [GgmlType::Q5_K; 3]
        && routed[0] == routed[1]
        && matches!(
            routed[0],
            GgmlType::IQ2_XXS | GgmlType::IQ2_XS | GgmlType::IQ2_S
        )
        && matches!(
            routed[2],
            GgmlType::IQ2_XXS | GgmlType::IQ2_XS | GgmlType::IQ2_S | GgmlType::IQ3_XXS
        )
}

fn router_first_selected(model: &Forward<'_>, id: usize) -> bool {
    #[cfg(test)]
    if let Some(enabled) = ROUTER_FIRST_OVERRIDE.with(|o| o.get()) {
        return enabled;
    }
    let c = &model.config;
    let l = &model.layers[id];
    router_first_enabled()
        && router_first_geometry(
            model.ctx.device_facts().name == "Apple M5 Ultra",
            [c.hidden, c.intermediate, c.experts, c.topk],
            l.router.tensor.dtype,
            [
                l.shared[0].tensor.dtype,
                l.shared[1].tensor.dtype,
                l.shared[2].tensor.dtype,
            ],
            [l.banks[0].dtype, l.banks[1].dtype, l.banks[2].dtype],
        )
}

/// Timestamp samples per layer of a sampled prefill chunk: six attention/FFN
/// stage pairs, then the FFN's seven further sub-stage pairs.
const PREFILL_LAYER_SAMPLES: usize = 12 + 2 * (ffn_gpu::PREFILL_FFN_STAGES.len() - 1);

pub(super) fn chunk_widths(
    model: &Forward<'_>,
    capacity: usize,
    rows: usize,
) -> Result<Vec<usize>> {
    chunk_widths_from_geometry(
        &model.config,
        model.layers.len(),
        &engram_projections(model),
        capacity,
        rows,
    )
}

pub(super) fn engram_projections(model: &Forward<'_>) -> Vec<(usize, usize)> {
    model
        .layers
        .iter()
        .filter_map(|layer| {
            layer
                .engram
                .as_ref()
                .map(|e| (e.projection.input, e.projection.output))
        })
        .collect()
}

pub(super) fn validate_chunk_geometry(c: &Config, capacity: usize, rows: usize) -> Result<()> {
    op::require(
        capacity > 0 && rows > 0 && rows <= capacity,
        "invalid chunk geometry",
    )?;
    op::require(c.candidate_block > 0, "zero candidate block")?;
    for (a, b) in [
        (4, c.hidden),
        (c.heads, c.head_dim),
        (c.groups, c.output_rank),
        (c.index_heads, c.index_dim),
        (c.intermediate, c.topk),
        (c.hidden, c.topk),
        (c.candidate_topk, c.candidate_block),
    ] {
        a.checked_mul(b).ok_or("chunk width overflow")?;
    }
    Ok(())
}

pub(super) fn chunk_widths_from_geometry(
    c: &Config,
    layers: usize,
    engram_projections: &[(usize, usize)],
    capacity: usize,
    rows: usize,
) -> Result<Vec<usize>> {
    validate_chunk_geometry(c, capacity, rows)?;
    let mut widths = vec![4 * c.hidden, 4 * c.hidden, c.hidden, 4];
    widths.extend(prefill::HcRows::widths(c));
    widths.extend(ffn_gpu::Rows::widths(c, layers));
    widths.extend(attention_gpu::Rows::widths(c, capacity));
    widths.extend(
        attention_gpu::Rows::select_widths(c, capacity, rows)?
            .into_iter()
            .filter(|&width| width != 0),
    );
    widths.extend(attention_gpu::Rows::tile_widths(c, rows)?);
    for &(input, output) in engram_projections {
        widths.extend([input, output]);
    }
    Ok(widths)
}

pub(super) fn bytes_with_schedule(
    c: &Config,
    capacity: usize,
    schedule: &super::super::gguf::Schedule,
    engrams: usize,
) -> Result<u64> {
    let attention = attention_gpu::bytes_with_schedule(c, capacity, schedule)?;
    let ffn = ffn_gpu::bytes_for_layers(c, schedule.layers)?;
    let mul = |a: u64, b: u64| {
        a.checked_mul(b)
            .ok_or("GPU step memory overflow".to_string())
    };
    let add = |a: u64, b: u64| {
        a.checked_add(b)
            .ok_or("GPU step memory overflow".to_string())
    };
    let h = c.hidden as u64;
    let layers = schedule.layers as u64;
    let engrams = engrams as u64;
    let checkpoints = schedule.index_source_layers.len() as u64;
    let slack = 16384 + 1024;
    let own = add(add(mul(11, h)?, 64)?, c.vocab as u64)?;
    let constants = mul(layers, add(h, 27)?)?;
    let engram = mul(engrams, add(6144, mul(13, h)?)?)?;
    let trace = mul(layers, add(mul(4, h)?, 4)?)?;
    let checkpoint = mul(
        checkpoints,
        add(
            add(mul(2, h)?, c.index_topk as u64)?,
            capacity.div_ceil(c.candidate_block) as u64,
        )?,
    )?;
    let allocations = add(
        add(
            add(mul(5, layers)?, mul(4, engrams)?)?,
            mul(4, checkpoints)?,
        )?,
        16,
    )?;
    let logical = add(add(add(add(own, constants)?, engram)?, trace)?, checkpoint)?;
    add(
        add(attention, ffn)?,
        add(mul(logical, 4)?, mul(allocations, slack)?)?,
    )
}

fn write(t: &MetalTensor, values: &[f32]) -> Result<()> {
    op::require(f32_slice(t)?.len() == values.len(), "GPU step upload shape")?;
    unsafe {
        std::ptr::copy_nonoverlapping(
            values.as_ptr(),
            t.buffer
                .contents()
                .as_ptr()
                .cast::<f32>()
                .add((t.offset / 4) as usize),
            values.len(),
        );
    }
    Ok(())
}

pub(super) struct ChunkScratch {
    pub(super) rows: usize,
    pub(super) x: MetalTensor,
    pub(super) half: MetalTensor,
    /// Per-chunk F16 scratch for the Q5_K dense preweight route; one linear
    /// at a time, shared across layers and the Full prefill chunk.
    pub(super) dense_weight: Option<MetalTensor>,
    pub(super) outputs: MetalTensor,
    pub(super) incoming: MetalTensor,
    pub(super) hc: prefill::HcRows,
    pub(super) ffn: ffn_gpu::Rows,
    pub(super) attention: attention_gpu::Rows,
    pub(super) engrams: Vec<(usize, MetalTensor, MetalTensor)>,
}

impl Workspace {
    pub(super) fn new_chunk_scratch(
        &self,
        model: &Forward<'_>,
        rows: usize,
    ) -> Result<ChunkScratch> {
        let c = &model.config;
        let ctx = model.ctx;
        let x = prefill::allocate(ctx, 4 * c.hidden, rows, GgmlType::F32)?
            .view_bytes(0, vec![c.hidden as u64, 4, rows as u64]);
        let half = prefill::allocate(ctx, 4 * c.hidden, rows, GgmlType::F32)?
            .view_bytes(0, vec![c.hidden as u64, 4, rows as u64]);
        let dense_weight = if metal::moe_grouped_tensor_selected(ctx) {
            Some(prefill::allocate(
                ctx,
                prefill::dense_preweight_elements(c)?,
                1,
                GgmlType::F16,
            )?)
        } else {
            None
        };
        let outputs = prefill::allocate(ctx, c.hidden, rows, GgmlType::F32)?;
        let incoming = upload(
            ctx,
            &[1.0, 0.0, 0.0, 0.0].repeat(rows),
            vec![4, rows as u64],
        )?;
        let hc = prefill::HcRows::new(ctx, c, rows)?;
        let ffn = ffn_gpu::Rows::new(ctx, c, rows, model.layers.len())?;
        let attention = attention_gpu::Rows::new(ctx, c, self.attention.capacity(), rows)?;
        let engrams = self
            .engrams
            .iter()
            .map(|slot| {
                let p = &model.layers[slot.layer]
                    .engram
                    .as_ref()
                    .ok_or("missing Engram")?
                    .projection;
                Ok((
                    slot.layer,
                    prefill::allocate(ctx, p.input, rows, GgmlType::F32)?,
                    prefill::allocate(ctx, p.output, rows, GgmlType::F32)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(ChunkScratch {
            rows,
            x,
            half,
            dense_weight,
            outputs,
            incoming,
            hc,
            ffn,
            attention,
            engrams,
        })
    }

    pub(super) fn run_chunk(
        &mut self,
        model: &Forward<'_>,
        start: usize,
        tokens: &[u32],
        hashes: &[engram::LayerRows],
        cancel: Option<&AtomicBool>,
        with_logits: bool,
        mut capture: Option<&mut dyn capture::Capture>,
        scratch: &ChunkScratch,
        mut interleave: Option<&mut prefill::LayerInterleave<'_>>,
    ) -> Result<Vec<f32>> {
        let ctx = model.ctx;
        let c = &model.config;
        let n = tokens.len();
        op::require(scratch.rows == n, "prefill chunk scratch rows")?;
        let prepare = profile::Wall("prefill_host_prepare", [0; 4], profile::start());
        let embedding_span = profile::Wall("prefill_embedding", [0; 4], profile::start());
        let mut embeddings = Vec::with_capacity(n * 4 * c.hidden);
        for &token in tokens {
            embeddings.extend(decode_rows(model.embedding, token as usize, 1)?.repeat(4));
        }
        write(&scratch.x, &embeddings)?;
        write(&scratch.incoming, &[1.0, 0.0, 0.0, 0.0].repeat(n))?;
        drop(embedding_span);
        let x = &scratch.x;
        let half = &scratch.half;
        let outputs = &scratch.outputs;
        let incoming = &scratch.incoming;
        let hc = &scratch.hc;
        let ffn = &scratch.ffn;
        let attention = &scratch.attention;
        let overlap = prefill_overlap::selected(model, start, n);
        let mut engrams = Vec::with_capacity(scratch.engrams.len());
        let engram_prepare = profile::Wall("prefill_engram_prepare", [0; 4], profile::start());
        for slot in &self.engrams {
            let (_, input, projected) = scratch
                .engrams
                .iter()
                .find(|(layer, _, _)| *layer == slot.layer)
                .ok_or("missing chunk Engram scratch")?;
            // An Engram at layer zero has no preceding GPU work to cover it.
            if !overlap || slot.layer == 0 {
                let values = model.engram_rows.decode_tokens(slot.layer, hashes)?;
                write(input, &values)?;
            }
            engrams.push((slot.layer, input.clone(), projected.clone()));
        }
        drop(engram_prepare);
        let snapshots = match capture.as_ref() {
            Some(sink) => capture::batch_snapshots(model, start, n, &**sink)?,
            None => Vec::new(),
        };
        self.attention.begin_batch(start, n)?;
        self.commands = 0;
        self.trace_copies = 0;
        cancelled(cancel)?;
        drop(prepare);
        let started = profile::start();
        let samples = if profile::stages() {
            Some(
                ctx.timestamp_sample_buffer(model.layers.len() * PREFILL_LAYER_SAMPLES)
                    .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        let mut segment_start = 0;
        while segment_start < model.layers.len() {
            let mut segment_end = if overlap {
                engrams
                    .iter()
                    .find(|(layer, _, _)| *layer > segment_start)
                    .map_or(model.layers.len(), |(layer, _, _)| *layer)
            } else {
                model.layers.len()
            };
            if let Some(slicing) = interleave.as_ref().filter(|s| !s.natural_only) {
                segment_end = segment_end.min(
                    *slicing
                        .ends
                        .iter()
                        .find(|&&end| end > segment_start)
                        .ok_or("missing layer boundary")?,
                );
            }
            // Drain this segment and its autoreleased encoder/driver objects
            // before creating the next. Peak live scratch/commands stays one.
            objc2::rc::autoreleasepool(|_| -> Result<()> {
                let started = if segment_start == 0 {
                    started
                } else {
                    profile::start()
                };
                let command = ctx
                    .queue
                    .commandBuffer()
                    .ok_or("Metal command buffer allocation")?;
                let mut enc = match &samples {
                    Some(samples) => KernelEncoder::begin_sampled(
                        &command,
                        samples,
                        segment_start * PREFILL_LAYER_SAMPLES,
                        segment_start * PREFILL_LAYER_SAMPLES + 1,
                        false,
                    ),
                    None => {
                        #[cfg(feature = "perf-ablations")]
                        if metal::causal_node_graph_active() {
                            KernelEncoder::begin_causal(&command)
                        } else {
                            KernelEncoder::begin(&command)
                        }
                        #[cfg(not(feature = "perf-ablations"))]
                        {
                            KernelEncoder::begin(&command)
                        }
                    }
                };
                let encoded = (|| -> Result<()> {
                    for id in segment_start..segment_end {
                        let layer = &model.layers[id];
                        cancelled(cancel)?;
                        if let Some((_, input, projected)) =
                            engrams.iter().find(|(layer, _, _)| *layer == id)
                        {
                            layer
                                .engram
                                .as_ref()
                                .unwrap()
                                .projection
                                .encode_rows(&enc, input, projected, n)
                                .map_err(|e| e.to_string())?;
                            self.engrams
                                .iter()
                                .find(|slot| slot.layer == id)
                                .unwrap()
                                .gate
                                .encode(ctx, &enc, &x, projected, n)?;
                        }
                        hc.encode(
                            ctx,
                            &enc,
                            c,
                            &layer.attn_hc.projection,
                            &self.constants[id],
                            &x,
                            &incoming,
                        )
                        .map_err(|e| e.to_string())?;
                        if let Some(samples) = &samples {
                            enc.finish();
                            enc = KernelEncoder::begin_sampled(
                                &command,
                                samples,
                                id * PREFILL_LAYER_SAMPLES + 2,
                                id * PREFILL_LAYER_SAMPLES + 3,
                                false,
                            );
                        }
                        metal::dispatch_profile_label("prefill_attention_prepare", Some(id));
                        self.attention.encode_rows_prepare_with_dense(
                            ctx,
                            &enc,
                            id,
                            start,
                            &layer.attention,
                            &hc.normalized,
                            &attention,
                            scratch.dense_weight.as_ref(),
                        )?;
                        // Keep the index/selection serial and wide-PV work out
                        // of the prepare/finish dispatch buckets.
                        metal::dispatch_profile_label("", None);
                        if let Some(samples) = &samples {
                            enc.finish();
                            enc = KernelEncoder::begin_sampled(
                                &command,
                                samples,
                                id * PREFILL_LAYER_SAMPLES + 4,
                                id * PREFILL_LAYER_SAMPLES + 5,
                                false,
                            );
                        }
                        self.attention.encode_rows_serial(
                            ctx,
                            &enc,
                            id,
                            start,
                            &layer.attention,
                            &hc.normalized,
                            &attention,
                        )?;
                        if let Some(samples) = &samples {
                            enc.finish();
                            enc = KernelEncoder::begin_sampled(
                                &command,
                                samples,
                                id * PREFILL_LAYER_SAMPLES + 6,
                                id * PREFILL_LAYER_SAMPLES + 7,
                                false,
                            );
                        }
                        self.attention
                            .encode_rows_tiles(ctx, &enc, id, start, &attention)?;
                        if let Some(samples) = &samples {
                            enc.finish();
                            enc = KernelEncoder::begin_sampled(
                                &command,
                                samples,
                                id * PREFILL_LAYER_SAMPLES + 8,
                                id * PREFILL_LAYER_SAMPLES + 9,
                                false,
                            );
                        }
                        metal::dispatch_profile_label("prefill_attention_finish_post", Some(id));
                        if prefill::hc_post_finite_enabled() {
                            attention.defer_finite();
                        }
                        self.attention.finish_rows_with_dense(
                            ctx,
                            &enc,
                            &layer.attention,
                            &attention,
                            &outputs,
                            scratch.dense_weight.as_ref(),
                            id as u32,
                        )?;
                        for (position, _, snapshot) in
                            snapshots.iter().filter(|(_, layer, _)| *layer == id)
                        {
                            let row = position - start;
                            self.attention.capture_row(
                                ctx,
                                &enc,
                                snapshot,
                                &prefill::row(&hc.normalized, c.hidden, row),
                                &prefill::row(&outputs, c.hidden, row),
                                &attention,
                                id,
                                *position,
                                row,
                            )?;
                        }
                        if attention.take_finite_pending() {
                            metal::encode_mhc4_post_rows_finite(
                                ctx,
                                &enc,
                                c.hidden,
                                n,
                                &outputs,
                                &x,
                                &hc.post,
                                &hc.comb,
                                &half,
                                self.attention.status(),
                            )
                        } else {
                            metal::encode_mhc4_post_rows(
                                ctx, &enc, c.hidden, n, &outputs, &x, &hc.post, &hc.comb, &half,
                            )
                        }
                        .map_err(|e| e.to_string())?;
                        metal::dispatch_profile_label("", None);
                        if let Some(samples) = &samples {
                            enc.finish();
                            enc = KernelEncoder::begin_sampled(
                                &command,
                                samples,
                                id * PREFILL_LAYER_SAMPLES + 10,
                                id * PREFILL_LAYER_SAMPLES + 11,
                                false,
                            );
                        }
                        match &samples {
                            Some(samples) => self.ffn.encode_rows_with_dense(
                                ctx,
                                &mut ffn_gpu::SampledRows {
                                    enc: &mut enc,
                                    command: &command,
                                    samples,
                                    base: id * PREFILL_LAYER_SAMPLES + 12,
                                },
                                c,
                                layer,
                                id,
                                &half,
                                &hc.pre,
                                &x,
                                &ffn,
                                scratch.dense_weight.as_ref(),
                            ),
                            None => self.ffn.encode_rows_dense(
                                ctx,
                                &enc,
                                c,
                                layer,
                                id,
                                &half,
                                &hc.pre,
                                &x,
                                &ffn,
                                scratch.dense_weight.as_ref(),
                            ),
                        }
                        .map_err(|e| e.to_string())?;
                        // Lagged incoming pre is the previous block's mix for this same token.
                        metal::encode_copy_offset_f32(ctx, &enc, &ffn.hc.pre, 0, &incoming, 4 * n)
                            .map_err(|e| e.to_string())?;
                        if with_logits && id + 1 == model.layers.len() {
                            let last = prefill::row(&x, 4 * c.hidden, n - 1)
                                .view_bytes(0, vec![c.hidden as u64, 4]);
                            metal::encode_mhc4_collapse(
                                ctx,
                                &enc,
                                c.hidden,
                                &last,
                                &prefill::row(&incoming, 4, n - 1),
                                &self.collapsed,
                            )
                            .map_err(|e| e.to_string())?;
                            metal::encode_rms_norm_mul_rows_f32(
                                ctx,
                                &enc,
                                &self.collapsed,
                                &self.norm,
                                &self.normalized,
                                1,
                                c.hidden,
                                c.norm_eps,
                            )
                            .map_err(|e| e.to_string())?;
                            model
                                .head
                                .encode(&enc, &self.normalized, &self.logits)
                                .map_err(|e| e.to_string())?;
                        }
                        if let Some(samples) = &samples {
                            if id + 1 < segment_end {
                                enc.finish();
                                enc = KernelEncoder::begin_sampled(
                                    &command,
                                    samples,
                                    (id + 1) * PREFILL_LAYER_SAMPLES,
                                    (id + 1) * PREFILL_LAYER_SAMPLES + 1,
                                    false,
                                );
                            }
                        }
                    }
                    cancelled(cancel)?;
                    Ok(())
                })();

                #[cfg(feature = "perf-ablations")]
                if enc.causal_mode {
                    enc.finish_causal_scope(ctx, false)
                        .map_err(|e| e.to_string())?;
                }
                enc.end();
                encoded?;
                let pending = prefill_overlap::Submitted::commit(
                    command,
                    [start, segment_end - segment_start, n, segment_start],
                    started,
                );
                self.commands += 1;
                if overlap && engrams.iter().any(|(layer, _, _)| *layer == segment_end) {
                    cancelled(cancel)?;
                    let (_, input, _) = engrams
                        .iter()
                        .find(|(layer, _, _)| *layer == segment_end)
                        .ok_or("missing next chunk Engram")?;
                    let _read = profile::Wall(
                        "prefill_engram_wait",
                        [segment_end, n, 0, 0],
                        profile::start(),
                    );
                    let values = model.engram_rows.decode_tokens(segment_end, hashes)?;
                    cancelled(cancel)?;
                    write(input, &values)?;
                }
                // On a read/cancellation/encode error the guard drains before
                // this pool or the caller's chunk resources can be released.
                let gpu_ms = if interleave.as_ref().is_some_and(|s| !s.natural_only) {
                    pending.wait_timed()?
                } else {
                    pending.wait()?;
                    0.0
                };
                cancelled(cancel)?;
                if let Some(slicing) = interleave.as_deref_mut() {
                    if !slicing.natural_only {
                        slicing.commands.push((segment_end, gpu_ms));
                    }
                    if segment_end < model.layers.len()
                        && (slicing.natural_only || slicing.ends.contains(&segment_end))
                    {
                        (slicing.between)()?;
                        cancelled(cancel)?;
                    }
                }
                Ok(())
            })?;
            segment_start = segment_end;
        }
        let _finish = profile::Wall("prefill_host_finish", [0; 4], profile::start());
        if let Some(samples) = &samples {
            let times = ctx
                .resolve_timestamp_samples(samples, model.layers.len() * PREFILL_LAYER_SAMPLES)
                .map_err(|e| e.to_string())?;
            for (layer, t) in times.chunks_exact(PREFILL_LAYER_SAMPLES).enumerate() {
                profile::gpu_interval_layer("prefill_attention_hc", n, layer, t[0], t[1]);
                profile::gpu_interval_layer("prefill_attention_prepare", n, layer, t[2], t[3]);
                profile::gpu_interval_layer("prefill_attention_serial", n, layer, t[4], t[5]);
                profile::gpu_interval_layer("prefill_attention_tiles", n, layer, t[6], t[7]);
                profile::gpu_interval_layer("prefill_attention_finish_post", n, layer, t[8], t[9]);
                let last = 12 + 2 * (ffn_gpu::PREFILL_FFN_STAGES.len() - 2);
                profile::gpu_interval_layer("prefill_ffn", n, layer, t[10], t[last + 1]);
                for (k, name) in ffn_gpu::PREFILL_FFN_STAGES.iter().enumerate() {
                    let (s, e) = if k == 0 {
                        (t[10], t[11])
                    } else {
                        (t[12 + 2 * (k - 1)], t[13 + 2 * (k - 1)])
                    };
                    profile::gpu_interval_layer(name, n, layer, s, e);
                }
            }
        }
        ffn.validate_status()?;
        let status = self.attention.status();
        let value = unsafe {
            *status
                .buffer
                .contents()
                .as_ptr()
                .cast::<i32>()
                .add((status.offset / 4) as usize)
        };
        op::require(value == 0, &format!("GPU attention status {value}"))?;
        cancelled(cancel)?;
        if let Some(sink) = capture.as_mut() {
            for (position, layer, snapshot) in &snapshots {
                snapshot.deliver(c, *position, *layer, &mut **sink)?;
                cancelled(cancel)?;
            }
        }
        self.attention.validate_snapshot_position(start + n)?;
        if with_logits {
            let values = f32_slice(&self.logits)?;
            op::require(values.iter().all(|v| v.is_finite()), "non-finite logits")?;
            Ok(values.to_vec())
        } else {
            Ok(Vec::new())
        }
    }

    pub(super) fn attention(&self) -> &attention_gpu::Workspace {
        &self.attention
    }

    pub(super) fn attention_mut(&mut self) -> &mut attention_gpu::Workspace {
        &mut self.attention
    }
    pub(super) fn new(
        model: &Forward<'_>,
        capacity: usize,
    ) -> std::result::Result<Self, StateError> {
        let c = &model.config;
        model.schedule.validate().map_err(|e| e.to_string())?;
        model.engram_hash.validate().map_err(|e| format!("{e:?}"))?;
        op::require(
            model.layers.len() == model.schedule.layers
                && model
                    .engram_hash
                    .layers
                    .iter()
                    .all(|hash| hash.layer < model.layers.len()),
            "GPU step schedule/Engram layer extent",
        )?;
        let estimate = model.estimate_request_memory_with_gpu_step(capacity)?;
        let admission = metal::evaluate_metal_memory_admission_with_cpu_bytes(
            estimate.metal_bytes,
            estimate.cpu_bytes,
            0,
            model.ctx.memory_signals(),
            true,
        );
        if let Some(reason) = admission.refusal() {
            return Err(StateError::MemoryAdmissionDenied(reason));
        }
        op::require(
            model.layers.iter().enumerate().all(|(id, l)| {
                l.engram.is_some() == model.engram_hash.layers.iter().any(|hash| hash.layer == id)
            }),
            "GPU step Engram placement",
        )?;
        let f = |n: usize| -> Result<MetalTensor> {
            let priced = model
                .ctx
                .price_shared_buffer_upper(n as u64 * 4)
                .map_err(|e| e.to_string())?;
            op::require(
                priced.priced_upper_bytes <= n as u64 * 4 + 16384,
                "GPU step allocation page slack",
            )?;
            MetalTensor::zeros_dtype_unstaged(model.ctx, vec![n as u64], GgmlType::F32)
                .map_err(|e| e.to_string())
        };
        let constants = model
            .layers
            .iter()
            .map(|l| {
                Ok([
                    upload(model.ctx, &l.attn_hc.scale, vec![3])?,
                    upload(model.ctx, &l.attn_hc.base, vec![24])?,
                    upload(model.ctx, &l.attn_hc.norm, vec![c.hidden as u64])?,
                ])
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            attention: attention_gpu::Workspace::new_with_schedule(
                model.ctx,
                c,
                capacity,
                &model
                    .layers
                    .iter()
                    .map(|l| &l.attention)
                    .collect::<Vec<_>>(),
                &model.schedule,
            )?,
            ffn: ffn_gpu::Workspace::new(model)?,
            x: f(4 * c.hidden)?.view_subrange(0, vec![c.hidden as u64, 4]),
            half: f(4 * c.hidden)?.view_subrange(0, vec![c.hidden as u64, 4]),
            initial_pre: upload(model.ctx, &[1.0, 0.0, 0.0, 0.0], vec![4])?,
            raw: f(24)?,
            pre: f(4)?,
            post: f(4)?,
            comb: f(16)?.view_subrange(0, vec![4, 4]),
            collapsed: f(c.hidden)?,
            normalized: f(c.hidden)?,
            norm: upload(model.ctx, &model.norm, vec![c.hidden as u64])?,
            logits: f(c.vocab)?,
            constants,
            commands: 0,
            trace_copies: 0,
            engrams: model
                .engram_hash
                .layers
                .iter()
                .map(|hash| {
                    let e = model.layers[hash.layer]
                        .engram
                        .as_ref()
                        .ok_or("missing Engram")?;
                    Ok(EngramWorkspace {
                        layer: hash.layer,
                        input: f(6144)?,
                        projected: f(e.projection.output)?,
                        gate: engram_gpu::BoundGate::new(model.ctx, &e.gate, c)?,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
        })
    }

    fn normalize_scalar_input(
        &self,
        model: &Forward<'_>,
        enc: &KernelEncoder,
        id: usize,
        x: &MetalTensor,
        incoming: &MetalTensor,
    ) -> Result<()> {
        let ctx = model.ctx;
        let c = &model.config;
        let l = &model.layers[id];
        let encode = || -> std::result::Result<(), metal::MetalError> {
            if hc_gpu::fused_supported(&l.attn_hc) {
                return hc_gpu::encode_pre(
                    ctx,
                    enc,
                    c,
                    &l.attn_hc,
                    &self.constants[id],
                    x,
                    hc_gpu::HcPreSite {
                        mix: &self.raw,
                        pre: &self.pre,
                        post: &self.post,
                        combination: &self.comb,
                        incoming_pre: incoming,
                        collapsed: &self.collapsed,
                        normalized: &self.normalized,
                    },
                );
            }
            l.attn_hc.projection.encode(enc, x, &self.raw)?;
            enc.set_pipeline(&ctx.pipeline("kernel_deepseek_v41_projected_rms")?);
            enc.set_bytes(0, &((4 * c.hidden) as u32));
            enc.set_bytes(1, &c.norm_eps);
            enc.set_tensor(2, x);
            enc.set_tensor(3, &self.raw);
            enc.dispatch(
                MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
            metal::encode_mhc4_controls(
                ctx,
                enc,
                c.hc_eps,
                &self.raw,
                &self.constants[id][0],
                &self.constants[id][1],
                &self.pre,
                &self.post,
                &self.comb,
            )?;
            metal::encode_mhc4_collapse(ctx, enc, c.hidden, x, incoming, &self.collapsed)?;
            metal::encode_rms_norm_mul_rows_f32(
                ctx,
                enc,
                &self.collapsed,
                &self.constants[id][2],
                &self.normalized,
                1,
                c.hidden,
                c.norm_eps,
            )
        };
        encode().map_err(|e| e.to_string())
    }

    fn layer(
        &mut self,
        model: &Forward<'_>,
        enc: &KernelEncoder,
        id: usize,
        position: usize,
        snapshot: Option<&capture::Snapshot>,
        ced: bool,
    ) -> Result<()> {
        self.layer_staged(
            model,
            &mut StageEncoder::borrowed(enc),
            id,
            position,
            snapshot,
            ced,
        )
    }

    /// `layer` with decode stage boundaries (HC pre | attention | HC post |
    /// FFN); boundaries only split encoders when stages are sampled.
    fn layer_staged(
        &mut self,
        model: &Forward<'_>,
        stages: &mut StageEncoder<'_>,
        id: usize,
        position: usize,
        snapshot: Option<&capture::Snapshot>,
        ced: bool,
    ) -> Result<()> {
        self.layer_until_ffn(model, stages, id, position, snapshot, ced)?;
        self.layer_ffn(model, stages, id)
    }

    /// The layer's FFN: one `ffn_gpu::Workspace::encode`, or its parts on
    /// separate encoders when `ffn_split_encoders()`.
    fn layer_ffn(
        &mut self,
        model: &Forward<'_>,
        stages: &mut StageEncoder<'_>,
        id: usize,
    ) -> Result<()> {
        if !ffn_split_encoders() {
            let (ctx, c, l) = (model.ctx, &model.config, &model.layers[id]);
            return self
                .ffn
                .encode(ctx, stages.enc(), c, l, id, &self.half, &self.pre, &self.x)
                .map_err(|e| e.to_string());
        }
        self.ffn_hc_pre(model, stages, id)?;
        let router_ready = router_first_selected(model, id);
        if router_ready {
            self.ffn
                .encode_router(model.ctx, stages.enc(), &model.layers[id], id)
                .map_err(|e| e.to_string())?;
        }
        stages.split();
        self.ffn
            .encode_shared(
                model.ctx,
                stages.enc(),
                &model.config,
                &model.layers[id],
                id,
            )
            .map_err(|e| e.to_string())?;
        self.layer_after_shared_with_router(model, stages, id, router_ready)
    }

    /// The FFN's HC pre, which writes the shared expert's input
    /// (`ffn_gpu::Workspace::shared_io`). It, a shared expert (this
    /// sequence's own, or a batch's) and `layer_after_shared` make
    /// `layer_ffn`.
    fn ffn_hc_pre(
        &mut self,
        model: &Forward<'_>,
        stages: &mut StageEncoder<'_>,
        id: usize,
    ) -> Result<()> {
        self.ffn
            .encode_hc_pre(
                model.ctx,
                stages.enc(),
                &model.config,
                &model.layers[id],
                id,
                &self.half,
                &self.pre,
            )
            .map_err(|e| e.to_string())
    }

    /// The FFN's routed experts and combine after its shared expert, on
    /// separate encoders when `ffn_split_encoders()`.
    fn layer_after_shared(
        &mut self,
        model: &Forward<'_>,
        stages: &mut StageEncoder<'_>,
        id: usize,
    ) -> Result<()> {
        self.layer_after_shared_with_router(model, stages, id, false)
    }

    fn layer_after_shared_with_router(
        &mut self,
        model: &Forward<'_>,
        stages: &mut StageEncoder<'_>,
        id: usize,
        router_ready: bool,
    ) -> Result<()> {
        let (ctx, c, l) = (model.ctx, &model.config, &model.layers[id]);
        let split = ffn_split_encoders();
        let err = |e: metal::MetalError| e.to_string();
        if split {
            stages.split();
        }
        if router_ready {
            self.ffn
                .encode_routed_after_router(ctx, stages.enc(), c, l, id, &self.half)
                .map_err(err)?;
        } else {
            self.ffn
                .encode_routed_experts(ctx, stages.enc(), c, l, id, &self.half)
                .map_err(err)?;
        }
        if split {
            stages.split();
        }
        self.ffn_combine(model, stages, id)
    }

    /// The FFN's combine (routed sum, shared output and HC post) into `x`.
    fn ffn_combine(
        &mut self,
        model: &Forward<'_>,
        stages: &mut StageEncoder<'_>,
        id: usize,
    ) -> Result<()> {
        let (ctx, c, l) = (model.ctx, &model.config, &model.layers[id]);
        self.ffn
            .encode_combine(ctx, stages.enc(), c, l, id, &self.half, &self.x)
            .map_err(|e| e.to_string())
    }

    /// `layer_staged` up to the FFN: HC pre, attention, HC post.
    fn layer_until_ffn(
        &mut self,
        model: &Forward<'_>,
        stages: &mut StageEncoder<'_>,
        id: usize,
        position: usize,
        snapshot: Option<&capture::Snapshot>,
        ced: bool,
    ) -> Result<()> {
        self.attention_input(model, stages, id)?;
        let (ctx, enc, l) = (model.ctx, stages.enc(), &model.layers[id].attention);
        let output = if ced {
            self.attention
                .encode_ced_scalar(ctx, enc, id, position, l, &self.normalized)?
        } else {
            if fold_finite() {
                // The post that reads the output checks it (attention_output).
                self.attention.defer_finite();
            }
            self.attention
                .encode(ctx, enc, id, position, l, &self.normalized)?
        }
        .clone();
        self.attention_output(model, stages, id, position, &output, snapshot)
    }

    /// The attention's HC pre: writes its input (`normalized`).
    fn attention_input(
        &mut self,
        model: &Forward<'_>,
        stages: &mut StageEncoder<'_>,
        id: usize,
    ) -> Result<()> {
        let incoming = if id == 0 {
            &self.initial_pre
        } else {
            self.ffn.next_pre()
        };
        metal::dispatch_profile_label("hc_pre", Some(id));
        self.normalize_scalar_input(model, stages.enc(), id, &self.x, incoming)?;
        stages.boundary();
        Ok(())
    }

    /// The attention's HC post of its `output` (and any snapshot capture).
    fn attention_output(
        &mut self,
        model: &Forward<'_>,
        stages: &mut StageEncoder<'_>,
        id: usize,
        position: usize,
        output: &MetalTensor,
        snapshot: Option<&capture::Snapshot>,
    ) -> Result<()> {
        let ctx = model.ctx;
        let c = &model.config;
        let l = &model.layers[id];
        stages.boundary();
        let enc = stages.enc();
        metal::dispatch_profile_label("hc_post", Some(id));
        let wide = hc_gpu::wide(
            &l.attn_hc,
            c.hidden,
            &self.x,
            &self.collapsed,
            &self.normalized,
            &self.constants[id][2],
        );
        // A deferred finite check of the attention output rides in the wide
        // post that reads it; otherwise it runs on its own, as before.
        let finite = self.attention.take_finite_pending();
        if finite && !wide {
            self.attention.encode_finite(ctx, enc)?;
        }
        hc_gpu::encode_post(
            ctx,
            enc,
            c,
            wide,
            &self.constants[id],
            hc_gpu::HcPostSite {
                block: output,
                residual: &self.x,
                mix: &self.raw,
                pre: &self.pre,
                post: &self.post,
                combination: &self.comb,
                output: &self.half,
            },
            (finite && wide).then(|| self.attention.status()),
        )
        .map_err(|e| e.to_string())?;
        if let Some(snapshot) = snapshot {
            self.attention
                .capture(ctx, enc, snapshot, &self.normalized, id, position)?;
        }
        stages.boundary();
        Ok(())
    }

    pub(super) fn run(
        &mut self,
        model: &Forward<'_>,
        position: usize,
        token: usize,
        rows: &engram::LayerRows,
        cancel: Option<&AtomicBool>,
        trace: Option<&mut dyn FnMut(LayerTrace<'_>) -> Result<()>>,
        capture: Option<&mut dyn capture::Capture>,
        with_logits: bool,
    ) -> Result<Vec<f32>> {
        self.run_prepared(
            model,
            position,
            token,
            rows,
            cancel,
            trace,
            capture,
            with_logits,
            None,
        )
    }

    /// One production decode step as up to three command buffers (see
    /// `split_submission`): [layers before the first Engram layer], then the
    /// Engram projections and `SPLIT_SUBMIT_MIDDLE_LAYERS` layers, then the
    /// rest and the head. The first is committed before the host reads the
    /// Engram rows. Cancellation is honored only before the first commit;
    /// every committed command is waited for, even after an encode error,
    /// before returning.
    fn submit_split(
        &mut self,
        model: &Forward<'_>,
        position: usize,
        rows: &engram::LayerRows,
        cancel: Option<&AtomicBool>,
        with_logits: bool,
    ) -> Result<()> {
        let ctx = model.ctx;
        let c = &model.config;
        let end = model.layers.len();
        let lead = self
            .engrams
            .iter()
            .map(|slot| slot.layer)
            .min()
            .unwrap_or(0)
            .min(end);
        let middle = (lead + SPLIT_SUBMIT_MIDDLE_LAYERS).min(end);
        cancelled(cancel)?;
        let started = profile::start();
        let _wall = profile::Wall("gpu_step", [position, 0, end, 0], started);
        let mut committed: Vec<
            objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLCommandBuffer>>,
        > = Vec::new();
        // Opt-in clocks on the existing production submissions. These do not
        // introduce encoders, barriers, commands or waits.
        let mut submit_times = started.map(|_| Vec::with_capacity(3));
        let encoded = (|| -> Result<()> {
            let segments = [
                (0..lead, false, false),
                (lead..middle, true, false),
                (middle..end, false, true),
            ];
            for (index, (range, engram_projection, head)) in segments.into_iter().enumerate() {
                if index == 1 {
                    // The lead layers are running; read this token's rows.
                    let _engram = profile::Wall(
                        "decode_engram_rows",
                        [position, self.engrams.len(), 0, 0],
                        profile::start(),
                    );
                    let layers: Vec<usize> = self.engrams.iter().map(|slot| slot.layer).collect();
                    let values = model.engram_rows.decode_layers(&layers, rows)?;
                    for (slot, values) in self.engrams.iter().zip(values) {
                        write(&slot.input, &values)?;
                    }
                }
                if range.is_empty() && !engram_projection && !head {
                    continue;
                }
                let segment_started = profile::start();
                let command = ctx
                    .queue
                    .commandBuffer()
                    .ok_or("Metal command buffer allocation")?;
                let mut stages = if solo_causal_enabled(ctx) {
                    StageEncoder::begin_causal(&command)
                } else {
                    StageEncoder::begin(&command, None)
                };
                let segment = (|| -> Result<()> {
                    if engram_projection {
                        for slot in &self.engrams {
                            let p = &model.layers[slot.layer].engram.as_ref().unwrap().projection;
                            p.encode(stages.enc(), &slot.input, &slot.projected)
                                .map_err(|e| e.to_string())?;
                        }
                    }
                    for id in range.clone() {
                        if let Some(slot) = self.engrams.iter().find(|slot| slot.layer == id) {
                            slot.gate
                                .encode(ctx, stages.enc(), &self.x, &slot.projected, 1)?;
                        }
                        self.layer_staged(model, &mut stages, id, position, None, false)?;
                        stages.causal_boundary(ctx).map_err(|e| e.to_string())?;
                    }
                    if head && with_logits {
                        metal::encode_mhc4_collapse(
                            ctx,
                            stages.enc(),
                            c.hidden,
                            &self.x,
                            self.ffn.next_pre(),
                            &self.collapsed,
                        )
                        .map_err(|e| e.to_string())?;
                        metal::encode_rms_norm_mul_rows_f32(
                            ctx,
                            stages.enc(),
                            &self.collapsed,
                            &self.norm,
                            &self.normalized,
                            1,
                            c.hidden,
                            c.norm_eps,
                        )
                        .map_err(|e| e.to_string())?;
                        model
                            .head
                            .encode(stages.enc(), &self.normalized, &self.logits)
                            .map_err(|e| e.to_string())?;
                    }
                    Ok(())
                })();
                let segment =
                    segment.and_then(|_| stages.finish_causal(ctx).map_err(|e| e.to_string()));
                if segment.is_err() {
                    stages.cancel_causal();
                }
                stages.end();
                segment?;
                if let (Some(times), Some(started)) = (&mut submit_times, segment_started) {
                    times.push((
                        index,
                        range.start,
                        range.end,
                        started.elapsed().as_secs_f64() * 1000.0,
                    ));
                }
                command.commit();
                committed.push(command);
            }
            Ok(())
        })();
        let encode_ms = started.map(|s| s.elapsed().as_secs_f64() * 1000.0);
        let wait = std::time::Instant::now();
        let mut waited: Result<()> = Ok(());
        for command in &committed {
            if let Err(error) = metal::wait_completed(command)
                && waited.is_ok()
            {
                waited = Err(error.to_string());
            }
        }
        let wait_ms = submit_times
            .as_ref()
            .map(|_| wait.elapsed().as_secs_f64() * 1000.0);
        if let Some(times) = submit_times {
            for ((index, start, end, encode_ms), command) in times.into_iter().zip(&committed) {
                profile::submitted_with_driver_scheduling(
                    "decode_submit",
                    [position, index, start, end],
                    encode_ms,
                    0.0,
                    encoded.is_ok() && waited.is_ok(),
                    command.GPUStartTime(),
                    command.GPUEndTime(),
                    || (command.kernelStartTime(), command.kernelEndTime()),
                );
            }
        }
        self.commands += committed.len();
        if let (Some(encode_ms), Some(wait_ms), Some(first), Some(last)) =
            (encode_ms, wait_ms, committed.first(), committed.last())
        {
            profile::submitted_with_driver_scheduling(
                "gpu_step",
                [position, 0, end, 0],
                encode_ms,
                wait_ms,
                encoded.is_ok() && waited.is_ok(),
                first.GPUStartTime(),
                last.GPUEndTime(),
                || (first.kernelStartTime(), last.kernelEndTime()),
            );
        }
        encoded?;
        waited?;
        let status = unsafe {
            *self
                .attention
                .status()
                .buffer
                .contents()
                .as_ptr()
                .cast::<i32>()
        };
        op::require(status == 0, &format!("GPU attention status {status}"))?;
        for id in 0..end {
            let status = self.ffn.status(id);
            op::require(
                status == metal::ROUTE_STATUS_READY,
                &format!("GPU FFN layer {id} route status {status}"),
            )?;
        }
        Ok(())
    }

    pub(super) fn run_prepared(
        &mut self,
        model: &Forward<'_>,
        position: usize,
        token: usize,
        rows: &engram::LayerRows,
        cancel: Option<&AtomicBool>,
        mut trace: Option<&mut dyn FnMut(LayerTrace<'_>) -> Result<()>>,
        mut capture: Option<&mut dyn capture::Capture>,
        with_logits: bool,
        prepared: Option<&[(usize, MetalTensor)]>,
    ) -> Result<Vec<f32>> {
        let c = &model.config;
        let ctx = model.ctx;
        let snapshots = if let Some(sink) = capture.as_ref().filter(|s| s.wants_position(position))
        {
            model
                .schedule
                .index_source_layers
                .iter()
                .copied()
                .map(|id| {
                    Ok((
                        id,
                        capture::Snapshot::new(
                            ctx,
                            c,
                            position,
                            id,
                            sink.is_checkpoint(position),
                            &model.schedule,
                        )?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        self.commands = 0;
        self.trace_copies = 0;
        {
            let _embedding =
                profile::Wall("decode_embedding", [position, 0, 0, 0], profile::start());
            let embedding = decode_rows(model.embedding, token, 1)?;
            write(&self.x, &embedding.repeat(4))?;
        }
        if split_submission()
            && prepared.is_none()
            && trace.is_none()
            && snapshots.is_empty()
            && !profile::stages()
            && !profile::dispatches()
        {
            self.submit_split(model, position, rows, cancel, with_logits)?;
            if !with_logits {
                return Ok(Vec::new());
            }
            let _readback = profile::Wall("decode_readback", [position, 0, 0, 0], profile::start());
            let logits = f32_slice(&self.logits)?;
            op::require(logits.iter().all(|v| v.is_finite()), "non-finite logits")?;
            return Ok(logits.to_vec());
        }
        let engram_rows = profile::Wall(
            "decode_engram_rows",
            [0, self.engrams.len(), 0, 0],
            profile::start(),
        );
        if prepared.is_none() {
            // All layers' rows are advised before any read: uncached rows are
            // SSD round trips that should overlap.
            let layers: Vec<usize> = self.engrams.iter().map(|slot| slot.layer).collect();
            let values = model.engram_rows.decode_layers(&layers, rows)?;
            for (slot, values) in self.engrams.iter().zip(values) {
                write(&slot.input, &values)?;
            }
        }
        drop(engram_rows);
        let captures = if trace.is_some() {
            (0..model.layers.len())
                .map(|_| {
                    Ok((
                        MetalTensor::zeros_dtype_unstaged(
                            ctx,
                            vec![(4 * c.hidden) as u64],
                            GgmlType::F32,
                        )
                        .map_err(|e| e.to_string())?,
                        MetalTensor::zeros_dtype_unstaged(ctx, vec![4], GgmlType::F32)
                            .map_err(|e| e.to_string())?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        {
            let (start, end) = (0, model.layers.len());
            cancelled(cancel)?;
            let started = profile::start();
            let _wall = profile::Wall("gpu_step", [position, start, end, 0], started);
            let command = ctx
                .queue
                .commandBuffer()
                .ok_or("Metal command buffer allocation")?;
            let samples = if profile::stages() {
                Some(
                    ctx.timestamp_sample_buffer(2 * decode_stage_count(end - start))
                        .map_err(|e| e.to_string())?,
                )
            } else {
                None
            };
            // Plain encoders begun under this guard split per dispatch, so it
            // must precede the step encoder; stage sampling excludes it.
            let dispatch_profile = if profile::dispatches() && samples.is_none() {
                Some(
                    metal::dispatch_profile_begin(ctx, DECODE_DISPATCH_PROFILE_CAPACITY)
                        .map_err(|e| e.to_string())?,
                )
            } else {
                None
            };
            metal::dispatch_profile_label("engram_projection", None);
            let mut stages = StageEncoder::begin(&command, samples.as_ref());
            let encoded = (|| -> Result<()> {
                for slot in &self.engrams {
                    if prepared.is_some() {
                        continue;
                    }
                    let p = &model.layers[slot.layer].engram.as_ref().unwrap().projection;
                    p.encode(stages.enc(), &slot.input, &slot.projected)
                        .map_err(|e| e.to_string())?;
                }
                for id in start..end {
                    cancelled(cancel)?;
                    stages.boundary();
                    metal::dispatch_profile_label("hc_pre", Some(id));
                    if let Some(slot) = self.engrams.iter().find(|slot| slot.layer == id) {
                        let projected = match prepared {
                            Some(rows) => {
                                &rows
                                    .iter()
                                    .find(|(layer, _)| *layer == id)
                                    .ok_or("missing prepared Engram projection")?
                                    .1
                            }
                            None => &slot.projected,
                        };
                        slot.gate.encode(ctx, stages.enc(), &self.x, projected, 1)?;
                    }
                    self.layer_staged(
                        model,
                        &mut stages,
                        id,
                        position,
                        snapshots
                            .iter()
                            .find(|(layer, _)| *layer == id)
                            .map(|(_, s)| s),
                        false,
                    )?;
                    if !captures.is_empty() {
                        metal::encode_copy_offset_f32(
                            ctx,
                            stages.enc(),
                            &self.x,
                            0,
                            &captures[id].0,
                            4 * c.hidden,
                        )
                        .map_err(|e| e.to_string())?;
                        metal::encode_copy_offset_f32(
                            ctx,
                            stages.enc(),
                            self.ffn.next_pre(),
                            0,
                            &captures[id].1,
                            4,
                        )
                        .map_err(|e| e.to_string())?;
                        self.trace_copies += 2;
                    }
                }
                stages.boundary();
                metal::dispatch_profile_label("head", None);
                if with_logits {
                    metal::encode_mhc4_collapse(
                        ctx,
                        stages.enc(),
                        c.hidden,
                        &self.x,
                        self.ffn.next_pre(),
                        &self.collapsed,
                    )
                    .map_err(|e| e.to_string())?;
                    metal::encode_rms_norm_mul_rows_f32(
                        ctx,
                        stages.enc(),
                        &self.collapsed,
                        &self.norm,
                        &self.normalized,
                        1,
                        c.hidden,
                        c.norm_eps,
                    )
                    .map_err(|e| e.to_string())?;
                    model
                        .head
                        .encode(stages.enc(), &self.normalized, &self.logits)
                        .map_err(|e| e.to_string())?;
                }
                Ok(())
            })();
            stages.end();
            encoded?;
            let encode_ms = started.map(|s| s.elapsed().as_secs_f64() * 1000.0);
            let wait = std::time::Instant::now();
            let result = metal::commit_and_wait(&command).map_err(|e| e.to_string());
            self.commands += 1;
            if let Some(encode_ms) = encode_ms {
                profile::submitted_with_driver_scheduling(
                    "gpu_step",
                    [position, start, end, 0],
                    encode_ms,
                    wait.elapsed().as_secs_f64() * 1000.0,
                    result.is_ok(),
                    command.GPUStartTime(),
                    command.GPUEndTime(),
                    || (command.kernelStartTime(), command.kernelEndTime()),
                );
            }
            result?;
            if let Some(guard) = dispatch_profile {
                profile::record_dispatches(
                    metal::dispatch_profile_finish(ctx, guard).map_err(|e| e.to_string())?,
                );
            }
            if let Some(samples) = &samples {
                let layers = end - start;
                let times = ctx
                    .resolve_timestamp_samples(samples, 2 * decode_stage_count(layers))
                    .map_err(|e| e.to_string())?;
                let interval = |stage: usize| (times[2 * stage], times[2 * stage + 1]);
                let (s, e) = interval(0);
                profile::gpu_interval_layer("decode_engram_projection", 1, 0, s, e);
                for layer in 0..layers {
                    for (k, name) in DECODE_LAYER_STAGES.iter().enumerate() {
                        let (s, e) = interval(1 + DECODE_LAYER_STAGES.len() * layer + k);
                        profile::gpu_interval_layer(name, 1, start + layer, s, e);
                    }
                }
                let (s, e) = interval(decode_stage_count(layers) - 1);
                profile::gpu_interval_layer("decode_head", 1, 0, s, e);
            }
            cancelled(cancel)?;
            let status = unsafe {
                *self
                    .attention
                    .status()
                    .buffer
                    .contents()
                    .as_ptr()
                    .cast::<i32>()
            };
            op::require(status == 0, &format!("GPU attention status {status}"))?;
            for id in start..end {
                let status = self.ffn.status(id);
                op::require(
                    status == metal::ROUTE_STATUS_READY,
                    &format!("GPU FFN layer {id} route status {status}"),
                )?;
            }
            if let Some(callback) = trace.as_mut() {
                for id in start..end {
                    callback(LayerTrace {
                        position,
                        layer: id,
                        hidden: f32_slice(&captures[id].0)?,
                        next_pre_mix: f32_slice(&captures[id].1)?,
                    })?;
                    cancelled(cancel)?;
                }
            }
            if let Some(sink) = capture.as_mut() {
                for (id, snapshot) in &snapshots {
                    if (start..end).contains(id) {
                        snapshot.deliver(c, position, *id, *sink)?;
                        cancelled(cancel)?;
                    }
                }
            }
        }
        if !with_logits {
            return Ok(Vec::new());
        }
        let _readback = profile::Wall("decode_readback", [position, 0, 0, 0], profile::start());
        let logits = f32_slice(&self.logits)?;
        op::require(logits.iter().all(|v| v.is_finite()), "non-finite logits")?;
        Ok(logits.to_vec())
    }
}
