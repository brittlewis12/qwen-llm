//! Bounded query tiles; compressor publication and discrete selection stay serial.
//! Raw SWA is layer-local in the scalar contract. Its old-window + chunk history
//! is consumed before this scratch is reused by the next layer. Shared compressed
//! KV/keys remain append-only, with each follower bounded by its query's length.
use super::*;

#[cfg(test)]
#[path = "query_batch/arithmetic.rs"]
mod arithmetic_tests;

#[cfg(test)]
#[path = "query_batch/lineage.rs"]
mod lineage_tests;

#[cfg(test)]
#[path = "query_batch/range.rs"]
mod range_tests;

pub(super) const TILE: usize = 512;

/// Skip source-mask-rejected eight-key panels in later F32 index layers for
/// ordinary 512..2048-row appends at depth 128K+ on M5 Ultra. Allowed scores
/// retain their MMA and head-sum order; no new tensors or precision changes.
/// Default on; 0/false/no restores full-domain scoring. Read per call for A/B.
const MASKED_REINDEX_ENV: &str = "QWEN_V41_MASKED_REINDEX";

crate::env_flag!(
    /// Exact compact launch for masked F32 index MMA; reuses long-selection pair scratch.
    /// Default on by recorded lead judgment; 0 restores the incumbent launch independently of radix coalescing.
    default_on masked_index_compact_env,
    "QWEN_V41_MASKED_INDEX_COMPACT"
);
fn masked_index_compact_enabled() -> bool {
    #[cfg(feature = "perf-ablations")]
    if let Some(
        super::super::PrefillExperiment::MaskedIndexCompact(enabled)
        | super::super::PrefillExperiment::IndexRadixCompose(enabled),
    ) = super::super::PREFILL_EXPERIMENT.with(|s| s.get())
    {
        return enabled;
    }
    masked_index_compact_env()
}

crate::env_flag!(
    /// Exact SIMD coalescing of masked negative-infinity radix histogram updates.
    /// Default on by recorded lead judgment; 0 restores per-key atomics independently of compact scoring.
    default_on radix_neg_inf_coalesce_env,
    "QWEN_V41_RADIX_NEG_INF_COALESCE"
);
fn radix_neg_inf_coalesce_enabled() -> bool {
    #[cfg(feature = "perf-ablations")]
    if let Some(
        super::super::PrefillExperiment::RadixCoalesce(enabled)
        | super::super::PrefillExperiment::IndexRadixCompose(enabled),
    ) = super::super::PREFILL_EXPERIMENT.with(|s| s.get())
    {
        return enabled;
    }
    radix_neg_inf_coalesce_env()
}

pub(super) fn compact_mask_ids(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    start: usize,
    first: usize,
    n: usize,
    mask: &MetalTensor,
    mask_stride: usize,
    ids: &MetalTensor,
    status: &MetalTensor,
) -> Result<()> {
    pipeline(ctx, enc, "compact_mask_ids")?;
    enc.set_bytes(
        0,
        &[start as u32, first as u32, n as u32, mask_stride as u32],
    );
    enc.set_tensor(1, mask);
    enc.set_tensor(2, ids);
    enc.set_tensor(3, status);
    enc.dispatch(
        MTLSize {
            width: 1,
            height: n,
            depth: 1,
        },
        MTLSize {
            width: 1024,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

pub(super) fn compact_index_scores(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    g: [usize; 6],
    q: &MetalTensor,
    weights: &MetalTensor,
    keys: &MetalTensor,
    scores: &MetalTensor,
    ids: &MetalTensor,
) -> Result<()> {
    let [start, ratio, last, first, n, stride] = g;
    pipeline(ctx, enc, "index_heads_rows_mma_compact")?;
    enc.set_bytes(0, &[start as u32, ratio as u32, 512u32, last as u32]);
    enc.set_bytes(1, &[128u32, 32, 4096, 32]);
    enc.set_bytes(2, &[stride as u32, n as u32, 8, 2048]);
    for (slot, tensor) in [(3, q), (4, weights), (5, keys), (6, scores), (8, ids)] {
        enc.set_tensor(slot, tensor);
    }
    enc.set_bytes(7, &(first as u32));
    enc.dispatch(
        MTLSize {
            width: 128,
            height: n,
            depth: 1,
        },
        MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

fn masked_reindex_enabled() -> bool {
    crate::env_flag::read_default_on(MASKED_REINDEX_ENV)
}

crate::env_flag!(
    /// Extend exact mask-skipping index scoring to ordinary 512..2048-row appends at 48K..128K on M5 Ultra. Qualified bitwise, native and three-agent serve; 0 restores the 128K eligibility threshold. The existing MASKED_REINDEX rollback still vetoes it.
    default_on masked_reindex_mid_env,
    "QWEN_V41_MASKED_REINDEX_MID"
);
crate::env_flag!(
    /// Extend exact mask-skipping index scoring to ordinary 128..511-row appends on M5 Ultra, using the existing depth threshold and MASKED_REINDEX veto. Qualified bitwise bundle, default on; 0 retains the qualified 512..2048-row range. No new tensors or arithmetic changes.
    default_on masked_reindex_short_env,
    "QWEN_V41_MASKED_REINDEX_SHORT"
);
fn masked_reindex_short_enabled() -> bool {
    #[cfg(feature = "perf-ablations")]
    if let Some(
        super::super::PrefillExperiment::MaskedReindexShort(enabled)
        | super::super::PrefillExperiment::AttentionBundle(enabled),
    ) = super::super::PREFILL_EXPERIMENT.with(|s| s.get())
    {
        return enabled;
    }
    masked_reindex_short_env()
}
crate::env_flag!(
    /// Use a D256/sixteen-simdgroup PV tile with normalized inverse-RoPE writeback on the M5 Ultra H64/D512/R64 tensor tier; K32 update order is retained. Qualified bitwise bundle, default on; 0 keeps D128/four-group PV.
    default_on pv_wide_env,
    "QWEN_V41_ATTN_PV_WIDE"
);
fn pv_wide_enabled() -> bool {
    #[cfg(feature = "perf-ablations")]
    if let Some(
        super::super::PrefillExperiment::PvWide(enabled)
        | super::super::PrefillExperiment::AttentionBundle(enabled),
    ) = super::super::PREFILL_EXPERIMENT.with(|s| s.get())
    {
        return enabled;
    }
    pv_wide_env()
}
crate::env_flag!(
    /// Let the wide PV epilogue also store the grouped F16 copy of the attention output that the output_a projections read, replacing the group_rows and F32-to-F16 convert dispatches (same F32 values, same round-to-nearest-even conversion; the F32 output is unchanged). Default off; `=1` enables it on the M5 Ultra wide PV path.
    default_off producer_f16_env,
    "QWEN_V41_PRODUCER_F16"
);
pub(super) fn producer_f16_enabled() -> bool {
    #[cfg(feature = "perf-ablations")]
    if let Some(super::super::PrefillExperiment::ProducerF16(enabled)) =
        super::super::PREFILL_EXPERIMENT.with(|s| s.get())
    {
        return enabled;
    }
    producer_f16_env()
}
fn masked_reindex_mid_enabled() -> bool {
    #[cfg(feature = "perf-ablations")]
    if let Some(super::super::PrefillExperiment::MaskedReindexMid(enabled)) =
        super::super::PREFILL_EXPERIMENT.with(|s| s.get())
    {
        return enabled;
    }
    masked_reindex_mid_env()
}

crate::env_flag!(
    /// Fuse the pruned-depth 4096-row compressor/key publication chain with the per-row RMS reduction tree on M5 Ultra; qualified bitwise and GPU-time A/B default on, set to 0 to restore per-row publication.
    default_on publication_4k_env,
    "QWEN_V41_PUBLICATION_4K"
);

pub(super) fn publication_4k_enabled() -> bool {
    #[cfg(feature = "perf-ablations")]
    if let Some(super::super::PrefillExperiment::Publication4k(enabled)) =
        super::super::PREFILL_EXPERIMENT.with(|s| s.get())
    {
        return enabled && metal::bf16_split_k_enabled();
    }
    publication_4k_env() && metal::bf16_split_k_enabled()
}

pub(super) fn publication_4k_qualified(ctx: &MetalContext) -> bool {
    ctx.device_facts().name == "Apple M5 Ultra" && publication_4k_enabled()
}

#[cfg(test)]
thread_local! {
    static OLD_HOST_LOOP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(in super::super) fn with_old_host_loop<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            OLD_HOST_LOOP.with(|flag| flag.set(self.0));
        }
    }
    let _restore = Restore(OLD_HOST_LOOP.with(|flag| flag.replace(true)));
    f()
}

fn range_host_enabled() -> bool {
    #[cfg(test)]
    if OLD_HOST_LOOP.with(|flag| flag.get()) {
        return false;
    }
    true
}

/// Mirrors only the two command-producing branches of prepared encode_inner_with.
fn command_free_prepared(
    ordinary: bool,
    owns: bool,
    publish: bool,
    index: bool,
    select: bool,
) -> bool {
    !(ordinary && owns && publish || index && select)
}

fn publication_row_geometry(
    unpruned: bool,
    long: bool,
    m5: bool,
    start: usize,
    rows: usize,
    long_enabled: bool,
    wide_enabled: bool,
) -> bool {
    unpruned
        || long
            && m5
            && start >= 32768
            && ((512..=2048).contains(&rows) || rows == 4096 && wide_enabled)
            && long_enabled
}

const HIER_K: usize = 512;
const HIER_PARTITION: usize = 4096;
const HIER_LIMIT: usize = 16384;

fn hier_partitions(length: usize) -> usize {
    if length <= HIER_PARTITION {
        0
    } else if length <= 8192 {
        2
    } else {
        4
    }
}

fn long_selection_tile(
    c: &Config,
    width: usize,
    rows: usize,
    capacity: usize,
    publish: bool,
) -> Option<usize> {
    let block_width = if publish {
        width.div_ceil(c.candidate_block)
    } else {
        0
    };
    let row_width = width.checked_add(block_width)?;
    (width > 0 && rows > 0 && row_width <= capacity).then(|| (capacity / row_width).min(rows))
}

/// Elements in two 4-byte allocations, independent of runtime rollback flags.
/// Capacity, not the current prefill length, determines the reusable pair slab.
pub(super) fn selection_shapes(
    c: &Config,
    capacity: usize,
    rows: usize,
    tile: usize,
) -> Result<[usize; 2]> {
    op::require(
        (1..=prefill::full_chunk_ceiling()).contains(&rows)
            && (1..=prefill::MAX_CHUNK_ROWS).contains(&tile),
        "selection scratch rows",
    )?;
    let unpruned = c
        .candidate_topk
        .checked_mul(c.candidate_block)
        .ok_or("selection unpruned extent overflow")?;
    let width = capacity.min(unpruned);
    let partitions = if c.index_topk == HIER_K {
        hier_partitions(width.min(HIER_LIMIT))
    } else {
        0
    };
    let t = rows.min(tile);
    Ok([
        checked_product(&[t, width])?,
        checked_product(&[t, partitions, HIER_K, 2])?,
    ])
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct SelectionOverrides {
    pub(super) per_row: bool,
    pub(super) split_sort: bool,
    pub(super) fuse_2048: bool,
    pub(super) no_hier: bool,
}

impl SelectionOverrides {
    fn env() -> Self {
        Self {
            per_row: std::env::var_os("QWEN_V41_SELECT_PER_ROW").is_some(),
            split_sort: std::env::var_os("QWEN_V41_SELECT_SPLIT_SORT").is_some(),
            fuse_2048: std::env::var_os("QWEN_V41_SELECT_FUSE_2048").is_some(),
            // Presence (including an empty value or "0") restores incumbent routing.
            no_hier: std::env::var_os("QWEN_V41_SELECT_NO_HIER").is_some(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SelectionRoute {
    All,
    Legacy,
    Fused2k,
    Fused4k,
    Hier(usize),
}

pub(super) fn selection_route(
    c: &Config,
    length: usize,
    flags: SelectionOverrides,
) -> SelectionRoute {
    if length <= c.index_topk {
        return SelectionRoute::All;
    }
    if flags.per_row
        || flags.split_sort
        || c.candidate_block == 0
        || length.div_ceil(c.candidate_block) > c.candidate_topk
    {
        return SelectionRoute::Legacy;
    }
    if c.index_topk <= 2048 {
        if length <= 2048 {
            return SelectionRoute::Fused2k;
        }
        if length <= 4096 && !flags.fuse_2048 {
            return SelectionRoute::Fused4k;
        }
    }
    if c.index_topk == HIER_K
        && (4097..=HIER_LIMIT).contains(&length)
        && !flags.no_hier
        && !flags.fuse_2048
    {
        return SelectionRoute::Hier(hier_partitions(length));
    }
    SelectionRoute::Legacy
}

/// Two serial dispatches, no submissions or retries. All addresses are tile-local
/// except selected output rows; the pair layout is compact for this dispatch's P.
pub(super) fn select_hier_rows(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    scores: &MetalTensor,
    pairs: &MetalTensor,
    selected: &MetalTensor,
    status: &MetalTensor,
    start: usize,
    ratio: usize,
    first: usize,
    n: usize,
    score_width: usize,
    partitions: usize,
) -> Result<()> {
    op::require(
        !enc.is_concurrent(),
        "hierarchical selection requires serial encoder",
    )?;
    op::require(
        ratio > 0
            && ratio <= u32::MAX as usize
            && n > 0
            && n <= tile_rows()
            && score_width <= u32::MAX as usize
            && matches!(partitions, 2 | 4),
        "hierarchical selection geometry",
    )?;
    let last = start
        .checked_add(first)
        .and_then(|v| v.checked_add(n))
        .ok_or("hierarchical selection position overflow")?;
    op::require(
        last <= u32::MAX as usize
            && last / ratio <= partitions * HIER_PARTITION
            && last / ratio <= score_width,
        "hierarchical selection visible extent",
    )?;
    selection_view(scores, checked_product(&[n, score_width])?, GgmlType::F32)?;
    selection_view(
        pairs,
        checked_product(&[n, partitions, HIER_K, 2])?,
        GgmlType::I32,
    )?;
    op::require(pairs.offset.is_multiple_of(8), "selection pair alignment")?;
    selection_view(
        selected,
        checked_product(&[
            first.checked_add(n).ok_or("selection row overflow")?,
            HIER_K,
        ])?,
        GgmlType::I32,
    )?;
    selection_view(status, 1, GgmlType::I32)?;
    pipeline(ctx, enc, "select_hier_local")?;
    enc.set_bytes(
        0,
        &[
            start as u32,
            ratio as u32,
            score_width as u32,
            partitions as u32,
        ],
    );
    enc.set_bytes(1, &[first as u32, n as u32, 0, 0]);
    enc.set_tensor(2, scores);
    enc.set_tensor(3, pairs);
    enc.set_tensor(4, status);
    enc.dispatch(
        MTLSize {
            width: partitions,
            height: n,
            depth: 1,
        },
        MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    pipeline(ctx, enc, "select_hier_merge")?;
    enc.set_tensor(2, pairs);
    enc.set_tensor(3, selected);
    enc.set_threadgroup_memory(0, partitions * HIER_K * 4);
    enc.set_threadgroup_memory(1, partitions * HIER_K * 4);
    enc.dispatch(
        MTLSize {
            width: 1,
            height: n,
            depth: 1,
        },
        MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

fn selection_view(t: &MetalTensor, count: usize, dtype: GgmlType) -> Result<()> {
    let end = (count as u64)
        .checked_mul(4)
        .and_then(|n| n.checked_add(t.offset));
    op::require(
        t.dtype == dtype
            && t.n_elements() >= count as u64
            && t.offset.is_multiple_of(4)
            && end.is_some_and(|end| end <= t.buffer.length() as u64),
        "selection buffer bounds/dtype",
    )
}

/// Rows per query batch tile. The default is the production width; the
/// environment override exists for same-binary A/B measurement of the width
/// itself and is read once per process.
pub(super) fn tile_rows() -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| {
        std::env::var("QWEN_V41_SINK_TILE")
            .ok()
            .and_then(|value| value.parse().ok())
            .filter(|&rows| (1..=prefill::MAX_CHUNK_ROWS).contains(&rows))
            .unwrap_or(TILE)
    })
}

crate::env_flag!(
    /// Batches the owner compressor/index publication over complete ratio groups; disabling restores the per-row chain for a same-binary A/B.
    default_on compress_rows_enabled,
    "QWEN_V41_COMPRESS_ROWS"
);

crate::env_flag!(
    /// Extend batched owner publication to long batched selection on M5 Ultra
    /// for 512..2048 rows at depth 32K+. No new buffers; complete ratio groups
    /// reuse the existing compressor/key kernel and head/tail rows stay serial.
    /// Disabling retains the per-row publication chain at pruned depths;
    /// QWEN_V41_COMPRESS_ROWS=0 still disables all batched publication.
    default_on compress_long_rows_enabled,
    "QWEN_V41_COMPRESS_LONG_ROWS"
);

crate::env_flag!(
    /// Routes wide index-score rows through the Metal 4 tensor tile; disabling restores the scalar/simd index kernel for a same-binary A/B.
    default_on index_tensor_enabled,
    "QWEN_V41_INDEX_TENSOR"
);

/// The cold Full prefill tile containing an absolute query position. Tiles
/// restart at each original chunk, even when the width does not divide it.
fn original_query_tile(
    prompt_rows: usize,
    chunk_rows: usize,
    position: usize,
    tile_rows: usize,
) -> Result<std::ops::Range<usize>> {
    op::require(
        (1..=prefill::MAX_CHUNK_ROWS).contains(&tile_rows)
            && (1..=prefill::full_chunk_ceiling()).contains(&chunk_rows),
        "original query tile width",
    )?;
    op::require(position < prompt_rows, "original query position")?;
    let chunk_start = position - position % chunk_rows;
    let chunk_end = chunk_start
        .checked_add((prompt_rows - chunk_start).min(chunk_rows))
        .ok_or("original query chunk overflow")?;
    let tile_start = chunk_start
        .checked_add((position - chunk_start) / tile_rows * tile_rows)
        .ok_or("original query tile overflow")?;
    let tile_end = tile_start
        .checked_add((chunk_end - tile_start).min(tile_rows))
        .ok_or("original query tile end overflow")?;
    Ok(tile_start..tile_end)
}

/// Physical span length and its Full arithmetic arity. Only CED decoder Rows
/// supply prompt_rows; ordinary Full and the uncompacted encoder stay physical.
fn query_tile_span(
    prompt_rows: Option<(usize, usize)>,
    position: usize,
    remaining: usize,
    tile_rows: usize,
) -> Result<(usize, usize)> {
    op::require(
        (1..=prefill::full_chunk_ceiling()).contains(&remaining)
            && (1..=prefill::MAX_CHUNK_ROWS).contains(&tile_rows),
        "query span geometry",
    )?;
    let end = position
        .checked_add(remaining)
        .ok_or("query span overflow")?;
    if let Some((prompt_rows, chunk_rows)) = prompt_rows {
        op::require(end <= prompt_rows, "query span outside original prompt")?;
        let original = original_query_tile(prompt_rows, chunk_rows, position, tile_rows)?;
        Ok((remaining.min(original.end - position), original.len()))
    } else {
        let n = remaining.min(tile_rows);
        Ok((n, n))
    }
}

#[cfg(test)]
thread_local! {
    static F32_ATTENTION_ROWS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(in super::super) fn with_f32_attention<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            F32_ATTENTION_ROWS.with(|flag| flag.set(self.0));
        }
    }
    let _restore = Restore(F32_ATTENTION_ROWS.with(|flag| flag.replace(true)));
    f()
}

/// Scratch planning and execution must agree on whether gathered F32 PV is reachable.
fn mma_geometry(c: &Config) -> bool {
    #[cfg(test)]
    if F32_ATTENTION_ROWS.with(|flag| flag.get()) {
        return false;
    }
    c.head_dim == MMA_DIM && c.heads.is_multiple_of(MMA_HEADS)
}

fn tensor_arithmetic(mma: bool, logical_arity: usize) -> bool {
    mma && logical_arity >= 128
}

/// Whether a tile with this logical arity takes the wide PV writeback. The
/// same predicate as the tensor/tensor64 chain in `sink_tile`, shared with
/// the producer pre-walk so both agree.
fn pv_wide_tile(c: &Config, ctx: &MetalContext, rows: usize, logical_arity: usize) -> bool {
    let mma = mma_geometry(c);
    let tensor = tensor_arithmetic(mma, logical_arity)
        && metal::moe_grouped_tensor_selected(ctx)
        && std::env::var_os("QWEN_V41_SINK_TENSOR").is_none_or(|v| v != "0");
    let tensor64 = tensor
        && c.heads == 64
        && c.head_dim == 512
        && std::env::var_os("QWEN_V41_SINK_TENSOR64").is_none_or(|v| v != "0");
    mma && tensor64
        && c.rope_dim == 64
        && (128..=4096).contains(&rows)
        && ctx.device_facts().name == "Apple M5 Ultra"
        && pv_wide_enabled()
}

pub(super) struct Scratch {
    pub(super) history: MetalTensor,
    pub(super) scores: MetalTensor,
    pub(super) attended: MetalTensor,
    pub(super) matrix: Option<ValueMatrix>,
    rows: usize,
    geometry: [usize; 5],
    prefix_view: bool,
}

impl Scratch {
    fn geometry(c: &Config) -> [usize; 5] {
        [c.window, c.head_dim, c.heads, c.index_topk, tile_rows()]
    }

    pub(super) fn shapes(c: &Config, rows: usize) -> Result<Vec<usize>> {
        op::require(
            (1..=prefill::full_chunk_ceiling()).contains(&rows),
            "query batch scratch rows",
        )?;
        let tile = rows.min(tile_rows());
        let mut sizes = vec![
            checked_product(&[
                c.window.checked_add(rows).ok_or("raw history extent")?,
                c.head_dim,
            ])?,
            checked_product(&[
                tile,
                c.heads,
                c.window
                    .checked_add(c.index_topk)
                    .and_then(|n| n.checked_add(1))
                    .ok_or("query score extent")?,
            ])?,
            checked_product(&[tile, c.heads, c.head_dim])?,
        ];
        if !mma_geometry(c) {
            for size in ValueMatrix::shapes(c)? {
                sizes.push(checked_product(&[tile, size])?);
            }
        }
        Ok(sizes)
    }

    pub(super) fn new(ctx: &MetalContext, c: &Config, rows: usize) -> Result<Self> {
        let sizes = Self::shapes(c, rows)?;
        let f = |i| tensor(ctx, sizes[i], GgmlType::F32);
        Ok(Self {
            rows,
            geometry: Self::geometry(c),
            prefix_view: false,
            history: f(0)?,
            scores: f(1)?,
            attended: f(2)?,
            matrix: if sizes.len() == 5 {
                Some(ValueMatrix {
                    values: f(3)?,
                    probabilities: f(4)?,
                })
            } else {
                None
            },
        })
    }

    pub(super) fn checked_prefix(&self, c: &Config, rows: usize) -> Result<Self> {
        prefill::checked_scratch_rows(self.rows, rows)?;
        op::require(
            !self.prefix_view && self.geometry == Self::geometry(c),
            "query scratch requires compatible original backing",
        )?;
        let backing = Self::shapes(c, self.rows)?;
        let active = Self::shapes(c, rows)?;
        op::require(
            self.matrix.is_some() == (active.len() == 5),
            "query scratch matrix backing missing/incompatible",
        )?;
        let f = |tensor, i| {
            prefill::checked_scratch_view(tensor, &[backing[i]], &[active[i]], GgmlType::F32)
        };
        Ok(Self {
            history: f(&self.history, 0)?,
            scores: f(&self.scores, 1)?,
            attended: f(&self.attended, 2)?,
            matrix: self
                .matrix
                .as_ref()
                .map(|matrix| -> Result<ValueMatrix> {
                    Ok(ValueMatrix {
                        values: f(&matrix.values, 3)?,
                        probabilities: f(&matrix.probabilities, 4)?,
                    })
                })
                .transpose()?,
            rows,
            geometry: self.geometry,
            prefix_view: true,
        })
    }
}

impl Rows {
    // Admission prices one allocation per entry. Round up rather than dropping
    // the fixed old-window prefix or underpricing a short final tile.
    pub(in super::super) fn tile_widths(c: &Config, rows: usize) -> Result<Vec<usize>> {
        Ok(Scratch::shapes(c, rows)?
            .into_iter()
            .map(|n| n.div_ceil(rows))
            .collect())
    }
}

#[cfg(test)]
mod scratch_prefix_geometry_tests {
    use super::*;

    #[test]
    fn long_selection_tile_requires_a_complete_score_and_publication_row() {
        let c = Config::default();
        let scratch = selection_shapes(&c, 32771, 2, 512).unwrap()[0];
        assert_eq!(scratch, 32768);
        assert_eq!(long_selection_tile(&c, 32770, 2, scratch, false), None);
        assert_eq!(long_selection_tile(&c, 32770, 2, scratch, true), None);
        assert_eq!(long_selection_tile(&c, 16385, 2, scratch, false), Some(1));
        assert_eq!(long_selection_tile(&c, 29127, 2, scratch, true), Some(1));
        assert_eq!(long_selection_tile(&c, 29128, 2, scratch, true), None);
        assert_eq!(long_selection_tile(&c, 29128, 2, scratch, false), Some(1));
        for publish in [false, true] {
            let width = 32770usize;
            let row = width
                + if publish {
                    width.div_ceil(c.candidate_block)
                } else {
                    0
                };
            assert_eq!(long_selection_tile(&c, width, 3, row - 1, publish), None);
            assert_eq!(long_selection_tile(&c, width, 3, row, publish), Some(1));
            assert_eq!(long_selection_tile(&c, width, 3, row * 2, publish), Some(2));
            assert_eq!(long_selection_tile(&c, width, 3, row * 4, publish), Some(3));
        }
        assert_eq!(long_selection_tile(&c, 0, 2, scratch, true), None);
        assert_eq!(long_selection_tile(&c, 32770, 0, usize::MAX, true), None);
        assert_eq!(
            long_selection_tile(&c, usize::MAX, 2, usize::MAX, true),
            None
        );
    }

    #[test]
    fn long_selection_tiles_keep_short_tails_safe_and_large_chunks_batched() {
        let c = Config::default();
        for prefix in [32768, 65536, 131072, 524288] {
            for rows in [2, 3, 5, 8, 32, 128, 512, 1024, 4096] {
                let end = prefix + rows;
                let scratch = selection_shapes(&c, end, rows, 512).unwrap()[0];
                for (ratio, publish) in [(1, true), (1, false), (2, false)] {
                    let width = end / ratio;
                    let row = width
                        + if publish {
                            width.div_ceil(c.candidate_block)
                        } else {
                            0
                        };
                    let expected = (row <= scratch).then(|| (scratch / row).min(rows));
                    let tile = long_selection_tile(&c, width, rows, scratch, publish);
                    assert_eq!(
                        tile, expected,
                        "prefix={prefix} rows={rows} ratio={ratio} publish={publish}"
                    );
                    if let Some(tile) = tile {
                        assert!((1..=rows).contains(&tile));
                        assert!(tile * row <= scratch);
                    }
                    if rows >= 512 {
                        assert!(tile.is_some(), "large chunks must retain batching");
                    }
                }
            }
        }
    }

    #[test]
    fn selected_4k_full_chunk_keeps_default_selection_tiles_bounded() {
        let c = Config::default();
        for capacity in [8192, 16384] {
            assert_eq!(
                selection_shapes(&c, capacity, 4096, 512).unwrap(),
                selection_shapes(&c, capacity, 2048, 512).unwrap()
            );
        }
    }

    #[test]
    fn query_prefix_shapes_recompute_history_span_and_matrix_tile_strides() {
        let c = Config {
            head_dim: 64,
            heads: 8,
            ..Config::default()
        };
        let backing = Scratch::shapes(&c, prefill::DEFAULT_CHUNK_ROWS).unwrap();
        let matrix = ValueMatrix::shapes(&c).unwrap();
        assert_eq!(matrix.len(), 2);
        for rows in [1, 3, 127, 512, prefill::DEFAULT_CHUNK_ROWS] {
            let active = Scratch::shapes(&c, rows).unwrap();
            let tile = rows.min(tile_rows());
            assert_eq!(active.len(), 5);
            assert_eq!(active[0], (c.window + rows) * c.head_dim);
            assert_eq!(active[1], tile * c.heads * (c.window + c.index_topk + 1));
            assert_eq!(active[2], tile * c.heads * c.head_dim);
            assert_eq!(active[3], tile * matrix[0]);
            assert_eq!(active[4], tile * matrix[1]);
            assert!(active.iter().zip(&backing).all(|(n, max)| n <= max));
        }
    }

    #[test]
    fn query_prefix_shapes_reject_invalid_rows_and_history_overflow() {
        let mut c = Config::default();
        assert!(Scratch::shapes(&c, 0).is_err());
        assert!(Scratch::shapes(&c, prefill::MAX_CHUNK_ROWS + 1).is_err());
        c.window = usize::MAX;
        assert!(Scratch::shapes(&c, 1).is_err());
    }

    #[test]
    fn selection_prefix_p4_backing_contains_compact_p2_and_p4_tiles() {
        let c = Config::default();
        let backing = selection_shapes(&c, 16384, prefill::DEFAULT_CHUNK_ROWS, 512).unwrap();
        for rows in [1, 3, 127, 512, prefill::DEFAULT_CHUNK_ROWS] {
            let tile = rows.min(512);
            for (capacity, partitions) in [(8192, 2), (16384, 4)] {
                let active = selection_shapes(&c, capacity, rows, 512).unwrap();
                assert_eq!(active[0], tile * capacity);
                assert_eq!(active[1], tile * partitions * HIER_K * 2);
                assert!(active.iter().zip(&backing).all(|(n, max)| n <= max));
            }
        }
    }
}

pub(super) fn rope_rows(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    input: &MetalTensor,
    output: &MetalTensor,
    frequencies: &MetalTensor,
    dim: usize,
    heads: usize,
    pairs: usize,
    start: usize,
    rows: usize,
    inverse_grouped: bool,
) -> Result<()> {
    // The grouped PV result is [head, query, dim]; this pass also restores
    // [query, head, dim], including the non-rotary coordinates.
    let pso = pipeline(ctx, enc, "rope_rows")?;
    enc.set_bytes(0, &[dim as u32, heads as u32, pairs as u32, start as u32]);
    enc.set_bytes(3, &[rows as u32, inverse_grouped as u32]);
    enc.set_tensor(1, input);
    enc.set_tensor(2, frequencies);
    enc.set_tensor(4, output);
    dispatch(enc, &pso, rows * heads * dim);
    Ok(())
}

/// Geometry the simdgroup-MMA sink tile kernels are written for.
const MMA_DIM: usize = 512;
const MMA_HEADS: usize = 16;

impl Workspace {
    /// The three steps below in order; production composes them itself so
    /// the stage profiler can sample each.
    #[cfg(test)]
    pub(in super::super) fn encode_rows(
        &mut self,
        ctx: &MetalContext,
        enc: &KernelEncoder,
        id: usize,
        start: usize,
        w: &Weights<'_>,
        input: &MetalTensor,
        rows: &Rows,
    ) -> Result<()> {
        self.encode_rows_prepare(ctx, enc, id, start, w, input, rows)?;
        self.encode_rows_serial(ctx, enc, id, start, w, input, rows)?;
        self.encode_rows_tiles(ctx, enc, id, start, rows)
    }

    /// Projections, RoPE, history gather and raw-ring publish for the chunk.
    pub(in super::super) fn encode_rows_prepare(
        &mut self,
        ctx: &MetalContext,
        enc: &KernelEncoder,
        id: usize,
        start: usize,
        w: &Weights<'_>,
        input: &MetalTensor,
        rows: &Rows,
    ) -> Result<()> {
        self.encode_rows_prepare_with_dense(ctx, enc, id, start, w, input, rows, None)
    }

    /// `encode_rows_prepare` with an optional per-chunk Q5_K dense preweight
    /// scratch; the public/test entry keeps the old signature and passes None.
    pub(in super::super) fn encode_rows_prepare_with_dense(
        &mut self,
        ctx: &MetalContext,
        enc: &KernelEncoder,
        id: usize,
        start: usize,
        w: &Weights<'_>,
        input: &MetalTensor,
        rows: &Rows,
        dense_weight: Option<&MetalTensor>,
    ) -> Result<()> {
        metal::dispatch_profile_label("attention_prepare", Some(id));
        op::require(!enc.is_concurrent(), "query batch requires serial encoder")?;
        op::require(
            self.active_batch().is_some_and(|b| {
                b.start == start && b.rows == rows.rows && b.layer == id && b.row == 0
            }),
            "query batch layer order",
        )?;
        validate_weights(&self.config, id, w, &self.schedule)?;
        valid_view(input, checked_product(&[self.config.hidden, rows.rows])?)?;
        let mode = self.global_mode(id, start, rows.rows)?;
        self.bind_ced_rows(id, start, rows)?;
        let history = self.row_history(id, start, rows.rows)?;
        self.prepare_rows_mode(ctx, enc, id, w, input, rows, mode, dense_weight)
            .map_err(|e| e.to_string())?;
        let c = &self.config;
        let constants = &self.constants[id];
        let needs_index = self.schedule.produces_index(id) && {
            let length = (start + rows.rows) / self.schedule.ratio(id);
            length > c.index_topk || length.div_ceil(c.candidate_block) > c.candidate_topk
        };
        let tile = tile_rows();
        for first in (0..rows.rows).step_by(tile) {
            let n = (rows.rows - first).min(tile);
            for (tensor, dim, heads) in [
                (&rows.query, c.head_dim, c.heads),
                (&rows.latent, c.head_dim, 1),
                (
                    &rows.index_query,
                    c.index_dim,
                    if needs_index { c.index_heads } else { 0 },
                ),
            ] {
                if heads == 0 || c.rope_dim == 0 {
                    continue;
                }
                let view = tensor.view_subrange(
                    (first * dim * heads) as u64,
                    vec![(dim * heads) as u64, n as u64],
                );
                rope_rows(
                    ctx,
                    enc,
                    &view,
                    &view,
                    &constants.frequencies,
                    dim,
                    heads,
                    c.rope_dim / 2,
                    start + first,
                    n,
                    false,
                )?;
            }
        }
        // Stage the post-RoPE query once in the shared half scratch; the
        // tensor64 score then reads half instead of re-converting F32 for
        // every 32-key panel. The scratch is reused by finish_rows later.
        if c.heads == 64
            && c.head_dim == 512
            && metal::moe_grouped_tensor_selected(ctx)
            && prefill_qhalf_enabled()
        {
            let half = rows.half.as_ref().ok_or("attention half scratch missing")?;
            let elements = (c.heads * c.head_dim)
                .checked_mul(rows.rows)
                .ok_or("attention query half extent overflow")?;
            let view = half
                .convert(ctx, enc, &rows.query, elements)
                .map_err(|e| e.to_string())?;
            *rows.query_half.borrow_mut() = Some(view);
        } else {
            *rows.query_half.borrow_mut() = None;
        }
        let raw = self.raw.view_subrange(
            (id * c.window * c.head_dim) as u64,
            vec![(c.window * c.head_dim) as u64],
        );
        let old = start - history.floor;
        let pso = pipeline(ctx, enc, "history")?;
        enc.set_bytes(
            0,
            &[
                c.head_dim as u32,
                c.window as u32,
                start as u32,
                rows.rows as u32,
            ],
        );
        enc.set_tensor(1, &raw);
        enc.set_tensor(2, &rows.latent);
        enc.set_tensor(3, &rows.tile.history);
        enc.set_bytes(4, &[old as u32, history.floor as u32]);
        dispatch(enc, &pso, (old + rows.rows) * c.head_dim);
        // Separate dispatch: no thread may overwrite the ring while another
        // still gathers its old prefix. Each physical slot has one writer.
        let pso = pipeline(ctx, enc, "publish_raw")?;
        dispatch(enc, &pso, rows.rows.min(c.window) * c.head_dim);
        rows.history.set(Some(history));
        Ok(())
    }

    /// Position-ordered compressor, index and selection transitions. For
    /// unpruned rows complete ratio-groups publish in one dispatch and the
    /// unaligned head/tail rows keep the per-row transition, then selection
    /// is batched over query tiles. Pruned rows batch only when the scratch
    /// can hold a complete score row and any candidate-publication scores.
    pub(in super::super) fn encode_rows_serial(
        &mut self,
        ctx: &MetalContext,
        enc: &KernelEncoder,
        id: usize,
        start: usize,
        w: &Weights<'_>,
        input: &MetalTensor,
        rows: &Rows,
    ) -> Result<()> {
        metal::dispatch_profile_label("attention_serial", Some(id));
        let range_host = range_host_enabled();
        let mode = if range_host {
            self.validate_serial_range(enc, id, start, w, input, rows)?
        } else {
            let mode = self.global_mode(id, start, rows.rows)?;
            self.validate_global_mode(id, start + rows.rows - 1, mode)?;
            mode
        };
        let c = &self.config;
        let hidden = c.hidden;
        let owner = self.schedule.owner_slot(id);
        let (unpruned_batch, long_batch) = self.selection_batches(
            id,
            start,
            rows.rows,
            rows.select_scores.n_elements() as usize,
        );
        let batched = unpruned_batch || long_batch;
        let owner_batch =
            self.owner_batch_enabled(ctx, id, start, rows.rows, unpruned_batch, long_batch, mode);
        let (head, body, _tail) = if owner_batch {
            self.publish_owner_rows(
                ctx,
                enc,
                id,
                start,
                rows.rows,
                w,
                &rows.compressor_value,
                &rows.compressor_gate,
            )?
        } else {
            (0, 0, 0)
        };
        let body_end = head + body;
        let mut row = 0;
        while row < rows.rows {
            let publish = body == 0 || row < head || row >= body_end;
            if range_host
                && command_free_prepared(
                    mode == GlobalKvMode::Ordinary,
                    self.schedule.owns_kv(id),
                    publish,
                    owner.is_some() && self.schedule.produces_index(id),
                    !batched,
                )
            {
                let end = if !publish { body_end } else { rows.rows };
                self.advance_prepared_range(id, start + row, end - row)?;
                row = end;
                continue;
            }
            self.encode_batch_row_mode(
                ctx,
                enc,
                id,
                start + row,
                w,
                &prefill::row(input, hidden, row),
                rows,
                row,
                publish,
                !batched,
                mode,
            )?;
            row += 1;
        }
        if long_batch {
            self.select_rows_long(ctx, enc, id, start, rows)?;
        } else if batched {
            let tile = tile_rows();
            for first in (0..rows.rows).step_by(tile) {
                self.select_rows_unpruned(
                    ctx,
                    enc,
                    id,
                    start,
                    rows,
                    first,
                    (rows.rows - first).min(tile),
                )?;
            }
        }
        #[cfg(test)]
        super::super::ced::tests::chunked::encode_control_probes(
            ctx,
            enc,
            id,
            start,
            rows.rows,
            &rows.selected,
            &rows.candidates,
        )?;
        Ok(())
    }

    pub(super) fn selection_batches(
        &self,
        id: usize,
        start: usize,
        rows: usize,
        score_capacity: usize,
    ) -> (bool, bool) {
        let c = &self.config;
        let ratio = self.schedule.ratio(id);
        let last_length = (start + rows) / ratio.max(1);
        let selector = self.schedule.produces_index(id)
            && self.schedule.owner_slot(id).is_some()
            && ratio > 0
            && std::env::var_os("QWEN_V41_SELECT_PER_ROW").is_none();
        let unpruned = selector && last_length.div_ceil(c.candidate_block) <= c.candidate_topk;
        let long = selector
            && !unpruned
            && super::select_radix_enabled()
            && super::index_ilp_supported(c)
            && long_selection_tile(
                c,
                last_length,
                rows,
                score_capacity,
                self.schedule.candidate_source_layer == Some(id),
            )
            .is_some();
        (unpruned, long)
    }

    pub(super) fn owner_batch_enabled(
        &self,
        ctx: &MetalContext,
        id: usize,
        start: usize,
        rows: usize,
        unpruned: bool,
        long: bool,
        mode: GlobalKvMode,
    ) -> bool {
        // Publication arithmetic follows Full's actual selector and row shape.
        // CED must use the same decision, including the pruned-depth rollback.
        publication_row_geometry(
            unpruned,
            long,
            ctx.device_facts().name == "Apple M5 Ultra",
            start,
            rows,
            compress_long_rows_enabled(),
            publication_4k_enabled(),
        ) && mode == GlobalKvMode::Ordinary
            && self.schedule.owns_kv(id)
            && compress_rows_enabled()
    }

    fn validate_serial_range(
        &self,
        enc: &KernelEncoder,
        id: usize,
        start: usize,
        w: &Weights<'_>,
        input: &MetalTensor,
        rows: &Rows,
    ) -> Result<GlobalKvMode> {
        op::require(
            !enc.is_concurrent(),
            "GPU attention requires serial encoder",
        )?;
        let b = self.active_batch().ok_or("attention batch missing")?;
        op::require(
            b.start == start && b.rows == rows.rows && b.row == 0,
            "query batch layer order",
        )?;
        b.advanced(id, start, rows.rows)?;
        let end = start
            .checked_add(rows.rows)
            .ok_or("attention serial range overflow")?;
        op::require(end <= self.capacity, "GPU attention order/capacity")?;
        validate_weights(&self.config, id, w, &self.schedule)?;
        valid_view(input, checked_product(&[self.config.hidden, rows.rows])?)?;
        let mode = self.global_mode(id, start, rows.rows)?;
        self.validate_global_mode(id, start, mode)?;
        self.validate_global_mode(id, end - 1, mode)?;
        Ok(mode)
    }

    /// Batched unpruned selection: prepare ids/masks, compute index scores,
    /// then fused <=4K, bounded hierarchical top512, or incumbent sorting. Pruning
    /// (block scores/keep) is not reached before 16,385 visible keys and
    /// stays on the per-row path.
    fn select_rows_unpruned(
        &mut self,
        ctx: &MetalContext,
        enc: &KernelEncoder,
        id: usize,
        start: usize,
        rows: &Rows,
        first: usize,
        n: usize,
    ) -> Result<()> {
        let c = &self.config;
        let owner = self
            .schedule
            .owner_slot(id)
            .ok_or("missing selection owner")?;
        let ratio = self.schedule.ratio(id);
        let publish = self.schedule.candidate_source_layer == Some(id);
        let last_length = (start + first + n) / ratio;
        let selected_stride = c.index_topk;
        let candidates_stride = self.capacity.div_ceil(c.candidate_block);
        let select_width = Rows::select_width(c, self.capacity);
        // The tile can contain both all-selected rows (length <= top_k) and
        // top-k rows. The last row may be top-k, so bound the x grid by the
        // tile's maximum visible all-selected extent, not by the last row.
        let all_bound = last_length.min(c.index_topk);
        let grid_w = all_bound.max(if publish {
            last_length.div_ceil(c.candidate_block)
        } else {
            0
        });
        if grid_w > 0 {
            pipeline(ctx, enc, "selection_prepare_rows")?;
            enc.set_bytes(
                0,
                &[
                    start as u32,
                    ratio as u32,
                    c.index_topk as u32,
                    c.candidate_block as u32,
                ],
            );
            enc.set_bytes(
                1,
                &[
                    selected_stride as u32,
                    candidates_stride as u32,
                    n as u32,
                    publish as u32,
                ],
            );
            enc.set_tensor(2, &rows.selected);
            enc.set_tensor(3, &rows.candidates);
            enc.set_bytes(4, &(first as u32));
            enc.dispatch(
                MTLSize {
                    width: grid_w.div_ceil(256),
                    height: n,
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
        }
        if last_length > c.index_topk {
            let tensor_index = c.index_heads == 32
                && c.index_dim == 128
                && metal::moe_grouped_tensor_selected(ctx)
                && index_tensor_enabled();
            let reused = if tensor_index && c.index_topk == 512 {
                if let Some(pairs) = rows.select_pairs.as_ref() {
                    metal::try_encode_v41_root_index_reuse(
                        ctx,
                        enc,
                        &metal::V41RootIndexReuse {
                            query: &rows.index_query,
                            weights: &rows.index_weights,
                            keys: &self.owners[owner].keys,
                            scores: &rows.select_scores,
                            scratch: pairs,
                        },
                        start,
                        ratio,
                        first,
                        n,
                        select_width,
                        4,
                    )
                    .map_err(|e| e.to_string())?
                } else {
                    false
                }
            } else {
                false
            };
            if !reused {
                if tensor_index {
                    tensor_pipeline(ctx, enc, "index_scores_tensor")?;
                } else {
                    pipeline(ctx, enc, "index_heads_rows")?;
                }
                enc.set_bytes(
                    0,
                    &[
                        start as u32,
                        ratio as u32,
                        c.index_topk as u32,
                        last_length as u32,
                    ],
                );
                enc.set_bytes(
                    1,
                    &[
                        c.index_dim as u32,
                        c.index_heads as u32,
                        (c.index_heads * c.index_dim) as u32,
                        c.index_heads as u32,
                    ],
                );
                enc.set_bytes(2, &[select_width as u32, n as u32, 0, 0]);
                enc.set_tensor(3, &rows.index_query);
                enc.set_tensor(4, &rows.index_weights);
                enc.set_tensor(5, &self.owners[owner].keys);
                enc.set_tensor(6, &rows.select_scores);
                enc.set_bytes(7, &(first as u32));
                enc.dispatch(
                    MTLSize {
                        width: if tensor_index {
                            1
                        } else {
                            last_length.div_ceil(8)
                        },
                        height: n,
                        depth: 1,
                    },
                    MTLSize {
                        width: if tensor_index { 128 } else { 256 },
                        height: 1,
                        depth: 1,
                    },
                );
            }
            let route = selection_route(c, last_length, SelectionOverrides::env());
            if let SelectionRoute::Hier(partitions) = route {
                select_hier_rows(
                    ctx,
                    enc,
                    &rows.select_scores,
                    rows.select_pairs
                        .as_ref()
                        .ok_or("missing hierarchical selection scratch")?,
                    &rows.selected,
                    &self.status,
                    start,
                    ratio,
                    first,
                    n,
                    select_width,
                    partitions,
                )?;
            } else if matches!(route, SelectionRoute::Fused2k | SelectionRoute::Fused4k) {
                pipeline(
                    ctx,
                    enc,
                    if route == SelectionRoute::Fused4k {
                        "select_fused_rows_4k"
                    } else {
                        "select_fused_rows"
                    },
                )?;
                enc.set_bytes(
                    0,
                    &[
                        start as u32,
                        ratio as u32,
                        c.index_topk as u32,
                        select_width as u32,
                    ],
                );
                enc.set_bytes(1, &[first as u32, n as u32, 0, 0]);
                enc.set_tensor(2, &rows.select_scores);
                enc.set_tensor(3, &rows.selected);
                enc.set_tensor(4, &self.status);
                enc.dispatch(
                    MTLSize {
                        width: 1,
                        height: n,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
            } else {
                for row in first..first + n {
                    let length = (start + row + 1) / ratio;
                    if length <= c.index_topk {
                        continue;
                    }
                    let scores = rows.select_scores.view_subrange(
                        ((row - first) * select_width) as u64,
                        vec![select_width as u64],
                    );
                    let selected = std::mem::replace(
                        &mut self.selected,
                        prefill::row(&rows.selected, selected_stride, row),
                    );
                    let candidates = std::mem::replace(
                        &mut self.candidates,
                        prefill::row(&rows.candidates, candidates_stride, row),
                    );
                    let result = (|| -> Result<()> {
                        self.sort(ctx, enc, &scores, length, false)?;
                        let pso = pipeline(ctx, enc, "chronological")?;
                        enc.set_bytes(0, &(c.index_topk as u32));
                        enc.set_tensor(1, &self.sort_ids);
                        enc.set_tensor(2, &self.selected);
                        dispatch(enc, &pso, c.index_topk);
                        Ok(())
                    })();
                    self.selected = selected;
                    self.candidates = candidates;
                    result?;
                }
            }
        }
        Ok(())
    }

    /// Batched selection for a chunk whose visible keys exceed the unpruned
    /// selectors' domain. Rows are processed in sub-tiles sized so their F32
    /// score rows fit the existing `select_scores` scratch: all-selected rows
    /// and unpruned source masks are prepared as on the unpruned path, every
    /// other row gets the one-row path's F32 index scores, the source layer
    /// publishes pruned rows' candidate blocks, and radix selection writes
    /// chronological top-k IDs (consumer layers restrict pruned rows to their
    /// candidate blocks). Same selected sets as the one-row path.
    pub(super) fn select_rows_long(
        &mut self,
        ctx: &MetalContext,
        enc: &KernelEncoder,
        id: usize,
        start: usize,
        rows: &Rows,
    ) -> Result<()> {
        let c = &self.config;
        let owner = self
            .schedule
            .owner_slot(id)
            .ok_or("missing selection owner")?;
        let ratio = self.schedule.ratio(id);
        let publish = self.schedule.candidate_source_layer == Some(id);
        let mask = self
            .schedule
            .candidate_source_layer
            .is_some_and(|source| id > source);
        let width = (start + rows.rows) / ratio;
        let block_width = if publish {
            width.div_ceil(c.candidate_block)
        } else {
            0
        };
        let capacity = rows.select_scores.n_elements() as usize;
        // Score rows, then (source layer) block-score rows, in one scratch.
        let tile = long_selection_tile(c, width, rows.rows, capacity, publish)
            .ok_or("long selection score width")?;
        let block_scores = publish.then(|| {
            rows.select_scores
                .view_subrange((tile * width) as u64, vec![(tile * block_width) as u64])
        });
        let candidates_stride = self.capacity.div_ceil(c.candidate_block);
        let compact = mask
            && ratio == 1
            && c.candidate_block == 8
            && c.candidate_topk == 2048
            && c.index_topk == 512
            && masked_index_compact_enabled()
            && masked_reindex_enabled()
            && super::select_grid_enabled()
            && super::index_ilp_supported(c)
            && (start >= 131_072 || start >= 49_152 && masked_reindex_mid_enabled())
            && ((512..=2048).contains(&rows.rows)
                || (128..512).contains(&rows.rows) && masked_reindex_short_enabled())
            && self.global_mode(id, start, rows.rows)? == GlobalKvMode::Ordinary
            && ctx.device_facts().name == "Apple M5 Ultra";
        let compact_ids = rows
            .select_pairs
            .as_ref()
            .filter(|ids| compact && ids.n_elements() as usize >= rows.rows * 2048);
        if let Some(ids) = compact_ids {
            compact_mask_ids(
                ctx,
                enc,
                start,
                0,
                rows.rows,
                &rows.candidates,
                candidates_stride,
                ids,
                &self.status,
            )?;
        }
        for first in (0..rows.rows).step_by(tile) {
            let n = (rows.rows - first).min(tile);
            let last_length = (start + first + n) / ratio;
            let grid_w = last_length.min(c.index_topk).max(if publish {
                last_length.div_ceil(c.candidate_block)
            } else {
                0
            });
            if grid_w > 0 {
                pipeline(ctx, enc, "selection_prepare_rows")?;
                enc.set_bytes(
                    0,
                    &[
                        start as u32,
                        ratio as u32,
                        c.index_topk as u32,
                        c.candidate_block as u32,
                    ],
                );
                enc.set_bytes(
                    1,
                    &[
                        c.index_topk as u32,
                        candidates_stride as u32,
                        n as u32,
                        publish as u32,
                    ],
                );
                enc.set_tensor(2, &rows.selected);
                enc.set_tensor(3, &rows.candidates);
                enc.set_bytes(4, &(first as u32));
                enc.dispatch(
                    MTLSize {
                        width: grid_w.div_ceil(256),
                        height: n,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
            }
            if last_length <= c.index_topk {
                continue;
            }
            // Later index layers already restrict selection to the source
            // layer's candidates. At long depth, avoid scoring rejected blocks.
            let masked_index = mask
                && ratio == 1
                && c.candidate_block == 8
                && c.candidate_topk == 2048
                && c.index_topk == 512
                && (start >= 131_072 || start >= 49_152 && masked_reindex_mid_enabled())
                && ((512..=2048).contains(&rows.rows)
                    || (128..512).contains(&rows.rows) && masked_reindex_short_enabled())
                && super::index_ilp_supported(c)
                && super::select_grid_enabled()
                && self.global_mode(id, start, rows.rows)? == GlobalKvMode::Ordinary
                && ctx.device_facts().name == "Apple M5 Ultra"
                && masked_reindex_enabled();
            let kernel = if masked_index {
                super::IndexRowsKernel::MmaMasked
            } else if super::select_grid_enabled() {
                super::IndexRowsKernel::Mma
            } else {
                super::IndexRowsKernel::Ilp
            };
            if let Some(ids) = compact_ids {
                compact_index_scores(
                    ctx,
                    enc,
                    [start, ratio, last_length, first, n, width],
                    &rows.index_query,
                    &rows.index_weights,
                    &self.owners[owner].keys,
                    &rows.select_scores,
                    ids,
                )?;
            } else {
                super::encode_index_scores_rows_kernel(
                    ctx,
                    enc,
                    c,
                    kernel,
                    [start, ratio, last_length, first, n, width],
                    &rows.index_query,
                    &rows.index_weights,
                    &self.owners[owner].keys,
                    &rows.select_scores,
                    masked_index.then_some((&rows.candidates, candidates_stride)),
                )?;
            }
            if let Some(block_scores) = &block_scores {
                pipeline(ctx, enc, "select_block_scores_rows")?;
                enc.set_bytes(
                    0,
                    &[
                        start as u32,
                        ratio as u32,
                        c.candidate_block as u32,
                        c.candidate_topk as u32,
                    ],
                );
                enc.set_bytes(
                    1,
                    &[width as u32, block_width as u32, n as u32, first as u32],
                );
                enc.set_tensor(2, &rows.select_scores);
                enc.set_tensor(3, block_scores);
                enc.dispatch(
                    MTLSize {
                        width: block_width.div_ceil(256),
                        height: n,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
                self.encode_radix_rows(
                    ctx,
                    enc,
                    start,
                    ratio,
                    block_scores,
                    rows,
                    [block_width, candidates_stride, n, 0],
                    [c.index_topk, first, c.candidate_topk, 1],
                )?;
            }
            self.encode_radix_rows(
                ctx,
                enc,
                start,
                ratio,
                &rows.select_scores,
                rows,
                [width, candidates_stride, n, mask as usize],
                [c.index_topk, first, c.candidate_topk, 0],
            )?;
        }
        Ok(())
    }

    /// One `select_radix_rows` dispatch over `n = b[2]` rows (see the kernel
    /// for the `b`/`c` argument layout).
    #[allow(clippy::too_many_arguments)]
    fn encode_radix_rows(
        &self,
        ctx: &MetalContext,
        enc: &KernelEncoder,
        start: usize,
        ratio: usize,
        scores: &MetalTensor,
        rows: &Rows,
        b: [usize; 4],
        c4: [usize; 4],
    ) -> Result<()> {
        let c = &self.config;
        let suffix = if b[3] != 0 && c4[3] == 0 && radix_neg_inf_coalesce_enabled() {
            "select_radix_rows_coalesced"
        } else {
            "select_radix_rows"
        };
        let pso = pipeline(ctx, enc, suffix)?;
        op::require(
            pso.maxTotalThreadsPerThreadgroup() >= 1024,
            "radix selection needs 1024-thread threadgroups",
        )?;
        enc.set_bytes(
            0,
            &[
                start as u32,
                ratio as u32,
                c.index_topk as u32,
                c.candidate_block as u32,
            ],
        );
        enc.set_bytes(1, &b.map(|v| v as u32));
        enc.set_bytes(2, &c4.map(|v| v as u32));
        enc.set_tensor(3, scores);
        enc.set_tensor(4, &rows.candidates);
        enc.set_tensor(5, &rows.selected);
        enc.set_tensor(6, &self.status);
        enc.dispatch(
            MTLSize {
                width: 1,
                height: b[2],
                depth: 1,
            },
            MTLSize {
                width: 1024,
                height: 1,
                depth: 1,
            },
        );
        Ok(())
    }

    /// Scores, softmax with sink, value accumulation and inverse RoPE per
    /// query tile.
    pub(in super::super) fn encode_rows_tiles(
        &self,
        ctx: &MetalContext,
        enc: &KernelEncoder,
        id: usize,
        start: usize,
        rows: &Rows,
    ) -> Result<()> {
        metal::dispatch_profile_label("attention_tiles", Some(id));
        let tile = tile_rows();
        rows.producer
            .set(self.producer_f16_chunk(ctx, id, start, rows)?);
        let mut first = 0;
        while first < rows.rows {
            let position = start.checked_add(first).ok_or("query position overflow")?;
            let (n, _) =
                self.query_rows_span(id, start, rows.rows, position, rows.rows - first, tile)?;
            self.sink_tile(ctx, enc, id, start, rows, first, n)?;
            first += n;
        }
        Ok(())
    }

    /// True when the chunk may skip the F32 attention output: the flag is on,
    /// every output_a reads halves (checked at prepare), and every tile takes
    /// the wide PV path, so each tile's epilogue stores the grouped F16 rows.
    /// Nothing else reads the F32 output; one tile off the wide path keeps
    /// the whole chunk on the unchanged group_rows + convert route.
    fn producer_f16_chunk(
        &self,
        ctx: &MetalContext,
        id: usize,
        start: usize,
        rows: &Rows,
    ) -> Result<bool> {
        if !producer_f16_enabled() || !rows.grouped_f16_ok.get() || rows.rows == 0 {
            return Ok(false);
        }
        let tile = tile_rows();
        let mut first = 0;
        while first < rows.rows {
            let position = start.checked_add(first).ok_or("query position overflow")?;
            let (n, arity) =
                self.query_rows_span(id, start, rows.rows, position, rows.rows - first, tile)?;
            if !pv_wide_tile(&self.config, ctx, rows.rows, arity) {
                return Ok(false);
            }
            first += n;
        }
        Ok(true)
    }

    fn query_rows_span(
        &self,
        id: usize,
        start: usize,
        rows: usize,
        position: usize,
        remaining: usize,
        tile: usize,
    ) -> Result<(usize, usize)> {
        let original = self.ced_decoder_prompt_rows(id, start, rows)?;
        if original.is_some()
            && let Some(chunk) = self.ced_query_chunk(position)?
        {
            return query_tile_span(
                Some((chunk.len(), chunk.len())),
                position - chunk.start,
                remaining.min(chunk.end - position),
                tile,
            );
        }
        query_tile_span(original, position, remaining, tile)
    }

    pub(super) fn sink_tile(
        &self,
        ctx: &MetalContext,
        enc: &KernelEncoder,
        id: usize,
        start: usize,
        rows: &Rows,
        first: usize,
        n: usize,
    ) -> Result<()> {
        let c = &self.config;
        op::require(
            n > 0 && n <= tile_rows() && first.checked_add(n).is_some_and(|end| end <= rows.rows),
            "query tile extent",
        )?;
        let position = start.checked_add(first).ok_or("query position overflow")?;
        let (span, logical_arity) =
            self.query_rows_span(id, start, rows.rows, position, n, tile_rows())?;
        op::require(span == n, "query tile crosses original Full tile")?;
        let history = match rows.history.get() {
            Some(history) => history,
            None if self.ced.is_none() => ced::HistoryRange {
                layer: id,
                start,
                floor: start - start.min(c.window),
                extent: start.min(c.window) + rows.rows,
            },
            None => return Err("CED history was not prepared".into()),
        };
        history.validate(id, start, rows.rows, c.window)?;
        let count = |p: usize| (p + 1).min(c.window) + self.selected_count(id, p);
        // Simdgroup-MMA QK^T and PV for the released geometry (512-wide
        // latent, head count a multiple of 16); other geometries keep the
        // scalar/gathered-GEMM path below.
        let mma = mma_geometry(c);
        #[cfg(test)]
        if !mma && !ValueMatrix::shapes(c)?.is_empty() {
            op::require(
                rows.tile.matrix.is_some(),
                "F32 attention scratch must be planned and allocated inside its arithmetic scope",
            )?;
        }
        // Preserve the incumbent per-query PV branch. Counts are monotone, so
        // at most one fixed tile per layer/chunk needs this extra boundary split.
        if !mma
            && rows.tile.matrix.is_some()
            && count(position) < 256
            && count(position + n - 1) >= 256
        {
            let split = (1..n).find(|&q| count(position + q) >= 256).unwrap();
            self.sink_tile(ctx, enc, id, start, rows, first, split)?;
            return self.sink_tile(ctx, enc, id, start, rows, first + split, n - split);
        }
        let padded = count(position + n - 1).div_ceil(32) * 32;
        // Heads of one query are rows, not separate grouped projections.
        let matrix = rows.tile.matrix.as_ref().filter(|_| count(position) >= 256);
        let query = rows.query.view_subrange(
            (first * c.heads * c.head_dim) as u64,
            vec![(c.heads * c.head_dim) as u64, n as u64],
        );
        let selected = rows.selected.view_subrange(
            (first * c.index_topk) as u64,
            vec![c.index_topk as u64, n as u64],
        );
        let attended = rows
            .tile
            .attended
            .view_subrange(0, vec![(c.head_dim * n) as u64, c.heads as u64]);
        enc.set_bytes(
            0,
            &[
                c.head_dim as u32,
                c.window as u32,
                c.index_topk as u32,
                (c.window + c.index_topk + 1) as u32,
            ],
        );
        enc.set_bytes(
            1,
            &[
                position as u32,
                history.floor as u32,
                history.extent as u32,
                self.schedule.ratio(id) as u32,
            ],
        );
        enc.set_bytes(11, &[padded as u32, c.heads as u32, n as u32, 0]);
        enc.set_tensor(2, &query);
        enc.set_tensor(3, &rows.tile.history);
        enc.set_tensor(
            4,
            self.schedule
                .owner_slot(id)
                .map_or(&rows.latent, |s| &self.owners[s].compressed),
        );
        enc.set_tensor(5, &selected);
        enc.set_tensor(6, &self.constants[id].sink);
        enc.set_tensor(7, &rows.tile.scores);
        enc.set_tensor(8, &attended);
        enc.set_tensor(10, &self.status);
        // Compaction must not change Full's QK/PV reduction tree. A physical
        // singleton can descend from a Tensor tile or from a short MMA tail.
        let tensor = tensor_arithmetic(mma, logical_arity)
            && metal::moe_grouped_tensor_selected(ctx)
            && std::env::var_os("QWEN_V41_SINK_TENSOR").is_none_or(|v| v != "0");
        // The wider-N score tile is the default tensor-tier form from 128
        // rows; `QWEN_V41_SINK_TENSOR32=0` restores the 16-key form.
        let score32 = tensor && std::env::var_os("QWEN_V41_SINK_TENSOR32").is_none_or(|v| v != "0");
        // All 64 heads in one threadgroup: 4x the tensor M and one key gather
        // per row. `QWEN_V41_SINK_TENSOR64=0` restores the 16-head blocks.
        let tensor64 = tensor
            && c.heads == 64
            && c.head_dim == 512
            && std::env::var_os("QWEN_V41_SINK_TENSOR64").is_none_or(|v| v != "0");
        if tensor64 {
            let qhalf = rows.query_half.borrow();
            let simdgroup_qk = qhalf.is_some()
                && prefill_qhalf_enabled()
                && prefill_qregister_enabled()
                && prefill_simdgroup_qk_enabled();
            if let Some(half) = qhalf.as_ref() {
                tensor_pipeline(
                    ctx,
                    enc,
                    if simdgroup_qk {
                        "score_simdgroup_qk"
                    } else if prefill_qregister_enabled() {
                        "score_tensor64_qregister"
                    } else {
                        "score_tensor64_qhalf"
                    },
                )?;
                let view = half.view_subrange(
                    (first * c.heads * c.head_dim) as u64,
                    vec![(c.heads * c.head_dim) as u64, n as u64],
                );
                enc.set_tensor(2, &view);
            } else {
                tensor_pipeline(ctx, enc, "score_tensor64")?;
            }
            enc.dispatch(
                MTLSize {
                    width: if simdgroup_qk {
                        count(position + n - 1).div_ceil(64)
                    } else {
                        1
                    },
                    height: n,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
        } else if tensor {
            tensor_pipeline(
                ctx,
                enc,
                if score32 {
                    "score_tensor32"
                } else {
                    "score_tensor"
                },
            )?;
            enc.dispatch(
                MTLSize {
                    width: c.heads / MMA_HEADS,
                    height: n,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
        } else if mma {
            pipeline(ctx, enc, "score_mma")?;
            enc.dispatch(
                MTLSize {
                    width: c.heads / MMA_HEADS,
                    height: n,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
        } else {
            enc.set_threadgroup_memory(0, c.head_dim * std::mem::size_of::<f32>());
            pipeline(ctx, enc, "score_rows_lane8")?;
            enc.dispatch(
                MTLSize {
                    width: count(position + n - 1).div_ceil(32),
                    height: c.heads,
                    depth: n,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
        }
        pipeline(ctx, enc, "softmax_rows")?;
        enc.dispatch(
            MTLSize {
                width: c.heads,
                height: n,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
        if mma {
            let wide = pv_wide_tile(c, ctx, rows.rows, logical_arity);
            // The chunk was pre-checked (encode_rows_tiles) so that every tile
            // takes the wide path and the epilogue writes the grouped F16
            // output_a input instead of the F32 attention output.
            let producer = rows.producer.get();
            op::require(!producer || wide, "producer F16 tile left the wide PV path")?;
            if wide {
                let pso = tensor_pipeline(
                    ctx,
                    enc,
                    if producer {
                        "pv_tensor64_wide_rope_grouped"
                    } else {
                        "pv_tensor64_wide_rope"
                    },
                )?;
                op::require(
                    pso.maxTotalThreadsPerThreadgroup() >= 512
                        && pso.staticThreadgroupMemoryLength()
                            <= ctx.device.maxThreadgroupMemoryLength(),
                    "wide PV pipeline resources",
                )?;
                enc.set_tensor(2, &query);
                enc.set_tensor(9, &self.constants[id].frequencies);
                enc.set_tensor(10, &self.status);
                enc.set_bytes(12, &((c.rope_dim / 2) as u32));
                if producer {
                    enc.set_tensor(13, &rows.grouped_f16(c)?);
                    enc.set_bytes(14, &[first as u32, rows.rows as u32, 0, c.groups as u32]);
                }
            } else if tensor64 {
                tensor_pipeline(ctx, enc, "pv_tensor64")?;
            } else if tensor {
                tensor_pipeline(ctx, enc, "pv_tensor")?;
            } else {
                pipeline(ctx, enc, "pv_mma")?;
            }
            enc.dispatch(
                MTLSize {
                    width: if tensor64 { 1 } else { c.heads / MMA_HEADS },
                    height: n,
                    depth: 1,
                },
                MTLSize {
                    width: if wide {
                        512
                    } else if tensor {
                        128
                    } else {
                        256
                    },
                    height: 1,
                    depth: 1,
                },
            );
            if wide {
                return Ok(());
            }
            let pso = pipeline(ctx, enc, "normalize_rows")?;
            dispatch(enc, &pso, n * c.heads * c.head_dim);
        } else if let Some(matrix) = matrix {
            pipeline(ctx, enc, "matrix_values_rows")?;
            enc.set_tensor(12, &matrix.values);
            enc.set_tensor(13, &matrix.probabilities);
            enc.dispatch(
                MTLSize {
                    width: padded / 16,
                    height: c.head_dim.max(c.heads).div_ceil(16),
                    depth: n,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
            metal::encode_mat_mat_grouped_f32(
                ctx,
                enc,
                &matrix
                    .values
                    .view_subrange(0, vec![padded as u64, c.head_dim as u64, n as u64]),
                &matrix
                    .probabilities
                    .view_subrange(0, vec![(padded * n) as u64, c.heads as u64]),
                &attended,
                padded,
                c.head_dim,
                n,
                c.heads,
            )
            .map_err(|e| e.to_string())?;
            let pso = pipeline(ctx, enc, "finite")?;
            enc.set_bytes(0, &((n * c.heads * c.head_dim) as u32));
            enc.set_tensor(1, &attended);
            enc.set_tensor(2, &self.status);
            dispatch(enc, &pso, n * c.heads * c.head_dim);
        } else {
            let pso = pipeline(ctx, enc, "output_rows")?;
            dispatch(enc, &pso, n * c.heads * c.head_dim);
        }
        rope_rows(
            ctx,
            enc,
            &attended,
            &query,
            &self.constants[id].frequencies,
            c.head_dim,
            c.heads,
            c.rope_dim / 2,
            position,
            n,
            true,
        )?;
        Ok(())
    }
}
