use super::*;

const MAX_OUTPUT_BYTES: usize = 32 * 1024 * 1024;
const ROW_WIDTH: usize = 256;
const COMBINED_TABLE: &str = "per_layer_token_embd.weight";

#[derive(Debug)]
pub(super) struct TableView {
    pub(super) layer: usize,
    pub(super) tensor: TensorDesc,
    pub(super) row_base: u64,
    pub(super) row_count: u64,
}

pub(super) fn is_table(name: &str) -> bool {
    name == COMBINED_TABLE || (name.starts_with("blk.") && name.ends_with(".engram_embd.weight"))
}

pub(super) fn resolve_tables(
    g: &GgufFile,
    hash: &HashConfig,
    main_layers: usize,
) -> Result<Vec<TableView>, LoadError> {
    let mut combined = None;
    let mut separate = BTreeMap::new();
    for t in g.tensors.iter().filter(|t| is_table(&t.name)) {
        if t.name == COMBINED_TABLE {
            if combined.replace(t).is_some() {
                return Err(invalid("duplicate combined Engram table"));
            }
        } else {
            let layer: usize = t
                .name
                .strip_prefix("blk.")
                .and_then(|name| name.strip_suffix(".engram_embd.weight"))
                .and_then(|layer| layer.parse().ok())
                .ok_or_else(|| invalid(format!("invalid Engram table name: {}", t.name)))?;
            if layer >= main_layers {
                continue;
            }
            if separate.insert(layer, t).is_some() {
                return Err(invalid(format!("duplicate Engram table for layer {layer}")));
            }
        }
    }
    let mut tables = Vec::with_capacity(hash.layers.len());
    if let Some(t) = combined {
        if !separate.is_empty() {
            return Err(invalid("ambiguous combined and separate Engram tables"));
        }
        if hash.layers.is_empty() {
            return Err(invalid("undeclared combined Engram table"));
        }
        validate(g, t)?;
        let mut end = 0u64;
        for layer in &hash.layers {
            let row_base = end;
            end = end
                .checked_add(layer.rows)
                .ok_or_else(|| invalid("combined Engram row extent overflow"))?;
            tables.push(TableView {
                layer: layer.layer,
                tensor: t.clone(),
                row_base,
                row_count: layer.rows,
            });
        }
        if end != t.shape[1] {
            return Err(invalid("combined Engram rows differ from bucket total"));
        }
    } else {
        for &layer in separate.keys() {
            if !hash.layers.iter().any(|l| l.layer == layer) {
                return Err(invalid(format!(
                    "undeclared Engram table for layer {layer}"
                )));
            }
        }
        for layer in &hash.layers {
            let t = separate.get(&layer.layer).ok_or_else(|| {
                invalid(format!("missing Engram table for layer {}", layer.layer))
            })?;
            validate(g, t)?;
            if t.shape[1] != layer.rows {
                return Err(invalid(format!(
                    "Engram table rows differ from bucket total: {}",
                    t.name
                )));
            }
            tables.push(TableView {
                layer: layer.layer,
                tensor: (*t).clone(),
                row_base: 0,
                row_count: layer.rows,
            });
        }
    }
    Ok(tables)
}
pub(super) fn validate(g: &GgufFile, t: &TensorDesc) -> Result<(), LoadError> {
    validate_encoding(g)?;
    let valid = t.shape.len() == 2 && t.shape[1] > 0 && t.shape[0] == ROW_WIDTH as u64;
    if !valid {
        return Err(invalid(format!(
            "unsupported Engram table: {} {:?} {:?}; expected a codec-supported [256, rows] matrix",
            t.name, t.dtype, t.shape
        )));
    }
    validate_storage(t)?;
    row_stride(t)?;
    if let Some(encoding) = g.get_str("deepseek41.engram.encoding") {
        if !encoding.eq_ignore_ascii_case(t.dtype.wire_name()) {
            return Err(invalid(format!(
                "Engram encoding {encoding:?} conflicts with {} {:?}",
                t.name, t.dtype
            )));
        }
    }
    // A zero-row descriptor checks the linked codec and block traits without
    // reading, allocating, or decoding any table payload.
    let probe = TensorDesc {
        name: t.name.clone(),
        shape: vec![ROW_WIDTH as u64, 0],
        dtype: t.dtype,
        shard_idx: t.shard_idx,
        data_offset: 0,
        n_bytes: 0,
    };
    crate::codec::validate_dequantization(&probe, &[]).map_err(|e| {
        invalid(format!(
            "unsupported Engram codec for {} {:?}: {e}",
            t.name, t.dtype
        ))
    })?;
    Ok(())
}
pub(super) fn row_stride(t: &TensorDesc) -> Result<usize, LoadError> {
    let (block_elements, block_bytes) = t
        .dtype
        .storage_layout()
        .ok_or_else(|| invalid(format!("unsupported Engram type: {} {:?}", t.name, t.dtype)))?;
    if block_elements == 0 || ROW_WIDTH as u64 % block_elements != 0 {
        return Err(invalid(format!(
            "Engram row is not block-aligned: {} {:?}",
            t.name, t.dtype
        )));
    }
    let stride = (ROW_WIDTH as u64 / block_elements)
        .checked_mul(block_bytes)
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or_else(|| invalid("Engram row stride overflow"))?;
    if stride == 0 || stride > MAX_OUTPUT_BYTES {
        return Err(invalid("Engram packed row exceeds bounded staging"));
    }
    Ok(stride)
}
pub(super) fn validate_encoding(g: &GgufFile) -> Result<(), LoadError> {
    let key = "deepseek41.engram.encoding";
    let standard_name = g.get_str(key).is_some_and(|name| {
        (0..llama_cpp_sys_2::GGML_TYPE_COUNT)
            .map(GgmlType::from_raw)
            .any(|dtype| {
                dtype.storage_layout().is_some() && name.eq_ignore_ascii_case(dtype.wire_name())
            })
    });
    if g.model.metadata().get(key).is_some() && !standard_name {
        return Err(invalid(format!(
            "unsupported {key}: {:?}; expected a standard GGML type name, not custom packed FP8",
            g.get_str(key)
        )));
    }
    Ok(())
}

/// Packed-byte capacity of the in-process Engram row cache in MiB; `0`
/// disables it. The default 1024 MiB holds about 7.4M IQ4_NL rows (144 B),
/// more than a ten-minute three-agent working set. Read once per process.
const ROW_CACHE_MB_ENV: &str = "QWEN_V41_ENGRAM_ROW_CACHE_MB";
const DEFAULT_ROW_CACHE_MB: usize = 1024;

/// Print the row cache's capacity at construction and its packed bytes,
/// rows, hits and misses at teardown. Default off; diagnostic only.
const ROW_CACHE_STATS_ENV: &str = "QWEN_V41_ENGRAM_ROW_CACHE_STATS";

fn row_cache_stats_enabled() -> bool {
    std::env::var(ROW_CACHE_STATS_ENV).as_deref() == Ok("1")
}

fn row_cache_capacity_bytes() -> usize {
    static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var(ROW_CACHE_MB_ENV)
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_ROW_CACHE_MB)
            .saturating_mul(1024 * 1024)
    })
}

/// Retains the parsed file handles. Reads only requested rows, never maps a
/// table into Metal or materializes a full table in host memory.
pub struct DiskEngram {
    gguf: Arc<GgufFile>,
    context: companion::TableContext,
    tables: BTreeMap<usize, TableView>,
    cache: Option<std::sync::Mutex<engram_cache::RowCache>>,
    direct_files: std::sync::Mutex<BTreeMap<usize, Arc<crate::gguf::DirectShardFile>>>,
}
impl DiskEngram {
    pub fn new(gguf: Arc<GgufFile>) -> Result<Self, LoadError> {
        gguf.revalidate_retained_shard_stamps()?;
        let p = metadata::parse(&gguf)?;
        p.engram_context.revalidate(&gguf)?;
        Ok(Self::for_tables(gguf, p.engram_context))
    }
    pub(super) fn for_tables(gguf: Arc<GgufFile>, mut context: companion::TableContext) -> Self {
        let tables = std::mem::take(&mut context.tables);
        let capacity = row_cache_capacity_bytes();
        if row_cache_stats_enabled() {
            eprintln!("Engram row cache: capacity_bytes={capacity}");
        }
        Self {
            gguf,
            context,
            tables: tables
                .into_iter()
                .map(|table| (table.layer, table))
                .collect(),
            cache: (capacity > 0)
                .then(|| std::sync::Mutex::new(engram_cache::RowCache::new(capacity))),
            direct_files: std::sync::Mutex::new(BTreeMap::new()),
        }
    }
    #[cfg(feature = "perf-ablations")]
    pub fn row_cache_capacity_bytes(&self) -> usize {
        self.cache.as_ref().map_or(0, |cache| {
            cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .stats()
                .capacity_bytes
        })
    }
    #[cfg(feature = "perf-ablations")]
    pub fn clear_row_cache(&self) {
        if let Some(cache) = &self.cache {
            let mut guard = cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let capacity = guard.stats().capacity_bytes;
            *guard = engram_cache::RowCache::new(capacity);
        }
    }
    #[cfg(feature = "perf-ablations")]
    pub fn row_cache_stats(&self) -> (usize, usize, u64, u64) {
        self.cache.as_ref().map_or((0, 0, 0, 0), |cache| {
            let s = cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .stats();
            (s.rows, s.bytes, s.hits, s.misses)
        })
    }
    /// Distinct shard file paths backing the Engram lookup tables (auxiliary
    /// companion shard if present, otherwise the inline backbone shard(s)).
    #[cfg(feature = "perf-ablations")]
    pub fn table_shard_paths(&self) -> Vec<std::path::PathBuf> {
        let stamps = if self.context.auxiliary.is_some() {
            &self.context.stamps.auxiliary
        } else {
            &self.context.stamps.backbone
        };
        let mut seen = std::collections::BTreeSet::new();
        let mut paths = Vec::new();
        for table in self.tables.values() {
            if seen.insert(table.tensor.shard_idx) {
                if let Some(stamp) = stamps.get(table.tensor.shard_idx) {
                    paths.push(stamp.path.clone());
                }
            }
        }
        paths
    }
    /// Summary of each Engram table: `(layer, dtype, row_count, row_stride_bytes)`.
    #[cfg(feature = "perf-ablations")]
    pub fn table_summary(&self) -> Vec<(usize, String, u64, usize)> {
        self.tables
            .values()
            .map(|table| {
                (
                    table.layer,
                    table.tensor.dtype.wire_name().to_string(),
                    table.row_count,
                    row_stride(&table.tensor).unwrap_or(0),
                )
            })
            .collect()
    }
    #[cfg(test)]
    pub(crate) fn set_row_cache_bytes(&mut self, bytes: usize) {
        self.cache = (bytes > 0).then(|| std::sync::Mutex::new(engram_cache::RowCache::new(bytes)));
    }
    #[cfg(test)]
    pub(crate) fn row_cache_usage(&self) -> Option<(usize, usize, usize)> {
        self.cache.as_ref().map(|cache| {
            let stats = cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .stats();
            (stats.rows, stats.bytes, stats.capacity_bytes)
        })
    }
    pub fn source_groups(&self) -> &SourceGroups {
        &self.context.stamps
    }
    pub fn revalidate_sources(&self) -> Result<(), LoadError> {
        self.context.revalidate(&self.gguf)
    }
    fn cached_row(&self, layer: usize, row: u64) -> bool {
        self.cache.as_ref().is_some_and(|cache| {
            let mut cache = cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            cache.contains(engram_cache::RowKey { layer, row })
        })
    }
    pub fn decode_rows(&self, layer: usize, ids: &[u64]) -> Result<Vec<f32>, String> {
        self.read_rows(layer, ids).map_err(|e| e.to_string())
    }
    /// Like [`Self::decode_rows`] for rows already passed to
    /// [`Self::advise_rows`]: reads without advising again.
    pub fn decode_advised_rows(&self, layer: usize, ids: &[u64]) -> Result<Vec<f32>, String> {
        self.read_rows_with(layer, ids, false)
            .map_err(|e| e.to_string())
    }
    /// Start asynchronous page-ins for rows that will be read soon, so a
    /// caller can overlap several layers' misses. Advisory only: invalid
    /// layers or IDs are left for the exact read to reject.
    pub fn advise_rows(&self, layer: usize, ids: &[u64]) {
        if !concurrent_reads() {
            return;
        }
        let Some(table) = self.tables.get(&layer) else {
            return;
        };
        let Ok(stride) = row_stride(&table.tensor) else {
            return;
        };
        let active = crate::deepseek_v41::forward::profile::active();
        let started = active.then(std::time::Instant::now);
        let mut offsets = Vec::new();
        if active {
            offsets.try_reserve(ids.len()).ok();
        }
        let mut advised = 0usize;
        for &id in ids.iter().filter(|&&id| id < table.row_count) {
            if self.cached_row(layer, id) {
                continue;
            }
            if let Ok(offset) = row_offset(table, stride, id) {
                if active {
                    offsets.push(offset);
                }
                self.source()
                    .advise_shard_read(table.tensor.shard_idx, offset, stride);
                advised += 1;
            }
        }
        if let Some(started) = started {
            let page_bytes = page_span_bytes(&offsets, stride);
            crate::deepseek_v41::forward::profile::engram_advise(
                advised,
                page_bytes,
                started.elapsed(),
            );
        }
    }
    /// Any number of rows (prefill chunks), read in order in bounded blocks.
    /// Cached rows take the plain serial path: advising every row, inline or
    /// from a helper thread, added 2-3% to a warm 512-token prefill. When a
    /// block reads slower than cached rows can (uncached rows are SSD round
    /// trips), read-ahead is queued for every remaining row at once.
    pub fn decode_rows_batched(&self, layer: usize, ids: &[u64]) -> Result<Vec<f32>, String> {
        if direct_parallel_io_enabled() {
            return self.decode_rows_direct_parallel(layer, ids);
        }
        self.decode_rows_batched_with_policy(layer, ids, early_advice_enabled())
    }
    fn direct_shard(
        &self,
        shard_idx: usize,
    ) -> Result<Arc<crate::gguf::DirectShardFile>, LoadError> {
        let mut files = self
            .direct_files
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(existing) = files.get(&shard_idx) {
            return Ok(Arc::clone(existing));
        }
        let opened = Arc::new(self.source().open_direct_shard(shard_idx)?);
        files.insert(shard_idx, Arc::clone(&opened));
        Ok(opened)
    }
    /// Deduplicated, offset-sorted, multi-threaded aligned `F_NOCACHE` prefill
    /// read path behind `QWEN_V41_ENGRAM_DIRECT_IO` (default on; `=0` rollback).
    /// Delivers bitwise-identical row bytes through the same codec while
    /// avoiding serial `F_RDADVISE` stalls and UBC page-cache pollution.
    pub(super) fn decode_rows_direct_parallel(
        &self,
        layer: usize,
        ids: &[u64],
    ) -> Result<Vec<f32>, String> {
        self.revalidate_sources().map_err(|e| e.to_string())?;
        let table = self
            .tables
            .get(&layer)
            .ok_or_else(|| invalid("missing Engram layer").to_string())?;
        if ids.iter().any(|&id| id >= table.row_count) {
            return Err(invalid("Engram row outside table").to_string());
        }
        let t = &table.tensor;
        let stride = row_stride(t).map_err(|e| e.to_string())?;
        trace_read(layer, ids);
        if ids.is_empty() {
            self.revalidate_sources().map_err(|e| e.to_string())?;
            return Ok(Vec::new());
        }
        if u32::try_from(ids.len()).is_err() {
            return Err(invalid("Engram request exceeds u32 index range").to_string());
        }

        let active = crate::deepseek_v41::forward::profile::active();
        let started = active.then(std::time::Instant::now);

        // Sort (id, orig_pos) ascending so duplicate rows coalesce and disk
        // reads proceed in ascending LBA/file-offset order.
        let mut order: Vec<(u64, u32)> = ids
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, i as u32))
            .collect();
        order.sort_unstable_by_key(|&(id, _)| id);

        let mut unique_ids: Vec<u64> = Vec::with_capacity(order.len());
        let mut orig_to_unique: Vec<u32> = vec![0u32; order.len()];
        for &(id, orig) in &order {
            if unique_ids.last() != Some(&id) {
                unique_ids.push(id);
            }
            orig_to_unique[orig as usize] = (unique_ids.len() - 1) as u32;
        }
        drop(order);

        let unique_count = unique_ids.len();
        let mut unique_raw = Vec::new();
        unique_raw
            .try_reserve_exact(unique_count * stride)
            .map_err(|e| format!("Engram packed allocation: {e}"))?;
        unique_raw.resize(unique_count * stride, 0);

        let mut misses: Vec<(u32, u64)> = Vec::new();
        if let Some(cache) = &self.cache {
            let mut guard = cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for (u, &id) in unique_ids.iter().enumerate() {
                let key = engram_cache::RowKey { layer, row: id };
                if let Some(data) = guard.get(key) {
                    if data.len() == stride {
                        unique_raw[u * stride..(u + 1) * stride].copy_from_slice(data);
                        continue;
                    }
                }
                let offset = row_offset(table, stride, id).map_err(|e| e.to_string())?;
                misses.push((u as u32, offset));
            }
        } else {
            misses.reserve(unique_count);
            for (u, &id) in unique_ids.iter().enumerate() {
                let offset = row_offset(table, stride, id).map_err(|e| e.to_string())?;
                misses.push((u as u32, offset));
            }
        }

        let mut direct_io_bytes = 0u64;
        if !misses.is_empty() {
            let direct = self.direct_shard(t.shard_idx).map_err(|e| e.to_string())?;
            if misses.len() == unique_count {
                direct_io_bytes = parallel_direct_read(&direct, &misses, stride, &mut unique_raw)?;
            } else {
                let mut miss_raw = Vec::new();
                miss_raw
                    .try_reserve_exact(misses.len() * stride)
                    .map_err(|e| format!("Engram miss buffer allocation: {e}"))?;
                miss_raw.resize(misses.len() * stride, 0);
                direct_io_bytes = parallel_direct_read(&direct, &misses, stride, &mut miss_raw)?;
                for (m, &(u, _)) in misses.iter().enumerate() {
                    let u = u as usize;
                    unique_raw[u * stride..(u + 1) * stride]
                        .copy_from_slice(&miss_raw[m * stride..(m + 1) * stride]);
                }
            }
            if let Some(cache) = &self.cache {
                let mut guard = cache
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                for &(u, _) in &misses {
                    let u = u as usize;
                    let key = engram_cache::RowKey {
                        layer,
                        row: unique_ids[u],
                    };
                    guard.insert(key, &unique_raw[u * stride..(u + 1) * stride]);
                }
            }
        }

        let row = TensorDesc {
            name: t.name.clone(),
            shape: vec![ROW_WIDTH as u64, 1],
            dtype: t.dtype,
            shard_idx: t.shard_idx,
            data_offset: 0,
            n_bytes: stride as u64,
        };
        let mut output = Vec::new();
        output
            .try_reserve_exact(ids.len() * ROW_WIDTH)
            .map_err(|e| format!("Engram output allocation: {e}"))?;
        output.resize(ids.len() * ROW_WIDTH, 0.0);

        let decode_parts =
            (ids.len() / DIRECT_DECODE_ROWS_PER_THREAD).clamp(1, DIRECT_DECODE_THREADS);
        let decode_chunk = ids.len().div_ceil(decode_parts);
        let unique_raw_ref = &unique_raw;
        let unique_ids_ref = &unique_ids;
        let row_ref = &row;
        let decode_res: Result<(), String> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(decode_parts.saturating_sub(1));
            let mut out_chunks = output.chunks_mut(decode_chunk * ROW_WIDTH);
            let mut idx_chunks = orig_to_unique.chunks(decode_chunk);
            let first_pair = out_chunks.next().zip(idx_chunks.next());
            for (out_slice, idx_slice) in out_chunks.zip(idx_chunks) {
                handles.push(scope.spawn(move || {
                    decode_indexed_rows(
                        row_ref,
                        stride,
                        unique_raw_ref,
                        unique_ids_ref,
                        idx_slice,
                        out_slice,
                    )
                }));
            }
            let mut result = if let Some((out_slice, idx_slice)) = first_pair {
                decode_indexed_rows(
                    row_ref,
                    stride,
                    unique_raw_ref,
                    unique_ids_ref,
                    idx_slice,
                    out_slice,
                )
            } else {
                Ok(())
            };
            for handle in handles {
                let worker = handle
                    .join()
                    .map_err(|_| "Engram decode worker panicked".to_string())?;
                if result.is_ok() {
                    result = worker;
                }
            }
            result
        });
        decode_res?;

        if let Some(started) = started {
            crate::deepseek_v41::forward::profile::engram_read(
                ids.len(),
                (ids.len() as u64).saturating_mul(stride as u64),
                direct_io_bytes,
                started.elapsed(),
            );
        }
        self.revalidate_sources().map_err(|e| e.to_string())?;
        Ok(output)
    }
    pub(super) fn decode_rows_batched_with_policy(
        &self,
        layer: usize,
        ids: &[u64],
        early_advice: bool,
    ) -> Result<Vec<f32>, String> {
        let mut output = Vec::new();
        output
            .try_reserve_exact(ids.len() * ROW_WIDTH)
            .map_err(|e| format!("Engram output allocation: {e}"))?;
        let mut advised = !concurrent_reads();
        let mut done = 0;
        while done < ids.len() {
            // A cached first probe can precede a cold region. Keep checking
            // before a large synchronous block can hide thousands of misses.
            let probe = done == 0;
            let block = if probe {
                PROBE_ROWS
            } else if !advised && early_advice {
                UNADVISED_BLOCK_ROWS
            } else {
                BLOCK_ROWS
            };
            let block = &ids[done..(done + block).min(ids.len())];
            let started = std::time::Instant::now();
            output.extend(
                self.read_rows_with(layer, block, false)
                    .map_err(|e| e.to_string())?,
            );
            done += block.len();
            let elapsed = started.elapsed();
            super::super::forward::profile::host_interval(
                "engram_read_block",
                [layer, block.len(), usize::from(probe), usize::from(advised)],
                elapsed.as_secs_f64() * 1000.0,
            );
            if !advised && elapsed > COLD_ROW * u32::try_from(block.len()).unwrap_or(u32::MAX) {
                let started = std::time::Instant::now();
                self.advise_rows(layer, &ids[done..]);
                super::super::forward::profile::host_interval(
                    "engram_read_advice",
                    [layer, ids.len() - done, done, 0],
                    started.elapsed().as_secs_f64() * 1000.0,
                );
                advised = true;
            }
        }
        Ok(output)
    }
    /// Rows are independent small positional reads. An uncached row is an
    /// SSD round trip (~70 us for one 16 KiB page), and the 103 GiB table
    /// cannot stay cached next to the resident model, so every row is
    /// advised first (asynchronous read-ahead) and then read: 48 uncached
    /// rows cost ~0.24 ms instead of ~3.4 ms, cached rows ~0.5 us more each.
    pub fn read_rows(&self, layer: usize, ids: &[u64]) -> Result<Vec<f32>, LoadError> {
        self.read_rows_with(layer, ids, true)
    }
    fn source(&self) -> &GgufFile {
        self.context.auxiliary.as_ref().unwrap_or(&self.gguf)
    }
    fn read_rows_with(
        &self,
        layer: usize,
        ids: &[u64],
        advise: bool,
    ) -> Result<Vec<f32>, LoadError> {
        self.revalidate_sources()?;
        if ids.len() > MAX_OUTPUT_BYTES / (ROW_WIDTH * std::mem::size_of::<f32>()) {
            return Err(invalid("Engram request exceeds bounded output"));
        }
        let table = self
            .tables
            .get(&layer)
            .ok_or_else(|| invalid("missing Engram layer"))?;
        if ids.iter().any(|&id| id >= table.row_count) {
            return Err(invalid("Engram row outside table"));
        }
        let t = &table.tensor;
        let stride = row_stride(t)?;
        trace_read(layer, ids);
        let source = self.source();
        let offsets = ids
            .iter()
            .map(|&id| row_offset(table, stride, id))
            .collect::<Result<Vec<_>, _>>()?;
        if advise && concurrent_reads() {
            for (&id, &offset) in ids.iter().zip(&offsets) {
                if !self.cached_row(layer, id) {
                    source.advise_shard_read(t.shard_idx, offset, stride);
                }
            }
        }
        let active = crate::deepseek_v41::forward::profile::active();
        let page_bytes = active.then(|| page_span_bytes(&offsets, stride));
        let mut raw = Vec::new();
        raw.try_reserve_exact(stride)
            .map_err(|e| invalid(format!("Engram row allocation: {e}")))?;
        raw.resize(stride, 0);
        let row = TensorDesc {
            name: t.name.clone(),
            shape: vec![ROW_WIDTH as u64, 1],
            dtype: t.dtype,
            shard_idx: t.shard_idx,
            data_offset: 0,
            n_bytes: stride as u64,
        };
        let mut output = Vec::new();
        output
            .try_reserve_exact(ids.len() * ROW_WIDTH)
            .map_err(|e| invalid(format!("Engram output allocation: {e}")))?;
        output.resize(ids.len() * ROW_WIDTH, 0.0);
        let read_started = active.then(std::time::Instant::now);
        for ((&id, &offset), destination) in ids
            .iter()
            .zip(&offsets)
            .zip(output.as_chunks_mut::<ROW_WIDTH>().0)
        {
            let key = engram_cache::RowKey { layer, row: id };
            let mut hit = false;
            if let Some(cache) = &self.cache {
                let mut cache = cache
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if let Some(data) = cache.get(key) {
                    if data.len() == raw.len() {
                        raw.copy_from_slice(data);
                        hit = true;
                    }
                }
            }
            if !hit {
                source.read_shard_exact_at(t.shard_idx, offset, &mut raw)?;
                if let Some(cache) = &self.cache {
                    let mut cache = cache
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    cache.insert(key, &raw);
                }
            }
            crate::codec::dequant_to_f32_in_place(&row, &raw, destination)
                .map_err(|e| invalid(format!("Engram row decode {} {:?}: {e}", t.name, t.dtype)))?;
            if destination.iter().any(|v| !v.is_finite()) {
                return Err(invalid(format!(
                    "non-finite Engram row: {} row {id}",
                    t.name
                )));
            }
        }
        if let (Some(started), Some(page_bytes)) = (read_started, page_bytes) {
            crate::deepseek_v41::forward::profile::engram_read(
                ids.len(),
                (ids.len() as u64).saturating_mul(stride as u64),
                page_bytes,
                started.elapsed(),
            );
        }
        self.revalidate_sources()?;
        Ok(output)
    }
}

/// Opt-in logical row trace for residency studies: `QWEN_V41_ENGRAM_TRACE`
/// names a prefix. `<prefix>.rows` receives fixed nine-byte `(layer, row)`
/// records and `<prefix>.times` receives `(epoch_ns, rows_written)` call
/// boundaries. The trace is written before the timed read loop, so it stays
/// outside the reported Engram read interval, and it is off unless the
/// variable is set.
fn trace_read(layer: usize, ids: &[u64]) {
    use std::io::Write;
    struct Trace {
        rows: std::io::BufWriter<std::fs::File>,
        times: std::io::BufWriter<std::fs::File>,
        written: u64,
    }
    static TRACE: std::sync::OnceLock<Option<std::sync::Mutex<Trace>>> = std::sync::OnceLock::new();
    let Some(trace) = TRACE.get_or_init(|| {
        let prefix = std::env::var_os("QWEN_V41_ENGRAM_TRACE")?;
        let open = |suffix: &str| {
            let path = std::path::PathBuf::from(&prefix).with_extension(suffix);
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .ok()
                .map(|file| std::io::BufWriter::with_capacity(1 << 20, file))
        };
        Some(std::sync::Mutex::new(Trace {
            rows: open("rows")?,
            times: open("times")?,
            written: 0,
        }))
    }) else {
        return;
    };
    let Ok(layer) = u8::try_from(layer) else {
        return;
    };
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos() as u64);
    let mut trace = trace
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Trace {
        rows,
        times,
        written,
    } = &mut *trace;
    for &id in ids {
        let mut record = [0u8; 9];
        record[0] = layer;
        record[1..].copy_from_slice(&id.to_le_bytes());
        let _ = rows.write_all(&record);
    }
    *written = written.saturating_add(ids.len() as u64);
    let _ = times.write_all(&stamp.to_le_bytes());
    let _ = times.write_all(&written.to_le_bytes());
    let _ = rows.flush();
    let _ = times.flush();
}

impl Drop for DiskEngram {
    fn drop(&mut self) {
        if !row_cache_stats_enabled() {
            return;
        }
        if let Some(cache) = &self.cache {
            let stats = cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .stats();
            eprintln!(
                "Engram row cache: capacity_bytes={} packed_bytes={} rows={} hits={} misses={}",
                stats.capacity_bytes, stats.bytes, stats.rows, stats.hits, stats.misses
            );
        }
    }
}

/// Upper bound on the distinct host pages touched by these rows: one page per
/// row, two when a row crosses a page boundary, deduplicated within the call.
fn page_span_bytes(offsets: &[u64], stride: usize) -> u64 {
    let page = crate::metal::host_page_size_bytes().unwrap_or(16 * 1024) as u64;
    if page == 0 {
        return 0;
    }
    let mut pages = std::collections::BTreeSet::new();
    for &offset in offsets {
        let first = offset / page;
        let last = offset.saturating_add(stride as u64).saturating_sub(1) / page;
        for page in first..=last {
            pages.insert(page);
        }
    }
    (pages.len() as u64).saturating_mul(page)
}

/// Batched reads: first (probe) block, later blocks, and the mean per-row
/// read time above which rows are treated as uncached. Cached rows read and
/// decode in under 1 us; an uncached row is ~60-70 us.
const PROBE_ROWS: usize = 64;
const BLOCK_ROWS: usize = 4096;
const UNADVISED_BLOCK_ROWS: usize = 256;
const COLD_ROW: std::time::Duration = std::time::Duration::from_micros(8);

crate::env_flag!(
    /// Recheck batched Engram read latency every 256 rows until read-ahead
    /// triggers, then retain 4096-row blocks. The initial 64-row probe,
    /// 8 us/row threshold, cached serial reads and explicit serial policy
    /// are unchanged. Set to 0 to restore 4096-row checks after the probe.
    default_on early_advice_enabled,
    "QWEN_V41_ENGRAM_EARLY_ADVISE"
);

crate::env_flag!(
    /// Read batched prefill Engram rows using per-chunk deduplication,
    /// ascending offset ordering, dynamic 16-thread aligned F_NOCACHE direct
    /// reads, and 8-thread parallel dequantization. Default on; set to 0 to
    /// restore the serial F_RDADVISE + buffered pread path.
    default_on direct_parallel_io_enabled,
    "QWEN_V41_ENGRAM_DIRECT_IO"
);

const DIRECT_READ_THREADS: usize = 16;
const DIRECT_ROWS_PER_THREAD: usize = 16;
const DIRECT_READ_TILE_ROWS: usize = 256;
const DIRECT_DECODE_THREADS: usize = 8;
const DIRECT_DECODE_ROWS_PER_THREAD: usize = 256;

fn parallel_direct_read(
    direct: &crate::gguf::DirectShardFile,
    misses: &[(u32, u64)],
    stride: usize,
    raw_buf: &mut [u8],
) -> Result<u64, String> {
    let n = misses.len();
    let parts = (n / DIRECT_ROWS_PER_THREAD).clamp(1, DIRECT_READ_THREADS);
    if parts == 1 {
        return read_direct_slice(direct, misses, stride, raw_buf);
    }
    let tile = (n / (parts * 4)).clamp(DIRECT_ROWS_PER_THREAD, DIRECT_READ_TILE_ROWS);
    let queue = std::sync::Mutex::new(misses.chunks(tile).zip(raw_buf.chunks_mut(tile * stride)));
    let failed = std::sync::atomic::AtomicBool::new(false);
    let worker_fn = || -> Result<u64, String> {
        let mut reader = direct.reader();
        let mut os_bytes = 0u64;
        loop {
            if failed.load(std::sync::atomic::Ordering::Relaxed) {
                return Ok(os_bytes);
            }
            let next = queue
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .next();
            let Some((miss_slice, raw_slice)) = next else {
                return Ok(os_bytes);
            };
            for (&(_, offset), dst) in miss_slice.iter().zip(raw_slice.chunks_exact_mut(stride)) {
                match reader.read_exact_at(offset, dst) {
                    Ok(n) => os_bytes = os_bytes.saturating_add(n),
                    Err(e) => {
                        failed.store(true, std::sync::atomic::Ordering::Relaxed);
                        return Err(e.to_string());
                    }
                }
            }
        }
    };
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(parts.saturating_sub(1));
        for _ in 1..parts {
            handles.push(scope.spawn(worker_fn));
        }
        let mut total = worker_fn();
        for handle in handles {
            let worker = handle
                .join()
                .map_err(|_| "Engram direct read worker panicked".to_string())?;
            match (&mut total, worker) {
                (Ok(sum), Ok(bytes)) => *sum = sum.saturating_add(bytes),
                (Ok(_), Err(err)) => total = Err(err),
                (Err(_), _) => {}
            }
        }
        total
    })
}

fn read_direct_slice(
    direct: &crate::gguf::DirectShardFile,
    misses: &[(u32, u64)],
    stride: usize,
    raw_slice: &mut [u8],
) -> Result<u64, String> {
    let mut reader = direct.reader();
    let mut os_bytes = 0u64;
    for (&(_, offset), dst) in misses.iter().zip(raw_slice.chunks_exact_mut(stride)) {
        let n = reader
            .read_exact_at(offset, dst)
            .map_err(|e| e.to_string())?;
        os_bytes = os_bytes.saturating_add(n);
    }
    Ok(os_bytes)
}

fn decode_indexed_rows(
    row: &TensorDesc,
    stride: usize,
    unique_raw: &[u8],
    unique_ids: &[u64],
    orig_to_unique: &[u32],
    output: &mut [f32],
) -> Result<(), String> {
    for (&u, destination) in orig_to_unique
        .iter()
        .zip(output.as_chunks_mut::<ROW_WIDTH>().0)
    {
        let u = u as usize;
        let raw = &unique_raw[u * stride..(u + 1) * stride];
        crate::codec::dequant_to_f32_in_place(row, raw, destination)
            .map_err(|e| format!("Engram row decode {} {:?}: {e}", row.name, row.dtype))?;
        if destination.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "non-finite Engram row: {} row {}",
                row.name, unique_ids[u]
            ));
        }
    }
    Ok(())
}

/// `QWEN_V41_ENGRAM_IO=serial` restores one blocking read per row with no
/// read-ahead advice (A/B control).
fn concurrent_reads() -> bool {
    static CONCURRENT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CONCURRENT.get_or_init(|| std::env::var("QWEN_V41_ENGRAM_IO").as_deref() != Ok("serial"))
}

fn row_offset(table: &TableView, stride: usize, id: u64) -> Result<u64, LoadError> {
    id.checked_add(table.row_base)
        .and_then(|n| n.checked_mul(stride as u64))
        .and_then(|n| table.tensor.data_offset.checked_add(n))
        .ok_or_else(|| invalid("Engram row offset overflow"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn q8_signed_codes_and_half_scales() {
        let mut raw = [0u8; 272];
        for chunk in raw.chunks_exact_mut(34) {
            chunk[..2].copy_from_slice(&0x3800u16.to_le_bytes());
            chunk[2..].fill(0xfe);
        }
        let desc = TensorDesc {
            name: "q8_row".into(),
            shape: vec![256, 1],
            dtype: GgmlType::Q8_0,
            shard_idx: 0,
            data_offset: 0,
            n_bytes: 272,
        };
        let mut out = vec![0.0; 256];
        crate::codec::dequant_to_f32_in_place(&desc, &raw, &mut out).unwrap();
        assert_eq!(out, vec![-1.0; 256]);
    }
}
