//! Dependency waves for a caller-owned compute pass. Recording owns bindings,
//! never tensor contents; normal Metal buffer barriers order successive waves.
use super::*;
use objc2_metal::MTLBinding;
#[cfg(feature = "perf-ablations")]
pub mod graph;
#[cfg(feature = "perf-ablations")]
mod token_price;
#[cfg(feature = "perf-ablations")]
pub use token_price::{TokenPriceBook, TokenPriceGuard, TokenPriceMode};

#[cfg(any(test, feature = "perf-ablations"))]
thread_local! {
    static REPLAY_MODE:Cell<u8>=const {Cell::new(3)};
    static TAIL_ENABLED:Cell<bool>=const {Cell::new(false)};
    static TAIL_TRACE:std::cell::RefCell<Vec<serde_json::Value>>=const {std::cell::RefCell::new(Vec::new())};
}
#[inline]
fn replay_mode() -> u8 {
    #[cfg(any(test, feature = "perf-ablations"))]
    {
        return REPLAY_MODE.with(Cell::get);
    }
    #[cfg(not(any(test, feature = "perf-ablations")))]
    {
        3
    }
}

#[derive(Clone)]
pub(crate) enum Binding {
    Buffer {
        buffer: Buffer,
        offset: usize,
        len: usize,
    },
    Bytes(Arc<[u8]>),
}

#[derive(Clone, Default)]
struct Bindings {
    pipeline: Option<Pipeline>,
    slots: Vec<(usize, Binding)>,
    threadgroup: Vec<(usize, usize)>,
    resources: Vec<Buffer>,
}

impl Bindings {
    fn bind(&mut self, index: usize, binding: Binding) {
        if let Some((_, value)) = self.slots.iter_mut().find(|(i, _)| *i == index) {
            *value = binding;
        } else {
            self.slots.push((index, binding));
        }
    }
    fn buffer(&self, index: usize) -> Option<&Binding> {
        self.slots.iter().find(|(i, _)| *i == index).map(|(_, v)| v)
    }
    fn words(&self, index: usize) -> Option<Vec<u32>> {
        match self.buffer(index)? {
            Binding::Bytes(b) => Some(
                b.chunks_exact(4)
                    .map(|v| u32::from_ne_bytes(v.try_into().unwrap()))
                    .collect(),
            ),
            _ => None,
        }
    }
}

#[derive(Clone)]
struct Node {
    state: Bindings,
    grid: MTLSize,
    threads: MTLSize,
    #[cfg(feature = "perf-ablations")]
    label: &'static str,
}
impl Node {
    fn name(&self) -> &str {
        &self.state.pipeline.as_ref().unwrap().name
    }
    fn encode(&self, enc: &KernelEncoder) {
        #[cfg(feature = "perf-ablations")]
        super::decode_bounds::label(self.label);
        enc.set_pipeline(self.state.pipeline.as_ref().unwrap());
        for (i, b) in &self.state.slots {
            match b {
                Binding::Buffer { buffer, offset, .. } => {
                    enc.set_buffer(*i, buffer, *offset as u64)
                }
                Binding::Bytes(bytes) => enc.set_bytes_slice(*i, bytes),
            }
        }
        for &(i, n) in &self.state.threadgroup {
            enc.set_threadgroup_memory(i, n);
        }
        for b in &self.state.resources {
            enc.use_resource_read(b);
        }
        enc.dispatch(self.grid, self.threads);
    }
}

#[derive(Default)]
pub(crate) struct Recording {
    bindings: Bindings,
    nodes: Vec<Node>,
}
impl Recording {
    pub(crate) fn pipeline(&mut self, p: &Pipeline) {
        self.bindings.pipeline = Some(p.clone());
    }
    pub(crate) fn buffer(&mut self, i: usize, b: &Buffer, offset: u64) {
        let offset = offset as usize;
        self.bindings.bind(
            i,
            Binding::Buffer {
                buffer: b.clone(),
                offset,
                len: b.length() - offset,
            },
        );
    }
    pub(crate) fn tensor(&mut self, i: usize, t: &MetalTensor) {
        self.bindings.bind(
            i,
            Binding::Buffer {
                buffer: t.buffer.clone(),
                offset: t.offset as usize,
                len: t.n_bytes() as usize,
            },
        );
    }
    pub(crate) fn bytes(&mut self, i: usize, b: &[u8]) {
        self.bindings.bind(i, Binding::Bytes(Arc::from(b)));
    }
    pub(crate) fn threadgroup(&mut self, i: usize, n: usize) {
        if let Some((_, old)) = self.bindings.threadgroup.iter_mut().find(|(j, _)| *j == i) {
            *old = n;
        } else {
            self.bindings.threadgroup.push((i, n));
        }
    }
    pub(crate) fn resource(&mut self, b: &Buffer) {
        self.bindings.resources.push(b.clone());
    }
    pub(crate) fn dispatch(&mut self, grid: MTLSize, threads: MTLSize) {
        // Metal binding state persists across pipelines. Snapshot only slots
        // that the current function uses, once reflection is warm; replaying
        // every stale slot adds host work and unnecessary resource bindings.
        let state = if let Some(accesses) = self.bindings.pipeline.as_ref().unwrap().accesses.get()
        {
            Bindings {
                pipeline: self.bindings.pipeline.clone(),
                slots: self
                    .bindings
                    .slots
                    .iter()
                    .filter(|(slot, _)| accesses.iter().any(|(used, _)| used == slot))
                    .cloned()
                    .collect(),
                threadgroup: self.bindings.threadgroup.clone(),
                resources: self.bindings.resources.clone(),
            }
        } else {
            self.bindings.clone()
        };
        self.nodes.push(Node {
            state,
            grid,
            threads,
            #[cfg(feature = "perf-ablations")]
            label: super::decode_bounds::current_label(),
        });
    }
}

#[derive(Clone, Copy)]
struct Access {
    buffer: usize,
    lo: usize,
    hi: usize,
    write: bool,
    read: bool,
}
fn conflict(a: Access, b: Access) -> bool {
    a.buffer == b.buffer && (a.write || b.write) && a.lo < b.hi && b.lo < a.hi
}

impl MetalContext {
    /// Raw `MTLBindingAccess` per used buffer slot: 0 read-only, 1 read-write,
    /// 2 write-only. Keeping the mode (instead of a single write flag) lets the
    /// diagnostic graph distinguish an in-place update from a pure output.
    fn buffer_accesses(&self, p: &Pipeline) -> Result<Arc<Vec<(usize, u8)>>, MetalError> {
        if let Some(a) = p.accesses.get() {
            return Ok(a.clone());
        }
        let mut reflection = None;
        unsafe {
            self.device
                .newComputePipelineStateWithFunction_options_reflection_error(
                    &p.function,
                    objc2_metal::MTLPipelineOption::BindingInfo,
                    Some(&mut reflection),
                )
        }
        .map_err(|e| MetalError::Pipeline(p.name.to_string(), e.to_string()))?;
        let reflection = reflection.ok_or_else(|| {
            MetalError::Pipeline(p.name.to_string(), "missing buffer reflection".into())
        })?;
        let accesses = Arc::new(
            reflection
                .bindings()
                .iter()
                .filter(|b| b.r#type().0 == 0 && b.isUsed())
                .map(|b| (b.index(), b.access().0 as u8))
                .collect(),
        );
        let _ = p.accesses.set(accesses);
        Ok(p.accesses.get().unwrap().clone())
    }
}

impl KernelEncoder {
    #[cfg(any(test, feature = "perf-ablations"))]
    pub fn take_diagnostic_causal_tail() -> Vec<serde_json::Value> {
        TAIL_TRACE.with(|t| std::mem::take(&mut *t.borrow_mut()))
    }
    /// Research-only control: bit 0 schedules waves, bit 1 fuses scalar leaves.
    /// It changes no normal-build policy and is scoped to the calling thread.
    #[cfg(any(test, feature = "perf-ablations"))]
    pub fn diagnostic_causal_replay(mode: u8) -> impl Drop {
        assert!(mode < 8);
        struct Guard(u8, bool);
        impl Drop for Guard {
            fn drop(&mut self) {
                REPLAY_MODE.with(|m| m.set(self.0));
                TAIL_ENABLED.with(|m| m.set(self.1));
            }
        }
        Guard(
            REPLAY_MODE.with(|m| m.replace(mode)),
            TAIL_ENABLED.with(|m| m.replace(true)),
        )
    }
    /// Begin a bounded causal scope within a concurrent pass. Scopes and
    /// independent sequence owners compose without sharing mutable session state.
    pub(crate) fn begin_causal_scope(&self) {
        assert!(self.concurrent);
        assert!(self.recording.borrow().is_none());
        *self.recording.borrow_mut() = Some(Recording::default());
    }
    pub(crate) fn cancel_causal_scope(&self) {
        self.recording.borrow_mut().take();
    }
    pub(crate) fn finish_causal_scope(
        &self,
        ctx: &MetalContext,
        fuse_ffn: bool,
    ) -> Result<(), MetalError> {
        let mut recording = self.recording.borrow_mut().take().expect("causal scope");
        if fuse_ffn && (replay_mode() & 2 != 0 || replay_mode() >= 4) {
            fuse_flash_next(ctx, &mut recording.nodes, replay_mode())?;
        }
        let mut spans = Vec::with_capacity(recording.nodes.len());
        for n in &mut recording.nodes {
            let mut accesses = Vec::new();
            let used = ctx.buffer_accesses(n.state.pipeline.as_ref().unwrap())?;
            n.state
                .slots
                .retain(|(slot, _)| used.iter().any(|(i, _)| i == slot));
            for &(i, mode) in used.iter() {
                if let Some(Binding::Buffer {
                    buffer,
                    offset,
                    len,
                }) = n.state.buffer(i)
                {
                    accesses.push(Access {
                        buffer: Retained::as_ptr(buffer) as *const () as usize,
                        lo: *offset,
                        hi: offset + len,
                        write: mode != 0,
                        read: mode != 2,
                    });
                }
            }
            spans.push(accesses);
        }
        let waves = if replay_mode() & 1 != 0 {
            dependency_waves(&spans)
        } else {
            (0..spans.len()).map(|i| vec![i]).collect()
        };
        #[cfg(any(test, feature = "perf-ablations"))]
        if TAIL_ENABLED.with(Cell::get)
            && (recording.nodes.len() < 10 || TAIL_TRACE.with(|t| t.borrow().len() < 3))
        {
            let rows:Vec<_>=recording.nodes.iter().zip(&spans).map(|(n,s)|serde_json::json!({"kernel":n.name(),"args":n.state.words(0),"spans":s.iter().map(|a|serde_json::json!({"buffer":a.buffer,"lo":a.lo,"hi":a.hi,"write":a.write})).collect::<Vec<_>>()})).collect();
            TAIL_TRACE.with(|t| {
                t.borrow_mut()
                    .push(serde_json::json!({"rows":rows,"waves":waves}))
            });
        }
        #[cfg(feature = "perf-ablations")]
        if graph::active() {
            graph::begin_scope();
            graph::record_plan(&recording.nodes, &spans, &waves);
            graph::suspend(self);
            if graph::nodes_active() {
                graph::isolate_node(self);
                for (wave_index, wave) in waves.iter().enumerate() {
                    for &i in wave {
                        let (enc, span) = graph::begin_wave(self);
                        recording.nodes[i].encode(&enc);
                        enc.end();
                        graph::finish_node(
                            graph::scope(),
                            wave_index,
                            i,
                            recording.nodes[i].name().to_string(),
                            span,
                        );
                        graph::isolate_node(self);
                    }
                }
                graph::resume(self);
                return Ok(());
            }
            for (wave_index, wave) in waves.iter().enumerate() {
                let (enc, span) = graph::begin_wave(self);
                for &i in wave {
                    if token_price::replace(ctx, &enc, &recording.nodes[i])? {
                        continue;
                    }
                    recording.nodes[i].encode(&enc);
                }
                token_price::after_wave(ctx, &enc, &recording.nodes, wave)?;
                enc.end();
                graph::finish_wave(
                    graph::scope(),
                    wave_index,
                    wave.iter()
                        .map(|&i| recording.nodes[i].name().to_string())
                        .collect(),
                    span,
                );
            }
            graph::resume(self);
            return Ok(());
        }
        for wave in waves {
            self.buffer_barrier();
            for &i in &wave {
                #[cfg(feature = "perf-ablations")]
                if token_price::replace(ctx, self, &recording.nodes[i])? {
                    continue;
                }
                recording.nodes[i].encode(self);
            }
            #[cfg(feature = "perf-ablations")]
            token_price::after_wave(ctx, self, &recording.nodes, &wave)?;
        }
        Ok(())
    }

    /// Order buffer accesses and start a fresh debug hazard scope. Unlike a
    /// threadgroup spin barrier this has Metal's normal forward-progress rules.
    pub fn buffer_barrier(&self) {
        self.raw
            .borrow()
            .memoryBarrierWithScope(objc2_metal::MTLBarrierScope::Buffers);
        #[cfg(debug_assertions)]
        {
            self.hazard_reads.borrow_mut().clear();
            self.hazard_writes.borrow_mut().clear();
        }
    }
}

fn dependency_waves(spans: &[Vec<Access>]) -> Vec<Vec<usize>> {
    let mut edges = vec![Vec::new(); spans.len()];
    let mut degree = vec![0; spans.len()];
    for j in 0..spans.len() {
        for k in j + 1..spans.len() {
            if spans[j]
                .iter()
                .any(|&a| spans[k].iter().any(|&b| conflict(a, b)))
            {
                edges[j].push(k);
                degree[k] += 1;
            }
        }
    }
    let mut ready: Vec<_> = degree
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| (d == 0).then_some(i))
        .collect();
    let mut waves = Vec::new();
    while !ready.is_empty() {
        let wave = std::mem::take(&mut ready);
        for &j in &wave {
            for &k in &edges[j] {
                degree[k] -= 1;
                if degree[k] == 0 {
                    ready.push(k);
                }
            }
        }
        waves.push(wave);
    }
    waves
}

fn same_buffer(a: Option<&Binding>, b: Option<&Binding>) -> bool {
    match (a, b) {
        (
            Some(Binding::Buffer {
                buffer: a,
                offset: ao,
                ..
            }),
            Some(Binding::Buffer {
                buffer: b,
                offset: bo,
                ..
            }),
        ) => Retained::as_ptr(a) == Retained::as_ptr(b) && ao == bo,
        _ => false,
    }
}

fn access(binding: Option<&Binding>, write: bool) -> Option<Access> {
    match binding {
        Some(Binding::Buffer {
            buffer,
            offset,
            len,
        }) => Some(Access {
            buffer: Retained::as_ptr(buffer) as *const () as usize,
            lo: *offset,
            hi: offset + len,
            write,
            read: !write,
        }),
        _ => None,
    }
}
fn touches(
    ctx: &MetalContext,
    nodes: &[Node],
    range: Access,
    writes_only: bool,
) -> Result<bool, MetalError> {
    for n in nodes {
        for &(slot, mode) in ctx
            .buffer_accesses(n.state.pipeline.as_ref().unwrap())?
            .iter()
        {
            let write = mode != 0;
            if (!writes_only || write)
                && access(n.state.buffer(slot), true).is_some_and(|a| conflict(a, range))
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

crate::env_flag!(
    /// Qwen4 singleton decode on Apple10 / tensor-capable devices: fuse post-PLE Q8_0 output projection + HC inject and Q6_K R1 MoE down + shared axpy + HC inject inside causal scopes, eliminating 86 serial critical-path waves with exact F32 arithmetic and no new buffers. Default off; set 1 to enable.
    default_off hc_inject_epilogue_m5_enabled,
    "QWEN_FN_HC_INJECT_EPILOGUE_M5"
);

#[cfg(test)]
thread_local! {
    static HC_INJECT_EPILOGUE_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_hc_inject_epilogue_m5_override<R>(value: bool, work: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            HC_INJECT_EPILOGUE_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(HC_INJECT_EPILOGUE_OVERRIDE.with(|c| c.replace(Some(value))));
    work()
}

fn hc_inject_epilogue_m5_active(ctx: &MetalContext) -> bool {
    let enabled = hc_inject_epilogue_m5_enabled();
    #[cfg(test)]
    let enabled = HC_INJECT_EPILOGUE_OVERRIDE.with(|c| c.get().unwrap_or(enabled));
    enabled
        && (ctx
            .device
            .supportsFamily(objc2_metal::MTLGPUFamily::Apple10)
            || ctx.tensor_ops_status().is_available())
}

/// Fuse only the proven scalar epilogue pattern, with all producer/consumer
/// identities checked. Other model geometries and packed kernels stay intact.
fn fuse_flash_next(ctx: &MetalContext, nodes: &mut Vec<Node>, mode: u8) -> Result<(), MetalError> {
    let sum = nodes
        .iter()
        .position(|n| n.name() == "kernel_moe_weighted_sum_f32");
    let axpy = nodes
        .iter()
        .position(|n| n.name() == "kernel_axpy_scalar_f32");
    let inject = nodes
        .iter()
        .rposition(|n| n.name() == "kernel_qwen4exp_hc_inject_f32");
    if let (true, Some(sum), Some(axpy), Some(inject)) = (mode < 4 || mode >= 6, sum, axpy, inject)
    {
        if sum < axpy && axpy + 2 == inject && nodes[axpy + 1].name() == "kernel_copy_offset_f32" {
            let s = &nodes[sum];
            let a = &nodes[axpy];
            let c = &nodes[axpy + 1];
            let inj = &nodes[inject];
            let sw = s.state.words(0).unwrap_or_default();
            let iw = inj.state.words(0).unwrap_or_default();
            let cw = c.state.words(0).unwrap_or_default();
            if sw.len() == 2
                && iw.len() == 2
                && sw[0] == iw[1]
                && cw.get(1) == Some(&0)
                && cw.first() == Some(&sw[0])
                && same_buffer(s.state.buffer(3), a.state.buffer(3))
                && same_buffer(a.state.buffer(3), c.state.buffer(1))
                && same_buffer(c.state.buffer(2), inj.state.buffer(1))
                // Moving a reduction extends both input lifetimes. Native
                // MoE paths can reuse their expert outputs as shared scratch.
                && !touches(ctx, &nodes[sum+1..inject], access(s.state.buffer(1),false).unwrap(),true)?
                && !touches(ctx, &nodes[sum+1..inject], access(s.state.buffer(2),false).unwrap(),true)?
                && !touches(ctx, &nodes[sum+1..axpy], access(s.state.buffer(3),true).unwrap(),false)?
            {
                let mut state = Bindings {
                    pipeline: Some(ctx.pipeline("kernel_qwen4exp_ffn_epilogue_f32")?),
                    ..Default::default()
                };
                for (dst, n, src) in [
                    (1, s, 1),
                    (2, s, 2),
                    (3, a, 1),
                    (4, a, 2),
                    (5, inj, 2),
                    (6, inj, 3),
                ] {
                    state.bind(dst, n.state.buffer(src).unwrap().clone());
                }
                state.bind(
                    0,
                    Binding::Bytes(Arc::from(bytemuck::cast_slice(&[sw[0], iw[0], sw[1]]))),
                );
                let fused = Node {
                    state,
                    grid: MTLSize {
                        width: (sw[0] as usize).div_ceil(256),
                        height: iw[0] as usize,
                        depth: 1,
                    },
                    threads: MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                    #[cfg(feature = "perf-ablations")]
                    label: nodes[inject].label,
                };
                nodes[inject] = fused;
                for i in [axpy + 1, axpy, sum] {
                    nodes.remove(i);
                }
            }
        }
    }
    // A scalar mixer copy followed immediately by injection has no other reader.
    if mode >= 6 {
        return Ok(());
    }
    let mut i = 0;
    while i + 1 < nodes.len() {
        if nodes[i].name() == "kernel_copy_offset_f32"
            && nodes[i + 1].name() == "kernel_qwen4exp_hc_inject_f32"
            && nodes[i]
                .state
                .words(0)
                .is_some_and(|w| w.get(1) == Some(&0))
            && same_buffer(nodes[i].state.buffer(2), nodes[i + 1].state.buffer(1))
            && nodes[i]
                .state
                .words(0)
                .zip(nodes[i + 1].state.words(0))
                .is_some_and(|(c, inj)| c.first() == inj.get(1))
            && !touches(
                ctx,
                &nodes[i + 2..],
                access(nodes[i].state.buffer(2), false).unwrap(),
                false,
            )?
        {
            let b = nodes[i].state.buffer(1).unwrap().clone();
            nodes[i + 1].state.bind(1, b);
            nodes.remove(i);
        } else {
            i += 1;
        }
    }
    if hc_inject_epilogue_m5_active(ctx) {
        // 1) Fuse Q6_K R1 MoE down weighted sum + shared axpy + HC inject
        //    on the 24 Q6_K post-PLE layers (eliminates 48 serial waves/token).
        let moe = nodes
            .iter()
            .position(|n| n.name() == "kernel_moe_down_weighted_sum_q6_K_r1_f32");
        let axpy = nodes
            .iter()
            .position(|n| n.name() == "kernel_axpy_scalar_f32");
        let inject = nodes
            .iter()
            .rposition(|n| n.name() == "kernel_qwen4exp_hc_inject_f32");
        if let (Some(moe), Some(axpy), Some(inject)) = (moe, axpy, inject) {
            if moe < axpy && axpy + 1 == inject {
                let m = &nodes[moe];
                let a = &nodes[axpy];
                let inj = &nodes[inject];
                let mw = m.state.words(0).unwrap_or_default();
                let aw = a.state.words(0).unwrap_or_default();
                let iw = inj.state.words(0).unwrap_or_default();
                if mw.len() == 4
                    && aw.len() == 1
                    && iw.len() == 2
                    && iw[0] == 4
                    && iw[1] == 2048
                    && mw[1] == iw[1]
                    && aw[0] == iw[1]
                    && same_buffer(m.state.buffer(5), a.state.buffer(3))
                    && same_buffer(a.state.buffer(3), inj.state.buffer(1))
                    && !touches(
                        ctx,
                        &nodes[moe + 1..inject],
                        access(m.state.buffer(1), false).unwrap(),
                        true,
                    )?
                    && !touches(
                        ctx,
                        &nodes[moe + 1..inject],
                        access(m.state.buffer(2), false).unwrap(),
                        true,
                    )?
                    && !touches(
                        ctx,
                        &nodes[moe + 1..inject],
                        access(m.state.buffer(3), false).unwrap(),
                        true,
                    )?
                    && !touches(
                        ctx,
                        &nodes[moe + 1..inject],
                        access(m.state.buffer(4), false).unwrap(),
                        true,
                    )?
                    && !touches(
                        ctx,
                        &nodes[moe + 1..axpy],
                        access(m.state.buffer(5), true).unwrap(),
                        false,
                    )?
                    && !touches(
                        ctx,
                        &nodes[inject + 1..],
                        access(m.state.buffer(5), false).unwrap(),
                        false,
                    )?
                {
                    if let Ok(pso) =
                        ctx.pipeline("kernel_moe_down_weighted_sum_q6_K_r1_axpy_hc_inject_m5")
                    {
                        let mut state = Bindings {
                            pipeline: Some(pso),
                            ..Default::default()
                        };
                        for (dst, n, src) in [
                            (1, m, 1),
                            (2, m, 2),
                            (3, m, 3),
                            (4, m, 4),
                            (5, a, 1),
                            (6, a, 2),
                            (7, inj, 2),
                            (8, inj, 3),
                        ] {
                            state.bind(dst, n.state.buffer(src).unwrap().clone());
                        }
                        state.bind(
                            0,
                            Binding::Bytes(Arc::from(bytemuck::cast_slice(&[
                                mw[0], mw[1], mw[2], mw[3], iw[0],
                            ]))),
                        );
                        let fused = Node {
                            state,
                            grid: m.grid,
                            threads: m.threads,
                            #[cfg(feature = "perf-ablations")]
                            label: nodes[inject].label,
                        };
                        nodes[inject] = fused;
                        nodes.remove(axpy);
                        nodes.remove(moe);
                    }
                }
            }
        }

        // 2) Fuse post-PLE Q8_0 output projection + HC inject (eliminates 38 serial waves/token).
        let mut j = 0;
        while j + 1 < nodes.len() {
            let is_q8_mv = matches!(
                nodes[j].name(),
                "kernel_mat_vec_q8_0_f32_lcpp"
                    | "kernel_mat_vec_q8_0_m5_exact_sg1_t32"
                    | "kernel_mat_vec_q8_0_m5_exact_sg1_t64"
                    | "kernel_mat_vec_q8_0_m5_exact_sg1_t128"
                    | "kernel_mat_vec_q8_0_m5_exact_sg1_r2_t64"
                    | "kernel_mat_vec_q8_0_m5_exact_nr1_nsg4"
            );
            if is_q8_mv && nodes[j + 1].name() == "kernel_qwen4exp_hc_inject_f32" {
                let mv = &nodes[j];
                let inj = &nodes[j + 1];
                let mw = mv.state.words(0).unwrap_or_default();
                let iw = inj.state.words(0).unwrap_or_default();
                if mw.len() == 2
                    && iw.len() == 2
                    && iw[0] == 4
                    && iw[1] == 2048
                    && mw[1] == iw[1]
                    && mw[0] > 0
                    && mw[0].is_multiple_of(32)
                    && same_buffer(mv.state.buffer(3), inj.state.buffer(1))
                    && !touches(
                        ctx,
                        &nodes[j + 2..],
                        access(mv.state.buffer(3), false).unwrap(),
                        false,
                    )?
                {
                    if let Ok(pso) = ctx.pipeline("kernel_mat_vec_q8_0_m5_exact_sg1_t32_hc_inject")
                    {
                        let mut state = Bindings {
                            pipeline: Some(pso),
                            ..Default::default()
                        };
                        state.bind(
                            0,
                            Binding::Bytes(Arc::from(bytemuck::cast_slice(&[mw[0], mw[1], iw[0]]))),
                        );
                        state.bind(1, mv.state.buffer(1).unwrap().clone());
                        state.bind(2, mv.state.buffer(2).unwrap().clone());
                        state.bind(3, inj.state.buffer(2).unwrap().clone());
                        state.bind(4, inj.state.buffer(3).unwrap().clone());
                        let fused = Node {
                            state,
                            grid: MTLSize {
                                width: mw[1] as usize,
                                height: 1,
                                depth: 1,
                            },
                            threads: MTLSize {
                                width: 32,
                                height: 1,
                                depth: 1,
                            },
                            #[cfg(feature = "perf-ablations")]
                            label: nodes[j + 1].label,
                        };
                        nodes[j] = fused;
                        nodes.remove(j + 1);
                        continue;
                    }
                }
            }
            j += 1;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "perf-ablations")]
    #[test]
    fn node_capture_events_isolate_independent_passes() {
        let ctx = MetalContext::new().unwrap();
        let seed: Vec<u32> = (1..=128).collect();
        let long_input = ctx.buffer_from(&seed).unwrap();
        let long_output = ctx.buffer_uninit(512).unwrap();
        let chain = [
            ctx.buffer_from(&seed).unwrap(),
            ctx.buffer_uninit(512).unwrap(),
        ];
        let guard = graph::causal_node_graph_begin(&ctx, 8).unwrap();
        let command = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin_causal(&command);
        for (kernel, input, output, iterations) in [
            (
                "kernel_dispatch_barrier_long",
                &long_input,
                &long_output,
                20000u32,
            ),
            ("kernel_dispatch_barrier_short", &chain[0], &chain[1], 1u32),
            ("kernel_dispatch_barrier_short", &chain[1], &chain[0], 1u32),
        ] {
            enc.set_pipeline(&ctx.pipeline(kernel).unwrap());
            enc.set_buffer(0, input, 0);
            enc.set_buffer(1, output, 0);
            enc.set_bytes(2, &iterations);
            enc.dispatch(
                MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
        }
        enc.finish_causal_scope(&ctx, false).unwrap();
        enc.end();
        commit_and_wait(&command).unwrap();
        let capture = graph::causal_graph_finish(&ctx, guard).unwrap();
        let rows = capture["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 3);
        for pair in rows.windows(2) {
            assert!(
                pair[1]["gpu_start"].as_u64().unwrap() >= pair[0]["gpu_end"].as_u64().unwrap(),
                "node windows overlap: {capture}"
            );
        }
        let words =
            unsafe { std::slice::from_raw_parts(chain[0].contents().as_ptr().cast::<u32>(), 128) };
        for (&actual, mut expected) in words.iter().zip(seed) {
            for _ in 0..2 {
                expected ^= expected >> 13;
                expected = expected.wrapping_mul(1664525).wrapping_add(1013904223);
            }
            assert_eq!(actual, expected);
        }
    }
    #[test]
    fn waves_preserve_read_write_and_alias_dependencies() {
        let a = |buffer, lo, hi, write| Access {
            buffer,
            lo,
            hi,
            write,
            read: !write,
        };
        let spans = vec![
            vec![a(1, 0, 16, true)],
            vec![a(2, 0, 16, true)],
            vec![a(1, 0, 16, false)],
            vec![a(1, 16, 32, true)],
            vec![a(1, 8, 24, true)],
        ];
        let waves = dependency_waves(&spans);
        assert_eq!(waves, vec![vec![0, 1, 3], vec![2], vec![4]]);
    }

    #[test]
    fn ffn_epilogue_f64_error_no_worse_than_unfused_chain() {
        let Some(ctx) = test_support::metal_test_context() else {
            return;
        };
        let (hidden, branches, topk) = (257usize, 3usize, 5usize);
        let values = |n: usize, salt: usize| {
            (0..n)
                .map(|i| ((i * 167 + salt * 31) % 521) as f32 / 521. - 0.5)
                .collect::<Vec<_>>()
        };
        let (experts, weights, shared, raw, residual) = (
            values(hidden * topk, 1),
            values(topk, 2),
            values(hidden, 3),
            values(branches, 4),
            values(hidden * branches, 5),
        );
        let scale = 0.37f32;
        let make = |v: &[f32]| {
            MetalTensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(v),
                vec![v.len() as u64],
                GgmlType::F32,
            )
            .unwrap()
        };
        let (e, w, s, r, old, gate) = (
            make(&experts),
            make(&weights),
            make(&shared),
            make(&raw),
            make(&residual),
            make(&[scale]),
        );
        let native = make(&residual);
        let fused = make(&residual);
        let rewritten = make(&residual);
        let sum = MetalTensor::zeros_f32(&ctx, vec![hidden as u64]).unwrap();
        let cmd = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin(&cmd);
        encode_moe_weighted_sum_f32(&ctx, &enc, &e, &w, &sum, hidden, topk).unwrap();
        encode_axpy_scalar_f32(&ctx, &enc, &s, &gate, &sum).unwrap();
        enc.set_pipeline(&ctx.pipeline("kernel_qwen4exp_hc_inject_f32").unwrap());
        enc.set_bytes(0, &[branches as u32, hidden as u32]);
        enc.set_tensor(1, &sum);
        enc.set_tensor(2, &r);
        enc.set_tensor(3, &native);
        enc.dispatch(
            MTLSize {
                width: hidden.div_ceil(256),
                height: branches,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        enc.set_pipeline(&ctx.pipeline("kernel_qwen4exp_ffn_epilogue_f32").unwrap());
        enc.set_bytes(0, &[hidden as u32, branches as u32, topk as u32]);
        for (i, t) in [&e, &w, &s, &gate, &r, &fused].into_iter().enumerate() {
            enc.set_tensor(i + 1, t);
        }
        enc.dispatch(
            MTLSize {
                width: hidden.div_ceil(256),
                height: branches,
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
        wait_completed(&cmd).unwrap();
        let cmd = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin_causal(&cmd);
        let copied = MetalTensor::zeros_f32(&ctx, vec![hidden as u64]).unwrap();
        encode_moe_weighted_sum_f32(&ctx, &enc, &e, &w, &sum, hidden, topk).unwrap();
        encode_axpy_scalar_f32(&ctx, &enc, &s, &gate, &sum).unwrap();
        encode_copy_offset_f32(&ctx, &enc, &sum, 0, &copied, hidden).unwrap();
        enc.set_pipeline(&ctx.pipeline("kernel_qwen4exp_hc_inject_f32").unwrap());
        enc.set_bytes(0, &[branches as u32, hidden as u32]);
        enc.set_tensor(1, &copied);
        enc.set_tensor(2, &r);
        enc.set_tensor(3, &rewritten);
        enc.dispatch(
            MTLSize {
                width: hidden.div_ceil(256),
                height: branches,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        enc.finish_causal_scope(&ctx, true).unwrap();
        enc.end();
        cmd.commit();
        wait_completed(&cmd).unwrap();
        let read = |t: &MetalTensor| unsafe {
            std::slice::from_raw_parts(
                t.buffer.contents().as_ptr().cast::<f32>(),
                hidden * branches,
            )
        };
        let (a, b) = (read(&native), read(&fused));
        assert_eq!(
            read(&rewritten),
            b,
            "recorded epilogue rewrite differs from direct leaf"
        );
        // A native shared-projection fallback reuses routed output scratch
        // after its reduction. Extending that input's lifetime is illegal.
        let guarded = make(&residual);
        let cmd = ctx.queue.commandBuffer().unwrap();
        let enc = KernelEncoder::begin_causal(&cmd);
        encode_moe_weighted_sum_f32(&ctx, &enc, &e, &w, &sum, hidden, topk).unwrap();
        let reused = e.view_subrange(0, vec![hidden as u64]);
        encode_copy_offset_f32(&ctx, &enc, &s, 0, &reused, hidden).unwrap();
        encode_axpy_scalar_f32(&ctx, &enc, &s, &gate, &sum).unwrap();
        encode_copy_offset_f32(&ctx, &enc, &sum, 0, &copied, hidden).unwrap();
        enc.set_pipeline(&ctx.pipeline("kernel_qwen4exp_hc_inject_f32").unwrap());
        enc.set_bytes(0, &[branches as u32, hidden as u32]);
        enc.set_tensor(1, &copied);
        enc.set_tensor(2, &r);
        enc.set_tensor(3, &guarded);
        enc.dispatch(
            MTLSize {
                width: hidden.div_ceil(256),
                height: branches,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        enc.finish_causal_scope(&ctx, true).unwrap();
        enc.end();
        cmd.commit();
        wait_completed(&cmd).unwrap();
        assert_eq!(read(&guarded), a, "fusion crossed a scratch overwrite");
        let mut error = [(0f64, 0f64); 2];
        for branch in 0..branches {
            for j in 0..hidden {
                let sum = (0..topk)
                    .map(|k| f64::from(weights[k]) * f64::from(experts[k * hidden + j]))
                    .sum::<f64>()
                    + f64::from(scale) * f64::from(shared[j]);
                let reference = f64::from(residual[branch * hidden + j])
                    + sum * 2. / (1. + (-f64::from(raw[branch]) / branches as f64).exp());
                for (slot, v) in [a, b].into_iter().enumerate() {
                    let d = (f64::from(v[branch * hidden + j]) - reference).abs();
                    error[slot].0 += d * d;
                    error[slot].1 = error[slot].1.max(d);
                }
            }
        }
        assert!(
            error[1].0 <= error[0].0 && error[1].1 <= error[0].1,
            "native={:?} fused={:?}",
            error[0],
            error[1]
        );
        drop(old);
    }

    #[test]
    fn m5_hc_inject_epilogue_fusions_match_unfused_bits() {
        let ctx = MetalContext::new().unwrap();
        if ctx
            .pipeline("kernel_mat_vec_q8_0_m5_exact_sg1_t32_hc_inject")
            .is_err()
        {
            return;
        }
        let hidden = 2048usize;
        let branches = 4usize;
        let k_q8 = 4096usize;
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s
        };
        let make_f32 = |v: &[f32]| {
            MetalTensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(v),
                vec![v.len() as u64],
                GgmlType::F32,
            )
            .unwrap()
        };
        let read_f32 = |t: &MetalTensor, len: usize| unsafe {
            std::slice::from_raw_parts(
                t.buffer
                    .contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(t.offset as usize)
                    .cast::<f32>(),
                len,
            )
            .to_vec()
        };

        // 1) Q8_0 out + HC inject exact match
        let nb = k_q8 / 32;
        let mut q8_bytes = Vec::with_capacity(hidden * nb * 34);
        for _ in 0..hidden * nb {
            let d = (((next() >> 48) as i32 % 401) - 200) as f32 / 1024.0;
            q8_bytes.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
            for _ in 0..32 {
                q8_bytes.push((next() >> 56) as u8);
            }
        }
        let x_vals: Vec<f32> = (0..k_q8)
            .map(|_| (((next() >> 48) as i32 % 2001) - 1000) as f32 / 512.0)
            .collect();
        let raw_vals = [0.7f32, -1.1, 0.3, 1.9];
        let resid_vals: Vec<f32> = (0..branches * hidden)
            .map(|_| (((next() >> 48) as i32 % 2001) - 1000) as f32 / 256.0)
            .collect();
        let w_q8 = MetalTensor::from_bytes(
            &ctx,
            &q8_bytes,
            vec![hidden as u64, k_q8 as u64],
            GgmlType::Q8_0,
        )
        .unwrap();
        let x = make_f32(&x_vals);
        let raw = make_f32(&raw_vals);
        let block_out = MetalTensor::zeros_f32(&ctx, vec![hidden as u64]).unwrap();

        let run_q8 = |enable_fusion: bool| {
            let resid = make_f32(&resid_vals);
            let prev = HC_INJECT_EPILOGUE_OVERRIDE.with(|c| c.replace(Some(enable_fusion)));
            let cmd = ctx.queue.commandBuffer().unwrap();
            let enc = KernelEncoder::begin_causal(&cmd);
            encode_mat_vec_q8_0_f32(&ctx, &enc, &w_q8, &x, &block_out, k_q8, hidden).unwrap();
            enc.set_pipeline(&ctx.pipeline("kernel_qwen4exp_hc_inject_f32").unwrap());
            enc.set_bytes(0, &[branches as u32, hidden as u32]);
            enc.set_tensor(1, &block_out);
            enc.set_tensor(2, &raw);
            enc.set_tensor(3, &resid);
            enc.dispatch(
                MTLSize {
                    width: hidden.div_ceil(256),
                    height: branches,
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
            enc.finish_causal_scope(&ctx, true).unwrap();
            enc.end();
            cmd.commit();
            wait_completed(&cmd).unwrap();
            HC_INJECT_EPILOGUE_OVERRIDE.with(|c| c.set(prev));
            read_f32(&resid, branches * hidden)
        };
        let unfused_q8 = run_q8(false);
        let fused_q8 = run_q8(true);
        for (i, (&a, &b)) in fused_q8.iter().zip(unfused_q8.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "Q8_0+hc_inject mismatch at {i}: {a} != {b}"
            );
        }

        // 2) Q6_K R1 MoE down + axpy_scalar + HC inject exact match
        let n_in = 512usize;
        let n_expert = 4usize;
        let topk = 2usize;
        let nb_q6 = n_in / 256;
        let mut q6_bytes = Vec::with_capacity(n_expert * hidden * nb_q6 * 210);
        for _ in 0..n_expert * hidden * nb_q6 {
            for _ in 0..208 {
                q6_bytes.push((next() >> 56) as u8);
            }
            let d = (((next() >> 48) as i32 % 401) - 200) as f32 / 2048.0;
            q6_bytes.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        }
        let w_q6 = MetalTensor::from_bytes(
            &ctx,
            &q6_bytes,
            vec![n_expert as u64, hidden as u64, n_in as u64],
            GgmlType::Q6_K,
        )
        .unwrap();
        let inner_vals: Vec<f32> = (0..topk * n_in)
            .map(|_| (((next() >> 48) as i32 % 2001) - 1000) as f32 / 512.0)
            .collect();
        let inner = make_f32(&inner_vals);
        let idx = MetalTensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&[2i32, 0i32]),
            vec![topk as u64],
            GgmlType::I32,
        )
        .unwrap();
        let top_w = make_f32(&[0.65f32, 0.35f32]);
        let shared_vals: Vec<f32> = (0..hidden)
            .map(|_| (((next() >> 48) as i32 % 2001) - 1000) as f32 / 512.0)
            .collect();
        let shared = make_f32(&shared_vals);
        let scale = make_f32(&[0.42f32]);
        let moe_out = MetalTensor::zeros_f32(&ctx, vec![hidden as u64]).unwrap();

        let run_q6 = |enable_fusion: bool| {
            let resid = make_f32(&resid_vals);
            let prev = HC_INJECT_EPILOGUE_OVERRIDE.with(|c| c.replace(Some(enable_fusion)));
            let cmd = ctx.queue.commandBuffer().unwrap();
            let enc = KernelEncoder::begin_causal(&cmd);
            enc.set_pipeline(
                &ctx.pipeline("kernel_moe_down_weighted_sum_q6_K_r1_f32")
                    .unwrap(),
            );
            enc.set_bytes(
                0,
                &[n_in as u32, hidden as u32, n_expert as u32, topk as u32],
            );
            enc.set_tensor(1, &w_q6);
            enc.set_tensor(2, &inner);
            enc.set_tensor(3, &idx);
            enc.set_tensor(4, &top_w);
            enc.set_tensor(5, &moe_out);
            enc.dispatch(
                MTLSize {
                    width: hidden.div_ceil(2),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 64,
                    height: 1,
                    depth: 1,
                },
            );
            encode_axpy_scalar_f32(&ctx, &enc, &shared, &scale, &moe_out).unwrap();
            enc.set_pipeline(&ctx.pipeline("kernel_qwen4exp_hc_inject_f32").unwrap());
            enc.set_bytes(0, &[branches as u32, hidden as u32]);
            enc.set_tensor(1, &moe_out);
            enc.set_tensor(2, &raw);
            enc.set_tensor(3, &resid);
            enc.dispatch(
                MTLSize {
                    width: hidden.div_ceil(256),
                    height: branches,
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
            enc.finish_causal_scope(&ctx, true).unwrap();
            enc.end();
            cmd.commit();
            wait_completed(&cmd).unwrap();
            HC_INJECT_EPILOGUE_OVERRIDE.with(|c| c.set(prev));
            read_f32(&resid, branches * hidden)
        };
        let unfused_q6 = run_q6(false);
        let fused_q6 = run_q6(true);
        for (i, (&a, &b)) in fused_q6.iter().zip(unfused_q6.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "Q6K+axpy+hc_inject mismatch at {i}: {a} != {b}"
            );
        }
    }
}
