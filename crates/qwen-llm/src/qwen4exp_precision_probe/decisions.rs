//! Decision localization on the original frozen v2/v3 early-layer limits.

use super::*;
use crate::metal::{encode_copy_offset_f32, encode_copy_offset_i32};
use serde_json::{Value, json};

const LAYERS: usize = 4;
const EXPERTS: usize = 256;
const TOP_K: usize = 8;
const QSA_LAYER: usize = 3;
const QSA_K: usize = 512;
const SELECTED_START: usize = 2051;
const STREAMS: usize = 4;
const HIDDEN: usize = 2048;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Kind {
    Moe(usize),
    Qsa(usize),
}

#[derive(Clone)]
struct Bank {
    tokens: usize,
    layers: usize,
    block_capacity: usize,
    moe_scores: MetalTensor,
    moe_ids: MetalTensor,
    qsa_scores: MetalTensor,
    qsa_ids: MetalTensor,
}

impl Bank {
    fn new(model: &ReplayModel<'_>, tokens: usize) -> TestResult<Self> {
        Self::with_layers(model, tokens, LAYERS)
    }

    fn full(model: &ReplayModel<'_>, tokens: usize) -> TestResult<Self> {
        Self::with_layers(model, tokens, 40)
    }

    fn with_layers(model: &ReplayModel<'_>, tokens: usize, layers: usize) -> TestResult<Self> {
        assert!(matches!(layers, 4 | 40));
        let ctx = model.ctx;
        let geometry = model
            .workspace
            .geometry()
            .post_ple()
            .iter()
            .find_map(|layer| layer.mixer().qsa())
            .unwrap();
        assert_eq!(geometry.block_budget(), QSA_K);
        let block_capacity = geometry.block_capacity();
        let f32_bank =
            |width, layers| MetalTensor::zeros_f32(ctx, vec![width as u64, tokens as u64, layers]);
        let i32_bank =
            |width, layers| MetalTensor::zeros_i32(ctx, vec![width as u64, tokens as u64, layers]);
        Ok(Self {
            tokens,
            layers,
            block_capacity,
            moe_scores: f32_bank(EXPERTS, layers as u64)?,
            moe_ids: i32_bank(TOP_K, layers as u64)?,
            qsa_scores: f32_bank(block_capacity, (layers / 4) as u64)?,
            qsa_ids: i32_bank(QSA_K, (layers / 4) as u64)?,
        })
    }

    fn widths(&self, kind: Kind) -> (usize, usize, usize) {
        match kind {
            Kind::Moe(layer) => (layer, EXPERTS, TOP_K),
            Kind::Qsa(layer) => (layer / 4, self.block_capacity, QSA_K),
        }
    }

    fn row_values(&self, kind: Kind, position: usize) -> (&[f32], &[i32]) {
        let (layer, width, k) = self.widths(kind);
        let (scores, ids) = match kind {
            Kind::Moe(_) => (&self.moe_scores, &self.moe_ids),
            Kind::Qsa(_) => (&self.qsa_scores, &self.qsa_ids),
        };
        let slot = layer * self.tokens + position;
        let scores = &read::<f32>(scores)[slot * width..(slot + 1) * width];
        let ids = &read::<i32>(ids)[slot * k..(slot + 1) * k];
        let visible = if matches!(kind, Kind::Qsa(_)) {
            (position + 1) / 4
        } else {
            width
        };
        (&scores[..visible], ids)
    }

    fn copy(
        &self,
        ctx: &MetalContext,
        enc: &KernelEncoder,
        kind: Kind,
        start: usize,
        count: usize,
        scores: &MetalTensor,
        ids: &MetalTensor,
    ) -> Result<(), MetalError> {
        let (layer, width, k) = self.widths(kind);
        let (score_bank, id_bank) = match kind {
            Kind::Moe(_) => (&self.moe_scores, &self.moe_ids),
            Kind::Qsa(_) => (&self.qsa_scores, &self.qsa_ids),
        };
        assert_eq!(scores.n_elements() as usize, count * width);
        assert_eq!(ids.n_elements() as usize, count * k);
        let offset = layer * self.tokens + start;
        encode_copy_offset_f32(
            ctx,
            enc,
            scores,
            0,
            &score_bank.view_subrange((offset * width) as u64, vec![(count * width) as u64]),
            count * width,
        )?;
        encode_copy_offset_i32(
            ctx,
            enc,
            ids,
            0,
            &id_bank.view_subrange((offset * k) as u64, vec![(count * k) as u64]),
            count * k,
        )
    }
}

type Forces = BTreeMap<(Kind, usize), Vec<i32>>;

struct Overrides {
    moe: MetalTensor,
    qsa: MetalTensor,
    forces: Option<Forces>,
    tokens: usize,
}

impl Overrides {
    fn new(ctx: &MetalContext, tokens: usize, forces: &Forces) -> TestResult<Self> {
        let mut moe = vec![-1i32; LAYERS * tokens * TOP_K];
        let mut qsa = vec![-1i32; tokens * QSA_K];
        for (&(kind, pos), ids) in forces {
            match kind {
                Kind::Moe(layer) => {
                    let start = (layer * tokens + pos) * TOP_K;
                    moe[start..start + TOP_K].copy_from_slice(ids);
                }
                Kind::Qsa(layer) => {
                    assert_eq!(layer, QSA_LAYER);
                    qsa[pos * QSA_K..(pos + 1) * QSA_K].copy_from_slice(ids);
                }
            }
        }
        Ok(Self {
            moe: MetalTensor::from_bytes(
                ctx,
                bytemuck::cast_slice(&moe),
                vec![moe.len() as u64],
                GgmlType::I32,
            )?,
            qsa: MetalTensor::from_bytes(
                ctx,
                bytemuck::cast_slice(&qsa),
                vec![qsa.len() as u64],
                GgmlType::I32,
            )?,
            forces: Some(forces.clone()),
            tokens,
        })
    }

    fn full(reference: &Bank) -> Self {
        assert_eq!(reference.layers, 40);
        Self {
            moe: reference.moe_ids.clone(),
            qsa: reference.qsa_ids.clone(),
            forces: None,
            tokens: reference.tokens,
        }
    }

    fn applies(&self, kind: Kind, range: Range<usize>) -> bool {
        self.forces.as_ref().is_none_or(|forces| {
            forces
                .range((kind, range.start)..(kind, range.end))
                .next()
                .is_some()
        })
    }
}

struct Visit {
    bank: Bank,
    range: Range<usize>,
    packed: bool,
    next: Cell<usize>,
    qsa_seen: [Cell<usize>; 10],
    capture: bool,
    inject: Option<Rc<Overrides>>,
}
thread_local! { static ACTIVE: RefCell<Option<Visit>> = const { RefCell::new(None) }; }

fn visit<R>(
    bank: &Bank,
    range: Range<usize>,
    packed: bool,
    inject: Option<Rc<Overrides>>,
    execute: impl FnOnce() -> R,
) -> R {
    visit_mode(bank, range, packed, inject, true, execute)
}

fn visit_mode<R>(
    bank: &Bank,
    range: Range<usize>,
    packed: bool,
    inject: Option<Rc<Overrides>>,
    capture: bool,
    execute: impl FnOnce() -> R,
) -> R {
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            ACTIVE.with(|slot| {
                slot.borrow_mut().take();
            });
        }
    }
    let control = Visit {
        bank: bank.clone(),
        range: range.clone(),
        packed,
        next: Cell::new(0),
        qsa_seen: std::array::from_fn(|_| Cell::new(range.start.max(SELECTED_START))),
        capture,
        inject,
    };
    ACTIVE.with(|slot| assert!(slot.borrow_mut().replace(control).is_none()));
    let _clear = Clear;
    let value = execute();
    ACTIVE.with(|slot| {
        let slot = slot.borrow();
        let visit = slot.as_ref().unwrap();
        assert_eq!(visit.next.get(), 40);
        for seen in &visit.qsa_seen[..bank.layers / 4] {
            assert_eq!(seen.get(), range.end.max(SELECTED_START));
        }
    });
    value
}

pub(crate) fn serial_moe(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    scores: &MetalTensor,
    ids: &MetalTensor,
    weights: &MetalTensor,
) -> Result<(), MetalError> {
    ACTIVE.with(|slot| {
        let slot = slot.borrow();
        let Some(v) = slot.as_ref() else {
            return Ok(());
        };
        assert!(!v.packed);
        let layer = v.next.get();
        process_moe(ctx, enc, v, layer, 1, scores, ids, weights)
    })
}

pub(crate) fn packed_moe(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    layer: u32,
    count: usize,
    scores: &MetalTensor,
    ids: &MetalTensor,
    weights: &MetalTensor,
) -> Result<(), MetalError> {
    ACTIVE.with(|slot| {
        let slot = slot.borrow();
        let Some(v) = slot.as_ref() else {
            return Ok(());
        };
        assert!(v.packed);
        process_moe(ctx, enc, v, layer as usize, count, scores, ids, weights)
    })
}

fn process_moe(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    v: &Visit,
    layer: usize,
    count: usize,
    scores: &MetalTensor,
    ids: &MetalTensor,
    weights: &MetalTensor,
) -> Result<(), MetalError> {
    assert_eq!(count, v.range.len());
    assert_eq!(v.next.replace(layer + 1), layer);
    if layer >= v.bank.layers {
        return Ok(());
    }
    let kind = Kind::Moe(layer);
    if v.capture {
        v.bank
            .copy(ctx, enc, kind, v.range.start, count, scores, ids)?;
    }
    let Some(inject) = v
        .inject
        .as_ref()
        .filter(|i| i.applies(kind, v.range.clone()))
    else {
        return Ok(());
    };
    let forced = inject.moe.view_subrange(
        ((layer * inject.tokens + v.range.start) * TOP_K) as u64,
        vec![(count * TOP_K) as u64],
    );
    let pso = ctx.pipeline("kernel_qwen4exp_diag_force_moe")?;
    enc.set_pipeline(&pso);
    enc.set_bytes(0, &[EXPERTS as u32, count as u32]);
    enc.set_tensor(1, scores);
    enc.set_tensor(2, &forced);
    enc.set_tensor(3, ids);
    enc.set_tensor(4, weights);
    enc.dispatch(
        MTLSize {
            width: count.div_ceil(32),
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

pub(crate) fn serial_qsa(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    layer: u32,
    position: usize,
    scores: &MetalTensor,
    ids: &MetalTensor,
) -> Result<(), MetalError> {
    qsa(ctx, enc, layer, position, 1, scores, ids, false)
}

pub(crate) fn packed_qsa(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    layer: u32,
    position: usize,
    rows: usize,
    scores: &MetalTensor,
    ids: &MetalTensor,
) -> Result<(), MetalError> {
    qsa(ctx, enc, layer, position, rows, scores, ids, true)
}

fn qsa(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    layer: u32,
    position: usize,
    count: usize,
    scores: &MetalTensor,
    ids: &MetalTensor,
    packed: bool,
) -> Result<(), MetalError> {
    ACTIVE.with(|slot| {
        let slot = slot.borrow();
        let layer = layer as usize;
        let Some(v) = slot.as_ref().filter(|v| layer < v.bank.layers) else {
            return Ok(());
        };
        assert_eq!(layer % 4, 3);
        assert_eq!(v.packed, packed);
        assert_eq!(v.qsa_seen[layer / 4].replace(position + count), position);
        let kind = Kind::Qsa(layer);
        if v.capture {
            v.bank.copy(ctx, enc, kind, position, count, scores, ids)?;
        }
        if let Some(inject) = &v.inject {
            let base = layer / 4 * inject.tokens;
            if let Some(forces) = &inject.forces {
                for (&(_, pos), _) in forces.range((kind, position)..(kind, position + count)) {
                    let forced = inject
                        .qsa
                        .view_subrange(((base + pos) * QSA_K) as u64, vec![QSA_K as u64]);
                    let output =
                        ids.view_subrange(((pos - position) * QSA_K) as u64, vec![QSA_K as u64]);
                    encode_copy_offset_i32(ctx, enc, &forced, 0, &output, QSA_K)?;
                }
            } else {
                let forced = inject.qsa.view_subrange(
                    ((base + position) * QSA_K) as u64,
                    vec![(count * QSA_K) as u64],
                );
                encode_copy_offset_i32(ctx, enc, &forced, 0, ids, count * QSA_K)?;
            }
        }
        Ok(())
    })
}

fn read<T: bytemuck::Pod>(tensor: &MetalTensor) -> &[T] {
    assert_eq!(size_of::<T>(), 4);
    // Observations are consumed only after the owning forward has completed.
    unsafe {
        std::slice::from_raw_parts(
            tensor
                .buffer
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add(tensor.offset as usize)
                .cast(),
            tensor.n_elements() as usize,
        )
    }
}

const HC: usize = STREAMS * HIDDEN;
struct Reference {
    baseline: Vec<u8>,
    natural: Vec<u8>,
    limits: Vec<f64>,
    original_failures: Vec<bool>,
    target: usize,
    tokens: usize,
}

impl Reference {
    fn new(input: &ReplayInput) -> TestResult<Self> {
        let load = |suffix: &str| {
            let mut path = input.path.as_os_str().to_os_string();
            path.push(suffix);
            std::fs::read(path)
        };
        let tokens = input.ids.len();
        let target = match tokens {
            920 => 522,
            4309 => 3727,
            _ => panic!("unexpected diagnostic corpus"),
        };
        let baseline = load(".serial.early.f32")?;
        let natural = load(".packed.early.f32")?;
        let limits = bytemuck::cast_slice::<u8, f64>(&load(".bounds.early-limits.f64")?).to_vec();
        assert_eq!(baseline.len(), 4 * LAYERS * tokens * HC);
        assert_eq!(baseline.len(), natural.len());
        assert_eq!(limits.len(), LAYERS * tokens * STREAMS);
        let serial = bytemuck::cast_slice::<_, f32>(&baseline);
        let packed = bytemuck::cast_slice::<_, f32>(&natural);
        let original_failures = serial
            .chunks_exact(HIDDEN)
            .zip(packed.chunks_exact(HIDDEN))
            .zip(&limits)
            .map(|((a, b), limit)| boundary::rrms(a, b) > *limit)
            .collect::<Vec<_>>();
        assert_eq!(
            original_failures.iter().filter(|&&x| x).count(),
            if tokens == 920 { 455 } else { 132 }
        );
        Ok(Self {
            baseline,
            natural,
            limits,
            original_failures,
            target,
            tokens,
        })
    }

    fn verify(&self, probe: &boundary::Probe, packed: bool) {
        let expected = bytemuck::cast_slice::<_, u32>(if packed {
            &self.natural
        } else {
            &self.baseline
        });
        for layer in 0..LAYERS {
            let start = layer * self.tokens * HC;
            assert!(
                bytemuck::cast_slice::<f32, u32>(probe.early_layer(layer as u32))
                    == &expected[start..start + self.tokens * HC],
                "original early observations changed at layer {layer}",
            );
        }
    }

    fn assess(&self, probe: &boundary::Probe) -> Value {
        let baseline = bytemuck::cast_slice::<_, f32>(&self.baseline);
        let mut failures = vec![];
        let mut old_surviving = 0;
        let mut by_layer = [0; LAYERS];
        let mut target_errors = vec![];
        for layer in 0..LAYERS {
            let start = layer * self.tokens * HC;
            let expected = &baseline[start..start + self.tokens * HC];
            let current = probe.early_layer(layer as u32);
            for (row, (a, b)) in expected
                .chunks_exact(HIDDEN)
                .zip(current.chunks_exact(HIDDEN))
                .enumerate()
            {
                let index = layer * self.tokens * STREAMS + row;
                let limit = self.limits[index];
                let error = boundary::rrms(a, b);
                let pos = row / STREAMS;
                let stream = row % STREAMS;
                if pos == self.target && stream == 0 {
                    target_errors.push(json!({"layer":layer,"error":error,"limit":limit}));
                }
                if error > limit {
                    by_layer[layer] += 1;
                    let was_original = self.original_failures[index];
                    old_surviving += usize::from(was_original);
                    failures.push(json!({"layer":layer,"position":pos,"stream":stream,"error":error,"limit":limit,
                                         "original":was_original}));
                }
            }
        }
        json!({"target":self.target,"target_stream0":target_errors,"failures_by_layer":by_layer,
               "original_surviving":old_surviving,"total_failures":failures.len(),"failures":failures})
    }
}

fn serial_reference(
    model: &mut ReplayModel<'_>,
    input: &ReplayInput,
    reference: &Reference,
) -> TestResult<Bank> {
    model.workspace.reset()?;
    let bank = Bank::new(model, reference.tokens)?;
    let early = boundary::Probe::for_layer_streams(model, input)?;
    for pos in 0..input.ids.len() {
        visit(&bank, pos..pos + 1, false, None, || {
            boundary::with_visit(&early, pos..pos + 1, false, || {
                forward_qwen4exp_text_token_sync(
                    model.ctx,
                    input.ids[pos],
                    model.table,
                    &model.weights,
                    &mut model.workspace,
                )
                .map(|logits| assert_eq!(logits.position(), pos))
            })
        })?;
    }
    reference.verify(&early, false);
    Ok(bank)
}

fn run_packed(
    model: &mut ReplayModel<'_>,
    input: &ReplayInput,
    reference: &Reference,
    forces: &Forces,
) -> TestResult<(Bank, Rc<boundary::Probe>)> {
    model.workspace.reset()?;
    let bank = Bank::new(model, reference.tokens)?;
    let early = boundary::Probe::for_layer_streams(model, input)?;
    let inject = Rc::new(Overrides::new(model.ctx, reference.tokens, forces)?);
    for range in model.commands.clone() {
        visit(&bank, range.clone(), true, Some(inject.clone()), || {
            boundary::with_visit(&early, range.clone(), true, || {
                packed_command(model, input, range, None)
            })
        })?;
    }
    Ok((bank, early))
}

fn swap_distance(
    scores: &[f32],
    reference: &BTreeSet<i32>,
    observed: &BTreeSet<i32>,
    midpoint: f64,
) -> f64 {
    let changed: Vec<_> = reference
        .symmetric_difference(observed)
        .map(|&id| scores[id as usize])
        .collect();
    // An order-only difference has no swapped members. This is the
    // intentional empty-set distance, not an invalid empty comparison.
    if changed.is_empty() {
        assert!(midpoint.is_finite(), "non-finite selection midpoint");
        return 0.0;
    }
    crate::compare::assert_max_abs_diff_f64(
        "decision swap distance",
        &changed,
        std::iter::repeat_n(midpoint, changed.len()),
    )
}

#[test]
fn swap_distance_preserves_order_only_zero_and_f64_midpoint() {
    let scores = [1.0f32, 0.5, 0.0];
    let reference = BTreeSet::from([0, 1]);
    assert_eq!(swap_distance(&scores, &reference, &reference, 0.25), 0.0);
    let observed = BTreeSet::from([0, 2]);
    let midpoint = 0.25 + f64::EPSILON;
    assert_eq!(
        swap_distance(&scores, &reference, &observed, midpoint),
        midpoint
    );
}

#[test]
#[should_panic(expected = "decision swap distance: non-finite expected")]
fn swap_distance_rejects_nonfinite_midpoint() {
    swap_distance(
        &[1.0, 0.5],
        &BTreeSet::from([0]),
        &BTreeSet::from([1]),
        f64::NAN,
    );
}

fn flips(serial: &Bank, candidate: &Bank, kind: Kind) -> Vec<Value> {
    let mut events = Vec::new();
    let start = if matches!(kind, Kind::Qsa(_)) {
        SELECTED_START
    } else {
        0
    };
    for pos in start..serial.tokens {
        let (a, ai) = serial.row_values(kind, pos);
        let (b, bi) = candidate.row_values(kind, pos);
        if ai == bi {
            continue;
        }
        assert!(a.iter().chain(b).all(|v| v.is_finite()));
        let ids = |source: &[i32]| {
            let copy = source.iter().copied().collect::<BTreeSet<_>>();
            assert_eq!(copy.len(), source.len());
            assert!(copy.iter().all(|&id| id >= 0 && (id as usize) < a.len()));
            copy
        };
        let reference = ids(ai);
        let observed = ids(bi);
        let worst_in = reference
            .iter()
            .map(|&id| a[id as usize])
            .min_by(f32::total_cmp)
            .unwrap();
        let best_out = a
            .iter()
            .enumerate()
            .filter(|(i, _)| !reference.contains(&(*i as i32)))
            .map(|(_, v)| *v)
            .max_by(f32::total_cmp)
            .unwrap();
        // Preserve the original F32 score subtraction before widening. The
        // checked comparison fails before min() can hide a non-finite error.
        let score_error =
            crate::compare::assert_max_abs_diff_f32("pre-override decision scores", a, b);
        let delta = (4.0 * f64::from(score_error)).min(
            4e-3 * (a.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / a.len() as f64).sqrt(),
        );
        let midpoint = (f64::from(worst_in) + f64::from(best_out)) / 2.0;
        let distance = swap_distance(a, &reference, &observed, midpoint);
        events.push(json!({
            "kind":format!("{kind:?}"),"position":pos,"reference":ai,"candidate":bi,
            "order_only":reference==observed,"reference_cutoff_margin":f64::from(worst_in-best_out),
            "score_rrms":boundary::rrms(a,b),"delta":delta,"distance":distance,"allowed":distance<=delta,
        }));
    }
    events
}

fn force_event(serial: &Bank, kind: Kind, event: &Value, forces: &mut Forces) {
    let pos = event["position"].as_u64().unwrap() as usize;
    forces.insert((kind, pos), serial.row_values(kind, pos).1.to_vec());
}

fn observe_stage(reference: &Reference, label: &str, probe: &boundary::Probe) -> Value {
    let mut assessment = reference.assess(probe);
    assessment["stage"] = json!(label);
    eprintln!(
        "{label}: original surviving {}, failures by layer {}; target stream0 {}",
        assessment["original_surviving"],
        assessment["failures_by_layer"],
        assessment["target_stream0"]
    );
    assessment
}

#[test]
#[ignore = "released Qwen4 diagnosis of every failed early-layer point under sparse root decision injection"]
fn qwen4_packed_root_decision_diagnosis() -> TestResult<()> {
    diagnose(false)
}

#[test]
#[ignore = "released Qwen4 diagnosis restricted to actual membership flips"]
fn qwen4_packed_membership_root_decision_diagnosis() -> TestResult<()> {
    diagnose(true)
}

fn diagnose(membership_only: bool) -> TestResult<()> {
    let input = ReplayInput::load()?;
    let reference = Reference::new(&input)?;
    with_model(&input, |mut model| {
        let serial = serial_reference(&mut model, &input, &reference)?;
        eprintln!("captured original serial decisions");
        let (natural, early) = run_packed(&mut model, &input, &reference, &Forces::new())?;
        reference.verify(&early, true);
        let mut traces = vec![observe_stage(&reference, "natural", &early)];
        drop(early);
        let order = [
            Kind::Moe(0),
            Kind::Moe(1),
            Kind::Moe(2),
            Kind::Qsa(QSA_LAYER),
            Kind::Moe(3),
        ];
        let mut target_events = vec![];
        for kind in order {
            for event in flips(&serial, &natural, kind) {
                if event["position"].as_u64() == Some(reference.target as u64)
                    && matches!(kind, Kind::Moe(0 | 1))
                    && !event["order_only"].as_bool().unwrap()
                {
                    eprintln!("target root candidate {event}");
                    target_events.push((kind, event));
                }
            }
        }
        // Verify the claimed root independently, before the wider layer-ordered correction.
        if let Some((kind, event)) = target_events.first() {
            let mut target = Forces::new();
            force_event(&serial, *kind, event, &mut target);
            let (_, early) = run_packed(&mut model, &input, &reference, &target)?;
            let mut record = observe_stage(&reference, "target only", &early);
            record["injected"] = json!(event);
            traces.push(record);
        }
        let mut forces = Forces::new();
        let mut current = natural;
        let mut roots = vec![];
        for kind in order {
            let mut changes = flips(&serial, &current, kind);
            if membership_only {
                changes.retain(|event| event["order_only"] == false);
            }
            eprintln!(
                "decision stage {kind:?}: {} differing rows, {} membership flips, {} outside near-tie",
                changes.len(),
                changes.iter().filter(|e| e["order_only"] == false).count(),
                changes.iter().filter(|e| e["allowed"] == false).count()
            );
            for event in &changes {
                force_event(&serial, kind, event, &mut forces);
            }
            if changes.is_empty() {
                continue;
            }
            roots.extend(changes);
            let (bank, early) = run_packed(&mut model, &input, &reference, &forces)?;
            traces.push(observe_stage(
                &reference,
                &format!("through {kind:?}"),
                &early,
            ));
            current = bank;
        }
        // A lower-layer correction must not leave any new selection changes in
        // an already corrected layer. Verify the effective routed decision set.
        let unresolved = order
            .into_iter()
            .flat_map(|kind| {
                flips(&serial, &current, kind)
                    .into_iter()
                    .filter(move |event| !event["order_only"].as_bool().unwrap())
                    .map(move |event| (kind, event))
            })
            .filter(|(kind, event)| {
                !forces.contains_key(&(*kind, event["position"].as_u64().unwrap() as usize))
            })
            .map(|(_, event)| event)
            .collect::<Vec<_>>();
        let report = json!({"target":reference.target,"tokens":reference.tokens,
                          "target_events":target_events.into_iter().map(|(_,value)|value).collect::<Vec<_>>(),
                          "roots":roots,"unresolved":unresolved,"trajectory":traces});
        let mut path = input.path.as_os_str().to_os_string();
        path.push(if membership_only {
            ".membership-diagnosis.json"
        } else {
            ".root-diagnosis.json"
        });
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .and_then(|mut file| {
                serde_json::to_writer_pretty(&mut file, &report)?;
                file.write_all(b"\n")
            })?;
        eprintln!("root diagnosis complete");
        Ok(())
    })
}

#[path = "qualification.rs"]
mod qualification;
