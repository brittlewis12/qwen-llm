//! Bulk early-layer observations and state checks for packed prefill.

use super::*;
use crate::metal::encode_copy_offset_f32;
use crate::qwen4exp::{MixerKind, PleHistory};
use crate::qwen4exp_composition_trace::Qwen4ExpCompositionTracePhase as Phase;
use crate::qwen4exp_gdn::GatedDeltaNetMetalGeometry;
use std::rc::Rc;

const EOS: u32 = 248044;
const HIDDEN: usize = 2048;
const STREAMS: usize = 4;
const STAGES: [(u32, Phase, usize, &str); 10] = [
    (0, Phase::AttentionInput, HIDDEN, "l0.input"),
    (0, Phase::MixerOutput, HIDDEN, "l0.mixer"),
    (1, Phase::AttentionInput, HIDDEN, "l1.input"),
    (1, Phase::MixerOutput, HIDDEN, "l1.mixer"),
    (0, Phase::LayerOutput, HIDDEN * STREAMS, "l0.hc"),
    (1, Phase::LayerOutput, HIDDEN * STREAMS, "l1.hc"),
    (2, Phase::LayerOutput, HIDDEN * STREAMS, "l2.hc"),
    (3, Phase::LayerOutput, HIDDEN * STREAMS, "l3.hc"),
    (19, Phase::LayerOutput, HIDDEN * STREAMS, "l19.hc"),
    (39, Phase::LayerOutput, HIDDEN * STREAMS, "l39.hc"),
];

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum State {
    GdnConv(u32),
    GdnDelta(u32),
    PleConv,
}

struct StageBank {
    values: MetalTensor,
    next: Cell<usize>,
}

pub(crate) struct GdnInterior {
    pub(crate) conv: MetalTensor,
    pub(crate) delta: MetalTensor,
    pub(crate) recurrent: MetalTensor,
    pub(crate) expected_last: MetalTensor,
    pub(crate) observed_last: MetalTensor,
}

pub(super) struct Probe {
    stages: Vec<StageBank>,
    eos: usize,
    gdn: Vec<(u32, GdnInterior)>,
    next_gdn: Cell<usize>,
    ple_conv: MetalTensor,
    ple_conv_seen: Cell<bool>,
    ple_history: RefCell<BTreeMap<usize, Vec<u32>>>,
}

struct Visit {
    probe: Rc<Probe>,
    range: Range<usize>,
    packed: bool,
}

thread_local! {
    static VISIT: RefCell<Option<Visit>> = const { RefCell::new(None) };
}

pub(super) fn with_visit<R>(
    probe: &Rc<Probe>,
    range: Range<usize>,
    packed: bool,
    action: impl FnOnce() -> R,
) -> R {
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            VISIT.with(|slot| *slot.borrow_mut() = None);
        }
    }
    VISIT.with(|slot| {
        assert!(slot.borrow().is_none());
        *slot.borrow_mut() = Some(Visit {
            probe: probe.clone(),
            range,
            packed,
        });
    });
    let _clear = Clear;
    action()
}

pub(crate) fn stage(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    layer: u32,
    phase: Phase,
    source: &MetalTensor,
    width: usize,
) -> Result<(), MetalError> {
    VISIT.with(|slot| {
        let slot = slot.borrow();
        let Some(visit) = slot.as_ref() else {
            return Ok(());
        };
        let Some(index) = STAGES
            .iter()
            .position(|&(l, p, _, _)| l == layer && p == phase)
        else {
            return Ok(());
        };
        let bank = &visit.probe.stages[index];
        let count = width * visit.range.len();
        assert_eq!(width, STAGES[index].2);
        assert_eq!(
            bank.next.get(),
            visit.range.start,
            "missing or duplicate {} capture",
            STAGES[index].3
        );
        assert_eq!(source.n_elements() as usize, count);
        let destination = bank
            .values
            .view_subrange((width * visit.range.start) as u64, vec![count as u64]);
        encode_copy_offset_f32(ctx, enc, source, 0, &destination, count)?;
        bank.next.set(visit.range.end);
        Ok(())
    })
}

pub(crate) fn packed_ple_history(history: &PleHistory) {
    VISIT.with(|slot| {
        let slot = slot.borrow();
        let Some(visit) = slot.as_ref().filter(|v| v.packed) else {
            return;
        };
        let next = history.next_position().unwrap() as usize;
        if (visit.probe.eos..=visit.probe.eos + 2).contains(&next) {
            let old = visit
                .probe
                .ple_history
                .borrow_mut()
                .insert(next, history.prior_tokens().to_vec());
            assert!(old.is_none(), "duplicate packed PLE history at {next}");
        }
    });
}

pub(crate) fn packed_ple_conv(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    conv_input: &MetalTensor,
    channels: usize,
    tokens: usize,
) -> Result<(), MetalError> {
    VISIT.with(|slot| {
        let slot = slot.borrow();
        let Some(visit) = slot
            .as_ref()
            .filter(|v| v.packed && v.range.contains(&v.probe.eos))
        else {
            return Ok(());
        };
        assert_eq!(tokens, visit.range.len());
        assert!(!visit.probe.ple_conv_seen.replace(true));
        let count = visit.probe.ple_conv.n_elements() as usize;
        let end = visit.probe.eos - visit.range.start + 1;
        assert_eq!(count % channels, 0);
        assert!(end >= count / channels);
        // The convolution kernel leaves the last inputs in chronological order
        // per channel. Capture those actual inputs and transpose at readback.
        encode_copy_offset_f32(
            ctx,
            enc,
            conv_input,
            end * channels - count,
            &visit.probe.ple_conv,
            count,
        )
    })
}

impl GdnInterior {
    pub(crate) fn at_eos<R>(
        tokens: usize,
        f: impl FnOnce(&Self, usize) -> Result<R, MetalError>,
    ) -> Result<Option<R>, MetalError> {
        VISIT.with(|slot| {
            let slot = slot.borrow();
            let Some(visit) = slot
                .as_ref()
                .filter(|v| v.packed && v.range.contains(&v.probe.eos))
            else {
                return Ok(None);
            };
            assert_eq!(tokens, visit.range.len());
            let index = visit.probe.next_gdn.get();
            visit.probe.next_gdn.set(index + 1);
            f(
                &visit.probe.gdn[index].1,
                visit.probe.eos - visit.range.start + 1,
            )
            .map(Some)
        })
    }

    pub(crate) fn record_last(
        ctx: &MetalContext,
        enc: &KernelEncoder,
        recurrent: &MetalTensor,
    ) -> Result<(), MetalError> {
        VISIT.with(|slot| {
            let slot = slot.borrow();
            let Some(visit) = slot
                .as_ref()
                .filter(|v| v.packed && v.range.contains(&v.probe.eos))
            else {
                return Ok(());
            };
            let gdn = &visit.probe.gdn[visit.probe.next_gdn.get() - 1].1;
            let width = gdn.observed_last.n_elements() as usize;
            encode_copy_offset_f32(
                ctx,
                enc,
                recurrent,
                (visit.probe.eos - visit.range.start) * width,
                &gdn.observed_last,
                width,
            )
        })
    }
}

impl Probe {
    pub(super) fn early_layer(&self, layer: u32) -> &[f32] {
        assert!(layer < 4);
        let index = STAGES
            .iter()
            .position(|&(l, phase, _, _)| l == layer && phase == Phase::LayerOutput)
            .unwrap();
        let bank = &self.stages[index];
        assert_eq!(
            bank.next.get() * HIDDEN * STREAMS,
            bank.values.n_elements() as usize
        );
        read(&bank.values)
    }
    fn new(
        model: &ReplayModel<'_>,
        count: usize,
        eos: usize,
        packed: bool,
    ) -> TestResult<Rc<Self>> {
        let allocate = |size| MetalTensor::zeros_f32(model.ctx, vec![size as u64]);
        let stages = STAGES
            .iter()
            .map(|&(_, _, width, _)| {
                Ok(StageBank {
                    values: allocate(width * count)?,
                    next: Cell::new(0),
                })
            })
            .collect::<Result<_, MetalError>>()?;
        let geometry = model.workspace.geometry();
        let g: GatedDeltaNetMetalGeometry = model.weights.zero_one.layer_zero.gdn.geometry;
        let mut gdn = Vec::new();
        if packed {
            let prefix = model
                .commands
                .iter()
                .find(|range| range.contains(&eos))
                .unwrap();
            let prefix_rows = eos - prefix.start + 1;
            let recurrent = allocate(prefix_rows * g.value_width())?;
            for layer in [0, 1].into_iter().chain(
                geometry
                    .post_ple()
                    .iter()
                    .filter(|b| b.mixer().kind() == MixerKind::GatedDeltaNet)
                    .map(|b| b.layer()),
            ) {
                gdn.push((
                    layer,
                    GdnInterior {
                        conv: allocate(g.conv_state_elements())?,
                        delta: allocate(g.delta_state_elements())?,
                        recurrent: recurrent.clone(),
                        expected_last: allocate(g.value_width())?,
                        observed_last: allocate(g.value_width())?,
                    },
                ));
            }
        }
        Ok(Rc::new(Self {
            stages,
            eos,
            gdn,
            next_gdn: Cell::new(0),
            ple_conv: allocate(geometry.zero_one().ple().conv_state_bytes() / size_of::<f32>())?,
            ple_conv_seen: Cell::new(false),
            ple_history: RefCell::new(BTreeMap::new()),
        }))
    }

    pub(super) fn for_layer_streams(
        model: &ReplayModel<'_>,
        input: &ReplayInput,
    ) -> TestResult<Rc<Self>> {
        Self::new(model, input.ids.len(), input.ids.len(), false)
    }

    pub(super) fn write_layer_streams(
        &self,
        input: &ReplayInput,
        arm: &str,
        out: &mut Output,
    ) -> TestResult<()> {
        let count = input.ids.len();
        assert!(self.stages.iter().all(|stage| stage.next.get() == count));
        let hc_width = HIDDEN * STREAMS;
        let values = |layer: u32| {
            let index = STAGES
                .iter()
                .position(|&(l, phase, _, _)| l == layer && phase == Phase::LayerOutput)
                .unwrap();
            read(&self.stages[index].values)
        };
        let mut early = BufWriter::new(create_arm_artifact(&input.path, arm, "early.f32")?);
        for layer in 0..4 {
            early.write_all(bytemuck::cast_slice(values(layer)))?;
        }
        early.flush()?;
        for &position in &input.steps {
            for layer in HC_LAYERS {
                let row = &values(layer)[position * hc_width..(position + 1) * hc_width];
                out.hc.write_all(bytemuck::cast_slice(row))?;
            }
        }
        Ok(())
    }
}

type Values = BTreeMap<State, Vec<f32>>;

struct Observation {
    probe: Rc<Probe>,
    states: BTreeMap<usize, Values>,
}

fn read(tensor: &MetalTensor) -> &[f32] {
    assert_eq!(tensor.dtype, GgmlType::F32);
    // Callers consume views after completion and before any reuse of their buffers.
    unsafe {
        std::slice::from_raw_parts(
            tensor
                .buffer
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add(tensor.offset as usize)
                .cast::<f32>(),
            tensor.n_elements() as usize,
        )
    }
}

pub(super) fn state(workspace: &Qwen4ExpTextSessionMetalWorkspace) -> Values {
    let tensors = workspace.persistent_state_tensors();
    let mut states = BTreeMap::from([
        (State::GdnConv(0), read(&tensors[0]).to_vec()),
        (State::GdnDelta(0), read(&tensors[1]).to_vec()),
        (State::PleConv, read(&tensors[2]).to_vec()),
        (State::GdnConv(1), read(&tensors[3]).to_vec()),
        (State::GdnDelta(1), read(&tensors[4]).to_vec()),
    ]);
    let qsa = workspace.qsa_persistent_state_tensors();
    let mut index = 5;
    for block in workspace.geometry().post_ple() {
        let layer = block.layer();
        if let Some((_, tensors)) = qsa.iter().find(|(name, _)| *name == layer) {
            index += tensors.len();
        } else {
            assert_eq!(block.mixer().kind(), MixerKind::GatedDeltaNet);
            states.insert(State::GdnConv(layer), read(&tensors[index]).to_vec());
            states.insert(State::GdnDelta(layer), read(&tensors[index + 1]).to_vec());
            index += 2;
        }
    }
    assert_eq!(index, tensors.len());
    states
}

fn observe(
    model: &mut ReplayModel<'_>,
    input: &ReplayInput,
    eos: usize,
    arm: Option<Arm>,
) -> TestResult<Observation> {
    let packed = arm.is_none();
    let probe = Probe::new(model, input.ids.len(), eos, packed)?;
    model.workspace.reset()?;
    let mut states = BTreeMap::from([(0, state(&model.workspace))]);
    probe.ple_history.borrow_mut().insert(0, Vec::new());
    let commands = model.commands.clone();
    for range in commands {
        if let Some(arm) = arm {
            for pos in range.clone() {
                let bfloat = arm == Arm::F16AndBfloat && range.len() >= 16;
                let forward = || -> TestResult<()> {
                    let mut token = || -> TestResult<()> {
                        let logits = forward_qwen4exp_text_token_sync(
                            model.ctx,
                            input.ids[pos],
                            model.table,
                            &model.weights,
                            &mut model.workspace,
                        )?;
                        assert_eq!(logits.position(), pos);
                        Ok(())
                    };
                    if arm == Arm::Serial {
                        token()
                    } else {
                        with_f16_staging(pos < model.dense_end, || {
                            if bfloat {
                                with_ple_bfloat(&model.ple_round, token)
                            } else {
                                token()
                            }
                        })
                    }
                };
                with_visit(&probe, pos..pos + 1, false, forward)?;
                if pos == eos || pos + 1 == range.end {
                    states.insert(pos + 1, state(&model.workspace));
                }
                if (eos..=eos + 2).contains(&(pos + 1)) || pos + 1 == range.end {
                    probe
                        .ple_history
                        .borrow_mut()
                        .insert(pos + 1, model.workspace.ple_prior_tokens().to_vec());
                }
            }
        } else {
            with_visit(&probe, range.clone(), true, || {
                packed_command(model, input, range.clone(), None)
            })?;
            states.insert(range.end, state(&model.workspace));
            probe
                .ple_history
                .borrow_mut()
                .insert(range.end, model.workspace.ple_prior_tokens().to_vec());
        }
        eprintln!(
            "{} profile observed through {}",
            arm.map_or("packed", Arm::name),
            range.end
        );
    }
    if packed {
        assert_eq!(probe.next_gdn.get(), probe.gdn.len());
        assert!(probe.ple_conv_seen.get());
        let mut interior = BTreeMap::new();
        for (layer, gdn) in &probe.gdn {
            assert_eq!(
                bytemuck::cast_slice::<f32, u32>(read(&gdn.expected_last)),
                bytemuck::cast_slice::<f32, u32>(read(&gdn.observed_last)),
                "GDN prefix observation did not reproduce actual packing at layer {layer}",
            );
            interior.insert(State::GdnConv(*layer), read(&gdn.conv).to_vec());
            interior.insert(State::GdnDelta(*layer), read(&gdn.delta).to_vec());
        }
        let ple = read(&probe.ple_conv);
        let history = ple.len() / (HIDDEN * STREAMS);
        let ple_state = (0..HIDDEN * STREAMS)
            .flat_map(|channel| {
                (0..history).map(move |time| ple[time * HIDDEN * STREAMS + channel])
            })
            .collect();
        interior.insert(State::PleConv, ple_state);
        assert!(states.insert(eos + 1, interior).is_none());
    }
    assert!(
        probe
            .stages
            .iter()
            .all(|bank| bank.next.get() == input.ids.len())
    );
    Ok(Observation { probe, states })
}

pub(super) fn rrms(reference: &[f32], actual: &[f32]) -> f64 {
    assert_eq!(reference.len(), actual.len());
    let (base, error) =
        reference
            .iter()
            .zip(actual)
            .fold((0.0_f64, 0.0_f64), |(base, error), (&a, &b)| {
                assert!(a.is_finite() && b.is_finite());
                let (a, b) = (f64::from(a), f64::from(b));
                (base + a * a, error + (a - b).powi(2))
            });
    if error == 0.0 {
        0.0
    } else {
        (error / base).sqrt()
    }
}

fn write_comparison(
    input: &ReplayInput,
    serial: &Observation,
    f16: &Observation,
    mixed: &Observation,
    packed: &Observation,
) -> TestResult<()> {
    let open = |suffix: &str| {
        let mut path = input.path.as_os_str().to_os_string();
        path.push(suffix);
        std::fs::File::options()
            .write(true)
            .create_new(true)
            .open(path)
    };
    let mut profile = BufWriter::new(open(".early-profile.tsv")?);
    writeln!(
        profile,
        "position\tstage\tstream\tpacked\tf16\tf16_ple_bfloat"
    )?;
    for (index, &(_, phase, width, label)) in STAGES.iter().enumerate() {
        let streams = if phase == Phase::LayerOutput {
            STREAMS
        } else {
            1
        };
        let views = [serial, packed, f16, mixed].map(|arm| read(&arm.probe.stages[index].values));
        for position in 0..input.ids.len() {
            for stream in 0..streams {
                let count = width / streams;
                let start = position * width + stream * count;
                let [a, b, c, d] = views.map(|view| &view[start..start + count]);
                writeln!(
                    profile,
                    "{position}\t{label}\t{stream}\t{:.9e}\t{:.9e}\t{:.9e}",
                    rrms(a, b),
                    rrms(a, c),
                    rrms(a, d)
                )?;
            }
        }
    }
    profile.flush()?;
    let mut states = BufWriter::new(open(".boundary-state.tsv")?);
    writeln!(
        states,
        "length\tstate\tpacked\tf16\tf16_ple_bfloat\tpacked_vs_f16\tpacked_vs_f16_ple_bfloat"
    )?;
    for (&length, observed) in &packed.states {
        let reference = &serial.states[&length];
        assert_eq!(observed.len(), reference.len());
        for (&name, actual) in observed {
            let base = &reference[&name];
            let rounded = &f16.states[&length][&name];
            let rounded_mixed = &mixed.states[&length][&name];
            writeln!(
                states,
                "{length}\t{name:?}\t{:.9e}\t{:.9e}\t{:.9e}\t{:.9e}\t{:.9e}",
                rrms(base, actual),
                rrms(base, rounded),
                rrms(base, rounded_mixed),
                rrms(rounded, actual),
                rrms(rounded_mixed, actual),
            )?;
        }
    }
    states.flush()?;
    let history = packed.probe.ple_history.borrow();
    for (&length, packed) in history.iter() {
        let serial = &serial.probe.ple_history.borrow()[&length];
        eprintln!("PLE history at completed length {length}: packed={packed:?} serial={serial:?}");
        assert_eq!(
            packed, serial,
            "PLE history mismatch at completed length {length}"
        );
    }
    assert!(history.keys().eq(serial.probe.ple_history.borrow().keys()));
    Ok(())
}

#[test]
#[ignore = "released Qwen4 full early-layer profiles and packed boundary histories on M4"]
fn qwen4_packed_boundary_amplification_profile() -> TestResult<()> {
    let input = ReplayInput::load()?;
    let eos_positions = input
        .ids
        .iter()
        .enumerate()
        .filter_map(|(i, &id)| (id == EOS).then_some(i))
        .collect::<Vec<_>>();
    let &[eos] = eos_positions.as_slice() else {
        panic!("expected one EOS, got {eos_positions:?}")
    };
    eprintln!("boundary profile: positions={} EOS={eos}", input.ids.len());
    with_model(&input, |mut model| {
        let serial = observe(&mut model, &input, eos, Some(Arm::Serial))?;
        let f16 = observe(&mut model, &input, eos, Some(Arm::F16))?;
        let mixed = observe(&mut model, &input, eos, Some(Arm::F16AndBfloat))?;
        let packed = observe(&mut model, &input, eos, None)?;
        write_comparison(&input, &serial, &f16, &mixed, &packed)
    })
}
