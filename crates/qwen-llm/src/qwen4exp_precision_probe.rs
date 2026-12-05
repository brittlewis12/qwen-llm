//! Test-only operand rounding for a chronological Qwen4 serial replay.

use crate::metal::{KernelEncoder, MetalContext, MetalError, MetalTensor};
use crate::tensor::GgmlType;
use objc2::rc::Retained;
use objc2_metal::MTLSize;
use std::cell::{Cell, RefCell};

mod replay;
pub(crate) use replay::boundary;
pub(crate) use replay::decisions;
pub(crate) use replay::seam;

#[derive(Clone, Copy, Default)]
struct F16Staging {
    projections: bool,
    dense_attention: bool,
}

thread_local! {
    static STAGING: Cell<F16Staging> = const { Cell::new(F16Staging {
        projections: false, dense_attention: false,
    }) };
    static PLE_BFLOAT: RefCell<Option<PleBfloat>> = const { RefCell::new(None) };
    static STOCHASTIC: Cell<Option<Stochastic>> = const { Cell::new(None) };
}

struct RestoreStaging(F16Staging);

impl Drop for RestoreStaging {
    fn drop(&mut self) {
        STAGING.set(self.0);
    }
}

fn with_f16_staging<R>(dense_attention: bool, forward: impl FnOnce() -> R) -> R {
    let _restore = RestoreStaging(STAGING.replace(F16Staging {
        projections: true,
        dense_attention,
    }));
    forward()
}

pub(crate) fn without_f16_projections() -> impl Drop {
    let current = STAGING.get();
    RestoreStaging(STAGING.replace(F16Staging {
        projections: false,
        ..current
    }))
}

pub(crate) fn f16_projections() -> bool {
    STAGING.get().projections
}

pub(crate) fn f16_dense_attention() -> bool {
    STAGING.get().dense_attention
}

#[derive(Clone, Copy)]
struct Stochastic {
    seed: u32,
    position: u32,
    chunk: u32,
    ordinal: u32,
}

fn with_stochastic<R>(seed: u32, position: usize, chunk: usize, f: impl FnOnce() -> R) -> R {
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            STOCHASTIC.set(None);
        }
    }
    assert!(
        STOCHASTIC
            .replace(Some(Stochastic {
                seed,
                position: position.try_into().unwrap(),
                chunk: chunk.try_into().unwrap(),
                ordinal: 0,
            }))
            .is_none()
    );
    let _clear = Clear;
    f()
}

pub(crate) fn stochastic_active() -> bool {
    STOCHASTIC.get().is_some()
}

pub(crate) fn next_stochastic_seeds() -> [u32; 2] {
    let mut s = STOCHASTIC
        .get()
        .expect("stochastic operand dispatch outside control");
    let mix = |mut h: u32| {
        h ^= h >> 16;
        h = h.wrapping_mul(0x7feb352d);
        h ^= h >> 15;
        h = h.wrapping_mul(0x846ca68b);
        h ^ (h >> 16)
    };
    let weight = mix(s.seed ^ mix(s.chunk) ^ mix(s.ordinal.wrapping_add(1)));
    let activation = mix(weight ^ mix(s.position) ^ 0xe86a741d);
    s.ordinal += 1;
    STOCHASTIC.set(Some(s));
    [weight, activation]
}

#[derive(Clone)]
struct PleBfloat {
    weights: [MetalTensor; 2],
    rounded: MetalTensor,
}

fn with_ple_bfloat<R>(projection: &PleBfloat, forward: impl FnOnce() -> R) -> R {
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            PLE_BFLOAT.with(|slot| *slot.borrow_mut() = None);
        }
    }
    PLE_BFLOAT.with(|slot| {
        assert!(slot.borrow_mut().replace(projection.clone()).is_none());
    });
    let _clear = Clear;
    forward()
}

pub(crate) fn bfloat_operand(
    ctx: &MetalContext,
    enc: &KernelEncoder,
    weight: &MetalTensor,
    operand: &MetalTensor,
) -> Result<Option<MetalTensor>, MetalError> {
    if weight.dtype != GgmlType::BF16 {
        return Ok(None);
    }
    PLE_BFLOAT.with(|slot| {
        let slot = slot.borrow();
        let Some(ple) = slot.as_ref().filter(|ple| {
            ple.weights.iter().any(|tensor| {
                tensor.offset == weight.offset
                    && std::ptr::eq(
                        Retained::as_ptr(&tensor.buffer),
                        Retained::as_ptr(&weight.buffer),
                    )
            })
        }) else {
            return Ok(None);
        };
        let n = operand.n_elements() as usize;
        assert_eq!(ple.rounded.n_elements() as usize, n);
        let stochastic = stochastic_active();
        let pipeline = ctx.pipeline(if stochastic {
            "kernel_qwen4exp_bfloat_stochastic_probe"
        } else {
            "kernel_qwen4exp_bfloat_operand_probe"
        })?;
        enc.set_pipeline(&pipeline);
        enc.set_bytes(0, &(n as u32));
        enc.set_tensor(1, operand);
        enc.set_tensor(2, &ple.rounded);
        if stochastic {
            enc.set_bytes(3, &next_stochastic_seeds()[1]);
        }
        enc.dispatch(
            MTLSize {
                width: n.div_ceil(256),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        Ok(Some(ple.rounded.clone()))
    })
}
