//! Qwen4 M4 singleton structure experiments; independent of batch policy.
use super::*;

crate::env_flag!(
    /// Qwen4 singleton parallel pool publication on pre-Apple10 SIMD devices, using the incumbent serial norm and half rounding. Set 0 for scalar publication; QWEN_FN_QSA_POOL_PAR=0 still has priority.
    default_off pool_flag, "QWEN_FN_QSA_POOL_PAR_M4"
);
crate::env_flag!(
    /// Qwen4 singleton Q16/KV2/D256 QSA logits reuse on the M4 tier; same F32 query/F16 key dot and SIMD reduction. Set 0 for incumbent; QWEN_FN_DECODE_QSA_REUSE=0 still has priority.
    default_off reuse_flag, "QWEN_FN_QSA_LOGITS_REUSE_Q16_M4"
);

crate::env_flag!(
    /// Qwen4 M4 singleton QSA preparation packets: serial-order norm shared per head, pending index write and optional parallel pool publication, main Q/K normalization and F16 KV publication. Set 0 for separate dispatches; pool rollback still controls the publication variant.
    default_off qsa_prep_flag, "QWEN_FN_QWEN4_QSA_PREP_M4"
);
crate::env_flag!(
    /// Qwen4 M4 singleton GDN output projection directly into the validated mixer bridge, removing its extra copy. No HC arithmetic or buffer allocation change. Set 0 for the original private output and copy.
    default_off direct_flag, "QWEN_FN_QWEN4_GDN_DIRECT_OUTPUT"
);
#[derive(Clone, Copy)]
pub(crate) enum Lever {
    Pool = 0,
    Reuse = 1,
    QsaPrep = 2,
    Direct = 3,
}

#[cfg(test)]
thread_local! {
    static OVERRIDE: std::cell::Cell<Option<[bool; 4]>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_override<R>(flags: [bool; 4], work: impl FnOnce() -> R) -> R {
    struct Restore(Option<[bool; 4]>);
    impl Drop for Restore {
        fn drop(&mut self) {
            OVERRIDE.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(OVERRIDE.with(|s| s.replace(Some(flags))));
    work()
}

pub(crate) fn selected(lever: Lever, ctx: &MetalContext) -> bool {
    let flag = match lever {
        Lever::Pool => pool_flag(),
        Lever::Reuse => reuse_flag(),
        Lever::QsaPrep => qsa_prep_flag(),
        Lever::Direct => direct_flag(),
    };
    #[cfg(test)]
    let flag = OVERRIDE.with(|s| s.get().map_or(flag, |a| a[lever as usize]));
    flag && ctx.device.supportsFamily(objc2_metal::MTLGPUFamily::Apple7)
        && !ctx
            .device
            .supportsFamily(objc2_metal::MTLGPUFamily::Apple10)
        && !ctx.tensor_ops_status().is_available()
}
