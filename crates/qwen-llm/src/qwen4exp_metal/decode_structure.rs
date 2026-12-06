//! Qwen4 M4 singleton structure experiments; independent of batch policy.
use super::*;

crate::env_flag!(
    /// Qwen4 singleton GDN controls and prep on the M4 tier, retaining incumbent F32 alpha/beta/decay, conv and L2 reduction orders. Set 0 for the original separate dispatches.
    default_off gdn_flag, "QWEN_FN_GDN_QWEN4_PREP_M4"
);
crate::env_flag!(
    /// Qwen4 singleton parallel pool publication on pre-Apple10 SIMD devices, using the incumbent serial norm and half rounding. Set 0 for scalar publication; QWEN_FN_QSA_POOL_PAR=0 still has priority.
    default_off pool_flag, "QWEN_FN_QSA_POOL_PAR_M4"
);
crate::env_flag!(
    /// Qwen4 singleton Q16/KV2/D256 QSA logits reuse on the M4 tier; same F32 query/F16 key dot and SIMD reduction. Set 0 for incumbent; QWEN_FN_DECODE_QSA_REUSE=0 still has priority.
    default_off reuse_flag, "QWEN_FN_QSA_LOGITS_REUSE_Q16_M4"
);
crate::env_flag!(
    /// Qwen4 M4 singleton projection packets: exact Q8 qkv+gate and QSA q/k/v grids, and BF16 index q+k. Preserves the selected row-local reduction and output buffers. Set 0 for separate projections; respects the Q8 tile/LCPP and BF16 split-K rollbacks.
    default_off packets_flag, "QWEN_FN_QWEN4_DECODE_PACKETS"
);
pub(crate) mod packets;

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
    Gdn = 0,
    Pool = 1,
    Reuse = 2,
    Packets = 3,
    QsaPrep = 4,
    Direct = 5,
}

#[cfg(test)]
thread_local! {
    static OVERRIDE: std::cell::Cell<Option<[bool;6]>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_override<R>(flags: [bool; 6], work: impl FnOnce() -> R) -> R {
    struct Restore(Option<[bool; 6]>);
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
        Lever::Gdn => gdn_flag(),
        Lever::Pool => pool_flag(),
        Lever::Reuse => reuse_flag(),
        Lever::Packets => packets_flag(),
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
