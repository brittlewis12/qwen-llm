//! Selective layer scheduling over the native packed row plan.
use anyhow::Context as _;

/// Nominal GPU milliseconds per layer slice with ready peers (default 200; Flash-Next and Qwen4). Zero restores the original native commands and decode-percentage policy.
const MS: &str = "QWEN_SERVE_FN_LAYER_SLICE_MS";
/// Slice only appends whose predicted original prefill wall exceeds this many milliseconds (default 500; Flash-Next and Qwen4).
const MIN_MS: &str = "QWEN_SERVE_FN_LAYER_SLICE_MIN_MS";
const DEFAULT_MS: usize = 200;
const DEFAULT_MIN_MS: usize = 500;
/// The model the cost constants below were measured on (Flash-Next, 48 trunk
/// layers, M5): a packed command cost about 225 ms of weight streaming plus
/// 0.42 ms per row. They are priced per layer, so the prediction scales with
/// the layer count (Qwen4: 40). That is a first-order scaling, not a Qwen4
/// measurement: Qwen4's per-layer cost differs (narrower hidden, 256 experts of
/// width 512 against 512 of 640), so its floor and slope need their own M5
/// measurement. The prediction only chooses how many slices to cut and which
/// appends to slice; the outputs are identical either way.
const MEASURED_LAYERS: usize = 48;
const FIXED_MS: f64 = 225.0;
const PER_ROW_MS: f64 = 0.42;
/// Fewer layers than this cannot form a fused first pair and eight cuts.
const MIN_LAYERS: usize = 16;

#[derive(Clone, Copy)]
pub(super) struct Policy {
    pub ms: usize,
    minimum: usize,
    /// The model's trunk layer count, set by [`Policy::for_layers`].
    layers: usize,
}
fn parse(key: &str, value: Option<&str>, default: usize) -> anyhow::Result<usize> {
    let n = value
        .map_or(Ok(default), str::parse::<usize>)
        .with_context(|| format!("{key} must be 0..=10000"))?;
    anyhow::ensure!(n <= 10000, "{key} must be 0..=10000");
    Ok(n)
}
impl Policy {
    /// Bind the policy to the model's layer count. Slicing needs the fused
    /// first two layers plus room for the 1/2/4/8 partitions; a model with
    /// fewer layers keeps the original native commands.
    pub fn for_layers(self, layers: usize) -> Self {
        Self {
            ms: if layers >= MIN_LAYERS { self.ms } else { 0 },
            layers,
            ..self
        }
    }
    pub fn from_env() -> anyhow::Result<Self> {
        Ok(Self {
            ms: parse(MS, std::env::var(MS).ok().as_deref(), DEFAULT_MS)?,
            minimum: parse(
                MIN_MS,
                std::env::var(MIN_MS).ok().as_deref(),
                DEFAULT_MIN_MS,
            )?,
            layers: MEASURED_LAYERS,
        })
    }
    pub fn selects(&self, commands: &std::collections::VecDeque<std::ops::Range<usize>>) -> bool {
        self.ms > 0
            && commands
                .iter()
                .map(|c| self.predicted_ms(c.len()))
                .sum::<f64>()
                > self.minimum as f64
    }
    pub fn end(&self, rows: usize, next: usize, peers: bool) -> usize {
        let layers = self.layers;
        if !peers {
            return layers;
        }
        // Preserve each original row command and the fused first two layers.
        // Quantize to the 1/2/4/8 partitions covered by the native regression.
        let slices = ((self.predicted_ms(rows) / self.ms.max(1) as f64).ceil() as usize)
            .clamp(1, 8)
            .next_power_of_two();
        (next + layers / slices).min(layers)
    }
    fn predicted_ms(&self, rows: usize) -> f64 {
        // Scalar commands already yield at a token. They cannot benefit from a
        // layer cut and must not pay a packed weight-streaming floor in admission.
        if rows < 2 {
            0.0
        } else {
            (FIXED_MS + PER_ROW_MS * rows as f64) * self.layers as f64 / MEASURED_LAYERS as f64
        }
    }
}

#[derive(Default)]
pub(super) struct Work {
    pub armed: bool,
    pub finished: bool,
    pub next: usize,
    pub elapsed_ms: f64,
    pub gpu_ms: f64,
    pub commands: usize,
    pub matched: usize,
    pub prompt: usize,
    pub reuse_source: &'static str,
}
impl Work {
    pub fn note(&mut self, ms: f64) {
        self.elapsed_ms += ms.max(0.0);
    }
    fn partial(&self) -> bool {
        !self.finished && self.elapsed_ms > 0.0
    }
}
impl Drop for Work {
    fn drop(&mut self) {
        if self.partial() {
            tracing::info!(target:"qwen_diag", "serve prefill: family=qwen4exp complete=false cancelled=true phase=layer prefill_ms={:.3} reused_tokens={} prefill_tokens={} reused_source={} layer_slices={} layer_gpu_ms={:.3}", self.elapsed_ms,self.matched,self.prompt.saturating_sub(self.matched),self.reuse_source,self.commands,self.gpu_ms);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_prediction_is_exact_for_the_measured_model_and_scales_by_layer() {
        let flash = Policy {
            ms: 200,
            minimum: 500,
            layers: 48,
        }
        .for_layers(48);
        let qwen4 = flash.for_layers(40);
        assert_eq!(flash.predicted_ms(1), 0.0);
        assert_eq!(flash.predicted_ms(2048), 225.0 + 0.42 * 2048.0);
        assert_eq!(
            qwen4.predicted_ms(2048),
            (225.0 + 0.42 * 2048.0) * 40.0 / 48.0
        );
    }

    use super::*;
    #[test]
    fn rollback_and_selective_policy_preserve_small_appends() {
        assert_eq!(parse(MS, None, DEFAULT_MS).unwrap(), DEFAULT_MS);
        assert_eq!(DEFAULT_MS, 200);
        assert_eq!(parse(MIN_MS, None, DEFAULT_MIN_MS).unwrap(), 500);
        for value in ["-1", "10001", "bad", ""] {
            assert!(parse(MS, Some(value), 0).is_err());
        }
        let off = Policy {
            ms: 0,
            minimum: 500,
            layers: 48,
        };
        let on = Policy {
            ms: 200,
            minimum: 500,
            layers: 48,
        };
        assert_eq!(on.for_layers(48).ms, 200);
        // Qwen4's 40 layers slice too; a model too shallow to cut keeps the
        // original native commands.
        assert_eq!(on.for_layers(40).ms, 200);
        for layers in [2, 12, 15] {
            assert_eq!(on.for_layers(layers).ms, 0);
        }
        for rows in [1, 32, 342] {
            let commands = std::collections::VecDeque::from([49152..49152 + rows]);
            assert!(!on.selects(&commands));
        }
        for rows in [1383, 1798, 2048] {
            let commands = std::collections::VecDeque::from([49152..49152 + rows]);
            assert!(on.selects(&commands));
            assert!(!off.selects(&commands));
        }
        let scalar_only = (2048..2080).map(|p| p..p + 1).collect();
        assert!(!on.selects(&scalar_only));
    }
    #[test]
    fn cold_and_warm_slices_preserve_the_row_plan_and_fused_ple_boundary() {
        for target in [1, 100, 200, 10000] {
            for layers in [48, 40, 16, 64] {
                let p = Policy {
                    ms: target,
                    minimum: 500,
                    layers: 48,
                }
                .for_layers(layers);
                for rows in [2, 32, 342, 1383, 2048] {
                    let mut next = 0;
                    let mut cuts = Vec::new();
                    while next < layers {
                        let end = p.end(rows, next, true);
                        assert!(end > next && end >= 2 && end <= layers);
                        cuts.push(end);
                        next = end;
                    }
                    // The last cut always lands on the last layer.
                    assert_eq!(*cuts.last().unwrap(), layers);
                    assert!(
                        [1, 2, 4, 8].contains(&cuts.len()),
                        "{layers} layers {cuts:?}"
                    );
                    assert_eq!(p.end(rows, 6, false), layers);
                }
            }
        }
    }
    #[test]
    fn cancellation_accounts_only_active_work_until_completion() {
        let p = Policy {
            ms: 200,
            minimum: 500,
            layers: 48,
        };
        let mut work = Work {
            armed: true,
            matched: 49152,
            prompt: 51200,
            ..Work::default()
        };
        work.next = p.end(2048, 0, true);
        work.note(150.0);
        // A peer round consumes wall time, but does not call note or commit
        // the appender. Cancellation disposes this work and its private state.
        assert!(work.next < 48 && work.partial());
        assert_eq!(work.elapsed_ms, 150.0);
        work.finished = true;
        assert!(!work.partial());
        let empty = Work::default();
        assert!(!empty.partial());
    }
}
