//! Day-to-day sampling defaults for `qwen run` and `qwen serve`, decided by
//! release identity (`release_identity` owns detection), with validated GGUF
//! declarations overlaid only for unknown Qwen releases. Each release entry follows
//! the release's own published `generation_config.json` or model card; the
//! sampler has no penalties, so penalty-dependent card presets are not
//! represented. A request that chooses no seed gets a fresh one
//! ([`fresh_seed`]), reported so the draw can be reproduced; no seed is
//! hard-coded. Bench, lens, JSONL batches and sampling attribution keep their
//! own explicit contracts and do not consult this module.

use crate::release_identity::{QwenShape, QwenVersion, ReleaseIdentity};
use crate::{Args, ExplicitCliOptions};
use qwen_llm::gguf::GgufFile;
use qwen_llm::sampling::SamplingConfig;

/// Seedless release policy, shared by serving and the seeded run API.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SamplingDefaults {
    pub(crate) temperature: f32,
    pub(crate) top_k: usize,
    pub(crate) top_p: f32,
    pub(crate) min_p: f32,
}

impl SamplingDefaults {
    pub(crate) fn with_seed(self, seed: u64) -> SamplingConfig {
        SamplingConfig {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
            seed,
        }
    }
}

impl From<SamplingConfig> for SamplingDefaults {
    fn from(config: SamplingConfig) -> Self {
        Self {
            temperature: config.temperature,
            top_k: config.top_k,
            top_p: config.top_p,
            min_p: config.min_p,
        }
    }
}

pub(crate) fn release_sampling_defaults(identity: ReleaseIdentity) -> SamplingDefaults {
    let seeded = match identity {
        // Qwen3.5-27B and Qwen3.5-122B-A10B generation_config.json.
        ReleaseIdentity::Qwen {
            version: QwenVersion::Qwen35,
            shape: QwenShape::Dense27b | QwenShape::Moe122bA10b,
        } => SamplingConfig::qwen3_release(0.6, 0),
        // Every other published Qwen3.x config (3.5-35B-A3B, 3.6, 3.8)
        // declares 1.0 / 20 / 0.95. Releases that publish none (Qwen3.5
        // 0.8B-9B) and unidentified Qwen models take the same convention: a
        // 2026-10-07 A/B on Qwen3.5-2B/9B against the 0.7/200/1/.05 chat
        // preset found it equal or better and loop-free.
        ReleaseIdentity::Qwen { .. } | ReleaseIdentity::Qwen4Unknown => {
            SamplingConfig::qwen3_release(1.0, 0)
        }
        ReleaseIdentity::FlashNext => SamplingConfig::qwen38_flash_next(0),
        // Qwen4's generation_config.json at every effort, `off` included; the
        // card's non-thinking preset needs penalties, which do not exist.
        ReleaseIdentity::Qwen4 => SamplingConfig::qwen4_release(0),
        ReleaseIdentity::DeepSeekV41 => crate::deepseek_v41::default_sampling(0),
        ReleaseIdentity::DeepSeekV4 => SamplingConfig::deepseek_v4_0731(0),
        ReleaseIdentity::MuseGlimmer => SamplingConfig::muse_glimmer(0),
        ReleaseIdentity::K2Horizon => SamplingConfig::k2_horizon(0),
        ReleaseIdentity::Glm53Flash => SamplingConfig::glm5_next(0),
    };
    SamplingDefaults {
        temperature: seeded.temperature,
        top_k: seeded.top_k,
        top_p: seeded.top_p,
        min_p: seeded.min_p,
    }
}

pub(crate) fn release_sampling(identity: ReleaseIdentity, seed: u64) -> SamplingConfig {
    release_sampling_defaults(identity).with_seed(seed)
}

/// Unknown Qwen releases may declare defaults without acquiring a release
/// identity. Invalid or absent fields individually retain the fallback.
pub(crate) fn gguf_sampling_defaults(
    identity: ReleaseIdentity,
    gguf: &GgufFile,
) -> SamplingDefaults {
    let mut defaults = release_sampling_defaults(identity);
    if !matches!(
        identity,
        ReleaseIdentity::Qwen {
            version: QwenVersion::Unknown,
            ..
        } | ReleaseIdentity::Qwen4Unknown
    ) {
        return defaults;
    }
    let number = |key| gguf.get_f64(key).ok().flatten();
    if let Some(value) = number("general.sampling.temp")
        .filter(|v| v.is_finite() && *v >= 0.0 && *v <= f64::from(f32::MAX))
    {
        defaults.temperature = value as f32;
    }
    if let Some(value) = gguf
        .get_u64("general.sampling.top_k")
        .and_then(|v| usize::try_from(v).ok())
    {
        defaults.top_k = value;
    }
    if let Some(value) = number("general.sampling.top_p")
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0 && (*v as f32) > 0.0)
    {
        defaults.top_p = value as f32;
    }
    if let Some(value) =
        number("general.sampling.min_p").filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
    {
        defaults.min_p = value as f32;
    }
    defaults
}

/// A fresh seed for a request that chose none: the standard library's
/// OS-seeded hasher keys mixed with a per-process counter and the clock.
/// Callers record it (stderr for `qwen run`, `x_qwen.stats` for serve).
pub(crate) fn fresh_seed() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};
    static DRAWS: AtomicU64 = AtomicU64::new(0);
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    hasher.write_u64(DRAWS.fetch_add(1, Ordering::Relaxed));
    hasher.write_u128(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos()),
    );
    hasher.finish()
}

/// A sampling value as its shortest decimal, so 0.95f32 reports 0.95 rather
/// than 0.949999988 in JSON echoes and projections.
pub(crate) fn decimal(value: f32) -> f64 {
    value.to_string().parse().unwrap_or(f64::from(value))
}

/// The effective defaults as `qwen info -m MODEL --json` reports them.
pub(crate) fn projection(identity: ReleaseIdentity, gguf: &GgufFile) -> serde_json::Value {
    let release = gguf_sampling_defaults(identity, gguf);
    serde_json::json!({
        "identity": identity.label(),
        "temperature": decimal(release.temperature),
        "top_k": release.top_k,
        "top_p": decimal(release.top_p),
        "min_p": decimal(release.min_p),
    })
}

/// Fill each CLI sampling field the user did not pass from the release
/// preset, and draw a fresh seed when none was passed (returned, for the
/// caller to report). `--prompt-lookup` is a greedy-only accelerator, so an
/// omitted temperature means greedy there; an explicit positive one is a
/// conflict the decode-policy check reports.
pub(crate) fn apply_run_defaults(
    args: &mut Args,
    explicit: ExplicitCliOptions,
    release: SamplingConfig,
) -> Option<u64> {
    if !explicit.temperature {
        args.temperature = if args.prompt_lookup {
            0.0
        } else {
            release.temperature
        };
    }
    if !explicit.top_k {
        args.top_k = release.top_k;
    }
    if !explicit.top_p {
        args.top_p = release.top_p;
    }
    if !explicit.min_p {
        args.min_p = release.min_p;
    }
    (!explicit.seed).then(|| {
        args.seed = fresh_seed();
        args.seed
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::release_identity::QwenShape::*;
    use crate::release_identity::QwenVersion::*;
    use clap::{CommandFactory, FromArgMatches};
    use qwen_llm::gguf::GgufFile;
    use qwen_llm::model_family::ModelFamily;

    fn qwen(version: QwenVersion, shape: QwenShape) -> ReleaseIdentity {
        ReleaseIdentity::Qwen { version, shape }
    }

    #[test]
    fn unknown_qwen_gguf_defaults_validate_each_field_without_qualifying_release() {
        use crate::qwen_contract_fixture::{TEMPLATE, Value::*, gguf};
        let declared = [
            ("general.sampling.temp", Float(0.60000002384)),
            ("general.sampling.top_k", Unsigned(20)),
            ("general.sampling.top_p", Float(0.949999988)),
            ("general.sampling.min_p", Float(0.05)),
        ];
        for name in ["Ornith 1.5 122B", "arbitrary posttrain"] {
            let gguf = gguf(name, TEMPLATE, &declared);
            let id = ReleaseIdentity::detect(ModelFamily::Qwen35Moe, &gguf);
            assert_eq!(id, qwen(Unknown, Moe122bA10b));
            let defaults = gguf_sampling_defaults(id, &gguf);
            assert_eq!(
                defaults,
                SamplingDefaults {
                    temperature: 0.6,
                    top_k: 20,
                    top_p: 0.95,
                    min_p: 0.05
                }
            );
            assert_eq!(defaults.with_seed(7).seed, 7);
            assert_eq!(projection(id, &gguf)["temperature"], 0.6);
            let (mut args, explicit) = run_args(&[]);
            assert_eq!(
                apply_run_defaults(&mut args, explicit, defaults.with_seed(42)),
                Some(args.seed)
            );
            assert_eq!(effective(&args), (0.6, 20, 0.95, 0.05));
        }
        let fallback = release_sampling_defaults(qwen(Unknown, Moe122bA10b));
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1, f64::MAX] {
            let gguf = gguf(
                "posttrain",
                TEMPLATE,
                &[
                    ("general.sampling.temp", Float(bad)),
                    ("general.sampling.top_p", Float(bad)),
                    ("general.sampling.min_p", Float(bad)),
                    ("general.sampling.top_k", Signed(-1)),
                ],
            );
            assert_eq!(
                gguf_sampling_defaults(qwen(Unknown, Moe122bA10b), &gguf),
                fallback
            );
        }
        for invalid in [Float(1.5), Float(f64::INFINITY), Text("20")] {
            let gguf = gguf(
                "posttrain",
                TEMPLATE,
                &[("general.sampling.top_k", invalid)],
            );
            assert_eq!(
                gguf_sampling_defaults(qwen(Unknown, Moe122bA10b), &gguf),
                fallback
            );
        }
        let edges = gguf(
            "posttrain",
            TEMPLATE,
            &[
                ("general.sampling.temp", Float(0.0)),
                ("general.sampling.top_k", Unsigned(0)),
                ("general.sampling.top_p", Float(0.0)),
                ("general.sampling.min_p", Float(1.0)),
            ],
        );
        assert_eq!(
            gguf_sampling_defaults(qwen(Unknown, Moe122bA10b), &edges),
            SamplingDefaults {
                temperature: 0.0,
                top_k: 0,
                top_p: 0.95,
                min_p: 1.0
            }
        );
        let official = gguf("Qwen3.6", TEMPLATE, &declared);
        let id = ReleaseIdentity::detect(ModelFamily::Qwen35Moe, &official);
        assert_eq!(id, qwen(Qwen36, Moe122bA10b));
        assert_eq!(
            gguf_sampling_defaults(id, &official),
            release_sampling_defaults(id)
        );
    }

    #[test]
    fn decisions_follow_each_release_and_never_default_to_greedy() {
        let cool = SamplingConfig::qwen3_release(0.6, 42);
        let standard = SamplingConfig::qwen3_release(1.0, 42);
        assert_eq!(release_sampling(qwen(Qwen35, Dense27b), 42), cool);
        assert_eq!(release_sampling(qwen(Qwen35, Moe122bA10b), 42), cool);
        for identity in [
            qwen(Qwen35, Moe35bA3b),
            qwen(Qwen35, Other),
            qwen(Qwen36, Dense27b),
            qwen(Qwen36, Moe35bA3b),
            qwen(Qwen38, Dense27b),
            qwen(Qwen38, Moe122bA10b),
            qwen(Unknown, Dense27b),
            qwen(Unknown, Other),
        ] {
            assert_eq!(release_sampling(identity, 42), standard, "{identity:?}");
        }
        for identity in [
            qwen(Qwen35, Dense27b),
            qwen(Unknown, Other),
            ReleaseIdentity::FlashNext,
            ReleaseIdentity::DeepSeekV4,
            ReleaseIdentity::MuseGlimmer,
            ReleaseIdentity::K2Horizon,
            ReleaseIdentity::Glm53Flash,
        ] {
            let config = release_sampling(identity, 7);
            assert!(config.temperature > 0.0, "{identity:?}");
            assert_eq!(config.seed, 7);
            config.validate().unwrap();
            let defaults = release_sampling_defaults(identity);
            assert_eq!(
                (
                    defaults.temperature,
                    defaults.top_k,
                    defaults.top_p,
                    defaults.min_p
                ),
                (config.temperature, config.top_k, config.top_p, config.min_p),
                "seedless and seeded release APIs must share one policy: {identity:?}"
            );
        }
    }

    fn run_args(extra: &[&str]) -> (Args, ExplicitCliOptions) {
        let mut argv = vec!["qwen", "run", "-m", "model.gguf", "--user", "hello"];
        argv.extend_from_slice(extra);
        let matches = Args::command().try_get_matches_from(argv).unwrap();
        let (_, run_matches) = matches.subcommand().unwrap();
        let explicit = ExplicitCliOptions::from_matches(run_matches);
        let mut args = Args::from_arg_matches(&matches).unwrap();
        let invocation = crate::cli::normalize(&mut args);
        invocation.apply_option_overrides(&mut args);
        (args, explicit)
    }

    /// The legacy flat form, which owns `--prompt-lookup`.
    fn flat_args(extra: &[&str]) -> (Args, ExplicitCliOptions) {
        let mut argv = vec!["qwen", "-m", "model.gguf", "--prompt", "hello"];
        argv.extend_from_slice(extra);
        let matches = Args::command().try_get_matches_from(argv).unwrap();
        let explicit = ExplicitCliOptions::from_matches(&matches);
        (Args::from_arg_matches(&matches).unwrap(), explicit)
    }

    fn effective(args: &Args) -> (f32, usize, f32, f32) {
        (args.temperature, args.top_k, args.top_p, args.min_p)
    }

    #[test]
    fn run_defaults_fill_only_omitted_fields_and_prompt_lookup_implies_greedy() {
        let release = SamplingConfig::qwen3_release(0.6, 42);
        let (mut args, explicit) = run_args(&[]);
        let drawn = apply_run_defaults(&mut args, explicit, release);
        assert_eq!(effective(&args), (0.6, 20, 0.95, 0.0));
        // No seed is hard-coded: an omitted one is drawn fresh and reported.
        assert_eq!(drawn, Some(args.seed));
        let (mut other, explicit) = run_args(&[]);
        assert_ne!(apply_run_defaults(&mut other, explicit, release), drawn);

        let (mut args, explicit) = run_args(&["--temp", "0", "--min-p", "0.05", "--seed", "7"]);
        assert_eq!(apply_run_defaults(&mut args, explicit, release), None);
        assert_eq!(effective(&args), (0.0, 20, 0.95, 0.05));
        assert_eq!(args.seed, 7, "an explicit seed is kept");

        let (mut args, explicit) = flat_args(&[]);
        apply_run_defaults(&mut args, explicit, release);
        assert_eq!(effective(&args), (0.6, 20, 0.95, 0.0), "legacy form too");

        let (mut args, explicit) = flat_args(&["--prompt-lookup"]);
        apply_run_defaults(&mut args, explicit, release);
        assert_eq!(
            args.temperature, 0.0,
            "omitted temperature is greedy for prompt lookup"
        );
        crate::validate_sampling_decode_policy(
            crate::cli_sampling_config(&args).unwrap(),
            args.prompt_lookup,
        )
        .unwrap();

        let (mut args, explicit) = flat_args(&["--prompt-lookup", "--temp", "0.7"]);
        apply_run_defaults(&mut args, explicit, release);
        assert_eq!(
            args.temperature, 0.7,
            "an explicit conflict is kept for the policy check"
        );
        assert!(
            crate::validate_sampling_decode_policy(
                crate::cli_sampling_config(&args).unwrap(),
                args.prompt_lookup
            )
            .is_err()
        );
    }

    /// The decisions are keyed by identity, not read from converter metadata,
    /// but where a local release GGUF restates its generation_config in
    /// `general.sampling.*`, the two must agree (absent keys mean "off").
    #[test]
    #[ignore = "model witness: qwen3.6-27b-q4_k_m"]
    fn decisions_agree_with_release_ggufs_that_restate_their_generation_config() {
        use qwen_llm::test_fixtures as fx;
        let mut paths = vec![fx::QWEN36_27B_Q4_K_M.required().clone()];
        paths.extend(
            [
                fx::A3B_Q4_K_M,
                fx::A3B_IQ4_XS,
                fx::A10B_Q4_K_XL,
                fx::DEEPSEEK_V4_IQ3_XXS,
                fx::QWEN4EXP_Q3_K_XL,
                fx::GLM53_FLASH_UD_IQ3_XXS,
            ]
            .iter()
            .filter_map(|fixture| fixture.path_or_skip()),
        );
        paths.extend(
            [
                qwen_llm::test_fixtures::required_filename("Qwen3.5-27B-Q4_K_M.gguf"),
                qwen_llm::test_fixtures::required_filename("Qwen3.8-27B-Q4_K_M.gguf"),
                qwen_llm::test_fixtures::required_filename(
                    "Qwen3.5-122B-A10B-UD-Q4_K_XL-00001-of-00003.gguf",
                ),
            ]
            .map(std::path::PathBuf::from)
            .into_iter()
            .filter(|path| path.exists()),
        );
        let mut checked = 0;
        for path in paths {
            let gguf = GgufFile::open(&path).unwrap();
            let Some(declared_temp) = gguf.get_f32("general.sampling.temp") else {
                continue;
            };
            let family = ModelFamily::detect(&gguf).unwrap();
            let identity = ReleaseIdentity::detect(family, &gguf);
            let decided = release_sampling(identity, 42);
            let declared_top_p = gguf.get_f32("general.sampling.top_p").unwrap_or(1.0);
            let declared_top_k = gguf
                .get_u64("general.sampling.top_k")
                .map_or(0, |k| k as usize);
            let declared_min_p = gguf.get_f32("general.sampling.min_p").unwrap_or(0.0);
            let context = format!("{} as {}", path.display(), identity.label());
            assert!(
                (decided.temperature - declared_temp).abs() < 1e-6,
                "{context}"
            );
            assert!((decided.top_p - declared_top_p).abs() < 1e-6, "{context}");
            assert_eq!(decided.top_k, declared_top_k, "{context}");
            assert!((decided.min_p - declared_min_p).abs() < 1e-6, "{context}");
            checked += 1;
        }
        assert!(
            checked > 0,
            "required model witness checked no sampling metadata"
        );
        eprintln!("release sampling cross-checked against {checked} local GGUF header(s)");
    }
}
