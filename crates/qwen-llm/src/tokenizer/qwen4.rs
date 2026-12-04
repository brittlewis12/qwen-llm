use super::{NativeToken, TokenAttr, qwen35_pretokenize_inner};

/// Official HF/tiktoken Qwen4 pretokenizer: Qwen3.5 split rules with Unicode
/// case folding (`U+017F` long s -> `s`) in contractions.
pub(super) fn pretokenize(text: &str) -> Vec<&str> {
    qwen35_pretokenize_inner(text, true)
}

/// Official spelling for Qwen4 GGUF type-5 (`TokenAttr::Unused`) padding slots
/// spelled `[PAD<id>]`: the reference tokenizer names them `<|reserved_token_<id>|>`.
pub(super) fn reserved_slot_text(id: usize, token: &NativeToken) -> Option<String> {
    if token.attr != TokenAttr::Unused {
        return None;
    }
    let digits = token.text.strip_prefix("[PAD")?.strip_suffix(']')?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if digits.parse::<usize>().ok() != Some(id) {
        return None;
    }
    Some(format!("<|reserved_token_{id}|>"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgufFile;
    use crate::test_fixtures::{Fixture, TestDir};
    use crate::tokenizer::{
        NativeTokenizer, PretokenizerKind, TokError, byte_to_unicode,
        validate_special_addition_config,
    };
    use fancy_regex::Regex;
    use proptest::prelude::*;
    use serde_json::Value;
    use std::fs;

    const QWEN4_35B_A3B_UD_Q4_K_XL: Fixture = Fixture {
        id: "qwen4-35b-a3b-ud-q4_k_xl",
        env: &[],
        filename: "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
    };

    const EOFT: i32 = 248_044;
    const IM_START: i32 = 248_045;
    const IM_END: i32 = 248_046;
    const THINK: i32 = 248_068;

    fn fixtures() -> Value {
        serde_json::from_str(include_str!(
            "../../tests/fixtures/qwen4_tokenizer_ref.json"
        ))
        .unwrap()
    }

    fn ids(case: &Value, field: &str) -> Vec<i32> {
        serde_json::from_value(case[field].clone()).unwrap()
    }

    fn synthetic_qwen4_gguf(architecture: &str, pre: &str, bos: Option<u32>) -> Vec<u8> {
        fn string(bytes: &mut Vec<u8>, text: &str) {
            bytes.extend_from_slice(&(text.len() as u64).to_le_bytes());
            bytes.extend_from_slice(text.as_bytes());
        }

        let extra_tokens = [
            ("ab", 1i32),
            ("ctrlword", 3i32),
            ("<|endoftext|>", 3i32),
            ("<|im_end|>", 3i32),
            ("[PAD260]", 5i32),
            ("[PAD261]", 5i32),
            ("[PAD]", 5i32),
        ];
        let n_vocab = 256 + extra_tokens.len() as u64;
        let kv_count = 7u64 + u64::from(bos.is_some());

        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&kv_count.to_le_bytes());

        for (key, value) in [
            ("general.architecture", architecture),
            ("tokenizer.ggml.model", "gpt2"),
            ("tokenizer.ggml.pre", pre),
        ] {
            string(&mut bytes, key);
            bytes.extend_from_slice(&8u32.to_le_bytes());
            string(&mut bytes, value);
        }

        string(&mut bytes, "tokenizer.ggml.tokens");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&n_vocab.to_le_bytes());
        for b in 0..=255u8 {
            string(&mut bytes, &byte_to_unicode(b).to_string());
        }
        for (text, _) in extra_tokens {
            string(&mut bytes, text);
        }

        string(&mut bytes, "tokenizer.ggml.merges");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());

        string(&mut bytes, "tokenizer.ggml.token_type");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&5u32.to_le_bytes());
        bytes.extend_from_slice(&n_vocab.to_le_bytes());
        for _ in 0..256 {
            bytes.extend_from_slice(&1i32.to_le_bytes());
        }
        for (_, ty) in extra_tokens {
            bytes.extend_from_slice(&ty.to_le_bytes());
        }

        string(&mut bytes, "tokenizer.ggml.eos_token_id");
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&259u32.to_le_bytes());

        if let Some(bos_id) = bos {
            string(&mut bytes, "tokenizer.ggml.bos_token_id");
            bytes.extend_from_slice(&4u32.to_le_bytes());
            bytes.extend_from_slice(&bos_id.to_le_bytes());
        }

        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes
    }

    #[test]
    fn splitter_folds_long_s_in_contractions() {
        assert_eq!(
            pretokenize("'\u{17f}ea it'\u{17f}"),
            ["'\u{17f}", "ea", " it", "'\u{17f}"]
        );
        assert_eq!(
            pretokenize("'\u{17f} 'S 'RE 'VE 'LL"),
            ["'\u{17f}", " '", "S", " '", "RE", " '", "VE", " '", "LL"]
        );
        assert_eq!(
            pretokenize("'\u{17f}top 'Stop it'\u{17f}"),
            ["'\u{17f}", "top", " '", "Stop", " it", "'\u{17f}"]
        );
        // Existing Qwen35 splitter does not fold U+017F; keep that behavior unchanged.
        assert_eq!(
            super::super::qwen35_pretokenize("'\u{17f}ea it'\u{17f}"),
            ["'\u{17f}ea", " it", "'\u{17f}"]
        );
        // Qwen3.5 and Qwen4 share the same HF regex (`pat_str`); under fancy-regex,
        // `(?i:'s)` folds U+017F (`ſ`) to `s`.
        let pattern = fixtures()["pat_str"].as_str().unwrap().to_owned();
        let regex = Regex::new(&pattern).unwrap();
        let hf_pieces: Vec<_> = regex
            .find_iter("'\u{17f}ea it'\u{17f}")
            .map(|m| m.unwrap().as_str())
            .collect();
        assert_eq!(hf_pieces, ["'\u{17f}", "ea", " it", "'\u{17f}"]);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]
        #[test]
        fn splitter_matches_regex_for_unicode_input(chars in prop::collection::vec(any::<char>(), 0..256)) {
            static REGEX: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
            let regex = REGEX.get_or_init(|| {
                let pattern = fixtures()["pat_str"].as_str().unwrap().to_owned();
                Regex::new(&pattern).unwrap()
            });
            let text: String = chars.into_iter().collect();
            let expected: Vec<_> = regex.find_iter(&text).map(|m| m.unwrap().as_str()).collect();
            prop_assert_eq!(pretokenize(&text), expected);
        }
    }

    #[test]
    fn reserved_slot_spelling_and_whole_piece_contract() {
        let dir = TestDir::new("qwen4-tok-unit");
        for arch in ["qwen4exp", "qwen4_exp", "qwen4", "qwen4moe", "qwen4dense"] {
            let path = dir.path().join(format!("{arch}.gguf"));
            fs::write(&path, synthetic_qwen4_gguf(arch, "qwen4", None)).unwrap();
            let gguf = GgufFile::open(&path).unwrap();
            let tok = NativeTokenizer::from_gguf(&gguf).unwrap();

            assert_eq!(
                tok.bos(),
                None,
                "qwen4 must not inherit Qwen3.5 fallback BOS"
            );
            assert_eq!(tok.eos(), Some(259));
            assert!(!tok.is_ordinary_content_token(257).unwrap());
            assert!(!tok.is_ordinary_content_token(258).unwrap());
            assert!(!tok.is_ordinary_content_token(260).unwrap());
            assert!(!tok.is_ordinary_content_token(262).unwrap());

            // Whole-piece lookup hits normal "ab" (id 256) even without merges.
            assert_eq!(tok.encode("ab", false).unwrap(), [256]);
            assert_eq!(tok.encode_ordinary("ab").unwrap(), [256]);

            // Whole-piece lookup must never yield a special or control id even
            // when a single pre-token ("ctrlword") matches a Control entry.
            assert_eq!(tok.encode("ctrlword", false).unwrap(), [257]);
            assert_eq!(
                tok.encode_ordinary("ctrlword").unwrap(),
                "ctrlword".bytes().map(i32::from).collect::<Vec<_>>()
            );

            // Official reserved spelling maps to slot id in special mode, stays ordinary in ordinary mode.
            assert_eq!(tok.encode("<|reserved_token_260|>", false).unwrap(), [260]);
            assert_eq!(tok.encode("<|reserved_token_261|>", true).unwrap(), [261]);
            assert_eq!(
                tok.encode_ordinary("<|reserved_token_260|>").unwrap(),
                "<|reserved_token_260|>"
                    .bytes()
                    .map(i32::from)
                    .collect::<Vec<_>>()
            );

            // Literal [PADnnnnnn] stays ordinary in both modes.
            let pad_bytes: Vec<i32> = "[PAD260]".bytes().map(i32::from).collect();
            assert_eq!(tok.encode("[PAD260]", false).unwrap(), pad_bytes);
            assert_eq!(tok.encode_ordinary("[PAD260]").unwrap(), pad_bytes);

            // Decoding reserved ids yields official spelling; non-matching Unused stays empty.
            assert_eq!(tok.try_decode_piece(260).unwrap(), "<|reserved_token_260|>");
            assert_eq!(
                tok.try_decode(&[260, 261]).unwrap(),
                "<|reserved_token_260|><|reserved_token_261|>"
            );
            assert_eq!(tok.try_decode_piece(262).unwrap(), "");
        }

        // qwen35 / qwen35moe architectures must not accept pre = "qwen4".
        for arch in ["qwen35", "qwen35moe"] {
            let path = dir.path().join(format!("{arch}-bad.gguf"));
            fs::write(&path, synthetic_qwen4_gguf(arch, "qwen4", None)).unwrap();
            let gguf = GgufFile::open(&path).unwrap();
            assert!(matches!(
                NativeTokenizer::from_gguf(&gguf),
                Err(TokError::UnsupportedNativeTokenizer { .. })
            ));
        }
    }

    #[test]
    fn qwen4_validates_special_addition_without_fallback_bos() {
        assert!(
            validate_special_addition_config(
                PretokenizerKind::Qwen4,
                None,
                Some(258),
                false,
                false
            )
            .is_ok()
        );
        assert!(
            validate_special_addition_config(PretokenizerKind::Qwen4, None, Some(258), true, false)
                .is_err()
        );
    }

    #[test]
    #[ignore = "model witness: qwen4-35b-a3b-ud-q4_k_xl"]
    fn gguf_tokenizer_matches_official_qwen4_reference() {
        let path = QWEN4_35B_A3B_UD_Q4_K_XL.required();
        let gguf = GgufFile::open(path).unwrap();
        assert_eq!(gguf.stop_token_ids().unwrap(), [IM_END]);

        let tokenizer = NativeTokenizer::from_gguf(&gguf).unwrap();
        assert_eq!(tokenizer.pretokenizer, PretokenizerKind::Qwen4);
        assert_eq!(tokenizer.n_vocab(), 248_320);
        assert_eq!(tokenizer.bos(), None);
        assert_eq!(tokenizer.eos(), Some(IM_END));
        assert!(!tokenizer.add_bos && !tokenizer.add_eos);
        assert_eq!(
            tokenizer.encode("<|im_start|><think>", false).unwrap(),
            [IM_START, THINK]
        );
        assert_eq!(tokenizer.encode("<|endoftext|>", false).unwrap(), [EOFT]);

        let data = fixtures();
        let cases = data["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 915);
        for case in cases {
            let text = case["text"].as_str().unwrap();
            if let Some(pieces) = case.get("pieces") {
                let expected_pieces: Vec<_> = pieces
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_str().unwrap())
                    .collect();
                assert_eq!(pretokenize(text), expected_pieces, "pieces {text:?}");
            }
            let expected_ordinary = ids(case, "ids");
            assert_eq!(
                tokenizer.encode_ordinary(text).unwrap(),
                expected_ordinary,
                "encode_ordinary {text:?}"
            );
            let expected_special = if case.get("ids_special").is_some() {
                ids(case, "ids_special")
            } else {
                expected_ordinary.clone()
            };
            assert_eq!(
                tokenizer.encode(text, false).unwrap(),
                expected_special,
                "encode(false) {text:?}"
            );
            assert_eq!(
                tokenizer.encode(text, true).unwrap(),
                expected_special,
                "encode(true) {text:?}"
            );
            let expected_decoded = case.get("decoded").and_then(|v| v.as_str()).unwrap_or(text);
            assert_eq!(
                tokenizer.try_decode(&expected_ordinary).unwrap(),
                expected_decoded,
                "decode {text:?}"
            );
        }

        let slots = data["special_slots"].as_array().unwrap();
        assert_eq!(slots.len(), 276);
        for slot in slots {
            let id = slot["id"].as_i64().unwrap() as i32;
            let text = slot["text"].as_str().unwrap();
            let ordinary_ids = ids(slot, "ordinary_ids");
            assert_eq!(
                tokenizer.encode(text, false).unwrap(),
                [id],
                "special slot {id} {text:?}"
            );
            assert_eq!(
                tokenizer.encode_ordinary(text).unwrap(),
                ordinary_ids,
                "ordinary slot {id} {text:?}"
            );
            assert_eq!(
                tokenizer.try_decode_piece(id).unwrap(),
                text,
                "decode slot {id} {text:?}"
            );
        }
    }
}
