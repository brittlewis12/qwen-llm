// Exhaustive bit-equality checks: the reference arithmetic below is the
// test-only old decoder (float sign multiply, shifts/masks), compared against
// the production sorted-tile decoders' unpack and sign-XOR forms.
const QUANT: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../kernels/quant_tiles.h"
));
const IQ2_XXS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../kernels/iq2_xxs_grid.metalh"
));
const IQ2_XS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../kernels/iq2_xs_grid.metalh"
));

fn array_body<'a>(source: &'a str, name: &str) -> &'a str {
    let marker = format!("{name}[");
    let at = source
        .find(&marker)
        .unwrap_or_else(|| panic!("missing {name}"));
    let rest = &source[at + marker.len()..];
    let open = rest.find('{').expect("array open");
    let close = rest[open + 1..].find('}').expect("array close");
    &rest[open + 1..open + 1 + close]
}

fn hex_array(source: &str, name: &str) -> Vec<u64> {
    array_body(source, name)
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|t| !t.is_empty())
        .map(|t| u64::from_str_radix(t.trim_start_matches("0x"), 16).expect("hex word"))
        .collect()
}

fn u8_array(source: &str, name: &str) -> Vec<u8> {
    array_body(source, name)
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|t| !t.is_empty())
        .map(|t| t.parse().expect("byte"))
        .collect()
}

const D_VALUES: [u16; 9] = [
    0x0000, 0x0001, 0x03ff, 0x0400, 0x3c00, 0x7bff, 0x8000, 0x8001, 0xfbff,
];

fn assert_iq2(label: &str, source: &str, grid_name: &str, signs: &[u8]) {
    let grids = hex_array(source, grid_name);
    for &d_bits in &D_VALUES {
        let d = half::f16::from_bits(d_bits).to_f32();
        for scale in 0..16u32 {
            let dl = d * (0.5 + scale as f32) * 0.25;
            for (gi, &grid) in grids.iter().enumerate() {
                let fast_bytes = grid.to_le_bytes();
                for &sign_byte in signs {
                    for i in 0..8 {
                        let neg = (sign_byte >> i) & 1 != 0;
                        let sign = if neg { -1.0f32 } else { 1.0f32 };
                        let incumbent_mag = ((grid >> (8 * i)) & 255) as f32;
                        let fast_mag = fast_bytes[i] as f32;
                        let incumbent = half::f16::from_f32(dl * incumbent_mag * sign).to_bits();
                        let fast = half::f16::from_f32(dl * fast_mag * sign).to_bits();
                        assert_eq!(
                            incumbent, fast,
                            "{label}: d={d_bits:#06x} scale={scale} grid={gi} signs={sign_byte:#04x} w={i}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn iq2_xxs_fast_decoder_is_bitwise_equal_to_incumbent() {
    let signs = u8_array(IQ2_XXS, "iq2_xxs_signs");
    assert_iq2("IQ2_XXS", IQ2_XXS, "iq2_xxs_grid", &signs);
}

#[test]
fn iq2_xs_fast_decoder_is_bitwise_equal_to_incumbent() {
    let signs = u8_array(QUANT, "qt_ksigns_iq2xs");
    assert_iq2("IQ2_XS", IQ2_XS, "mv_iq2xs_grid", &signs);
}

#[test]
fn iq2_s_fast_decoder_is_bitwise_equal_to_incumbent() {
    let signs: Vec<u8> = (0..=255).collect();
    assert_iq2("IQ2_S", QUANT, "qt_iq2s_grid", &signs);
}

#[test]
fn iq3_xxs_fast_decoder_is_bitwise_equal_to_incumbent() {
    let grids: Vec<[u8; 4]> = hex_array(QUANT, "qt_iq3xxs_grid")
        .into_iter()
        .map(|w| w.to_le_bytes()[..4].try_into().unwrap())
        .collect();
    let signs = u8_array(QUANT, "qt_ksigns_iq2xs");
    for &d_bits in &D_VALUES {
        let d = half::f16::from_bits(d_bits).to_f32();
        for scale in 0..16u32 {
            let dl = d * (0.5 + scale as f32) * 0.5;
            for (gi, grid) in grids.iter().enumerate() {
                for &sign_byte in &signs {
                    for shift in [0u32, 4] {
                        let nibble = sign_byte >> shift;
                        for (i, &mag) in grid.iter().enumerate() {
                            let neg = (nibble >> i) & 1 != 0;
                            let sign = if neg { -1.0f32 } else { 1.0f32 };
                            let incumbent = half::f16::from_f32(dl * mag as f32 * sign).to_bits();
                            let fast = half::f16::from_f32(dl * mag as f32).to_bits()
                                ^ if neg { 0x8000 } else { 0 };
                            assert_eq!(
                                incumbent, fast,
                                "IQ3_XXS: d={d_bits:#06x} scale={scale} grid={gi} signs={sign_byte:#04x} shift={shift} w={i} mag={mag}"
                            );
                        }
                    }
                }
            }
        }
    }
}
