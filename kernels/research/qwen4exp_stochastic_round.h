#ifndef QWEN4EXP_STOCHASTIC_ROUND_H
#define QWEN4EXP_STOCHASTIC_ROUND_H

// Counter-addressed draw: a single projection shares a coefficient draw across
// its input rows, and every consumer of a staged activation sees the same draw.
inline uint q4_round_bits(uint seed, uint index) {
    uint h = seed ^ (index * 0x9e3779b9u);
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    return h ^ (h >> 16);
}

// Work in float's integer representation. For normal half values the low
// 13 bits are the fraction between adjacent half values. Uniform addition
// and truncation to that boundary chooses the upper neighbour with precisely
// that probability. This also preserves exactly representable values.
inline float q4_stochastic_half(float x, uint seed, uint index) {
    const uint bits = as_type<uint>(x);
    const uint magnitude = bits & 0x7fffffffu;
    const uint random = q4_round_bits(seed, index);
    if (magnitude >= 0x38800000u && magnitude <= 0x477fe000u) {
        return as_type<float>((bits & 0x80000000u) |
            ((magnitude + (random & 0x1fffu)) & ~0x1fffu));
    }
    if (magnitude < 0x38800000u) {
        // Subnormals have fixed spacing 2^-24, not a mantissa-bit boundary.
        const float scaled = abs(x) * 16777216.0f;
        const float base = floor(scaled);
        const float draw = float(random >> 8) * (1.0f / 16777216.0f);
        const float rounded = (base + float(draw < scaled - base)) * (1.0f / 16777216.0f);
        return (bits & 0x80000000u) != 0 ? -rounded : rounded;
    }
    // Preserve ordinary cast semantics outside the finite half range.
    return float(half(x));
}

inline float q4_stochastic_bfloat(float x, uint seed, uint index) {
    const uint bits = as_type<uint>(x);
    if ((bits & 0x7f800000u) == 0x7f800000u) return x;
    return as_type<float>((bits + (q4_round_bits(seed, index) & 0xffffu)) & 0xffff0000u);
}

template <ushort Mode>
inline float q4_probe_half(float x, uint seed, uint index) {
    if (Mode == 2) return q4_stochastic_half(x, seed, index);
    if (Mode == 1) return float(half(x));
    return x;
}
#endif
