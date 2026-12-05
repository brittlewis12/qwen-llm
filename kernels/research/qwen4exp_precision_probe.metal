#include <metal_stdlib>
using namespace metal;
#include "qwen4exp_stochastic_round.h"

// PLE packed staging uses BF16 for activations in its wide BF16 GEMM.
kernel void kernel_qwen4exp_bfloat_operand_probe(
    constant uint & n [[buffer(0)]],
    device const float * input [[buffer(1)]],
    device float * output [[buffer(2)]],
    uint index [[thread_position_in_grid]]) {
    if (index < n) output[index] = float(bfloat(input[index]));
}

// Diagnostic-only selection replacement. Negative first id leaves the row
// untouched. Routing masses come from the current path's scores.
kernel void kernel_qwen4exp_diag_force_moe(
        constant uint2 & shape [[buffer(0)]],
        device const float * scores [[buffer(1)]],
        device const int * forced [[buffer(2)]],
        device int * ids [[buffer(3)]],
        device float * weights [[buffer(4)]],
        uint row [[thread_position_in_grid]]) {
    const uint experts = shape.x;
    const uint rows = shape.y;
    if (row >= rows || forced[row * 8] < 0) return;
    bool same = true;
    for (uint k = 0; k < 8; ++k)
        same = same && ids[row * 8 + k] == forced[row * 8 + k];
    // Preserve the incumbent routing masses bitwise for already matched rows.
    if (same) return;
    float peak = -INFINITY;
    float masses[8];
    for (uint k = 0; k < 8; ++k) {
        int expert = forced[row * 8 + k];
        ids[row * 8 + k] = expert;
        masses[k] = scores[row * experts + uint(expert)];
        peak = max(peak, masses[k]);
    }
    float sum = 0.0f;
    for (uint k = 0; k < 8; ++k) {
        masses[k] = exp(masses[k] - peak);
        sum += masses[k];
    }
    for (uint k = 0; k < 8; ++k) {
        weights[row * 8 + k] = masses[k] / sum;
    }
}

kernel void kernel_qwen4exp_bfloat_stochastic_probe(
    constant uint & n [[buffer(0)]],
    device const float * input [[buffer(1)]],
    device float * output [[buffer(2)]],
    constant uint & seed [[buffer(3)]],
    uint index [[thread_position_in_grid]]) {
    if (index < n) output[index] = q4_stochastic_bfloat(input[index], seed, index);
}

kernel void kernel_qwen4exp_rounding_fixture(
    constant uint & n [[buffer(0)]],
    device const float * input [[buffer(1)]],
    device float * f16_output [[buffer(2)]],
    device float * bf16_output [[buffer(3)]],
    uint index [[thread_position_in_grid]]) {
    if (index < n) {
        f16_output[index] = q4_stochastic_half(input[index], 11u, index);
        bf16_output[index] = q4_stochastic_bfloat(input[index], 23u, index);
    }
}
