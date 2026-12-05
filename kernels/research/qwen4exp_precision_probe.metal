#include <metal_stdlib>
using namespace metal;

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
