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
