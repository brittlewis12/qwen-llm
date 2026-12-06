#include <metal_stdlib>
using namespace metal;

struct fn_f32_mma_args { uint k; uint n; uint m; };

// Host qualifies complete M32/K128 tiles for HC injection (N4), GDN
// controls (N48), and the M4 router (N512). Keep operands and accumulation
// in F32. Each SIMD group
// owns eight query rows; the four groups reuse one transposed weight panel.
[[max_total_threads_per_threadgroup(128)]]
kernel void kernel_qwen4exp_small_f32_mma_k128_s4(
    constant fn_f32_mma_args &a [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    threadgroup float *panel [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = group.x * 32, n0 = group.y * 8;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (uint k0 = 0; k0 < a.k; k0 += 128) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 8 * 128; i += 128) {
            const uint row = i / 128, col = i % 128;
            panel[i] = n0 + row < a.n ? w[ulong(n0 + row) * a.k + k0 + col] : 0.f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ki = 0; ki < 128; ki += 8) {
            simdgroup_float8x8 q, b;
            simdgroup_load(q, x + ulong(m0 + sg * 8) * a.k + k0 + ki, a.k);
            simdgroup_load(b, panel + ki, 128, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, q, b, acc);
        }
    }
    // The last weight panel is dead; reuse its first 256 floats for output.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc, panel + sg * 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 4 * 64; i += 128) {
        const uint row = i / 8, col = i % 8;
        if (n0 + col < a.n) y[ulong(m0 + row) * a.n + n0 + col] = panel[i];
    }
}

// Partial-M companion of kernel_qwen4exp_small_f32_mma_k128_s4 for ragged
// prompt widths (a.m >= 8, a.m % 32 != 0). Shifts the final partial SIMD tile
// into the valid query range and writes only each tile's original rows.
[[max_total_threads_per_threadgroup(128)]]
kernel void kernel_qwen4exp_small_f32_mma_k128_s4_tail(
    constant fn_f32_mma_args &a [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    threadgroup float *panel [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = group.x * 32, n0 = group.y * 8;
    const uint natural_m = m0 + sg * 8;
    const uint load_m = min(natural_m, a.m - 8);
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (uint k0 = 0; k0 < a.k; k0 += 128) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 8 * 128; i += 128) {
            const uint row = i / 128, col = i % 128;
            panel[i] = n0 + row < a.n ? w[ulong(n0 + row) * a.k + k0 + col] : 0.f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ki = 0; ki < 128; ki += 8) {
            simdgroup_float8x8 q, b;
            simdgroup_load(q, x + ulong(load_m) * a.k + k0 + ki, a.k);
            simdgroup_load(b, panel + ki, 128, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, q, b, acc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc, panel + sg * 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 4 * 64; i += 128) {
        const uint row = i / 8, col = i % 8;
        const uint tile_m = m0 + (row / 8) * 8;
        const uint query = min(tile_m, a.m - 8) + row % 8;
        if (query >= tile_m && query < a.m && n0 + col < a.n)
            y[ulong(query) * a.n + n0 + col] = panel[i];
    }
}

// Few-row companion of kernel_qwen4exp_small_f32_mma_k128_s4 for 1 <= a.m < 8
// (an append's generation header, short tool results). The query rows are
// staged through threadgroup memory with zero rows beyond a.m, so no load reads
// past the input view; every output keeps the same linear K-order F32
// accumulation as the 32-row kernels (one 8x8 tile, K in 128-wide panels).
[[max_total_threads_per_threadgroup(128)]]
kernel void kernel_qwen4exp_small_f32_mma_k128_s4_tiny(
    constant fn_f32_mma_args &a [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    threadgroup float *panel [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint n0 = group.y * 8;
    threadgroup float *xs = panel + 8 * 128;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (uint k0 = 0; k0 < a.k; k0 += 128) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 8 * 128; i += 128) {
            const uint row = i / 128, col = i % 128;
            panel[i] = n0 + row < a.n ? w[ulong(n0 + row) * a.k + k0 + col] : 0.f;
            xs[i] = row < a.m ? x[ulong(row) * a.k + k0 + col] : 0.f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            for (uint ki = 0; ki < 128; ki += 8) {
                simdgroup_float8x8 q, b;
                simdgroup_load(q, xs + ki, 128);
                simdgroup_load(b, panel + ki, 128, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, q, b, acc);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) simdgroup_store(acc, panel, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 64; i += 128) {
        const uint row = i / 8, col = i % 8;
        if (row < a.m && n0 + col < a.n) y[ulong(row) * a.n + n0 + col] = panel[i];
    }
}
