// Flash-Next BF16 HC down + SiLU, optionally preparing F32 injection early.
// Original BF16 mat-vec row arithmetic and 1024-lane injection sum order.
#include <metal_stdlib>
using namespace metal;

inline float fn_hc_dot8(uint4 u, float4 x0, float4 x1) {
    const float4 lo = float4(as_type<float>(u.x << 16), as_type<float>(u.x & 0xffff0000u),
                             as_type<float>(u.y << 16), as_type<float>(u.y & 0xffff0000u));
    const float4 hi = float4(as_type<float>(u.z << 16), as_type<float>(u.z & 0xffff0000u),
                             as_type<float>(u.w << 16), as_type<float>(u.w & 0xffff0000u));
    return dot(lo, x0) + dot(hi, x1);
}
inline void fn_hc_down_silu(
        device const uint4 * weights, device const float4 * normalized,
        device float * low, threadgroup float * partial,
        uint row, ushort tid, ushort sg, ushort lane) {
    device const uint4 * w = weights + ulong(row) * 1280;
    float s0 = 0.0f, s1 = 0.0f;
    for (uint c = tid; c < 1280; c += 256) {
        const uint d = c + 128;
        s0 += fn_hc_dot8(w[c], normalized[2*c], normalized[2*c+1]);
        s1 += fn_hc_dot8(w[d], normalized[2*d], normalized[2*d+1]);
    }
    const float sum = simd_sum(s0 + s1);
    if (lane == 0) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        volatile float raw = (partial[0] + partial[1]) + (partial[2] + partial[3]);
        const float value = raw * 0.25f;
        low[row] = value / (1.0f + exp(-value));
    }
}
kernel void kernel_qwen4exp_hc_down_silu_bf16(
        device const uint4 * weights [[buffer(0)]],
        device const float4 * normalized [[buffer(1)]],
        device float * low [[buffer(2)]],
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[4];
    fn_hc_down_silu(weights, normalized, low, partial, row, tid, sg, lane);
}
template <uint HYPER>
inline void fn_hc_inject_dot_1024(
        device const float * inject,
        device const float * normalized,
        device float * injection,
        threadgroup float * partial,
        uint branch, ushort tid, ushort sg, ushort lane) {
    device const float * w = inject + ulong(branch) * HYPER;
    float sums[8] = {0.0f};
#pragma clang loop unroll(disable)
    for (uint i = 0; i < HYPER / 1024u; ++i) {
#pragma clang loop unroll(full)
        for (uint v = 0; v < 8; ++v) {
            const uint k = uint(tid) + v * 128 + i * 1024;
            sums[v] += w[k] * normalized[k];
        }
    }
#pragma clang loop unroll(full)
    for (uint v = 0; v < 8; ++v) {
        const float sum = simd_sum(sums[v]);
        if (lane == 0) partial[v * 4 + sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float sum = simd_sum(partial[lane]);
        if (lane == 0) injection[branch] = sum;
    }
}
inline void fn_hc_down_inject(device const uint4 * weights,
        device const float4 * normalized, device float * low,
        device const float * inject, device float * injection,
        threadgroup float * partial,
        uint row, ushort tid, ushort sg, ushort lane) {
    if (row < 320) {
        fn_hc_down_silu(weights, normalized, low, partial, row, tid, sg, lane);
        return;
    }
    fn_hc_inject_dot_1024<10240u>(
        inject, (device const float *)normalized, injection, partial, row - 320, tid, sg, lane);
}
kernel void kernel_qwen4exp_hc_down_silu_inject_bf16(
        device const uint4 * weights [[buffer(0)]],
        device const float4 * normalized [[buffer(1)]],
        device float * low [[buffer(2)]],
        device const float * inject [[buffer(3)]],
        device float * injection [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[32];
    fn_hc_down_inject(weights, normalized, low, inject, injection, partial, row, tid, sg, lane);
}

kernel void kernel_qwen4exp_hc_down_inject_bf16_batch(
        device const uint4 * weights [[buffer(0)]],
        device const float4 * normalized0 [[buffer(1)]],
        device const float4 * normalized1 [[buffer(2)]],
        device const float4 * normalized2 [[buffer(3)]],
        device const float4 * normalized3 [[buffer(4)]],
        device float * low0 [[buffer(5)]],
        device float * low1 [[buffer(6)]],
        device float * low2 [[buffer(7)]],
        device float * low3 [[buffer(8)]],
        device const float * inject [[buffer(9)]],
        device float * injection0 [[buffer(10)]],
        device float * injection1 [[buffer(11)]],
        device float * injection2 [[buffer(12)]],
        device float * injection3 [[buffer(13)]],
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[32];
    const uint seq = group.y;
    fn_hc_down_inject(weights, seq == 0 ? normalized0 : seq == 1 ? normalized1 : seq == 2 ? normalized2 : normalized3, seq == 0 ? low0 : seq == 1 ? low1 : seq == 2 ? low2 : low3, inject, seq == 0 ? injection0 : seq == 1 ? injection1 : seq == 2 ? injection2 : injection3, partial, group.x, tid, sg, lane);
}

// Exact-order Q8_0 HC down + SiLU (preserving LCPP split-K stripe and both
// 32-lane SIMD reductions) with optional 1024-lane F32 injection preparation.
template <uint HYPER, uint RANK, ushort NR>
inline void fn_hc_down_silu_q8(
        device const uchar * weights,
        device const float * normalized,
        device float * low,
        threadgroup float * partial,
        uint group, ushort sg, ushort lane) {
    constexpr ushort NQ = 8;
    constexpr ushort NSG = 4;
    constexpr uint NB = HYPER / 32u;
    constexpr ulong ROW_STRIDE = ulong(NB) * 34ul;
    const uint first_row = group * uint(NR);
    if (first_row >= RANK) return;

    const ushort ix = lane / 4;
    const ushort il = lane % 4;
    const uint ib0 = uint(sg) * NQ + ix;

    device const uchar * row0 = weights + ulong(first_row) * ROW_STRIDE;
    device const float * xb = normalized + ulong(ib0) * 32ul + ulong(il) * NQ;

    float sumf[NR] = {};
    float xv[NQ];
    for (uint ib = ib0; ib < NB; ib += NSG * NQ) {
        for (ushort i = 0; i < NQ; ++i) xv[i] = xb[i];
        for (ushort r = 0; r < NR; ++r) {
            if (first_row + r >= RANK) break;
            device const uchar * blk = row0 + ulong(r) * ROW_STRIDE + ulong(ib) * 34ul;
            device const half * dh = (device const half *)blk;
            device const int8_t * qs = (device const int8_t *)(blk + 2) + il * NQ;
            float sumq = 0.0f;
            for (ushort i = 0; i < NQ; ++i) sumq += (float)qs[i] * xv[i];
            sumf[r] += sumq * (float)dh[0];
        }
        xb += ulong(NSG * NQ * 32u);
    }

    for (ushort r = 0; r < NR; ++r) {
        const float s = simd_sum(sumf[r]);
        if (lane == 0) partial[r * 4 + sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (ushort r = 0; r < NR && first_row + r < RANK; ++r) {
            const float total = simd_sum(lane < 4 ? partial[r * 4 + lane] : 0.0f);
            if (lane == 0) {
                volatile float raw = total;
                const float value = raw * 0.25f;
                low[first_row + r] = value / (1.0f + exp(-value));
            }
        }
    }
}

template <uint HYPER, uint RANK, ushort NR>
inline void fn_hc_down_silu_inject_q8(
        device const uchar * weights,
        device const float * normalized,
        device float * low,
        device const float * inject,
        device float * injection,
        threadgroup float * partial,
        uint group, ushort tid, ushort sg, ushort lane) {
    constexpr uint DOWN_GROUPS = RANK / uint(NR);
    if (group < DOWN_GROUPS) {
        fn_hc_down_silu_q8<HYPER, RANK, NR>(weights, normalized, low, partial, group, sg, lane);
        return;
    }
    fn_hc_inject_dot_1024<HYPER>(
        inject, normalized, injection, partial, group - DOWN_GROUPS, tid, sg, lane);
}

kernel void kernel_qwen4exp_hc_down_silu_q8_k8192(
        device const uchar * weights [[buffer(0)]],
        device const float * normalized [[buffer(1)]],
        device float * low [[buffer(2)]],
        uint group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[4];
    fn_hc_down_silu_q8<8192u, 256u, 1>(weights, normalized, low, partial, group, sg, lane);
}

kernel void kernel_qwen4exp_hc_down_silu_inject_q8_k8192(
        device const uchar * weights [[buffer(0)]],
        device const float * normalized [[buffer(1)]],
        device float * low [[buffer(2)]],
        device const float * inject [[buffer(3)]],
        device float * injection [[buffer(4)]],
        uint group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[32];
    fn_hc_down_silu_inject_q8<8192u, 256u, 1>(
        weights, normalized, low, inject, injection, partial, group, tid, sg, lane);
}

// Independent sequence axis (grid.y = batch) calling the exact singleton
// Q8_0 down+SiLU(+inject) helpers.
kernel void kernel_qwen4exp_hc_down_silu_q8_k8192_batch(
        device const uchar * weights [[buffer(0)]],
        device const float * n0 [[buffer(1)]],
        device const float * n1 [[buffer(2)]],
        device const float * n2 [[buffer(3)]],
        device const float * n3 [[buffer(4)]],
        device float * l0 [[buffer(5)]],
        device float * l1 [[buffer(6)]],
        device float * l2 [[buffer(7)]],
        device float * l3 [[buffer(8)]],
        uint2 group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[4];
    const uint seq = group.y;
    fn_hc_down_silu_q8<8192u, 256u, 1>(
        weights,
        seq == 0 ? n0 : seq == 1 ? n1 : seq == 2 ? n2 : n3,
        seq == 0 ? l0 : seq == 1 ? l1 : seq == 2 ? l2 : l3,
        partial, group.x, sg, lane);
}

kernel void kernel_qwen4exp_hc_down_silu_inject_q8_k8192_batch(
        device const uchar * weights [[buffer(0)]],
        device const float * n0 [[buffer(1)]],
        device const float * n1 [[buffer(2)]],
        device const float * n2 [[buffer(3)]],
        device const float * n3 [[buffer(4)]],
        device float * l0 [[buffer(5)]],
        device float * l1 [[buffer(6)]],
        device float * l2 [[buffer(7)]],
        device float * l3 [[buffer(8)]],
        device const float * inject [[buffer(9)]],
        device float * i0 [[buffer(10)]],
        device float * i1 [[buffer(11)]],
        device float * i2 [[buffer(12)]],
        device float * i3 [[buffer(13)]],
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[32];
    const uint seq = group.y;
    fn_hc_down_silu_inject_q8<8192u, 256u, 1>(
        weights,
        seq == 0 ? n0 : seq == 1 ? n1 : seq == 2 ? n2 : n3,
        seq == 0 ? l0 : seq == 1 ? l1 : seq == 2 ? l2 : l3,
        inject,
        seq == 0 ? i0 : seq == 1 ? i1 : seq == 2 ? i2 : i3,
        partial, group.x, tid, sg, lane);
}
