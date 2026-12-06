// Exact-order M5 (80-core / tensor-tier) Qwen4 singleton decode kernels:
// vectorized Q8_0 HC down(+inject)/up-mix and R1 Q6_K MoE down weighted sum.
// Preserves incumbent per-row F32 dot and SIMD reduction order (bitwise equal).
#include <metal_stdlib>
using namespace metal;

inline float q8_m5_dot8_exact(
        device const uchar * blk,
        ushort il,
        float4 x0,
        float4 x1) {
    device const half * dh = (device const half *)blk;
    const packed_ushort4 u = *(device const packed_ushort4 *)(blk + 2 + il * 8);
    const char2 c0 = as_type<char2>(u.x);
    const char2 c1 = as_type<char2>(u.y);
    const char2 c2 = as_type<char2>(u.z);
    const char2 c3 = as_type<char2>(u.w);
    float sumq = 0.0f;
    sumq += float(c0.x) * x0.x;
    sumq += float(c0.y) * x0.y;
    sumq += float(c1.x) * x0.z;
    sumq += float(c1.y) * x0.w;
    sumq += float(c2.x) * x1.x;
    sumq += float(c2.y) * x1.y;
    sumq += float(c3.x) * x1.z;
    sumq += float(c3.y) * x1.w;
    return sumq * float(dh[0]);
}

// ============================================================================
// Lever 2: Exact-order M5 vectorized HC Q8_0 down(+inject) and up-mix
// ============================================================================

inline void hc_m5_inject_dot_1024_k8192(
        device const float * inject,
        device const float * normalized,
        device float * injection,
        threadgroup float * partial,
        uint branch,
        ushort tid,
        ushort sg,
        ushort lane) {
    device const float * w = inject + ulong(branch) * 8192ul;
    float sums[8] = {0.0f};
#pragma clang loop unroll(disable)
    for (uint i = 0; i < 8u; ++i) {
#pragma clang loop unroll(full)
        for (uint v = 0; v < 8; ++v) {
            const uint k = uint(tid) + v * 128u + i * 1024u;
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

inline void hc_m5_down_silu_q8_k8192_row(
        device const uchar * weights,
        device const float * normalized,
        device float * low,
        threadgroup float * partial,
        uint group,
        ushort sg,
        ushort lane) {
    const ushort ix = lane / 4;
    const ushort il = lane % 4;
    const uint ib0 = uint(sg) * 8u + ix;
    device const uchar * rw = weights + ulong(group) * 256ul * 34ul;
    device const float * xb = normalized + ulong(ib0) * 32ul + ulong(il) * 8ul;
    float sumf = 0.0f;
    for (uint ib = ib0; ib < 256u; ib += 32u) {
        const float4 x0 = *(device const float4 *)(xb);
        const float4 x1 = *(device const float4 *)(xb + 4);
        sumf += q8_m5_dot8_exact(rw + ulong(ib) * 34ul, il, x0, x1);
        xb += 1024ul;
    }
    const float s = simd_sum(sumf);
    if (lane == 0) partial[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float total = simd_sum(lane < 4 ? partial[lane] : 0.0f);
        if (lane == 0) {
            volatile float raw = total;
            const float value = raw * 0.25f;
            low[group] = value / (1.0f + exp(-value));
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void kernel_qwen4exp_hc_down_silu_q8_k8192_m5(
        device const uchar * weights [[buffer(0)]],
        device const float * normalized [[buffer(1)]],
        device float * low [[buffer(2)]],
        uint group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if (group >= 256u) return;
    threadgroup float partial[4];
    hc_m5_down_silu_q8_k8192_row(weights, normalized, low, partial, group, sg, lane);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void kernel_qwen4exp_hc_down_silu_inject_q8_k8192_m5(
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
    if (group >= 256u) {
        hc_m5_inject_dot_1024_k8192(inject, normalized, injection, partial, group - 256u, tid, sg, lane);
        return;
    }
    hc_m5_down_silu_q8_k8192_row(weights, normalized, low, partial, group, sg, lane);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void kernel_qwen4exp_hc_up_mix_q8_exact_k256_m5(
        device const uchar * weight [[buffer(0)]],
        device const float * low [[buffer(1)]],
        device const float * normalized [[buffer(2)]],
        device float * raw_gate [[buffer(3)]],
        device float * mixed [[buffer(4)]],
        uint group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint hidden = group * 4u + uint(sg);
    if (hidden >= 2048u) return;
    const ushort ix = lane / 4;
    const ushort il = lane % 4;
    device const float * xb = low + ulong(ix) * 32ul + ulong(il) * 8ul;
    const float4 x0 = *(device const float4 *)(xb);
    const float4 x1 = *(device const float4 *)(xb + 4);
    constexpr ulong ROW_STRIDE = 8ul * 34ul;
    constexpr ulong BRANCH_STRIDE = 2048ul * ROW_STRIDE;
    device const uchar * base = weight + ulong(hidden) * ROW_STRIDE + ulong(ix) * 34ul;
    float totals[4];
    for (ushort b = 0; b < 4; ++b) {
        const float sumf = simd_sum(q8_m5_dot8_exact(base + ulong(b) * BRANCH_STRIDE, il, x0, x1));
        totals[b] = sumf + 0.0f;
    }
    if (lane == 0) {
        float sum = 0.0f;
#pragma clang loop unroll(disable)
        for (uint b = 0; b < 4; ++b) {
            const ulong index = ulong(b) * 2048u + hidden;
            volatile float raw = totals[b];
            raw_gate[index] = raw;
            const float gate = 1.0f / (1.0f + exp(-raw));
            sum += gate * normalized[index];
        }
        mixed[hidden] = sum / 4.0f;
    }
}

// ============================================================================
// Lever 3: Exact-order M5 Q6_K MoE down weighted sum (NR0=1, NSG=2)
// ============================================================================

struct moe_q6k_r1_args {
    uint n_in;
    uint n_out;
    uint n_expert;
    uint topk;
};

// One row per SIMDgroup (NR0=1, NSG=2, 64 threads/TG), doubling threadgroups
// across M5's 80 cores while preserving the exact Q6_K lane dot, SIMD sum,
// and top-k weighted accumulation order of kernel_moe_down_weighted_sum_q6_K_f32.
[[max_total_threads_per_threadgroup(64)]]
kernel void kernel_moe_down_weighted_sum_q6_K_r1_f32(
        constant moe_q6k_r1_args & args [[buffer(0)]],
        device const uchar * weight [[buffer(1)]],
        device const float * inner [[buffer(2)]],
        device const int * top_idx [[buffer(3)]],
        device const float * top_w [[buffer(4)]],
        device float * out [[buffer(5)]],
        uint tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr uchar kmask1 = 0x03;
    constexpr uchar kmask2 = 0x0C;
    constexpr uchar kmask3 = 0x30;
    constexpr uchar kmask4 = 0xC0;

    const uint nb = args.n_in / 256u;
    const uint row = tgpig * 2u + uint(sgitg);
    if (row >= args.n_out) return;

    const ulong row_stride_bytes = ulong(nb) * 210ul;
    const ulong expert_stride_bytes = ulong(args.n_out) * row_stride_bytes;

    const ushort tid = tiisg / 2;
    const ushort ix = tiisg % 2;
    const ushort ip = tid / 8;
    const ushort il = tid % 8;
    const ushort l0 = 4u * il;
    const ushort is = 8u * ip + l0 / 16u;
    const ushort y_offset = 128u * ip + l0;
    const ushort q_offset_l = 64u * ip + l0;
    const ushort q_offset_h = 32u * ip + l0;

    float acc = 0.0f;
    float yl[16];

    for (uint slot = 0; slot < args.topk; ++slot) {
        const int expert_i = top_idx[slot];
        if (expert_i < 0 || expert_i >= int(args.n_expert)) continue;

        device const uchar * expert_w =
            weight + ulong(expert_i) * expert_stride_bytes + ulong(row) * row_stride_bytes;
        device const float * x = inner + ulong(slot) * args.n_in;
        float sumf = 0.0f;

        for (uint i = ix; i < nb; i += 2) {
            device const float * y_blk = x + ulong(i) * 256ul + y_offset;
            for (short l = 0; l < 4; ++l) {
                yl[4 * l + 0] = y_blk[l + 0];
                yl[4 * l + 1] = y_blk[l + 32];
                yl[4 * l + 2] = y_blk[l + 64];
                yl[4 * l + 3] = y_blk[l + 96];
            }

            device const uchar * blk = expert_w + ulong(i) * 210ul;
            device const uchar * q1 = blk + q_offset_l;
            device const uchar * q2 = q1 + 32;
            device const uchar * qh = blk + 128 + q_offset_h;
            device const int8_t * sc = (device const int8_t *)(blk + 192) + is;
            device const half * dh = (device const half *)(blk + 208);

            float4 sums = {0.f, 0.f, 0.f, 0.f};
            for (short l = 0; l < 4; ++l) {
                sums[0] += yl[4 * l + 0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                sums[1] += yl[4 * l + 1] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                sums[2] += yl[4 * l + 2] * ((int8_t)((q1[l] >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                sums[3] += yl[4 * l + 3] * ((int8_t)((q2[l] >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
            }
            sumf += float(dh[0]) * (
                  sums[0] * float(sc[0])
                + sums[1] * float(sc[2])
                + sums[2] * float(sc[4])
                + sums[3] * float(sc[6])
            );
        }

        const float total = simd_sum(sumf);
        if (tiisg == 0) {
            acc += top_w[slot] * total;
        }
    }

    if (tiisg == 0) {
        out[row] = acc;
    }
}

// ============================================================================
// Lever 4: Concurrency-preserving exact-order M5 Q8_0 decode mat-vec (NR=1)
// ============================================================================

struct q8_m5_exact_args {
    uint n_in;
    uint n_out;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void kernel_mat_vec_q8_0_m5_exact_nr1_nsg4(
        constant q8_m5_exact_args & args [[buffer(0)]],
        device const uchar * weight [[buffer(1)]],
        device const float * x [[buffer(2)]],
        device float * y [[buffer(3)]],
        uint row [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if (row >= args.n_out) return;
    threadgroup float partial[4];
    const uint nb = args.n_in / 32u;
    const ushort ix = lane >> 2;
    const ushort il = lane & 3;
    const uint ib0 = uint(sg) * 8u + uint(ix);
    device const uchar * rw = weight + ulong(row) * ulong(nb) * 34ul;
    device const float * xb = x + ulong(ib0) * 32ul + ulong(il) * 8ul;
    float sumf = 0.0f;
    for (uint ib = ib0; ib < nb; ib += 32u) {
        const float4 x0 = *(device const float4 *)(xb);
        const float4 x1 = *(device const float4 *)(xb + 4);
        sumf += q8_m5_dot8_exact(rw + ulong(ib) * 34ul, il, x0, x1);
        xb += 1024ul;
    }
    const float s = simd_sum(sumf);
    if (lane == 0) partial[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float total = simd_sum(lane < 4 ? partial[lane] : 0.0f);
        if (lane == 0) y[row] = total;
    }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void kernel_mat_vec_q8_0_m5_exact_nr1_nsg2_k512(
        constant q8_m5_exact_args & args [[buffer(0)]],
        device const uchar * weight [[buffer(1)]],
        device const float * x [[buffer(2)]],
        device float * y [[buffer(3)]],
        uint row [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if (row >= args.n_out) return;
    threadgroup float partial[2];
    const uint nb = args.n_in / 32u;
    const ushort ix = lane >> 2;
    const ushort il = lane & 3;
    const uint ib0 = uint(sg) * 8u + uint(ix);
    device const uchar * rw = weight + ulong(row) * ulong(nb) * 34ul;
    float sumf = 0.0f;
    if (ib0 < nb) {
        device const float * xb = x + ulong(ib0) * 32ul + ulong(il) * 8ul;
        const float4 x0 = *(device const float4 *)(xb);
        const float4 x1 = *(device const float4 *)(xb + 4);
        sumf += q8_m5_dot8_exact(rw + ulong(ib0) * 34ul, il, x0, x1);
    }
    const float s = simd_sum(sumf);
    if (lane == 0) partial[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float total = simd_sum(lane < 2 ? partial[lane] : 0.0f);
        if (lane == 0) y[row] = total;
    }
}

// ============================================================================
// Lever 5: Exact-order M5 fused HC-inject epilogues for Q8_0 out & Q6_K MoE down
// ============================================================================

struct q8_m5_hc_inject_args {
    uint n_in;
    uint n_out;
    uint branch_count;
};

[[max_total_threads_per_threadgroup(32)]]
kernel void kernel_mat_vec_q8_0_m5_exact_sg1_t32_hc_inject(
        constant q8_m5_hc_inject_args & args [[buffer(0)]],
        device const uchar * weight [[buffer(1)]],
        device const float * x [[buffer(2)]],
        device const float * raw_injection [[buffer(3)]],
        device float * residual [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if (row >= args.n_out) return;

    const uint nb = args.n_in / 32u;
    const ushort ix = lane >> 2;
    const ushort il = lane & 3;
    const ulong row_stride = ulong(nb) * 34ul;
    device const uchar * rw = weight + ulong(row) * row_stride;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    uint base = 0u;
    for (; base + 32u <= nb; base += 32u) {
        const uint b0 = base + uint(ix);
        device const float * xb0 = x + ulong(b0) * 32ul + ulong(il) * 8ul;
        acc0 += q8_m5_dot8_exact(
            rw + ulong(b0) * 34ul, il, *(device const float4 *)(xb0), *(device const float4 *)(xb0 + 4));

        const uint b1 = base + 8u + uint(ix);
        device const float * xb1 = x + ulong(b1) * 32ul + ulong(il) * 8ul;
        acc1 += q8_m5_dot8_exact(
            rw + ulong(b1) * 34ul, il, *(device const float4 *)(xb1), *(device const float4 *)(xb1 + 4));

        const uint b2 = base + 16u + uint(ix);
        device const float * xb2 = x + ulong(b2) * 32ul + ulong(il) * 8ul;
        acc2 += q8_m5_dot8_exact(
            rw + ulong(b2) * 34ul, il, *(device const float4 *)(xb2), *(device const float4 *)(xb2 + 4));

        const uint b3 = base + 24u + uint(ix);
        device const float * xb3 = x + ulong(b3) * 32ul + ulong(il) * 8ul;
        acc3 += q8_m5_dot8_exact(
            rw + ulong(b3) * 34ul, il, *(device const float4 *)(xb3), *(device const float4 *)(xb3 + 4));
    }
    if (base < nb) {
        const uint b0 = base + uint(ix);
        if (b0 < nb) {
            device const float * xb0 = x + ulong(b0) * 32ul + ulong(il) * 8ul;
            acc0 += q8_m5_dot8_exact(
                rw + ulong(b0) * 34ul, il, *(device const float4 *)(xb0), *(device const float4 *)(xb0 + 4));
        }
        const uint b1 = base + 8u + uint(ix);
        if (b1 < nb) {
            device const float * xb1 = x + ulong(b1) * 32ul + ulong(il) * 8ul;
            acc1 += q8_m5_dot8_exact(
                rw + ulong(b1) * 34ul, il, *(device const float4 *)(xb1), *(device const float4 *)(xb1 + 4));
        }
        const uint b2 = base + 16u + uint(ix);
        if (b2 < nb) {
            device const float * xb2 = x + ulong(b2) * 32ul + ulong(il) * 8ul;
            acc2 += q8_m5_dot8_exact(
                rw + ulong(b2) * 34ul, il, *(device const float4 *)(xb2), *(device const float4 *)(xb2 + 4));
        }
        const uint b3 = base + 24u + uint(ix);
        if (b3 < nb) {
            device const float * xb3 = x + ulong(b3) * 32ul + ulong(il) * 8ul;
            acc3 += q8_m5_dot8_exact(
                rw + ulong(b3) * 34ul, il, *(device const float4 *)(xb3), *(device const float4 *)(xb3 + 4));
        }
    }

    const float s0 = simd_sum(acc0);
    const float s1 = simd_sum(acc1);
    const float s2 = simd_sum(acc2);
    const float s3 = simd_sum(acc3);
    float v = 0.0f;
    if (lane == 0) v = s0;
    else if (lane == 1) v = s1;
    else if (lane == 2) v = s2;
    else if (lane == 3) v = s3;
    const float total = simd_sum(v);
    if (lane == 0) {
        for (uint b = 0u; b < args.branch_count; ++b) {
            const float value = raw_injection[b] / float(args.branch_count);
            const float injection = 2.0f / (1.0f + exp(-value));
            residual[ulong(b) * args.n_out + row] += total * injection;
        }
    }
}

struct moe_down_q6k_r1_hc_inject_args {
    uint n_in;
    uint n_out;
    uint n_expert;
    uint topk;
    uint branch_count;
};

[[max_total_threads_per_threadgroup(64)]]
kernel void kernel_moe_down_weighted_sum_q6_K_r1_axpy_hc_inject_m5(
        constant moe_down_q6k_r1_hc_inject_args & args [[buffer(0)]],
        device const uchar * weight [[buffer(1)]],
        device const float * inner [[buffer(2)]],
        device const int * top_idx [[buffer(3)]],
        device const float * top_w [[buffer(4)]],
        device const float * shared_output [[buffer(5)]],
        device const float * shared_scale [[buffer(6)]],
        device const float * raw_injection [[buffer(7)]],
        device float * residual [[buffer(8)]],
        uint tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint8_t kmask1 = 0x03;
    const uint8_t kmask2 = 0x0C;
    const uint8_t kmask3 = 0x30;
    const uint8_t kmask4 = 0xC0;

    const uint nb = args.n_in / 256u;
    const uint row = tgpig * 2u + uint(sgitg);
    if (row >= args.n_out) return;

    const ulong row_stride_bytes = ulong(nb) * 210ul;
    const ulong expert_stride_bytes = ulong(args.n_out) * row_stride_bytes;

    const ushort tid = tiisg / 2;
    const ushort ix = tiisg % 2;
    const ushort ip = tid / 8;
    const ushort il = tid % 8;
    const ushort l0 = 4u * il;
    const ushort is = 8u * ip + l0 / 16u;
    const ushort y_offset = 128u * ip + l0;
    const ushort q_offset_l = 64u * ip + l0;
    const ushort q_offset_h = 32u * ip + l0;

    float acc = 0.0f;
    float yl[16];

    for (uint slot = 0; slot < args.topk; ++slot) {
        const int expert_i = top_idx[slot];
        if (expert_i < 0 || expert_i >= int(args.n_expert)) continue;

        device const uchar * expert_w =
            weight + ulong(expert_i) * expert_stride_bytes + ulong(row) * row_stride_bytes;
        device const float * x = inner + ulong(slot) * args.n_in;
        float sumf = 0.0f;

        for (uint i = ix; i < nb; i += 2) {
            device const float * y_blk = x + ulong(i) * 256ul + y_offset;
            for (short l = 0; l < 4; ++l) {
                yl[4 * l + 0] = y_blk[l + 0];
                yl[4 * l + 1] = y_blk[l + 32];
                yl[4 * l + 2] = y_blk[l + 64];
                yl[4 * l + 3] = y_blk[l + 96];
            }

            device const uchar * blk = expert_w + ulong(i) * 210ul;
            device const uchar * q1 = blk + q_offset_l;
            device const uchar * q2 = q1 + 32;
            device const uchar * qh = blk + 128 + q_offset_h;
            device const int8_t * sc = (device const int8_t *)(blk + 192) + is;
            device const half * dh = (device const half *)(blk + 208);

            float4 sums = {0.f, 0.f, 0.f, 0.f};
            for (short l = 0; l < 4; ++l) {
                sums[0] += yl[4 * l + 0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                sums[1] += yl[4 * l + 1] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                sums[2] += yl[4 * l + 2] * ((int8_t)((q1[l] >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                sums[3] += yl[4 * l + 3] * ((int8_t)((q2[l] >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
            }
            sumf += float(dh[0]) * (
                  sums[0] * float(sc[0])
                + sums[1] * float(sc[2])
                + sums[2] * float(sc[4])
                + sums[3] * float(sc[6])
            );
        }

        const float total = simd_sum(sumf);
        if (tiisg == 0) {
            acc += top_w[slot] * total;
        }
    }

    if (tiisg == 0) {
        acc += shared_scale[0] * shared_output[row];
        for (uint b = 0u; b < args.branch_count; ++b) {
            const float value = raw_injection[b] / float(args.branch_count);
            const float injection = 2.0f / (1.0f + exp(-value));
            residual[ulong(b) * args.n_out + row] += acc * injection;
        }
    }
}

// ============================================================================
// Lever 6: Exact-order M5 zero-barrier vectorized routed expert gate/up (Q4_K, Q5_K)
// ============================================================================

struct expert_m5_args {
    ulong row_bytes;
    uint n_in;
    uint n_out;
    uint experts;
    uint top_k;
    uint mode;
    float clamp;
};

inline float expert_m5_q4k_frag_dot(
        device const uchar * blk,
        short il,
        float4 x0,
        float4 x1,
        float4 x2,
        float4 x3,
        float sum) {
    const half d_h = ((device const half *)blk)[0];
    const half dmin_h = ((device const half *)blk)[1];
    device const uchar * scales = blk + 4;
    const short is = (il / 4) * 2;
    const short k01 = (il / 2) & 1;
    uchar sc_u, m_u;
    if (is < 4) {
        sc_u = scales[is + k01] & 63;
        m_u = scales[is + k01 + 4] & 63;
    } else {
        sc_u = (scales[is + k01 + 4] & 0x0F) | ((scales[is + k01 - 4] >> 6) << 4);
        m_u = (scales[is + k01 + 4] >> 4) | ((scales[is + k01] >> 6) << 4);
    }
    const short il_inner = il & 3;
    const float d = il_inner < 2 ? float(d_h) : float(d_h) / 16.0f;
    const float dl = d * float(sc_u);
    const float ml = float(dmin_h) * float(m_u);
    const uint mask = il_inner < 2 ? 0x0Fu : 0xF0u;
    const uint4 qs4 = *(device const uint4 *)(blk + 16 + (il / 4) * 32 + 16 * (il & 1));
    const float4 xv[4] = {x0, x1, x2, x3};
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
        const uint w = qs4[j];
        sum = fma(float(dl * float((w >> 0u) & mask) - ml), xv[j].x, sum);
        sum = fma(float(dl * float((w >> 8u) & mask) - ml), xv[j].y, sum);
        sum = fma(float(dl * float((w >> 16u) & mask) - ml), xv[j].z, sum);
        sum = fma(float(dl * float((w >> 24u) & mask) - ml), xv[j].w, sum);
    }
    return sum;
}

template <ushort NSG>
inline void expert_m5_gate_up_q4k_body(
        constant expert_m5_args & args,
        device const uchar * gate_bank,
        device const float * input,
        device const int * ids,
        device const int * status,
        device float * output,
        device const uchar * up_bank,
        uint3 group,
        ushort lane,
        ushort simd) {
    const uint channel = group.x * uint(NSG) + uint(simd);
    const uint slot = group.y;
    const uint token = group.z;
    if (channel >= args.n_out || slot >= args.top_k) return;
    const ulong selected = ulong(token) * args.top_k + slot;
    const ulong out_index = selected * args.n_out + channel;
    if (status[token] != 1) {
        if (lane == 0) output[out_index] = 0.0f;
        return;
    }
    const int expert = ids[selected];
    if (expert < 0 || uint(expert) >= args.experts) {
        if (lane == 0) output[out_index] = 0.0f;
        return;
    }
    const ulong row_off = (ulong(expert) * args.n_out + channel) * args.row_bytes;
    device const uchar * g_row = gate_bank + row_off;
    device const uchar * u_row = up_bank + row_off;
    device const float * x = input + ulong(token) * args.n_in;
    float sum_g = 0.0f;
    float sum_u = 0.0f;
    for (ulong k = ulong(lane) * 16u; k < args.n_in; k += 512u) {
        device const float * xk = x + k;
        const float4 x0 = *(device const float4 *)(xk + 0);
        const float4 x1 = *(device const float4 *)(xk + 4);
        const float4 x2 = *(device const float4 *)(xk + 8);
        const float4 x3 = *(device const float4 *)(xk + 12);
        const ulong blk_off = (k / 256u) * 144u;
        const short il = short((k / 16u) % 16u);
        sum_g = expert_m5_q4k_frag_dot(g_row + blk_off, il, x0, x1, x2, x3, sum_g);
        sum_u = expert_m5_q4k_frag_dot(u_row + blk_off, il, x0, x1, x2, x3, sum_u);
    }
    const float gv = simd_sum(sum_g);
    const float uv = simd_sum(sum_u);
    if (lane == 0) {
        const float g = min(gv, args.clamp);
        const float u = clamp(uv, -args.clamp, args.clamp);
        output[out_index] = (g / (1.0f + exp(-g))) * u;
    }
}

#define EXPERT_M5_GATE_UP_Q4K(NSG, THR) \
[[max_total_threads_per_threadgroup(THR)]] \
kernel void kernel_expert_native_gate_up_q4_K_m5_t##THR( \
        constant expert_m5_args & args [[buffer(0)]], \
        device const uchar * gate_bank [[buffer(1)]], \
        device const float * input [[buffer(2)]], \
        device const int * ids [[buffer(3)]], \
        device const int * status [[buffer(4)]], \
        device float * output [[buffer(5)]], \
        device const uchar * up_bank [[buffer(6)]], \
        uint3 group [[threadgroup_position_in_grid]], \
        ushort lane [[thread_index_in_simdgroup]], \
        ushort simd [[simdgroup_index_in_threadgroup]]) { \
    expert_m5_gate_up_q4k_body<NSG>(args, gate_bank, input, ids, status, output, up_bank, group, lane, simd); \
}
EXPERT_M5_GATE_UP_Q4K(1, 32)
EXPERT_M5_GATE_UP_Q4K(2, 64)
EXPERT_M5_GATE_UP_Q4K(4, 128)
#undef EXPERT_M5_GATE_UP_Q4K

inline float expert_m5_q5k_split_block(
        device const uchar * block,
        ushort iq,
        ushort q_offset,
        ushort l0,
        uchar hm1,
        uchar hm2,
        uchar hm3,
        uchar hm4,
        thread const float yl[16],
        thread const float yh[16],
        float4 sumy) {
    constexpr ushort kmask1 = 0x3f3f;
    constexpr ushort kmask2 = 0x0f0f;
    constexpr ushort kmask3 = 0xc0c0;
    device const half * dh = (device const half *)block;
    device const ushort * a = (device const ushort *)(block + 4) + iq;
    ushort sc16[4];
    sc16[0] = a[0] & kmask1;
    sc16[1] = a[2] & kmask1;
    sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
    sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);
    thread const uchar * sc8 = (thread const uchar *)sc16;
    const uint2 q1_2 = *(device const uint2 *)(block + 48 + q_offset);
    const uint2 q2_2 = *(device const uint2 *)(block + 48 + q_offset + 64);
    const uint2 qh_2 = *(device const uint2 *)(block + 16 + l0);
    float4 acc1 = 0.0f;
    float4 acc2 = 0.0f;
#pragma clang loop unroll(full)
    for (ushort l = 0; l < 8; ++l) {
        const uint sh = 8u * (l & 3u);
        const uint w = l >> 2;
        const uchar q1b = uchar((q1_2[w] >> sh) & 0xFFu);
        const uchar q2b = uchar((q2_2[w] >> sh) & 0xFFu);
        const uchar h = uchar((qh_2[w] >> sh) & 0xFFu);
        acc1[0] += yl[l + 0] * float(q1b & 0x0F);
        acc1[1] += yl[l + 8] * float(q1b & 0xF0);
        acc1[2] += yh[l + 0] * float(q2b & 0x0F);
        acc1[3] += yh[l + 8] * float(q2b & 0xF0);
        acc2[0] += (h & hm1) ? yl[l + 0] : 0.0f;
        acc2[1] += (h & hm2) ? yl[l + 8] : 0.0f;
        acc2[2] += (h & hm3) ? yh[l + 0] : 0.0f;
        acc2[3] += (h & hm4) ? yh[l + 8] : 0.0f;
    }
    return float(dh[0]) * (float(sc8[0]) * (acc1[0] + 16.0f * acc2[0]) +
                           float(sc8[1]) * (acc1[1] / 16.0f + 16.0f * acc2[1]) +
                           float(sc8[4]) * (acc1[2] + 16.0f * acc2[2]) +
                           float(sc8[5]) * (acc1[3] / 16.0f + 16.0f * acc2[3])) -
           float(dh[1]) * (sumy[0] * float(sc8[2]) + sumy[1] * float(sc8[3]) +
                           sumy[2] * float(sc8[6]) + sumy[3] * float(sc8[7]));
}

template <ushort NSG>
inline void expert_m5_gate_up_q5k_body(
        constant expert_m5_args & args,
        device const uchar * gate_bank,
        device const float * input,
        device const int * ids,
        device const int * status,
        device float * output,
        device const uchar * up_bank,
        uint3 group,
        ushort lane,
        ushort simd) {
    const uint channel = group.x * uint(NSG) + uint(simd);
    const uint slot = group.y;
    const uint token = group.z;
    if (channel >= args.n_out || slot >= args.top_k) return;
    const ulong selected = ulong(token) * args.top_k + slot;
    const ulong out_index = selected * args.n_out + channel;
    if (status[token] != 1) {
        if (lane == 0) output[out_index] = 0.0f;
        return;
    }
    const int expert = ids[selected];
    if (expert < 0 || uint(expert) >= args.experts) {
        if (lane == 0) output[out_index] = 0.0f;
        return;
    }
    const ulong row_off = (ulong(expert) * args.n_out + channel) * args.row_bytes;
    device const uchar * g_row = gate_bank + row_off;
    device const uchar * u_row = up_bank + row_off;
    device const float * x = input + ulong(token) * args.n_in;
    const uint nb = args.n_in / 256u;
    const ushort tid = lane / 4;
    const ushort ix = lane % 4;
    const ushort iq = tid / 4;
    const ushort ir = tid % 4;
    const ushort l0 = 8 * ir;
    const ushort q_offset = 32 * iq + l0;
    const ushort y_offset = 64 * iq + l0;
    const uchar hm1 = 1u << (2 * iq);
    const uchar hm2 = hm1 << 1;
    const uchar hm3 = hm1 << 4;
    const uchar hm4 = hm2 << 4;
    device const float * y1 = x + uint(ix) * 256u + y_offset;
    float sum_g = 0.0f;
    float sum_u = 0.0f;
    float yl[16], yh[16];
    for (uint i = ix; i < nb; i += 4) {
        device const float * y2 = y1 + 128;
        const float4 y1a = *(device const float4 *)(y1 + 0);
        const float4 y1b = *(device const float4 *)(y1 + 4);
        const float4 y1c = *(device const float4 *)(y1 + 32);
        const float4 y1d = *(device const float4 *)(y1 + 36);
        const float4 y2a = *(device const float4 *)(y2 + 0);
        const float4 y2b = *(device const float4 *)(y2 + 4);
        const float4 y2c = *(device const float4 *)(y2 + 32);
        const float4 y2d = *(device const float4 *)(y2 + 36);
        float4 sumy = 0.0f;
#pragma clang loop unroll(full)
        for (ushort l = 0; l < 4; ++l) {
            yl[l + 0] = y1a[l]; sumy[0] += y1a[l];
            yl[l + 8] = y1c[l]; sumy[1] += y1c[l];
            yh[l + 0] = y2a[l]; sumy[2] += y2a[l];
            yh[l + 8] = y2c[l]; sumy[3] += y2c[l];
        }
#pragma clang loop unroll(full)
        for (ushort l = 0; l < 4; ++l) {
            yl[l + 4] = y1b[l]; sumy[0] += y1b[l];
            yl[l + 12] = y1d[l]; sumy[1] += y1d[l];
            yh[l + 4] = y2b[l]; sumy[2] += y2b[l];
            yh[l + 12] = y2d[l]; sumy[3] += y2d[l];
        }
        const ulong blk_off = ulong(i) * 176ul;
        sum_g += expert_m5_q5k_split_block(g_row + blk_off, iq, q_offset, l0, hm1, hm2, hm3, hm4, yl, yh, sumy);
        sum_u += expert_m5_q5k_split_block(u_row + blk_off, iq, q_offset, l0, hm1, hm2, hm3, hm4, yl, yh, sumy);
        y1 += 4 * 256;
    }
    const float gv = simd_sum(sum_g);
    const float uv = simd_sum(sum_u);
    if (lane == 0) {
        const float g = min(gv, args.clamp);
        const float u = clamp(uv, -args.clamp, args.clamp);
        output[out_index] = (g / (1.0f + exp(-g))) * u;
    }
}

#define EXPERT_M5_GATE_UP_Q5K(NSG, THR) \
[[max_total_threads_per_threadgroup(THR)]] \
kernel void kernel_expert_native_gate_up_q5_K_m5_t##THR( \
        constant expert_m5_args & args [[buffer(0)]], \
        device const uchar * gate_bank [[buffer(1)]], \
        device const float * input [[buffer(2)]], \
        device const int * ids [[buffer(3)]], \
        device const int * status [[buffer(4)]], \
        device float * output [[buffer(5)]], \
        device const uchar * up_bank [[buffer(6)]], \
        uint3 group [[threadgroup_position_in_grid]], \
        ushort lane [[thread_index_in_simdgroup]], \
        ushort simd [[simdgroup_index_in_threadgroup]]) { \
    expert_m5_gate_up_q5k_body<NSG>(args, gate_bank, input, ids, status, output, up_bank, group, lane, simd); \
}
EXPERT_M5_GATE_UP_Q5K(1, 32)
EXPERT_M5_GATE_UP_Q5K(2, 64)
EXPERT_M5_GATE_UP_Q5K(4, 128)
#undef EXPERT_M5_GATE_UP_Q5K

// ============================================================================
// Lever 7: Exact-order M5 vectorized Q5_K routed down (split_rows2)
// ============================================================================

template <ushort NSG>
inline void expert_m5_down_q5k_rows2_body(
        constant expert_m5_args & args,
        device const uchar * bank,
        device const float * input,
        device const int * ids,
        device const int * status,
        device float * output,
        uint3 group,
        ushort lane,
        ushort simd) {
    const uint channel0 = (group.x * uint(NSG) + uint(simd)) * 2u;
    const uint slot = group.y;
    const uint token = group.z;
    if (channel0 >= args.n_out || slot >= args.top_k) return;
    const ulong selected = ulong(token) * args.top_k + slot;
    const ulong out_index = selected * args.n_out + channel0;
    const bool has_second = channel0 + 1u < args.n_out;
    if (status[token] != 1) {
        if (lane == 0) {
            output[out_index] = 0.0f;
            if (has_second) output[out_index + 1u] = 0.0f;
        }
        return;
    }
    const int expert = ids[selected];
    if (expert < 0 || uint(expert) >= args.experts) {
        if (lane == 0) {
            output[out_index] = 0.0f;
            if (has_second) output[out_index + 1u] = 0.0f;
        }
        return;
    }
    const ushort ixl = lane % 4;
    const bool second = ixl >= 2;
    const ushort ix = second ? ixl - 2 : ixl;
    float part = 0.0f;
    if (!second || has_second) {
        device const uchar * row = bank
            + (ulong(expert) * args.n_out + channel0 + (second ? 1u : 0u)) * args.row_bytes;
        device const float * x = input + selected * args.n_in;
        const uint nb = args.n_in / 256u;
        const ushort tid = lane / 4;
        const ushort iq = tid / 4;
        const ushort ir = tid % 4;
        const ushort l0 = 8 * ir;
        const ushort q_offset = 32 * iq + l0;
        const ushort y_offset = 64 * iq + l0;
        const uchar hm1 = 1u << (2 * iq);
        const uchar hm2 = hm1 << 1;
        const uchar hm3 = hm1 << 4;
        const uchar hm4 = hm2 << 4;
        float yl[16], yh[16];
        device const float * y1 = x + uint(ix) * 256u + y_offset;
        for (uint i = ix; i < nb; i += 4) {
            device const float * y2 = y1 + 128;
            const float4 y1a = *(device const float4 *)(y1 + 0);
            const float4 y1b = *(device const float4 *)(y1 + 4);
            const float4 y1c = *(device const float4 *)(y1 + 32);
            const float4 y1d = *(device const float4 *)(y1 + 36);
            const float4 y2a = *(device const float4 *)(y2 + 0);
            const float4 y2b = *(device const float4 *)(y2 + 4);
            const float4 y2c = *(device const float4 *)(y2 + 32);
            const float4 y2d = *(device const float4 *)(y2 + 36);
            float4 sumy = 0.0f;
#pragma clang loop unroll(full)
            for (ushort l = 0; l < 4; ++l) {
                yl[l + 0] = y1a[l]; sumy[0] += y1a[l];
                yl[l + 8] = y1c[l]; sumy[1] += y1c[l];
                yh[l + 0] = y2a[l]; sumy[2] += y2a[l];
                yh[l + 8] = y2c[l]; sumy[3] += y2c[l];
            }
#pragma clang loop unroll(full)
            for (ushort l = 0; l < 4; ++l) {
                yl[l + 4] = y1b[l]; sumy[0] += y1b[l];
                yl[l + 12] = y1d[l]; sumy[1] += y1d[l];
                yh[l + 4] = y2b[l]; sumy[2] += y2b[l];
                yh[l + 12] = y2d[l]; sumy[3] += y2d[l];
            }
            part += expert_m5_q5k_split_block(
                row + ulong(i) * 176ul, iq, q_offset, l0, hm1, hm2, hm3, hm4, yl, yh, sumy);
            y1 += 4 * 256;
        }
    }
    const float moved = simd_shuffle_xor(part, 2);
    const float first = simd_sum(second ? 0.0f : part);
    const float other = simd_sum(second ? 0.0f : moved);
    if (lane == 0) {
        output[out_index] = first;
        if (has_second) output[out_index + 1u] = other;
    }
}

#define EXPERT_M5_DOWN_Q5K(NSG, THR) \
[[max_total_threads_per_threadgroup(THR)]] \
kernel void kernel_expert_native_q5_K_m5_split_rows2_t##THR( \
        constant expert_m5_args & args [[buffer(0)]], \
        device const uchar * bank [[buffer(1)]], \
        device const float * input [[buffer(2)]], \
        device const int * ids [[buffer(3)]], \
        device const int * status [[buffer(4)]], \
        device float * output [[buffer(5)]], \
        uint3 group [[threadgroup_position_in_grid]], \
        ushort lane [[thread_index_in_simdgroup]], \
        ushort simd [[simdgroup_index_in_threadgroup]]) { \
    expert_m5_down_q5k_rows2_body<NSG>(args, bank, input, ids, status, output, group, lane, simd); \
}
EXPERT_M5_DOWN_Q5K(4, 128)
EXPERT_M5_DOWN_Q5K(2, 64)
#undef EXPERT_M5_DOWN_Q5K
