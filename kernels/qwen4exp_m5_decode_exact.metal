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
// Lever 4: Concurrency-preserving exact-order M5 Q8_0 decode mat-vec & SwiGLU
// ============================================================================

struct q8_m5_exact_args {
    uint n_in;
    uint n_out;
};

template <ushort NSG>
inline void q8_m5_exact_sg1_body(
        constant q8_m5_exact_args & args,
        device const uchar * weight,
        device const float * x,
        device float * y,
        uint tgpig,
        ushort sgitg,
        ushort lane) {
    const uint row = tgpig * uint(NSG) + uint(sgitg);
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

    if (nb == 16u) {
        const uint b0 = uint(ix);
        device const float * xb0 = x + ulong(b0) * 32ul + ulong(il) * 8ul;
        acc0 += q8_m5_dot8_exact(
            rw + ulong(b0) * 34ul, il, *(device const float4 *)(xb0), *(device const float4 *)(xb0 + 4));
        const uint b1 = 8u + uint(ix);
        device const float * xb1 = x + ulong(b1) * 32ul + ulong(il) * 8ul;
        acc1 += q8_m5_dot8_exact(
            rw + ulong(b1) * 34ul, il, *(device const float4 *)(xb1), *(device const float4 *)(xb1 + 4));
        const float s0 = simd_sum(acc0);
        const float s1 = simd_sum(acc1);
        const float total = simd_sum(lane == 0 ? s0 : (lane == 1 ? s1 : 0.0f));
        if (lane == 0) y[row] = total;
        return;
    }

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
    if (lane == 0) y[row] = total;
}

#define Q8_M5_EXACT_SG1(NSG, THR) \
[[max_total_threads_per_threadgroup(THR)]] \
kernel void kernel_mat_vec_q8_0_m5_exact_sg1_t##THR( \
        constant q8_m5_exact_args & args [[buffer(0)]], \
        device const uchar * weight [[buffer(1)]], \
        device const float * x [[buffer(2)]], \
        device float * y [[buffer(3)]], \
        uint tgpig [[threadgroup_position_in_grid]], \
        ushort sgitg [[simdgroup_index_in_threadgroup]], \
        ushort lane [[thread_index_in_simdgroup]]) { \
    q8_m5_exact_sg1_body<NSG>(args, weight, x, y, tgpig, sgitg, lane); \
}
Q8_M5_EXACT_SG1(1, 32)
Q8_M5_EXACT_SG1(2, 64)
Q8_M5_EXACT_SG1(4, 128)
#undef Q8_M5_EXACT_SG1

[[max_total_threads_per_threadgroup(64)]]
kernel void kernel_mat_vec_q8_0_m5_exact_sg1_r2_t64(
        constant q8_m5_exact_args & args [[buffer(0)]],
        device const uchar * weight [[buffer(1)]],
        device const float * x [[buffer(2)]],
        device float * y [[buffer(3)]],
        uint tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (tgpig * 2u + uint(sgitg)) * 2u;
    if (row0 >= args.n_out) return;
    const bool has1 = (row0 + 1u) < args.n_out;

    const uint nb = args.n_in / 32u;
    const ushort ix = lane >> 2;
    const ushort il = lane & 3;
    const ulong row_stride = ulong(nb) * 34ul;
    device const uchar * rw0 = weight + ulong(row0) * row_stride;
    device const uchar * rw1 = has1 ? (rw0 + row_stride) : rw0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0v = 0.0f, b1v = 0.0f, b2v = 0.0f, b3v = 0.0f;

    if (nb == 16u) {
        const uint k0 = uint(ix);
        device const float * xb0 = x + ulong(k0) * 32ul + ulong(il) * 8ul;
        const float4 x00 = *(device const float4 *)(xb0);
        const float4 x01 = *(device const float4 *)(xb0 + 4);
        a0 += q8_m5_dot8_exact(rw0 + ulong(k0) * 34ul, il, x00, x01);
        if (has1) b0v += q8_m5_dot8_exact(rw1 + ulong(k0) * 34ul, il, x00, x01);

        const uint k1 = 8u + uint(ix);
        device const float * xb1 = x + ulong(k1) * 32ul + ulong(il) * 8ul;
        const float4 x10 = *(device const float4 *)(xb1);
        const float4 x11 = *(device const float4 *)(xb1 + 4);
        a1 += q8_m5_dot8_exact(rw0 + ulong(k1) * 34ul, il, x10, x11);
        if (has1) b1v += q8_m5_dot8_exact(rw1 + ulong(k1) * 34ul, il, x10, x11);

        const float sa0 = simd_sum(a0), sa1 = simd_sum(a1);
        const float ta = simd_sum(lane == 0 ? sa0 : (lane == 1 ? sa1 : 0.0f));
        if (lane == 0) y[row0] = ta;
        if (has1) {
            const float sb0 = simd_sum(b0v), sb1 = simd_sum(b1v);
            const float tb = simd_sum(lane == 0 ? sb0 : (lane == 1 ? sb1 : 0.0f));
            if (lane == 0) y[row0 + 1u] = tb;
        }
        return;
    }

    uint base = 0u;
    for (; base + 32u <= nb; base += 32u) {
        const uint k0 = base + uint(ix);
        device const float * xb0 = x + ulong(k0) * 32ul + ulong(il) * 8ul;
        const float4 x00 = *(device const float4 *)(xb0);
        const float4 x01 = *(device const float4 *)(xb0 + 4);
        a0 += q8_m5_dot8_exact(rw0 + ulong(k0) * 34ul, il, x00, x01);
        if (has1) b0v += q8_m5_dot8_exact(rw1 + ulong(k0) * 34ul, il, x00, x01);

        const uint k1 = base + 8u + uint(ix);
        device const float * xb1 = x + ulong(k1) * 32ul + ulong(il) * 8ul;
        const float4 x10 = *(device const float4 *)(xb1);
        const float4 x11 = *(device const float4 *)(xb1 + 4);
        a1 += q8_m5_dot8_exact(rw0 + ulong(k1) * 34ul, il, x10, x11);
        if (has1) b1v += q8_m5_dot8_exact(rw1 + ulong(k1) * 34ul, il, x10, x11);

        const uint k2 = base + 16u + uint(ix);
        device const float * xb2 = x + ulong(k2) * 32ul + ulong(il) * 8ul;
        const float4 x20 = *(device const float4 *)(xb2);
        const float4 x21 = *(device const float4 *)(xb2 + 4);
        a2 += q8_m5_dot8_exact(rw0 + ulong(k2) * 34ul, il, x20, x21);
        if (has1) b2v += q8_m5_dot8_exact(rw1 + ulong(k2) * 34ul, il, x20, x21);

        const uint k3 = base + 24u + uint(ix);
        device const float * xb3 = x + ulong(k3) * 32ul + ulong(il) * 8ul;
        const float4 x30 = *(device const float4 *)(xb3);
        const float4 x31 = *(device const float4 *)(xb3 + 4);
        a3 += q8_m5_dot8_exact(rw0 + ulong(k3) * 34ul, il, x30, x31);
        if (has1) b3v += q8_m5_dot8_exact(rw1 + ulong(k3) * 34ul, il, x30, x31);
    }
    if (base < nb) {
        for (uint s = 0u; s < 4u; ++s) {
            const uint k = base + s * 8u + uint(ix);
            if (k < nb) {
                device const float * xb = x + ulong(k) * 32ul + ulong(il) * 8ul;
                const float4 x0 = *(device const float4 *)(xb);
                const float4 x1 = *(device const float4 *)(xb + 4);
                const float d0 = q8_m5_dot8_exact(rw0 + ulong(k) * 34ul, il, x0, x1);
                const float d1 = has1 ? q8_m5_dot8_exact(rw1 + ulong(k) * 34ul, il, x0, x1) : 0.0f;
                if (s == 0u) { a0 += d0; b0v += d1; }
                else if (s == 1u) { a1 += d0; b1v += d1; }
                else if (s == 2u) { a2 += d0; b2v += d1; }
                else { a3 += d0; b3v += d1; }
            }
        }
    }

    const float sa0 = simd_sum(a0), sa1 = simd_sum(a1), sa2 = simd_sum(a2), sa3 = simd_sum(a3);
    float va = 0.0f;
    if (lane == 0) va = sa0;
    else if (lane == 1) va = sa1;
    else if (lane == 2) va = sa2;
    else if (lane == 3) va = sa3;
    const float ta = simd_sum(va);
    if (lane == 0) y[row0] = ta;
    if (has1) {
        const float sb0 = simd_sum(b0v), sb1 = simd_sum(b1v), sb2 = simd_sum(b2v), sb3 = simd_sum(b3v);
        float vb = 0.0f;
        if (lane == 0) vb = sb0;
        else if (lane == 1) vb = sb1;
        else if (lane == 2) vb = sb2;
        else if (lane == 3) vb = sb3;
        const float tb = simd_sum(vb);
        if (lane == 0) y[row0 + 1u] = tb;
    }
}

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

template <ushort NSG>
inline void q8_m5_shared_swiglu_sg1_body(
        constant q8_m5_exact_args & args,
        device const uchar * gate_weight,
        device const uchar * up_weight,
        device const float * x,
        device float * y,
        uint tgpig,
        ushort sgitg,
        ushort lane) {
    const uint row = tgpig * uint(NSG) + uint(sgitg);
    if (row >= args.n_out) return;

    const uint nb = args.n_in / 32u;
    const ushort ix = lane >> 2;
    const ushort il = lane & 3;
    const ulong row_stride = ulong(nb) * 34ul;
    device const uchar * gw = gate_weight + ulong(row) * row_stride;
    device const uchar * uw = up_weight + ulong(row) * row_stride;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    uint base = 0u;
    for (; base + 32u <= nb; base += 32u) {
        const uint b0 = base + uint(ix);
        device const float * xb0 = x + ulong(b0) * 32ul + ulong(il) * 8ul;
        const float4 x00 = *(device const float4 *)(xb0);
        const float4 x01 = *(device const float4 *)(xb0 + 4);
        g0 += q8_m5_dot8_exact(gw + ulong(b0) * 34ul, il, x00, x01);
        u0 += q8_m5_dot8_exact(uw + ulong(b0) * 34ul, il, x00, x01);

        const uint b1 = base + 8u + uint(ix);
        device const float * xb1 = x + ulong(b1) * 32ul + ulong(il) * 8ul;
        const float4 x10 = *(device const float4 *)(xb1);
        const float4 x11 = *(device const float4 *)(xb1 + 4);
        g1 += q8_m5_dot8_exact(gw + ulong(b1) * 34ul, il, x10, x11);
        u1 += q8_m5_dot8_exact(uw + ulong(b1) * 34ul, il, x10, x11);

        const uint b2 = base + 16u + uint(ix);
        device const float * xb2 = x + ulong(b2) * 32ul + ulong(il) * 8ul;
        const float4 x20 = *(device const float4 *)(xb2);
        const float4 x21 = *(device const float4 *)(xb2 + 4);
        g2 += q8_m5_dot8_exact(gw + ulong(b2) * 34ul, il, x20, x21);
        u2 += q8_m5_dot8_exact(uw + ulong(b2) * 34ul, il, x20, x21);

        const uint b3 = base + 24u + uint(ix);
        device const float * xb3 = x + ulong(b3) * 32ul + ulong(il) * 8ul;
        const float4 x30 = *(device const float4 *)(xb3);
        const float4 x31 = *(device const float4 *)(xb3 + 4);
        g3 += q8_m5_dot8_exact(gw + ulong(b3) * 34ul, il, x30, x31);
        u3 += q8_m5_dot8_exact(uw + ulong(b3) * 34ul, il, x30, x31);
    }
    if (base < nb) {
        for (uint s = 0u; s < 4u; ++s) {
            const uint k = base + s * 8u + uint(ix);
            if (k < nb) {
                device const float * xb = x + ulong(k) * 32ul + ulong(il) * 8ul;
                const float4 x0 = *(device const float4 *)(xb);
                const float4 x1 = *(device const float4 *)(xb + 4);
                const float dg = q8_m5_dot8_exact(gw + ulong(k) * 34ul, il, x0, x1);
                const float du = q8_m5_dot8_exact(uw + ulong(k) * 34ul, il, x0, x1);
                if (s == 0u) { g0 += dg; u0 += du; }
                else if (s == 1u) { g1 += dg; u1 += du; }
                else if (s == 2u) { g2 += dg; u2 += du; }
                else { g3 += dg; u3 += du; }
            }
        }
    }

    const float sg0 = simd_sum(g0), sg1 = simd_sum(g1), sg2 = simd_sum(g2), sg3 = simd_sum(g3);
    const float su0 = simd_sum(u0), su1 = simd_sum(u1), su2 = simd_sum(u2), su3 = simd_sum(u3);
    float vg = 0.0f, vu = 0.0f;
    if (lane == 0) { vg = sg0; vu = su0; }
    else if (lane == 1) { vg = sg1; vu = su1; }
    else if (lane == 2) { vg = sg2; vu = su2; }
    else if (lane == 3) { vg = sg3; vu = su3; }
    const float gate_total = simd_sum(vg);
    const float up_total = simd_sum(vu);
    if (lane == 0) {
        y[row] = gate_total / (1.0f + exp(-gate_total)) * up_total;
    }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void kernel_shared_swiglu_q8_0_m5_exact_sg1_t32(
        constant q8_m5_exact_args & args [[buffer(0)]],
        device const uchar * gate_weight [[buffer(1)]],
        device const uchar * up_weight [[buffer(2)]],
        device const float * x [[buffer(3)]],
        device float * y [[buffer(4)]],
        uint tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    q8_m5_shared_swiglu_sg1_body<1>(args, gate_weight, up_weight, x, y, tgpig, sgitg, lane);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void kernel_shared_swiglu_q8_0_m5_exact_sg1_t64(
        constant q8_m5_exact_args & args [[buffer(0)]],
        device const uchar * gate_weight [[buffer(1)]],
        device const uchar * up_weight [[buffer(2)]],
        device const float * x [[buffer(3)]],
        device float * y [[buffer(4)]],
        uint tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    q8_m5_shared_swiglu_sg1_body<2>(args, gate_weight, up_weight, x, y, tgpig, sgitg, lane);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void kernel_shared_swiglu_q8_0_m5_exact_nr1_nsg4(
        constant q8_m5_exact_args & args [[buffer(0)]],
        device const uchar * gate_weight [[buffer(1)]],
        device const uchar * up_weight [[buffer(2)]],
        device const float * x [[buffer(3)]],
        device float * y [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if (row >= args.n_out) return;
    threadgroup float partial_g[4];
    threadgroup float partial_u[4];
    const uint nb = args.n_in / 32u;
    const ushort ix = lane >> 2;
    const ushort il = lane & 3;
    const uint ib0 = uint(sg) * 8u + uint(ix);
    const ulong row_stride = ulong(nb) * 34ul;
    device const uchar * gw = gate_weight + ulong(row) * row_stride;
    device const uchar * uw = up_weight + ulong(row) * row_stride;
    device const float * xb = x + ulong(ib0) * 32ul + ulong(il) * 8ul;
    float sumg = 0.0f;
    float sumu = 0.0f;
    for (uint ib = ib0; ib < nb; ib += 32u) {
        const float4 x0 = *(device const float4 *)(xb);
        const float4 x1 = *(device const float4 *)(xb + 4);
        sumg += q8_m5_dot8_exact(gw + ulong(ib) * 34ul, il, x0, x1);
        sumu += q8_m5_dot8_exact(uw + ulong(ib) * 34ul, il, x0, x1);
        xb += 1024ul;
    }
    const float sg_sum = simd_sum(sumg);
    const float su_sum = simd_sum(sumu);
    if (lane == 0) {
        partial_g[sg] = sg_sum;
        partial_u[sg] = su_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float gate_total = simd_sum(lane < 4 ? partial_g[lane] : 0.0f);
        const float up_total = simd_sum(lane < 4 ? partial_u[lane] : 0.0f);
        if (lane == 0) {
            y[row] = gate_total / (1.0f + exp(-gate_total)) * up_total;
        }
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
