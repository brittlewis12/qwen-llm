// Exact-order M5 (80-core / tensor-tier) Qwen4 singleton decode kernels.
// Preserves incumbent per-row F32 dot and SIMD reduction order (bitwise equal).
#include <metal_stdlib>
using namespace metal;

struct q8_m5_args {
    uint n_in;
    uint n_out;
};

struct q8_m5_x2_args {
    uint n_in;
    uint n0;
    uint n1;
};

struct q8_m5_x3_args {
    uint n_in;
    uint n0;
    uint n1;
    uint n2;
};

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

inline void q8_m5_row_exact(
        device const uchar * rw,
        device const float * x,
        device float * y_out,
        uint nb,
        ushort lane) {
    const ushort ix = lane / 4;
    const ushort il = lane % 4;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    if (nb == 16u) {
        const uint ib0 = ix;
        const uint ib1 = 8u + ix;
        const float4 x0a = *(device const float4 *)(x + ulong(ib0) * 32ul + ulong(il) * 8ul);
        const float4 x0b = *(device const float4 *)(x + ulong(ib0) * 32ul + ulong(il) * 8ul + 4ul);
        const float4 x1a = *(device const float4 *)(x + ulong(ib1) * 32ul + ulong(il) * 8ul);
        const float4 x1b = *(device const float4 *)(x + ulong(ib1) * 32ul + ulong(il) * 8ul + 4ul);
        s0 += q8_m5_dot8_exact(rw + ulong(ib0) * 34ul, il, x0a, x0b);
        s1 += q8_m5_dot8_exact(rw + ulong(ib1) * 34ul, il, x1a, x1b);
    } else {
        for (uint base = 0; base < nb; base += 32u) {
            const uint ib0 = base + ix;
            const uint ib1 = base + 8u + ix;
            const uint ib2 = base + 16u + ix;
            const uint ib3 = base + 24u + ix;
            if (ib0 < nb) {
                const float4 xa = *(device const float4 *)(x + ulong(ib0) * 32ul + ulong(il) * 8ul);
                const float4 xb = *(device const float4 *)(x + ulong(ib0) * 32ul + ulong(il) * 8ul + 4ul);
                s0 += q8_m5_dot8_exact(rw + ulong(ib0) * 34ul, il, xa, xb);
            }
            if (ib1 < nb) {
                const float4 xa = *(device const float4 *)(x + ulong(ib1) * 32ul + ulong(il) * 8ul);
                const float4 xb = *(device const float4 *)(x + ulong(ib1) * 32ul + ulong(il) * 8ul + 4ul);
                s1 += q8_m5_dot8_exact(rw + ulong(ib1) * 34ul, il, xa, xb);
            }
            if (ib2 < nb) {
                const float4 xa = *(device const float4 *)(x + ulong(ib2) * 32ul + ulong(il) * 8ul);
                const float4 xb = *(device const float4 *)(x + ulong(ib2) * 32ul + ulong(il) * 8ul + 4ul);
                s2 += q8_m5_dot8_exact(rw + ulong(ib2) * 34ul, il, xa, xb);
            }
            if (ib3 < nb) {
                const float4 xa = *(device const float4 *)(x + ulong(ib3) * 32ul + ulong(il) * 8ul);
                const float4 xb = *(device const float4 *)(x + ulong(ib3) * 32ul + ulong(il) * 8ul + 4ul);
                s3 += q8_m5_dot8_exact(rw + ulong(ib3) * 34ul, il, xa, xb);
            }
        }
    }
    const float p0 = simd_sum(s0);
    const float p1 = simd_sum(s1);
    const float p2 = (nb > 16u) ? simd_sum(s2) : 0.0f;
    const float p3 = (nb > 24u) ? simd_sum(s3) : 0.0f;
    const float v = (lane == 0) ? p0 : ((lane == 1) ? p1 : ((lane == 2) ? p2 : ((lane == 3) ? p3 : 0.0f)));
    const float total = simd_sum(v);
    if (lane == 0) {
        *y_out = total;
    }
}

// Zero-barrier exact 4-stripe Q8_0 mat-vec: 1 SIMDgroup per row, 4 SIMDgroups
// (128 threads) per threadgroup, vectorized packed_ushort4/float4 loads.
[[max_total_threads_per_threadgroup(128)]]
kernel void kernel_mat_vec_q8_0_m5_sg1_r1_t128(
        constant q8_m5_args & args [[buffer(0)]],
        device const uchar * weight [[buffer(1)]],
        device const float * x [[buffer(2)]],
        device float * y [[buffer(3)]],
        uint tg [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tg * 4u + uint(sg);
    if (row >= args.n_out) return;
    const uint nb = args.n_in / 32u;
    q8_m5_row_exact(weight + ulong(row) * ulong(nb) * 34ul, x, y + row, nb, lane);
}

// Fused two-output Q8_0 mat-vec sharing x (GDN qkv + gate) in one dispatch.
[[max_total_threads_per_threadgroup(128)]]
kernel void kernel_mat_vec_q8_0_m5_sg1_x2_t128(
        constant q8_m5_x2_args & args [[buffer(0)]],
        device const uchar * w0 [[buffer(1)]],
        device const uchar * w1 [[buffer(2)]],
        device const float * x [[buffer(3)]],
        device float * y0 [[buffer(4)]],
        device float * y1 [[buffer(5)]],
        uint tg [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint grow = tg * 4u + uint(sg);
    if (grow >= args.n0 + args.n1) return;
    const bool m1 = grow >= args.n0;
    const uint row = m1 ? (grow - args.n0) : grow;
    device const uchar * w = m1 ? w1 : w0;
    device float * y = m1 ? y1 : y0;
    const uint nb = args.n_in / 32u;
    q8_m5_row_exact(w + ulong(row) * ulong(nb) * 34ul, x, y + row, nb, lane);
}

// Fused three-output Q8_0 mat-vec sharing x (QSA q + k + v) in one dispatch.
[[max_total_threads_per_threadgroup(128)]]
kernel void kernel_mat_vec_q8_0_m5_sg1_x3_t128(
        constant q8_m5_x3_args & args [[buffer(0)]],
        device const uchar * w0 [[buffer(1)]],
        device const uchar * w1 [[buffer(2)]],
        device const uchar * w2 [[buffer(3)]],
        device const float * x [[buffer(4)]],
        device float * y0 [[buffer(5)]],
        device float * y1 [[buffer(6)]],
        device float * y2 [[buffer(7)]],
        uint tg [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint grow = tg * 4u + uint(sg);
    if (grow >= args.n0 + args.n1 + args.n2) return;
    const uint m = grow < args.n0 ? 0u : (grow < args.n0 + args.n1 ? 1u : 2u);
    const uint row = grow - (m == 0u ? 0u : (m == 1u ? args.n0 : args.n0 + args.n1));
    device const uchar * w = m == 0u ? w0 : (m == 1u ? w1 : w2);
    device float * y = m == 0u ? y0 : (m == 1u ? y1 : y2);
    const uint nb = args.n_in / 32u;
    q8_m5_row_exact(w + ulong(row) * ulong(nb) * 34ul, x, y + row, nb, lane);
}

// Zero-barrier exact 4-stripe shared SwiGLU Q8_0 (1 SIMDgroup/row, 4 SGs/TG).
[[max_total_threads_per_threadgroup(128)]]
kernel void kernel_shared_swiglu_q8_0_m5_sg1_t128(
        constant q8_m5_args & args [[buffer(0)]],
        device const uchar * gate_weight [[buffer(1)]],
        device const uchar * up_weight [[buffer(2)]],
        device const float * x [[buffer(3)]],
        device float * y [[buffer(4)]],
        uint tg [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tg * 4u + uint(sg);
    if (row >= args.n_out) return;
    const uint nb = args.n_in / 32u;
    const ushort ix = lane / 4;
    const ushort il = lane % 4;
    const ulong row_stride = ulong(nb) * 34ul;
    device const uchar * gr = gate_weight + ulong(row) * row_stride;
    device const uchar * ur = up_weight + ulong(row) * row_stride;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    for (uint base = 0; base < nb; base += 32u) {
        const uint ib0 = base + ix;
        const uint ib1 = base + 8u + ix;
        const uint ib2 = base + 16u + ix;
        const uint ib3 = base + 24u + ix;
        if (ib0 < nb) {
            const float4 xa = *(device const float4 *)(x + ulong(ib0) * 32ul + ulong(il) * 8ul);
            const float4 xb = *(device const float4 *)(x + ulong(ib0) * 32ul + ulong(il) * 8ul + 4ul);
            g0 += q8_m5_dot8_exact(gr + ulong(ib0) * 34ul, il, xa, xb);
            u0 += q8_m5_dot8_exact(ur + ulong(ib0) * 34ul, il, xa, xb);
        }
        if (ib1 < nb) {
            const float4 xa = *(device const float4 *)(x + ulong(ib1) * 32ul + ulong(il) * 8ul);
            const float4 xb = *(device const float4 *)(x + ulong(ib1) * 32ul + ulong(il) * 8ul + 4ul);
            g1 += q8_m5_dot8_exact(gr + ulong(ib1) * 34ul, il, xa, xb);
            u1 += q8_m5_dot8_exact(ur + ulong(ib1) * 34ul, il, xa, xb);
        }
        if (ib2 < nb) {
            const float4 xa = *(device const float4 *)(x + ulong(ib2) * 32ul + ulong(il) * 8ul);
            const float4 xb = *(device const float4 *)(x + ulong(ib2) * 32ul + ulong(il) * 8ul + 4ul);
            g2 += q8_m5_dot8_exact(gr + ulong(ib2) * 34ul, il, xa, xb);
            u2 += q8_m5_dot8_exact(ur + ulong(ib2) * 34ul, il, xa, xb);
        }
        if (ib3 < nb) {
            const float4 xa = *(device const float4 *)(x + ulong(ib3) * 32ul + ulong(il) * 8ul);
            const float4 xb = *(device const float4 *)(x + ulong(ib3) * 32ul + ulong(il) * 8ul + 4ul);
            g3 += q8_m5_dot8_exact(gr + ulong(ib3) * 34ul, il, xa, xb);
            u3 += q8_m5_dot8_exact(ur + ulong(ib3) * 34ul, il, xa, xb);
        }
    }
    const float gp0 = simd_sum(g0), gp1 = simd_sum(g1);
    const float gp2 = (nb > 16u) ? simd_sum(g2) : 0.0f;
    const float gp3 = (nb > 24u) ? simd_sum(g3) : 0.0f;
    const float up0 = simd_sum(u0), up1 = simd_sum(u1);
    const float up2 = (nb > 16u) ? simd_sum(u2) : 0.0f;
    const float up3 = (nb > 24u) ? simd_sum(u3) : 0.0f;
    const float gtot = simd_sum((lane == 0) ? gp0 : ((lane == 1) ? gp1 : ((lane == 2) ? gp2 : ((lane == 3) ? gp3 : 0.0f))));
    const float utot = simd_sum((lane == 0) ? up0 : ((lane == 1) ? up1 : ((lane == 2) ? up2 : ((lane == 3) ? up3 : 0.0f))));
    if (lane == 0) {
        y[row] = gtot / (1.0f + exp(-gtot)) * utot;
    }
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
