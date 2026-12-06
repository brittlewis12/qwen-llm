// Q8_0 mat-vec.
//
// Block layout (block_q8_0, 34 bytes / 32 elements):
//   half  d                  (super-block scale)
//   int8  qs[32]             (signed 8-bit quants)
//
// Element value:
//   x[k] = d * (float)qs[k]
//
// Q8_0 is the simplest K-quant variant: one scale per 32-element block,
// no min/dmin, no scale packing, no high-bit path. Dramatically simpler
// than Q4_K/Q5_K/Q6_K.
//
// The default host path uses the `_lcpp` kernel below: NR0=2 / NSG=4,
// four simdgroups cooperate over K stripes, and each lane handles 8 quants
// per visited block. The original one-row-per-simdgroup kernel is kept as
// a rollback path via `QWEN_MATVEC_Q8_0_LCPP=0`.

#include <metal_stdlib>
using namespace metal;

constant constexpr int  QK8_0      = 32;
constant constexpr int  Q8_0_BYTES = 34;  // sizeof(half) + 32 int8

struct mat_vec_q8_0_args {
    uint n_in;
    uint n_out;
};

struct ds4_shared_swiglu_q8_0_args {
    uint n_in;
    uint n_out;
    float clamp;
};

#define NR0_Q80 1
#define NSG_Q80 2
#define NQ_Q80 8       // quants per thread per super-block iter

#define NR0_Q80_LCPP 2
#define NSG_Q80_LCPP 4

kernel void kernel_mat_vec_q8_0_f32(
        constant mat_vec_q8_0_args & args   [[buffer(0)]],
        device const uchar         * weight [[buffer(1)]],
        device const float         * x      [[buffer(2)]],
        device       float         * y      [[buffer(3)]],
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr ushort NQ = NQ_Q80;
    // 32 lanes / 8 quants-per-lane = 4 lane-groups per K-step.
    // Each lane-group covers NQ=8 quants of the row's super-block.
    const ushort ig             = tiisg / NQ;       // lane-group index in [0, 4)
    const ushort il             = tiisg % NQ;       // intra-group lane in [0, 8)

    // Number of super-blocks per row (Q8_0 has QK8_0=32 elements/block).
    const uint nb = args.n_in / QK8_0;
    const uint first_row = (tgpig * NSG_Q80 + sgitg) * NR0_Q80;
    if (first_row >= args.n_out) return;

    // Pointer to the start of this row's first super-block.
    const ulong row_stride_bytes = (ulong)nb * Q8_0_BYTES;
    device const uchar * row_blk = weight + (ulong)first_row * row_stride_bytes;

    float sumf = 0.0f;

    // Each lane-group covers NQ=8 quants out of each super-block's 32.
    // Lane-group `ig` reads quants [ig*NQ .. ig*NQ + NQ).
    for (uint ib = 0; ib < nb; ++ib) {
        device const uchar * blk = row_blk + (ulong)ib * Q8_0_BYTES;
        device const half  * dh  = (device const half *)blk;
        device const int8_t* qs  = (device const int8_t *)(blk + 2);

        // Each lane reads one quant out of the lane-group's 8.
        const short qi = ig * NQ + il;
        const float xv = x[ib * QK8_0 + qi];
        const float qv = (float)qs[qi];
        sumf += xv * qv * (float)dh[0];
    }

    const float tot = simd_sum(sumf);
    if (tiisg == 0 && first_row < args.n_out) {
        y[first_row] = tot;
    }
}

kernel void kernel_mat_vec_q8_0_f32_lcpp(
        constant mat_vec_q8_0_args & args   [[buffer(0)]],
        device const uchar         * weight [[buffer(1)]],
        device const float         * x      [[buffer(2)]],
        device       float         * y      [[buffer(3)]],
        threadgroup  float         * shmem  [[threadgroup(0)]],
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr ushort NW = 32;
    constexpr ushort NQ = NQ_Q80;
    constexpr ushort NR0 = NR0_Q80_LCPP;
    constexpr ushort NSG = NSG_Q80_LCPP;

    const uint nb = args.n_in / QK8_0;
    const uint first_row = tgpig * NR0;
    if (first_row >= args.n_out) return;

    const ushort ix = tiisg / (NW / NQ);
    const ushort il = tiisg % (NW / NQ);
    const uint ib0 = sgitg * NQ + ix;

    const ulong row_stride_bytes = (ulong)nb * Q8_0_BYTES;
    device const uchar * row0 = weight + (ulong)first_row * row_stride_bytes;
    device const float * xb = x + (ulong)ib0 * QK8_0 + (ulong)il * NQ;

    float sumf[NR0] = {0.0f, 0.0f};
    float xv[NQ];

    for (uint ib = ib0; ib < nb; ib += NSG * NQ) {
        for (ushort i = 0; i < NQ; ++i) {
            xv[i] = xb[i];
        }

        for (ushort row = 0; row < NR0; ++row) {
            if (first_row + row >= args.n_out) break;
            device const uchar * blk = row0
                + (ulong)row * row_stride_bytes
                + (ulong)ib * Q8_0_BYTES;
            device const half   * dh = (device const half *)blk;
            device const int8_t * qs = (device const int8_t *)(blk + 2) + il * NQ;

            float sumq = 0.0f;
            for (ushort i = 0; i < NQ; ++i) {
                sumq += (float)qs[i] * xv[i];
            }
            sumf[row] += sumq * (float)dh[0];
        }

        xb += (ulong)NSG * NQ * QK8_0;
    }

    for (ushort row = 0; row < NR0; ++row) {
        threadgroup float * row_shmem = shmem + NW * row;
        if (sgitg == 0) {
            row_shmem[tiisg] = 0.0f;
        }
        sumf[row] = simd_sum(sumf[row]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ushort row = 0; row < NR0; ++row) {
        threadgroup float * row_shmem = shmem + NW * row;
        if (tiisg == 0) {
            row_shmem[sgitg] = sumf[row];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ushort row = 0; row < NR0 && first_row + row < args.n_out; ++row) {
        threadgroup float * row_shmem = shmem + NW * row;
        const float total = simd_sum(row_shmem[tiisg]);
        if (tiisg == 0 && sgitg == 0) {
            y[first_row + row] = total;
        }
    }
}

// Singleton LCPP arithmetic with more rows per logical group. The original
// K stripe is eight Q8 blocks per SIMDgroup, four SIMDgroups per K step.
// For <=8 or <=16 blocks, the unused stripe(s) are exactly +0, so independent
// output row groups can occupy those SIMDgroups. For long K keep all four
// original stripes. Each row still has its original lane-local dot and both
// original 32-lane sums (the absent stripe lanes explicitly supply +0).
template <ushort NR, ushort G>
inline void q8_lcpp_exact_tile(
        constant mat_vec_q8_0_args & args,
        device const uchar * weight,
        device const float * x,
        device float * y,
        threadgroup float * partials,
        uint tg, ushort sg, ushort lane) {
    constexpr ushort NQ = NQ_Q80;
    const uint nb = args.n_in / QK8_0;
    const ushort stripe = sg % G;
    const ushort row_group = sg / G;
    const uint first_row = (tg * (4 / G) + row_group) * NR;
    const ushort ix = lane / 4;
    const ushort il = lane % 4;
    const uint ib0 = stripe * NQ + ix;
    const ulong row_stride = ulong(nb) * Q8_0_BYTES;
    float sumf[NR] = {};
    if (first_row < args.n_out) {
        device const uchar * row0 = weight + ulong(first_row) * row_stride;
        device const float * xb = x + ulong(ib0) * QK8_0 + ulong(il) * NQ;
        for (uint ib = ib0; ib < nb; ib += 4 * NQ) {
            float xv[NQ];
            for (ushort i = 0; i < NQ; ++i) xv[i] = xb[i];
            for (ushort row = 0; row < NR; ++row) {
                if (first_row + row >= args.n_out) break;
                device const uchar * blk = row0 + ulong(row) * row_stride + ulong(ib) * Q8_0_BYTES;
                device const half * dh = (device const half *)blk;
                device const int8_t * qs = (device const int8_t *)(blk + 2) + il * NQ;
                float sumq = 0.0f;
                for (ushort i = 0; i < NQ; ++i) sumq += (float)qs[i] * xv[i];
                sumf[row] += sumq * (float)dh[0];
            }
            xb += ulong(4 * NQ * QK8_0);
        }
    }
    for (ushort row = 0; row < NR; ++row) sumf[row] = simd_sum(sumf[row]);
    if (G == 1) {
        for (ushort row = 0; row < NR; ++row) {
            const float total = simd_sum(lane == 0 ? sumf[row] : 0.0f);
            if (lane == 0 && first_row + row < args.n_out) y[first_row + row] = total;
        }
    } else {
        if (lane == 0) {
            for (ushort row = 0; row < NR; ++row) partials[sg * NR + row] = sumf[row];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort row = 0; row < NR; ++row) {
            const float v = lane < G ? partials[(row_group * G + lane) * NR + row] : 0.0f;
            const float total = simd_sum(v);
            if (lane == 0 && stripe == 0 && first_row + row < args.n_out) y[first_row + row] = total;
        }
    }
}

#define Q8_EXACT_TILE(NR, G) \
kernel void kernel_mat_vec_q8_0_exact_r##NR##_g##G( \
        constant mat_vec_q8_0_args & args [[buffer(0)]], \
        device const uchar * weight [[buffer(1)]], \
        device const float * x [[buffer(2)]], \
        device float * y [[buffer(3)]], \
        threadgroup float * partials [[threadgroup(0)]], \
        uint tg [[threadgroup_position_in_grid]], \
        ushort sg [[simdgroup_index_in_threadgroup]], \
        ushort lane [[thread_index_in_simdgroup]]) { \
    q8_lcpp_exact_tile<NR, G>(args, weight, x, y, partials, tg, sg, lane); \
}
Q8_EXACT_TILE(4, 1)
Q8_EXACT_TILE(4, 2)
Q8_EXACT_TILE(4, 4)
#undef Q8_EXACT_TILE

// Qwen4 singleton projection packet. Matrix selection is uniform per TG;
/// the large projections keep the qualified R4 tile, small K/V keep R2.
kernel void kernel_qwen4exp_q8_projection_packet(
        constant mat_vec_q8_0_args * args [[buffer(0)]],
        device const uchar * w0 [[buffer(1)]],
        device const uchar * w1 [[buffer(2)]],
        device const uchar * w2 [[buffer(3)]],
        device const float * x [[buffer(4)]],
        device float * y0 [[buffer(5)]],
        device float * y1 [[buffer(6)]],
        device float * y2 [[buffer(7)]],
        threadgroup float * partials [[threadgroup(0)]],
        uint tg [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint groups0 = args[0].n_out / 4;
    const uint groups1 = args[1].n_out / (args[1].n_out >= 4096 ? 4 : 2);
    if (tg < groups0) {
        q8_lcpp_exact_tile<4,4>(args[0],w0,x,y0,partials,tg,sg,lane);
    } else if (tg < groups0+groups1) {
        if (args[1].n_out >= 4096) {
            q8_lcpp_exact_tile<4,4>(args[1],w1,x,y1,partials,tg-groups0,sg,lane);
        } else {
            q8_lcpp_exact_tile<2,4>(args[1],w1,x,y1,partials,tg-groups0,sg,lane);
        }
    } else {
        q8_lcpp_exact_tile<2,4>(args[2],w2,x,y2,partials,tg-groups0-groups1,sg,lane);
    }
}

struct mat_vec_q8_x3_args { uint n_in; uint n0; uint n1; uint n2; };
// Matrix selection is uniform within each two-row threadgroup. Everything
// after selecting the native weight/output pointers matches the singleton
// LCPP body above, including its split-K and SIMD reductions.
kernel void kernel_mat_vec_q8_0_f32_lcpp_x3(
        constant mat_vec_q8_x3_args & args [[buffer(0)]],
        device const uchar * w0 [[buffer(1)]],
        device const uchar * w1 [[buffer(2)]],
        device const uchar * w2 [[buffer(3)]],
        device const float * x [[buffer(4)]],
        device float * y0 [[buffer(5)]],
        device float * y1 [[buffer(6)]],
        device float * y2 [[buffer(7)]],
        threadgroup float * shmem [[threadgroup(0)]],
        uint tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr ushort NW = 32;
    constexpr ushort NQ = NQ_Q80;
    constexpr ushort NR0 = NR0_Q80_LCPP;
    constexpr ushort NSG = NSG_Q80_LCPP;

    const uint nb = args.n_in / QK8_0;
    const uint global_row = tgpig * NR0;
    if (global_row >= args.n0 + args.n1 + args.n2) return;
    const uint matrix = global_row < args.n0 ? 0u : (global_row < args.n0 + args.n1 ? 1u : 2u);
    const uint first_row = global_row - (matrix == 0u ? 0u : (matrix == 1u ? args.n0 : args.n0 + args.n1));
    const uint n_out = matrix == 0u ? args.n0 : (matrix == 1u ? args.n1 : args.n2);
    device const uchar * weight = matrix == 0u ? w0 : (matrix == 1u ? w1 : w2);
    device float * y = matrix == 0u ? y0 : (matrix == 1u ? y1 : y2);
    if (first_row >= n_out) return;

    const ushort ix = tiisg / (NW / NQ);
    const ushort il = tiisg % (NW / NQ);
    const uint ib0 = sgitg * NQ + ix;

    const ulong row_stride_bytes = (ulong)nb * Q8_0_BYTES;
    device const uchar * row0 = weight + (ulong)first_row * row_stride_bytes;
    device const float * xb = x + (ulong)ib0 * QK8_0 + (ulong)il * NQ;

    float sumf[NR0] = {0.0f, 0.0f};
    float xv[NQ];

    for (uint ib = ib0; ib < nb; ib += NSG * NQ) {
        for (ushort i = 0; i < NQ; ++i) {
            xv[i] = xb[i];
        }

        for (ushort row = 0; row < NR0; ++row) {
            if (first_row + row >= n_out) break;
            device const uchar * blk = row0
                + (ulong)row * row_stride_bytes
                + (ulong)ib * Q8_0_BYTES;
            device const half   * dh = (device const half *)blk;
            device const int8_t * qs = (device const int8_t *)(blk + 2) + il * NQ;

            float sumq = 0.0f;
            for (ushort i = 0; i < NQ; ++i) {
                sumq += (float)qs[i] * xv[i];
            }
            sumf[row] += sumq * (float)dh[0];
        }

        xb += (ulong)NSG * NQ * QK8_0;
    }

    for (ushort row = 0; row < NR0; ++row) {
        threadgroup float * row_shmem = shmem + NW * row;
        if (sgitg == 0) {
            row_shmem[tiisg] = 0.0f;
        }
        sumf[row] = simd_sum(sumf[row]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ushort row = 0; row < NR0; ++row) {
        threadgroup float * row_shmem = shmem + NW * row;
        if (tiisg == 0) {
            row_shmem[sgitg] = sumf[row];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ushort row = 0; row < NR0 && first_row + row < n_out; ++row) {
        threadgroup float * row_shmem = shmem + NW * row;
        const float total = simd_sum(row_shmem[tiisg]);
        if (tiisg == 0 && sgitg == 0) {
            y[first_row + row] = total;
        }
    }
}

// Activation VJP for a frozen Q8_0 linear map. Weight rows are output
// features, while each simdgroup owns one 32-wide input block and one
// cotangent row:
//
//   grad_input[q, i] = sum_o weight[o, i] * grad_output[q, o]
//
// No gradient through the quantizer or weight storage is implied.
kernel void kernel_frozen_linear_q8_0_vjp_f32(
        constant mat_vec_q8_0_args & args       [[buffer(0)]],
        device const uchar         * weight     [[buffer(1)]],
        device const float         * grad_output[[buffer(2)]],
        device       float         * grad_input [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr ushort NSG = 8;

    const uint nb = args.n_in / QK8_0;
    const uint ib = tgpig.x * NSG + sgitg;
    if (ib >= nb) return;

    const uint query = tgpig.z;
    const ulong row_stride_bytes = (ulong)nb * Q8_0_BYTES;
    float sumf = 0.0f;

    for (uint row = 0; row < args.n_out; ++row) {
        device const uchar * blk = weight
            + (ulong)row * row_stride_bytes
            + (ulong)ib * Q8_0_BYTES;
        device const int8_t * qs = (device const int8_t *)(blk + 2);

        float factor = 0.0f;
        if (tiisg == 0) {
            device const half * dh = (device const half *)blk;
            factor = (float)dh[0]
                * grad_output[(ulong)query * args.n_out + row];
        }
        factor = simd_broadcast_first(factor);
        sumf += (float)qs[tiisg] * factor;
    }

    grad_input[(ulong)query * args.n_in + (ulong)ib * QK8_0 + tiisg] = sumf;
}

// Banked matrix VJP. Four SIMDgroups retain query parallelism while sharing one
// dequantized 16-input by 64-output weight tile through threadgroup memory.
[[max_total_threads_per_threadgroup(128)]]
kernel void kernel_frozen_linear_q8_0_vjp_r2c16k64_f32(
        constant mat_vec_q8_0_args & args        [[buffer(0)]],
        device const uchar         * weight      [[buffer(1)]],
        device const float         * grad_output [[buffer(2)]],
        device       float         * grad_input  [[buffer(3)]],
        threadgroup  float         * shmem       [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint input0 = tgpig.y * 16u;
    const uint query0 = tgpig.x * 128u + (uint)sgitg * 32u;
    const uint blocks_per_row = args.n_in / QK8_0;
    const ulong row_stride_bytes = (ulong)blocks_per_row * Q8_0_BYTES;
    const uint block_index = input0 / QK8_0;
    const uint quant_offset = input0 % QK8_0;

    simdgroup_float8x8 acc[2][4];
    for (short input_tile = 0; input_tile < 2; ++input_tile) {
        for (short query_tile = 0; query_tile < 4; ++query_tile) {
            acc[input_tile][query_tile] =
                make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    for (uint output0 = 0; output0 < args.n_out; output0 += 64u) {
        if (tiitg < 64u) {
            device const uchar * block = weight
                + (ulong)(output0 + (uint)tiitg) * row_stride_bytes
                + (ulong)block_index * Q8_0_BYTES;
            const float scale = (float)((device const half *)block)[0];
            device const int8_t * quants =
                (device const int8_t *)(block + 2) + quant_offset;
            for (short input = 0; input < 16; ++input) {
                shmem[(uint)input * 64u + (uint)tiitg] =
                    scale * (float)quants[input];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short output_tile = 0; output_tile < 8; ++output_tile) {
            simdgroup_float8x8 cotangent[4];
            for (short query_tile = 0; query_tile < 4; ++query_tile) {
                simdgroup_load(
                    cotangent[query_tile],
                    grad_output
                        + (ulong)(query0 + (uint)query_tile * 8u) * args.n_out
                        + output0 + (uint)output_tile * 8u,
                    args.n_out,
                    ulong2(0, 0),
                    true);
            }
            for (short input_tile = 0; input_tile < 2; ++input_tile) {
                simdgroup_float8x8 weight_tile;
                simdgroup_load(
                    weight_tile,
                    shmem + (uint)input_tile * 8u * 64u
                        + (uint)output_tile * 8u,
                    64);
                for (short query_tile = 0; query_tile < 4; ++query_tile) {
                    simdgroup_multiply_accumulate(
                        acc[input_tile][query_tile],
                        weight_tile,
                        cotangent[query_tile],
                        acc[input_tile][query_tile]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (short input_tile = 0; input_tile < 2; ++input_tile) {
        for (short query_tile = 0; query_tile < 4; ++query_tile) {
            const uint query = query0 + (uint)query_tile * 8u;
            simdgroup_store(
                acc[input_tile][query_tile],
                grad_input + (ulong)query * args.n_in
                    + input0 + (uint)input_tile * 8u,
                args.n_in,
                ulong2(0, 0),
                true);
        }
    }
}

// Group-axis variant of the `_lcpp` kernel above. Grid depth indexes
// `n_groups` consecutive weight blocks of `n_out` rows, consecutive
// `n_in`-element input slices, and consecutive `n_out`-element output
// slices. The per-row traversal, accumulation order, and reductions are
// byte-for-byte the singleton `_lcpp` body, so each group's output is
// bitwise identical to a separate singleton dispatch over its slice.
kernel void kernel_mat_vec_q8_0_f32_lcpp_grouped(
        constant mat_vec_q8_0_args & args   [[buffer(0)]],
        device const uchar         * weight [[buffer(1)]],
        device const float         * x      [[buffer(2)]],
        device       float         * y      [[buffer(3)]],
        threadgroup  float         * shmem  [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr ushort NW = 32;
    constexpr ushort NQ = NQ_Q80;
    constexpr ushort NR0 = NR0_Q80_LCPP;
    constexpr ushort NSG = NSG_Q80_LCPP;

    const uint nb = args.n_in / QK8_0;
    const uint first_row = tgpig.x * NR0;
    if (first_row >= args.n_out) return;

    const ushort ix = tiisg / (NW / NQ);
    const ushort il = tiisg % (NW / NQ);
    const uint ib0 = sgitg * NQ + ix;

    const ulong row_stride_bytes = (ulong)nb * Q8_0_BYTES;
    device const uchar * gweight = weight
        + (ulong)tgpig.z * (ulong)args.n_out * row_stride_bytes;
    device const float * gx = x + (ulong)tgpig.z * (ulong)args.n_in;
    device       float * gy = y + (ulong)tgpig.z * (ulong)args.n_out;

    device const uchar * row0 = gweight + (ulong)first_row * row_stride_bytes;
    device const float * xb = gx + (ulong)ib0 * QK8_0 + (ulong)il * NQ;

    float sumf[NR0] = {0.0f, 0.0f};
    float xv[NQ];

    for (uint ib = ib0; ib < nb; ib += NSG * NQ) {
        for (ushort i = 0; i < NQ; ++i) {
            xv[i] = xb[i];
        }

        for (ushort row = 0; row < NR0; ++row) {
            if (first_row + row >= args.n_out) break;
            device const uchar * blk = row0
                + (ulong)row * row_stride_bytes
                + (ulong)ib * Q8_0_BYTES;
            device const half   * dh = (device const half *)blk;
            device const int8_t * qs = (device const int8_t *)(blk + 2) + il * NQ;

            float sumq = 0.0f;
            for (ushort i = 0; i < NQ; ++i) {
                sumq += (float)qs[i] * xv[i];
            }
            sumf[row] += sumq * (float)dh[0];
        }

        xb += (ulong)NSG * NQ * QK8_0;
    }

    for (ushort row = 0; row < NR0; ++row) {
        threadgroup float * row_shmem = shmem + NW * row;
        if (sgitg == 0) {
            row_shmem[tiisg] = 0.0f;
        }
        sumf[row] = simd_sum(sumf[row]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ushort row = 0; row < NR0; ++row) {
        threadgroup float * row_shmem = shmem + NW * row;
        if (tiisg == 0) {
            row_shmem[sgitg] = sumf[row];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ushort row = 0; row < NR0 && first_row + row < args.n_out; ++row) {
        threadgroup float * row_shmem = shmem + NW * row;
        const float total = simd_sum(row_shmem[tiisg]);
        if (tiisg == 0 && sgitg == 0) {
            gy[first_row + row] = total;
        }
    }
}

// Projection-axis pair for the DSv4 singleton compressor frontier. Grid depth
// selects KV or score, preserving the standalone `_lcpp` arithmetic body while
// collapsing two GEMV launches and the following frontier-write launch.
kernel void kernel_ds4_compressor_pair_q8_0_f32_lcpp(
        constant mat_vec_q8_0_args & args             [[buffer(0)]],
        device const uchar         * kv_weight        [[buffer(1)]],
        device const uchar         * score_weight     [[buffer(2)]],
        device const float         * x                [[buffer(3)]],
        device volatile float      * projected_score  [[buffer(4)]],
        device const float         * ape              [[buffer(5)]],
        device       float         * kv_state         [[buffer(6)]],
        device       float         * score_state      [[buffer(7)]],
        threadgroup  float         * shmem            [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr ushort NW = 32;
    constexpr ushort NQ = NQ_Q80;
    constexpr ushort NR0 = NR0_Q80_LCPP;
    constexpr ushort NSG = NSG_Q80_LCPP;

    const uint nb = args.n_in / QK8_0;
    const uint first_row = tgpig.x * NR0;
    if (first_row >= args.n_out) return;

    const ushort ix = tiisg / (NW / NQ);
    const ushort il = tiisg % (NW / NQ);
    const uint ib0 = sgitg * NQ + ix;

    device const uchar * weight = tgpig.z == 0u ? kv_weight : score_weight;
    const ulong row_stride_bytes = (ulong)nb * Q8_0_BYTES;
    device const uchar * row0 = weight + (ulong)first_row * row_stride_bytes;
    device const float * xb = x + (ulong)ib0 * QK8_0 + (ulong)il * NQ;

    float sumf[NR0] = {0.0f, 0.0f};
    float xv[NQ];
    for (uint ib = ib0; ib < nb; ib += NSG * NQ) {
        for (ushort i = 0; i < NQ; ++i) {
            xv[i] = xb[i];
        }
        for (ushort row = 0; row < NR0; ++row) {
            if (first_row + row >= args.n_out) break;
            device const uchar * blk = row0
                + (ulong)row * row_stride_bytes
                + (ulong)ib * Q8_0_BYTES;
            device const half   * dh = (device const half *)blk;
            device const int8_t * qs = (device const int8_t *)(blk + 2) + il * NQ;
            float sumq = 0.0f;
            for (ushort i = 0; i < NQ; ++i) {
                sumq += (float)qs[i] * xv[i];
            }
            sumf[row] += sumq * (float)dh[0];
        }
        xb += (ulong)NSG * NQ * QK8_0;
    }

    for (ushort row = 0; row < NR0; ++row) {
        threadgroup float * row_shmem = shmem + NW * row;
        if (sgitg == 0) {
            row_shmem[tiisg] = 0.0f;
        }
        sumf[row] = simd_sum(sumf[row]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort row = 0; row < NR0; ++row) {
        threadgroup float * row_shmem = shmem + NW * row;
        if (tiisg == 0) {
            row_shmem[sgitg] = sumf[row];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort row = 0; row < NR0 && first_row + row < args.n_out; ++row) {
        threadgroup float * row_shmem = shmem + NW * row;
        const float total = simd_sum(row_shmem[tiisg]);
        if (tiisg == 0 && sgitg == 0) {
            const uint index = first_row + row;
            if (tgpig.z == 0u) {
                kv_state[index] = total;
            } else {
                // Preserve the composed GEMV-store/load rounding boundary so
                // fast-math cannot reassociate APE into the score reduction.
                projected_score[index] = total;
                score_state[index] = projected_score[index] + ape[index];
            }
        }
    }
}

kernel void kernel_mat_vec_q8_0_f32_lcpp_batch(
        constant mat_vec_q8_0_args & args   [[buffer(0)]],
        device const uchar         * weight [[buffer(1)]],
        device const float         * x      [[buffer(2)]],
        device       float         * y      [[buffer(3)]],
        threadgroup  float         * shmem  [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr ushort NW = 32;
    constexpr ushort NQ = NQ_Q80;
    constexpr ushort NR0 = NR0_Q80_LCPP;
    constexpr ushort NSG = NSG_Q80_LCPP;

    const uint nb = args.n_in / QK8_0;
    const uint first_row = tgpig.x * NR0;
    if (first_row >= args.n_out) return;
    x += (ulong)tgpig.y * args.n_in;
    y += (ulong)tgpig.y * args.n_out;

    const ushort ix = tiisg / (NW / NQ);
    const ushort il = tiisg % (NW / NQ);
    const uint ib0 = sgitg * NQ + ix;

    const ulong row_stride_bytes = (ulong)nb * Q8_0_BYTES;
    device const uchar * row0 = weight + (ulong)first_row * row_stride_bytes;
    device const float * xb = x + (ulong)ib0 * QK8_0 + (ulong)il * NQ;

    float sumf[NR0] = {0.0f, 0.0f};
    float xv[NQ];
    for (uint ib = ib0; ib < nb; ib += NSG * NQ) {
        for (ushort i = 0; i < NQ; ++i) {
            xv[i] = xb[i];
        }
        for (ushort row = 0; row < NR0; ++row) {
            if (first_row + row >= args.n_out) break;
            device const uchar * blk = row0
                + (ulong)row * row_stride_bytes
                + (ulong)ib * Q8_0_BYTES;
            device const half   * dh = (device const half *)blk;
            device const int8_t * qs = (device const int8_t *)(blk + 2) + il * NQ;
            float sumq = 0.0f;
            for (ushort i = 0; i < NQ; ++i) {
                sumq += (float)qs[i] * xv[i];
            }
            sumf[row] += sumq * (float)dh[0];
        }
        xb += (ulong)NSG * NQ * QK8_0;
    }

    for (ushort row = 0; row < NR0; ++row) {
        threadgroup float * row_shmem = shmem + NW * row;
        if (sgitg == 0) {
            row_shmem[tiisg] = 0.0f;
        }
        sumf[row] = simd_sum(sumf[row]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort row = 0; row < NR0; ++row) {
        threadgroup float * row_shmem = shmem + NW * row;
        if (tiisg == 0) {
            row_shmem[sgitg] = sumf[row];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort row = 0; row < NR0 && first_row + row < args.n_out; ++row) {
        threadgroup float * row_shmem = shmem + NW * row;
        const float total = simd_sum(row_shmem[tiisg]);
        if (tiisg == 0 && sgitg == 0) {
            y[first_row + row] = total;
        }
    }
}

kernel void kernel_shared_swiglu_q8_0_f32_lcpp(
        constant mat_vec_q8_0_args & args        [[buffer(0)]],
        device const uchar         * gate_weight [[buffer(1)]],
        device const uchar         * up_weight   [[buffer(2)]],
        device const float         * x           [[buffer(3)]],
        device       float         * y           [[buffer(4)]],
        threadgroup  float         * shmem       [[threadgroup(0)]],
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr ushort NW = 32;
    constexpr ushort NQ = NQ_Q80;
    constexpr ushort NR0 = NR0_Q80_LCPP;
    constexpr ushort NSG = NSG_Q80_LCPP;

    const uint nb = args.n_in / QK8_0;
    const uint first_row = tgpig * NR0;
    if (first_row >= args.n_out) return;

    const ushort ix = tiisg / (NW / NQ);
    const ushort il = tiisg % (NW / NQ);
    const uint ib0 = sgitg * NQ + ix;

    const ulong row_stride_bytes = (ulong)nb * Q8_0_BYTES;
    device const uchar * gate_row0 = gate_weight + (ulong)first_row * row_stride_bytes;
    device const uchar * up_row0   = up_weight   + (ulong)first_row * row_stride_bytes;
    device const float * xb = x + (ulong)ib0 * QK8_0 + (ulong)il * NQ;

    float sumg[NR0] = {0.0f, 0.0f};
    float sumu[NR0] = {0.0f, 0.0f};
    float xv[NQ];

    for (uint ib = ib0; ib < nb; ib += NSG * NQ) {
        for (ushort i = 0; i < NQ; ++i) {
            xv[i] = xb[i];
        }

        for (ushort row = 0; row < NR0; ++row) {
            if (first_row + row >= args.n_out) break;
            device const uchar * gate_blk = gate_row0
                + (ulong)row * row_stride_bytes
                + (ulong)ib * Q8_0_BYTES;
            device const uchar * up_blk = up_row0
                + (ulong)row * row_stride_bytes
                + (ulong)ib * Q8_0_BYTES;
            device const half   * gate_dh = (device const half *)gate_blk;
            device const half   * up_dh   = (device const half *)up_blk;
            device const int8_t * gate_qs = (device const int8_t *)(gate_blk + 2) + il * NQ;
            device const int8_t * up_qs   = (device const int8_t *)(up_blk + 2) + il * NQ;

            float sum_gate = 0.0f;
            float sum_up = 0.0f;
            for (ushort i = 0; i < NQ; ++i) {
                sum_gate += (float)gate_qs[i] * xv[i];
                sum_up += (float)up_qs[i] * xv[i];
            }
            sumg[row] += sum_gate * (float)gate_dh[0];
            sumu[row] += sum_up * (float)up_dh[0];
        }

        xb += (ulong)NSG * NQ * QK8_0;
    }

    for (ushort row = 0; row < NR0; ++row) {
        threadgroup float * gate_shmem = shmem + NW * row;
        threadgroup float * up_shmem = shmem + NW * (NR0 + row);
        if (sgitg == 0) {
            gate_shmem[tiisg] = 0.0f;
            up_shmem[tiisg] = 0.0f;
        }
        sumg[row] = simd_sum(sumg[row]);
        sumu[row] = simd_sum(sumu[row]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ushort row = 0; row < NR0; ++row) {
        threadgroup float * gate_shmem = shmem + NW * row;
        threadgroup float * up_shmem = shmem + NW * (NR0 + row);
        if (tiisg == 0) {
            gate_shmem[sgitg] = sumg[row];
            up_shmem[sgitg] = sumu[row];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ushort row = 0; row < NR0 && first_row + row < args.n_out; ++row) {
        threadgroup float * gate_shmem = shmem + NW * row;
        threadgroup float * up_shmem = shmem + NW * (NR0 + row);
        const float gate_total = simd_sum(gate_shmem[tiisg]);
        const float up_total = simd_sum(up_shmem[tiisg]);
        if (tiisg == 0 && sgitg == 0) {
            y[first_row + row] = gate_total / (1.0f + exp(-gate_total)) * up_total;
        }
    }
}

kernel void kernel_ds4_shared_swiglu_q8_0_f32_lcpp(
        constant ds4_shared_swiglu_q8_0_args & args [[buffer(0)]],
        device const uchar         * gate_weight [[buffer(1)]],
        device const uchar         * up_weight   [[buffer(2)]],
        device const float         * x           [[buffer(3)]],
        device       float         * y           [[buffer(4)]],
        threadgroup  float         * shmem       [[threadgroup(0)]],
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr ushort NW = 32;
    constexpr ushort NQ = NQ_Q80;
    constexpr ushort NR0 = NR0_Q80_LCPP;
    constexpr ushort NSG = NSG_Q80_LCPP;

    const uint nb = args.n_in / QK8_0;
    const uint first_row = tgpig * NR0;
    if (first_row >= args.n_out) return;

    const ushort ix = tiisg / (NW / NQ);
    const ushort il = tiisg % (NW / NQ);
    const uint ib0 = sgitg * NQ + ix;

    const ulong row_stride_bytes = (ulong)nb * Q8_0_BYTES;
    device const uchar * gate_row0 = gate_weight + (ulong)first_row * row_stride_bytes;
    device const uchar * up_row0   = up_weight   + (ulong)first_row * row_stride_bytes;
    device const float * xb = x + (ulong)ib0 * QK8_0 + (ulong)il * NQ;

    float sumg[NR0] = {0.0f, 0.0f};
    float sumu[NR0] = {0.0f, 0.0f};
    float xv[NQ];

    for (uint ib = ib0; ib < nb; ib += NSG * NQ) {
        for (ushort i = 0; i < NQ; ++i) {
            xv[i] = xb[i];
        }

        for (ushort row = 0; row < NR0; ++row) {
            if (first_row + row >= args.n_out) break;
            device const uchar * gate_blk = gate_row0
                + (ulong)row * row_stride_bytes
                + (ulong)ib * Q8_0_BYTES;
            device const uchar * up_blk = up_row0
                + (ulong)row * row_stride_bytes
                + (ulong)ib * Q8_0_BYTES;
            device const half   * gate_dh = (device const half *)gate_blk;
            device const half   * up_dh   = (device const half *)up_blk;
            device const int8_t * gate_qs = (device const int8_t *)(gate_blk + 2) + il * NQ;
            device const int8_t * up_qs   = (device const int8_t *)(up_blk + 2) + il * NQ;

            float sum_gate = 0.0f;
            float sum_up = 0.0f;
            for (ushort i = 0; i < NQ; ++i) {
                sum_gate += (float)gate_qs[i] * xv[i];
                sum_up += (float)up_qs[i] * xv[i];
            }
            sumg[row] += sum_gate * (float)gate_dh[0];
            sumu[row] += sum_up * (float)up_dh[0];
        }

        xb += (ulong)NSG * NQ * QK8_0;
    }

    for (ushort row = 0; row < NR0; ++row) {
        threadgroup float * gate_shmem = shmem + NW * row;
        threadgroup float * up_shmem = shmem + NW * (NR0 + row);
        if (sgitg == 0) {
            gate_shmem[tiisg] = 0.0f;
            up_shmem[tiisg] = 0.0f;
        }
        sumg[row] = simd_sum(sumg[row]);
        sumu[row] = simd_sum(sumu[row]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ushort row = 0; row < NR0; ++row) {
        threadgroup float * gate_shmem = shmem + NW * row;
        threadgroup float * up_shmem = shmem + NW * (NR0 + row);
        if (tiisg == 0) {
            gate_shmem[sgitg] = sumg[row];
            up_shmem[sgitg] = sumu[row];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ushort row = 0; row < NR0 && first_row + row < args.n_out; ++row) {
        threadgroup float * gate_shmem = shmem + NW * row;
        threadgroup float * up_shmem = shmem + NW * (NR0 + row);
        const float gate_total = simd_sum(gate_shmem[tiisg]);
        const float up_total = simd_sum(up_shmem[tiisg]);
        if (tiisg == 0 && sgitg == 0) {
            const float clamped_gate = min(gate_total, args.clamp);
            const float clamped_up = clamp(up_total, -args.clamp, args.clamp);
            y[first_row + row] = clamped_gate / (1.0f + exp(-clamped_gate)) * clamped_up;
        }
    }
}

struct mat_vec_q8_0_short_args {
    uint n_in;
    uint n_out;
    uint rows;
};

constant constexpr ushort Q8_0_SHORT_SIMDGROUPS = 4;

// Q8_0 mat-vec for short rows: n_in = 32 * nb with nb in {1, 2, 4, 8}. The
// generic kernels split K across lanes and simdgroups, so a 4-block row
// leaves most lanes idle; here each row takes 2 * nb lanes (16 quants per
// lane) and a simdgroup covers 16 / nb rows, reduced with xor shuffles
// inside each row's aligned lane group. Grid y indexes independent input
// rows (x [n_in, rows] -> y [n_out, rows]); a row's result does not depend
// on how many share the dispatch.
[[max_total_threads_per_threadgroup(128)]]
kernel void kernel_mat_vec_q8_0_f32_short_k(
        constant mat_vec_q8_0_short_args & args [[buffer(0)]],
        device const uchar * weight [[buffer(1)]],
        device const float * x [[buffer(2)]],
        device       float * y [[buffer(3)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint nb = args.n_in / QK8_0;
    const uint lanes_per_row = nb * 2u;
    const uint rows_per_simdgroup = 32u / lanes_per_row;
    const uint part = tiisg % lanes_per_row;
    const uint out_row = (tgpig.x * Q8_0_SHORT_SIMDGROUPS + sgitg) * rows_per_simdgroup
        + tiisg / lanes_per_row;
    const uint token = tgpig.y;
    const bool active = out_row < args.n_out && token < args.rows;

    float sum = 0.0f;
    if (active) {
        const uint block = part / 2u;
        const uint half_offset = (part % 2u) * 16u;
        device const uchar * blk = weight + ((ulong)out_row * nb + block) * Q8_0_BYTES;
        const float d = (float)*(device const half *)blk;
        device const int8_t * qs = (device const int8_t *)(blk + 2) + half_offset;
        device const float * xv = x + (ulong)token * args.n_in + block * QK8_0 + half_offset;
        float sumq = 0.0f;
        for (ushort i = 0; i < 16; ++i) {
            sumq += (float)qs[i] * xv[i];
        }
        sum = sumq * d;
    }
    for (uint offset = lanes_per_row / 2u; offset > 0u; offset /= 2u) {
        sum += simd_shuffle_xor(sum, (ushort)offset);
    }
    if (active && part == 0u) {
        y[(ulong)token * args.n_out + out_row] = sum;
    }
}
