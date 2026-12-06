#include <metal_stdlib>
using namespace metal;

#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)

constant constexpr int Q8_0_BYTES = 34;

struct q8_prefill_args {
    uint M;        // n_out
    uint N;        // n_query
    uint K;        // n_in
    uint nb01;     // (K / 32) * 34
    uint stride_b; // K
};

// Exact-order Q8_0 dequantization to half: identical to dequantize_q8_0_half.
inline void dequant_q8_0_half_vec(
    device const uchar * blk_bytes,
    short il,
    thread half4x4 & reg
) {
    const float d = (float)(((device const half *)blk_bytes)[0]);
    device const int8_t * qs = (device const int8_t *)(blk_bytes + 2) + 16 * il;
    FOR_UNROLL (int i = 0; i < 16; ++i) {
        reg[i / 4][i % 4] = (half)(d * (float)qs[i]);
    }
}

// ---------------------------------------------------------------------------
// 1) 32x32x32 swizzled (4096B shmem, 128 threads / 4 sgs, each owns 16x16 = mc[4]).
// ---------------------------------------------------------------------------
[[max_total_threads_per_threadgroup(128)]]
kernel void kernel_qwen4exp_q8_0_f32_32x32x32(
    constant q8_prefill_args & args [[buffer(0)]],
    device const uchar       * srcA [[buffer(1)]],
    device const float       * srcB [[buffer(2)]],
    device       float       * dst  [[buffer(3)]],
    threadgroup  uchar       * shmem [[threadgroup(0)]],
    uint2  tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half * sa = (threadgroup half *)(shmem);        // 2048 B
    threadgroup half * sb = (threadgroup half *)(shmem + 2048); // 2048 B

    const int r0 = tgpig.y * 32;
    const int r1 = tgpig.x * 32;

    const short lr0 = tiitg / 2;
    const short il0 = tiitg & 1;
    const short lr1 = tiitg / 4;
    const short iy  = 8 * (tiitg & 3);

    device const uchar * x_ptr = srcA + (ulong)args.nb01 * (r0 + (lr0 & 31));
    device const float * y_ptr = srcB + (ulong)args.stride_b * (r1 + lr1) + iy;

    simdgroup_half8x8  ma[2];
    simdgroup_half8x8  mb[2];
    simdgroup_float8x8 mc[4];
    FOR_UNROLL (short i = 0; i < 4; ++i) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    const short sx_a_base = 2 * il0;
    const short sy_a = lr0 / 8;
    const short lx_a = lr0 & 7;
    const short sx_b = tiitg & 3;
    const short sy_b = lr1 / 8;
    const short ly_b = lr1 & 7;
    const short ib_b = 4 * sx_b + sy_b;

    for (uint loop_k = 0; loop_k < args.K; loop_k += 32) {
        half4x4 temp_a;
        if (tiitg < 64) {
            dequant_q8_0_half_vec(x_ptr, il0, temp_a);
        }
        const half2x4 temp_b = (half2x4)(*((device const float2x4 *)y_ptr));

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiitg < 64) {
            FOR_UNROLL (short i = 0; i < 16; ++i) {
                const short sx = sx_a_base + (i >> 3);
                const short ly = i & 7;
                const short ib = 4 * sx + sy_a;
                *(sa + 64 * ib + 8 * ly + lx_a) = temp_a[i >> 2][i & 3];
            }
        }
        *(threadgroup half2x4 *)(sb + 64 * ib_b + 8 * ly_b) = temp_b;

        x_ptr += Q8_0_BYTES;
        y_ptr += 32;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half * lsma = sa + 2 * 64 * (sgitg & 1);
        threadgroup const half * lsmb = sb + 2 * 64 * (sgitg >> 1);

        FOR_UNROLL (short ik = 0; ik < 4; ++ik) {
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL (short i = 0; i < 2; ++i) {
                simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
                simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                simdgroup_multiply_accumulate(mc[i], mb[i >> 1], ma[i & 1], mc[i]);
            }
            lsma += 4 * 64;
            lsmb += 4 * 64;
        }
    }

    device float * C = dst + (r0 + 16 * (sgitg & 1)) + (ulong)(r1 + 16 * (sgitg >> 1)) * args.M;
    FOR_UNROLL (short i = 0; i < 4; ++i) {
        simdgroup_store(mc[i], C + 8 * (i & 1) + 8 * (ulong)args.M * (i >> 1), args.M, 0, false);
    }
}

// ---------------------------------------------------------------------------
// 2) 32x16x32 swizzled (3072B shmem, 128 threads / 4 sgs, each owns 16x8 = mc[2]).
// ---------------------------------------------------------------------------
[[max_total_threads_per_threadgroup(128)]]
kernel void kernel_qwen4exp_q8_0_f32_32x16x32(
    constant q8_prefill_args & args [[buffer(0)]],
    device const uchar       * srcA [[buffer(1)]],
    device const float       * srcB [[buffer(2)]],
    device       float       * dst  [[buffer(3)]],
    threadgroup  uchar       * shmem [[threadgroup(0)]],
    uint2  tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half * sa = (threadgroup half *)(shmem);        // 2048 B
    threadgroup half * sb = (threadgroup half *)(shmem + 2048); // 1024 B

    const int r0 = tgpig.y * 32;
    const int r1 = tgpig.x * 16;

    const short lr0 = tiitg / 2;
    const short il0 = tiitg & 1;
    const short lr1 = tiitg / 4;
    const short iy  = 8 * (tiitg & 3);

    device const uchar * x_ptr = srcA + (ulong)args.nb01 * (r0 + (lr0 & 31));
    device const float * y_ptr = srcB + (ulong)args.stride_b * (r1 + (lr1 & 15)) + iy;

    simdgroup_half8x8  ma[2];
    simdgroup_half8x8  mb;
    simdgroup_float8x8 mc[2];
    FOR_UNROLL (short i = 0; i < 2; ++i) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    const short sx_a_base = 2 * il0;
    const short sy_a = lr0 / 8;
    const short lx_a = lr0 & 7;
    const short sx_b = tiitg & 3;
    const short sy_b = lr1 / 8;
    const short ly_b = lr1 & 7;
    const short ib_b = 2 * sx_b + sy_b;

    for (uint loop_k = 0; loop_k < args.K; loop_k += 32) {
        half4x4 temp_a;
        if (tiitg < 64) {
            dequant_q8_0_half_vec(x_ptr, il0, temp_a);
        }
        half2x4 temp_b;
        if (tiitg < 64) {
            temp_b = (half2x4)(*((device const float2x4 *)y_ptr));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiitg < 64) {
            FOR_UNROLL (short i = 0; i < 16; ++i) {
                const short sx = sx_a_base + (i >> 3);
                const short ly = i & 7;
                const short ib = 4 * sx + sy_a;
                *(sa + 64 * ib + 8 * ly + lx_a) = temp_a[i >> 2][i & 3];
            }
            *(threadgroup half2x4 *)(sb + 64 * ib_b + 8 * ly_b) = temp_b;
        }

        x_ptr += Q8_0_BYTES;
        y_ptr += 32;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half * lsma = sa + 2 * 64 * (sgitg & 1);
        threadgroup const half * lsmb = sb + 64 * (sgitg >> 1);

        FOR_UNROLL (short ik = 0; ik < 4; ++ik) {
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL (short i = 0; i < 2; ++i) {
                simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            }
            simdgroup_load(mb, lsmb, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL (short i = 0; i < 2; ++i) {
                simdgroup_multiply_accumulate(mc[i], mb, ma[i], mc[i]);
            }
            lsma += 4 * 64;
            lsmb += 2 * 64;
        }
    }

    device float * C = dst + (r0 + 16 * (sgitg & 1)) + (ulong)(r1 + 8 * (sgitg >> 1)) * args.M;
    FOR_UNROLL (short i = 0; i < 2; ++i) {
        simdgroup_store(mc[i], C + 8 * i, args.M, 0, false);
    }
}

// ---------------------------------------------------------------------------
// 3) 64x64x32 swizzled (8192B shmem, 128 threads / 4 sgs, each owns 32x32 = mc[16]).
// ---------------------------------------------------------------------------
[[max_total_threads_per_threadgroup(128)]]
kernel void kernel_qwen4exp_q8_0_f32_64x64x32_swz(
    constant q8_prefill_args & args [[buffer(0)]],
    device const uchar       * srcA [[buffer(1)]],
    device const float       * srcB [[buffer(2)]],
    device       float       * dst  [[buffer(3)]],
    threadgroup  uchar       * shmem [[threadgroup(0)]],
    uint2  tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half * sa = (threadgroup half *)(shmem);        // 4096 B
    threadgroup half * sb = (threadgroup half *)(shmem + 4096); // 4096 B

    const int r0 = tgpig.y * 64;
    const int r1 = tgpig.x * 64;

    const short lr0 = tiitg / 2;
    const short il0 = tiitg & 1;
    const short lr1 = tiitg / 4;
    const short iy  = 8 * (tiitg & 3);

    device const uchar * x_ptr = srcA + (ulong)args.nb01 * (r0 + lr0);
    device const float * y_ptr0 = srcB + (ulong)args.stride_b * (r1 + lr1) + iy;
    device const float * y_ptr1 = srcB + (ulong)args.stride_b * (r1 + 32 + lr1) + iy;

    simdgroup_half8x8  ma[4];
    simdgroup_half8x8  mb[4];
    simdgroup_float8x8 mc[16];
    FOR_UNROLL (short i = 0; i < 16; ++i) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    const short sx_a_base = 2 * il0;
    const short sy_a = lr0 / 8;
    const short lx_a = lr0 & 7;
    const short sx_b = tiitg & 3;
    const short sy_b0 = lr1 / 8;
    const short sy_b1 = (lr1 + 32) / 8;
    const short ly_b = lr1 & 7;
    const short ib_b0 = 8 * sx_b + sy_b0;
    const short ib_b1 = 8 * sx_b + sy_b1;

    for (uint loop_k = 0; loop_k < args.K; loop_k += 32) {
        half4x4 temp_a;
        dequant_q8_0_half_vec(x_ptr, il0, temp_a);
        const half2x4 temp_b0 = (half2x4)(*((device const float2x4 *)y_ptr0));
        const half2x4 temp_b1 = (half2x4)(*((device const float2x4 *)y_ptr1));

        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short i = 0; i < 16; ++i) {
            const short sx = sx_a_base + (i >> 3);
            const short ly = i & 7;
            const short ib = 8 * sx + sy_a;
            *(sa + 64 * ib + 8 * ly + lx_a) = temp_a[i >> 2][i & 3];
        }
        *(threadgroup half2x4 *)(sb + 64 * ib_b0 + 8 * ly_b) = temp_b0;
        *(threadgroup half2x4 *)(sb + 64 * ib_b1 + 8 * ly_b) = temp_b1;

        x_ptr += Q8_0_BYTES;
        y_ptr0 += 32;
        y_ptr1 += 32;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half * lsma = sa + 4 * 64 * (sgitg & 1);
        threadgroup const half * lsmb = sb + 4 * 64 * (sgitg >> 1);

        FOR_UNROLL (short ik = 0; ik < 4; ++ik) {
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL (short i = 0; i < 16; ++i) {
                simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3], mc[i]);
            }
            lsma += 8 * 64;
            lsmb += 8 * 64;
        }
    }

    device float * C = dst + (r0 + 32 * (sgitg & 1)) + (ulong)(r1 + 32 * (sgitg >> 1)) * args.M;
    FOR_UNROLL (short i = 0; i < 16; ++i) {
        simdgroup_store(mc[i], C + 8 * (i & 3) + 8 * (ulong)args.M * (i >> 2), args.M, 0, false);
    }
}

// ---------------------------------------------------------------------------
// 4) 32x32x32 with 2 simdgroups (64 threads, 4096B shmem, each sg owns 16x32 = mc[8]).
// ---------------------------------------------------------------------------
[[max_total_threads_per_threadgroup(64)]]
kernel void kernel_qwen4exp_q8_0_f32_32x32x32_2sg(
    constant q8_prefill_args & args [[buffer(0)]],
    device const uchar       * srcA [[buffer(1)]],
    device const float       * srcB [[buffer(2)]],
    device       float       * dst  [[buffer(3)]],
    threadgroup  uchar       * shmem [[threadgroup(0)]],
    uint2  tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half * sa = (threadgroup half *)(shmem);        // 2048 B
    threadgroup half * sb = (threadgroup half *)(shmem + 2048); // 2048 B

    const int r0 = tgpig.y * 32;
    const int r1 = tgpig.x * 32;

    const short lr0 = tiitg / 2;
    const short il0 = tiitg & 1;
    const short lr1 = tiitg / 4;
    const short iy  = 8 * (tiitg & 3);

    device const uchar * x_ptr = srcA + (ulong)args.nb01 * (r0 + lr0);
    device const float * y_ptr0 = srcB + (ulong)args.stride_b * (r1 + lr1) + iy;
    device const float * y_ptr1 = srcB + (ulong)args.stride_b * (r1 + 16 + lr1) + iy;

    simdgroup_half8x8  ma[2];
    simdgroup_half8x8  mb[4];
    simdgroup_float8x8 mc[8];
    FOR_UNROLL (short i = 0; i < 8; ++i) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    const short sx_a_base = 2 * il0;
    const short sy_a = lr0 / 8;
    const short lx_a = lr0 & 7;
    const short sx_b = tiitg & 3;
    const short sy_b0 = lr1 / 8;
    const short sy_b1 = (lr1 + 16) / 8;
    const short ly_b = lr1 & 7;
    const short ib_b0 = 4 * sx_b + sy_b0;
    const short ib_b1 = 4 * sx_b + sy_b1;

    for (uint loop_k = 0; loop_k < args.K; loop_k += 32) {
        half4x4 temp_a;
        dequant_q8_0_half_vec(x_ptr, il0, temp_a);
        const half2x4 temp_b0 = (half2x4)(*((device const float2x4 *)y_ptr0));
        const half2x4 temp_b1 = (half2x4)(*((device const float2x4 *)y_ptr1));

        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short i = 0; i < 16; ++i) {
            const short sx = sx_a_base + (i >> 3);
            const short ly = i & 7;
            const short ib = 4 * sx + sy_a;
            *(sa + 64 * ib + 8 * ly + lx_a) = temp_a[i >> 2][i & 3];
        }
        *(threadgroup half2x4 *)(sb + 64 * ib_b0 + 8 * ly_b) = temp_b0;
        *(threadgroup half2x4 *)(sb + 64 * ib_b1 + 8 * ly_b) = temp_b1;

        x_ptr += Q8_0_BYTES;
        y_ptr0 += 32;
        y_ptr1 += 32;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half * lsma = sa + 2 * 64 * sgitg;
        threadgroup const half * lsmb = sb;

        FOR_UNROLL (short ik = 0; ik < 4; ++ik) {
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL (short i = 0; i < 2; ++i) {
                simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL (short i = 0; i < 8; ++i) {
                simdgroup_multiply_accumulate(mc[i], mb[i >> 1], ma[i & 1], mc[i]);
            }
            lsma += 4 * 64;
            lsmb += 4 * 64;
        }
    }

    device float * C = dst + (r0 + 16 * sgitg) + (ulong)r1 * args.M;
    FOR_UNROLL (short i = 0; i < 8; ++i) {
        simdgroup_store(mc[i], C + 8 * (i & 1) + 8 * (ulong)args.M * (i >> 1), args.M, 0, false);
    }
}
