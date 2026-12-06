// Exact-order Qwen4 Q16/KV2/D256 selected-prefill softmax, value, and logits kernels.
// Preserves incumbent F32 chronological accumulation order (value) and F32 lane-local
// dot + simd_sum reduction order (logits); no precision narrowing or new device buffers.
#include <metal_stdlib>
using namespace metal;

struct qwen4exp_qsa_q16_args {
    uint start_position;
    uint query_count;
    uint query_heads;
    uint kv_heads;
    uint head_dim;
    uint block_budget;
    uint ratio;
    uint row_stride;
    uint cache_capacity;
    float scale;
};
static_assert(sizeof(qwen4exp_qsa_q16_args) == 40, "");

inline bool q16_shape_ok(constant qwen4exp_qsa_q16_args & args) {
    return args.query_heads == 16u && args.kv_heads == 2u
        && args.head_dim == 256u && args.block_budget == 512u
        && args.ratio == 4u && args.row_stride == 2051u
        && args.query_count > 0u && args.query_count <= 32u;
}

// Exact GQA4 softmax for Q16/KV2 (identical reduction tree to softmax_value_packed_gqa4_f16).
// Grid: (2, 2, query_count), threads: 256, threadgroup scratch: 4 * 9 floats.
[[max_total_threads_per_threadgroup(256)]]
kernel void kernel_qwen4exp_qsa_selected_softmax_q16_f32(
        constant qwen4exp_qsa_q16_args & args [[buffer(0)]],
        device const int * selected_counts [[buffer(1)]],
        device const int * status [[buffer(2)]],
        device float * logits [[buffer(3)]],
        device float * denominators [[buffer(4)]],
        threadgroup float * scratch [[threadgroup(0)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_threadgroup]],
        ushort simdgroup [[simdgroup_index_in_threadgroup]],
        ushort simd_lane [[thread_index_in_simdgroup]]) {
    if (!q16_shape_ok(args) || group.x >= 2u || group.y >= 2u || group.z >= args.query_count) return;
    constexpr uint scratch_stride = 9u;
    const uint query_index = group.z;
    const uint first_head = group.y * 8u + group.x * 4u;
    const ulong sequence_length = ulong(args.start_position) + query_index + 1u;
    const int selected_i = selected_counts[query_index];
    const bool metadata_valid = status[query_index] == 0
        && selected_i == int(args.block_budget);
    const uint id_count = metadata_valid
        ? uint(selected_i) * args.ratio + uint(sequence_length % args.ratio) : 0u;
    const ulong denominator_start = ulong(query_index) * 16u + first_head;
    if (!metadata_valid || id_count == 0u || id_count > args.row_stride) {
        if (lane < 4u) denominators[denominator_start + lane] = 0.0f;
        return;
    }

    device float * logits_0 = logits + (ulong(query_index) * 16u + first_head) * 2051u;
    device float * logits_1 = logits_0 + 2051u;
    device float * logits_2 = logits_1 + 2051u;
    device float * logits_3 = logits_2 + 2051u;
    float maximum_0 = -INFINITY;
    float maximum_1 = -INFINITY;
    float maximum_2 = -INFINITY;
    float maximum_3 = -INFINITY;
    for (uint slot = uint(lane); slot < id_count; slot += 256u) {
        maximum_0 = max(maximum_0, logits_0[slot]);
        maximum_1 = max(maximum_1, logits_1[slot]);
        maximum_2 = max(maximum_2, logits_2[slot]);
        maximum_3 = max(maximum_3, logits_3[slot]);
    }
    maximum_0 = simd_max(maximum_0);
    maximum_1 = simd_max(maximum_1);
    maximum_2 = simd_max(maximum_2);
    maximum_3 = simd_max(maximum_3);
    if (simd_lane == 0u) {
        scratch[0u * scratch_stride + uint(simdgroup)] = maximum_0;
        scratch[1u * scratch_stride + uint(simdgroup)] = maximum_1;
        scratch[2u * scratch_stride + uint(simdgroup)] = maximum_2;
        scratch[3u * scratch_stride + uint(simdgroup)] = maximum_3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0u) {
        maximum_0 = simd_max(simd_lane < 8u ? scratch[0u * scratch_stride + uint(simd_lane)] : -INFINITY);
        maximum_1 = simd_max(simd_lane < 8u ? scratch[1u * scratch_stride + uint(simd_lane)] : -INFINITY);
        maximum_2 = simd_max(simd_lane < 8u ? scratch[2u * scratch_stride + uint(simd_lane)] : -INFINITY);
        maximum_3 = simd_max(simd_lane < 8u ? scratch[3u * scratch_stride + uint(simd_lane)] : -INFINITY);
        if (simd_lane == 0u) {
            scratch[0u * scratch_stride + 8u] = maximum_0;
            scratch[1u * scratch_stride + 8u] = maximum_1;
            scratch[2u * scratch_stride + 8u] = maximum_2;
            scratch[3u * scratch_stride + 8u] = maximum_3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maximum_0 = scratch[0u * scratch_stride + 8u];
    maximum_1 = scratch[1u * scratch_stride + 8u];
    maximum_2 = scratch[2u * scratch_stride + 8u];
    maximum_3 = scratch[3u * scratch_stride + 8u];

    float denominator_0 = 0.0f;
    float denominator_1 = 0.0f;
    float denominator_2 = 0.0f;
    float denominator_3 = 0.0f;
    for (uint slot = uint(lane); slot < id_count; slot += 256u) {
        const float mass_0 = exp(logits_0[slot] - maximum_0);
        const float mass_1 = exp(logits_1[slot] - maximum_1);
        const float mass_2 = exp(logits_2[slot] - maximum_2);
        const float mass_3 = exp(logits_3[slot] - maximum_3);
        logits_0[slot] = mass_0;
        logits_1[slot] = mass_1;
        logits_2[slot] = mass_2;
        logits_3[slot] = mass_3;
        denominator_0 += mass_0;
        denominator_1 += mass_1;
        denominator_2 += mass_2;
        denominator_3 += mass_3;
    }
    denominator_0 = simd_sum(denominator_0);
    denominator_1 = simd_sum(denominator_1);
    denominator_2 = simd_sum(denominator_2);
    denominator_3 = simd_sum(denominator_3);
    if (simd_lane == 0u) {
        scratch[0u * scratch_stride + uint(simdgroup)] = denominator_0;
        scratch[1u * scratch_stride + uint(simdgroup)] = denominator_1;
        scratch[2u * scratch_stride + uint(simdgroup)] = denominator_2;
        scratch[3u * scratch_stride + uint(simdgroup)] = denominator_3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0u) {
        denominator_0 = simd_sum(simd_lane < 8u ? scratch[0u * scratch_stride + uint(simd_lane)] : 0.0f);
        denominator_1 = simd_sum(simd_lane < 8u ? scratch[1u * scratch_stride + uint(simd_lane)] : 0.0f);
        denominator_2 = simd_sum(simd_lane < 8u ? scratch[2u * scratch_stride + uint(simd_lane)] : 0.0f);
        denominator_3 = simd_sum(simd_lane < 8u ? scratch[3u * scratch_stride + uint(simd_lane)] : 0.0f);
        if (simd_lane == 0u) {
            denominators[denominator_start] = denominator_0;
            denominators[denominator_start + 1u] = denominator_1;
            denominators[denominator_start + 2u] = denominator_2;
            denominators[denominator_start + 3u] = denominator_3;
        }
    }
}

// Exact-order head_dim-split GQA8 selected value accumulation:
// 1 SIMDgroup (32 threads) owns 64 contiguous dims (half2 = 128B cache line) across all 8 heads
// for one (query, kv_head). Loads 32 token_ids and 32x8 masses coalesced into registers via
// simd_broadcast (zero TG memory, zero barriers), issues 4-way value prefetches for MLP, and
// accumulates in exact chronological slot order (0..id_count-1). Query on group.x promotes L2
// sharing across adjacent queries in a band.
// Grid: (query_count, 4, 2), threads: 32.
[[max_total_threads_per_threadgroup(32)]]
kernel void kernel_qwen4exp_qsa_selected_value_q16_d64_sg1_p4(
        constant qwen4exp_qsa_q16_args & args [[buffer(0)]],
        device const float * query_gate_projection [[buffer(1)]],
        device const half * value_cache [[buffer(2)]],
        device const int * token_ids [[buffer(3)]],
        device const int * selected_counts [[buffer(4)]],
        device const int * status [[buffer(5)]],
        device const float * masses [[buffer(6)]],
        device float * output [[buffer(7)]],
        device const float * denominators [[buffer(8)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if (!q16_shape_ok(args) || group.x >= args.query_count || group.y >= 4u || group.z >= 2u) return;
    const uint query_index = group.x;
    const uint d = group.y * 64u + uint(lane) * 2u;
    const uint kv_head = group.z;
    const uint first_head = kv_head * 8u;
    const ulong sequence_length = ulong(args.start_position) + query_index + 1u;
    const int selected_i = selected_counts[query_index];
    const bool metadata_valid = status[query_index] == 0 && selected_i == 512;
    const uint id_count = metadata_valid ? 2048u + uint(sequence_length % 4u) : 0u;
    const ulong output_start = (ulong(query_index) * 16u + first_head) * 256u + d;
    if (!metadata_valid || id_count == 0u || id_count > 2051u) {
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 8u; ++h) {
            output[output_start + ulong(h) * 256u] = 0.0f;
            output[output_start + ulong(h) * 256u + 1u] = 0.0f;
        }
        return;
    }

    const ulong id_start = ulong(query_index) * 2051u;
    device const float * m0p = masses + (ulong(query_index) * 16u + first_head) * 2051u;
    device const float * m1p = m0p + 2051u;
    device const float * m2p = m1p + 2051u;
    device const float * m3p = m2p + 2051u;
    device const float * m4p = m3p + 2051u;
    device const float * m5p = m4p + 2051u;
    device const float * m6p = m5p + 2051u;
    device const float * m7p = m6p + 2051u;
    device const half2 * vbase = (device const half2 *)(value_cache + ulong(kv_head) * 256u + d);

    float2 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float2 a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint base = 0u; base < id_count; base += 32u) {
        const uint s = base + uint(lane);
        const bool in_b = s < id_count;
        int pos = in_b ? token_ids[id_start + s] : -1;
        if (pos < 0 || uint(pos) >= args.cache_capacity || ulong(pos) >= sequence_length) pos = -1;
        const float m0 = in_b ? m0p[s] : 0.0f;
        const float m1 = in_b ? m1p[s] : 0.0f;
        const float m2 = in_b ? m2p[s] : 0.0f;
        const float m3 = in_b ? m3p[s] : 0.0f;
        const float m4 = in_b ? m4p[s] : 0.0f;
        const float m5 = in_b ? m5p[s] : 0.0f;
        const float m6 = in_b ? m6p[s] : 0.0f;
        const float m7 = in_b ? m7p[s] : 0.0f;

        if (base + 32u <= id_count) {
            for (uint k = 0u; k < 32u; k += 4u) {
                const int p0 = simd_broadcast(pos, ushort(k + 0u));
                const int p1 = simd_broadcast(pos, ushort(k + 1u));
                const int p2 = simd_broadcast(pos, ushort(k + 2u));
                const int p3 = simd_broadcast(pos, ushort(k + 3u));
                const float2 v0 = p0 >= 0 ? float2(vbase[ulong(uint(p0)) * 256u]) : float2(0.0f);
                const float2 v1 = p1 >= 0 ? float2(vbase[ulong(uint(p1)) * 256u]) : float2(0.0f);
                const float2 v2 = p2 >= 0 ? float2(vbase[ulong(uint(p2)) * 256u]) : float2(0.0f);
                const float2 v3 = p3 >= 0 ? float2(vbase[ulong(uint(p3)) * 256u]) : float2(0.0f);
                if (p0 >= 0) {
                    a0 += v0 * simd_broadcast(m0, ushort(k + 0u));
                    a1 += v0 * simd_broadcast(m1, ushort(k + 0u));
                    a2 += v0 * simd_broadcast(m2, ushort(k + 0u));
                    a3 += v0 * simd_broadcast(m3, ushort(k + 0u));
                    a4 += v0 * simd_broadcast(m4, ushort(k + 0u));
                    a5 += v0 * simd_broadcast(m5, ushort(k + 0u));
                    a6 += v0 * simd_broadcast(m6, ushort(k + 0u));
                    a7 += v0 * simd_broadcast(m7, ushort(k + 0u));
                }
                if (p1 >= 0) {
                    a0 += v1 * simd_broadcast(m0, ushort(k + 1u));
                    a1 += v1 * simd_broadcast(m1, ushort(k + 1u));
                    a2 += v1 * simd_broadcast(m2, ushort(k + 1u));
                    a3 += v1 * simd_broadcast(m3, ushort(k + 1u));
                    a4 += v1 * simd_broadcast(m4, ushort(k + 1u));
                    a5 += v1 * simd_broadcast(m5, ushort(k + 1u));
                    a6 += v1 * simd_broadcast(m6, ushort(k + 1u));
                    a7 += v1 * simd_broadcast(m7, ushort(k + 1u));
                }
                if (p2 >= 0) {
                    a0 += v2 * simd_broadcast(m0, ushort(k + 2u));
                    a1 += v2 * simd_broadcast(m1, ushort(k + 2u));
                    a2 += v2 * simd_broadcast(m2, ushort(k + 2u));
                    a3 += v2 * simd_broadcast(m3, ushort(k + 2u));
                    a4 += v2 * simd_broadcast(m4, ushort(k + 2u));
                    a5 += v2 * simd_broadcast(m5, ushort(k + 2u));
                    a6 += v2 * simd_broadcast(m6, ushort(k + 2u));
                    a7 += v2 * simd_broadcast(m7, ushort(k + 2u));
                }
                if (p3 >= 0) {
                    a0 += v3 * simd_broadcast(m0, ushort(k + 3u));
                    a1 += v3 * simd_broadcast(m1, ushort(k + 3u));
                    a2 += v3 * simd_broadcast(m2, ushort(k + 3u));
                    a3 += v3 * simd_broadcast(m3, ushort(k + 3u));
                    a4 += v3 * simd_broadcast(m4, ushort(k + 3u));
                    a5 += v3 * simd_broadcast(m5, ushort(k + 3u));
                    a6 += v3 * simd_broadcast(m6, ushort(k + 3u));
                    a7 += v3 * simd_broadcast(m7, ushort(k + 3u));
                }
            }
        } else {
            const uint lim = id_count - base;
            for (uint k = 0u; k < lim; ++k) {
                const int pk = simd_broadcast(pos, ushort(k));
                if (pk < 0) continue;
                const float2 vk = float2(vbase[ulong(uint(pk)) * 256u]);
                a0 += vk * simd_broadcast(m0, ushort(k));
                a1 += vk * simd_broadcast(m1, ushort(k));
                a2 += vk * simd_broadcast(m2, ushort(k));
                a3 += vk * simd_broadcast(m3, ushort(k));
                a4 += vk * simd_broadcast(m4, ushort(k));
                a5 += vk * simd_broadcast(m5, ushort(k));
                a6 += vk * simd_broadcast(m6, ushort(k));
                a7 += vk * simd_broadcast(m7, ushort(k));
            }
        }
    }

    const ulong gate_start = (ulong(query_index) * 16u + first_head) * 512u + 256u + d;
    const ulong denom_start = ulong(query_index) * 16u + first_head;
    const float2 accs[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 8u; ++h) {
        const float denom = denominators[denom_start + h];
        const ulong gidx = gate_start + ulong(h) * 512u;
        const float g0 = 1.0f / (1.0f + exp(-query_gate_projection[gidx]));
        const float g1 = 1.0f / (1.0f + exp(-query_gate_projection[gidx + 1u]));
        output[output_start + ulong(h) * 256u] = denom > 0.0f ? accs[h].x / denom * g0 : 0.0f;
        output[output_start + ulong(h) * 256u + 1u] = denom > 0.0f ? accs[h].y / denom * g1 : 0.0f;
    }
}

// Batched-4 shared-key GQA8 selected logits: 128 threads = 2 slot-halves x 2 head-groups of 4 heads.
// Cooperatively loads 4 F16 key rows in parallel into 4 KB threadgroup memory before 1 barrier,
// halving key_cache traffic while reusing register-cached F32 queries across 16 keys/SIMDgroup.
// Preserves exact d=simd_lane+32*j FMA and simd_sum reduction order (bitwise identical).
// Grid: (query_count, 65, 2), threads: 128.
[[max_total_threads_per_threadgroup(128)]]
kernel void kernel_qwen4exp_qsa_logits_q16_gqa8_s16_b4(
        constant qwen4exp_qsa_q16_args & args [[buffer(0)]],
        device const float * query [[buffer(1)]],
        device const half * key_cache [[buffer(2)]],
        device const int * token_ids [[buffer(3)]],
        device const int * selected_counts [[buffer(4)]],
        device const int * status [[buffer(5)]],
        device float * logits [[buffer(6)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort simdgroup [[simdgroup_index_in_threadgroup]],
        ushort simd_lane [[thread_index_in_simdgroup]]) {
    if (!q16_shape_ok(args)) return;
    constexpr uint slots_per_tg = 32u;
    const uint slot_tiles = (args.row_stride + slots_per_tg - 1u) / slots_per_tg;
    const uint query_index = group.x;
    const uint slot_tile = group.y;
    const uint kv_head = group.z;
    if (query_index >= args.query_count || slot_tile >= slot_tiles || kv_head >= 2u) return;

    const uint sg_head = uint(simdgroup) & 1u;
    const uint sg_slot = uint(simdgroup) >> 1u;
    const uint first_head = kv_head * 8u + sg_head * 4u;
    const ulong sequence_length = ulong(args.start_position) + query_index + 1u;
    const int selected_i = selected_counts[query_index];
    const bool metadata_valid = status[query_index] == 0 && selected_i == 512;
    const uint active_count = metadata_valid ? 2048u + uint(sequence_length % 4u) : 0u;
    const ulong id_start = ulong(query_index) * 2051u;
    const ulong query_start = (ulong(query_index) * 16u + first_head) * 256u;

    const uint d0 = uint(simd_lane) + 0u;
    const uint d1 = uint(simd_lane) + 32u;
    const uint d2 = uint(simd_lane) + 64u;
    const uint d3 = uint(simd_lane) + 96u;
    const uint d4 = uint(simd_lane) + 128u;
    const uint d5 = uint(simd_lane) + 160u;
    const uint d6 = uint(simd_lane) + 192u;
    const uint d7 = uint(simd_lane) + 224u;
    const float4 q0 = float4(query[query_start+d0], query[query_start+256u+d0], query[query_start+512u+d0], query[query_start+768u+d0]);
    const float4 q1 = float4(query[query_start+d1], query[query_start+256u+d1], query[query_start+512u+d1], query[query_start+768u+d1]);
    const float4 q2 = float4(query[query_start+d2], query[query_start+256u+d2], query[query_start+512u+d2], query[query_start+768u+d2]);
    const float4 q3 = float4(query[query_start+d3], query[query_start+256u+d3], query[query_start+512u+d3], query[query_start+768u+d3]);
    const float4 q4 = float4(query[query_start+d4], query[query_start+256u+d4], query[query_start+512u+d4], query[query_start+768u+d4]);
    const float4 q5 = float4(query[query_start+d5], query[query_start+256u+d5], query[query_start+512u+d5], query[query_start+768u+d5]);
    const float4 q6 = float4(query[query_start+d6], query[query_start+256u+d6], query[query_start+512u+d6], query[query_start+768u+d6]);
    const float4 q7 = float4(query[query_start+d7], query[query_start+256u+d7], query[query_start+512u+d7], query[query_start+768u+d7]);

    threadgroup half kbuf[2][4][256];
    const uint pair_lane = sg_head * 32u + uint(simd_lane);
    const uint k_off = pair_lane * 4u;

    for (uint blk = 0u; blk < 16u; blk += 4u) {
        bool valid_b[4];
        uint slot_b[4];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint slot = slot_tile * slots_per_tg + sg_slot * 16u + blk + j;
            slot_b[j] = slot;
            int position = (slot < 2051u && slot < active_count) ? token_ids[id_start + slot] : -1;
            const bool v = slot < 2051u && metadata_valid && active_count <= 2051u
                && position >= 0 && uint(position) < args.cache_capacity
                && ulong(position) < sequence_length;
            valid_b[j] = v;
            if (v) {
                const ulong key_start = (ulong(uint(position)) * 2u + kv_head) * 256u;
                *((threadgroup half4 *)(kbuf[sg_slot][j] + k_off)) =
                    *((device const half4 *)(key_cache + key_start + k_off));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint slot = slot_b[j];
            if (slot >= 2051u) continue;
            if (!valid_b[j]) {
                if (simd_lane == 0u) {
                    const ulong out = (ulong(query_index) * 16u + first_head) * 2051u + slot;
                    logits[out] = -INFINITY;
                    logits[out + 2051u] = -INFINITY;
                    logits[out + 4102u] = -INFINITY;
                    logits[out + 6153u] = -INFINITY;
                }
            } else {
                float4 dot = 0.0f;
                dot += q0 * float(kbuf[sg_slot][j][d0]);
                dot += q1 * float(kbuf[sg_slot][j][d1]);
                dot += q2 * float(kbuf[sg_slot][j][d2]);
                dot += q3 * float(kbuf[sg_slot][j][d3]);
                dot += q4 * float(kbuf[sg_slot][j][d4]);
                dot += q5 * float(kbuf[sg_slot][j][d5]);
                dot += q6 * float(kbuf[sg_slot][j][d6]);
                dot += q7 * float(kbuf[sg_slot][j][d7]);
                const float p0 = simd_sum(dot.x);
                const float p1 = simd_sum(dot.y);
                const float p2 = simd_sum(dot.z);
                const float p3 = simd_sum(dot.w);
                if (simd_lane == 0u) {
                    const ulong out = (ulong(query_index) * 16u + first_head) * 2051u + slot;
                    logits[out] = p0 * args.scale;
                    logits[out + 2051u] = p1 * args.scale;
                    logits[out + 4102u] = p2 * args.scale;
                    logits[out + 6153u] = p3 * args.scale;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
