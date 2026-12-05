// Ordinary selected Flash prefill: production GQA4 softmax reduction followed
// by scalar GQA12 value reuse. PackedAttentionArgs ABI, unchanged F32 scalar
// slot order and gate/division expressions; no MMA or new rounding point.
// The host promotes only full N32 bands. N1..31 are retained for direct product
// qualification, not production routing. Scratch is [query_heads, query_tile]
// F32 denominators; logits are reused for masses. No per-dispatch allocation.
#include <metal_stdlib>
using namespace metal;

struct qwen4exp_qsa_value_args {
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
static_assert(sizeof(qwen4exp_qsa_value_args) == 40);

// Eight SIMD groups accumulate disjoint key subsequences for one D32 tile.
// The final F32 reduction changes PV addition order only: the cache, masses,
// softmax and gate retain their production precision. No device scratch.
[[max_total_threads_per_threadgroup(256)]]
kernel void kernel_qwen4exp_qsa_selected_value_split8_f32(
        constant qwen4exp_qsa_value_args & args [[buffer(0)]],
        device const float * query_gate_projection [[buffer(1)]],
        device const half * value_cache [[buffer(2)]],
        device const int * token_ids [[buffer(3)]],
        device const int * selected_counts [[buffer(4)]],
        device const int * status [[buffer(5)]],
        device const float * masses [[buffer(6)]],
        device float * output [[buffer(7)]],
        device const float * denominators [[buffer(8)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort simdgroup [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if (args.query_heads != 24u || args.kv_heads != 2u
            || args.head_dim != 256u || args.block_budget != 512u
            || args.ratio != 4u || args.row_stride != 2051u
            || args.query_count == 0u || args.query_count > 32u
            || group.x >= 8u || group.y >= 2u || group.z >= args.query_count) return;
    const uint query = group.z;
    const uint first_head = group.y * 12u;
    const uint d0 = group.x * 32u;
    const ulong sequence = ulong(args.start_position) + query + 1u;
    const bool valid = status[query] == 0 && selected_counts[query] == 512;
    const uint count = valid ? 2048u + uint(sequence % 4u) : 0u;
    if (!valid) {
        for (uint cell = tid; cell < 12u * 32u; cell += 256u) {
            output[(ulong(query) * 24u + first_head + cell / 32u) * 256u
                + d0 + cell % 32u] = 0.0f;
        }
        return;
    }
    float acc[12] = {};
    for (uint slot = simdgroup; slot < count; slot += 8u) {
        const int position = token_ids[ulong(query) * 2051u + slot];
        if (position < 0 || uint(position) >= args.cache_capacity
                || ulong(position) >= sequence) continue;
        const float value = float(value_cache[(ulong(position) * 2u + group.y) * 256u
            + d0 + lane]);
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 12u; ++h) {
            acc[h] += value * masses[(ulong(query) * 24u + first_head + h) * 2051u + slot];
        }
    }
    threadgroup float partials[8u * 12u * 32u];
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 12u; ++h) {
        partials[(uint(simdgroup) * 12u + h) * 32u + lane] = acc[h];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint cell = tid; cell < 12u * 32u; cell += 256u) {
        float total = 0.0f;
        #pragma clang loop unroll(full)
        for (uint split = 0u; split < 8u; ++split) total += partials[split * 384u + cell];
        const ulong head = ulong(query) * 24u + first_head + cell / 32u;
        const uint dimension = d0 + cell % 32u;
        const float denominator = denominators[head];
        const float gate = 1.0f / (1.0f + exp(-query_gate_projection[head * 512u + 256u + dimension]));
        output[head * 256u + dimension] = denominator > 0.0f ? total / denominator * gate : 0.0f;
    }
}

inline bool qwen4exp_qsa_value_shape(constant qwen4exp_qsa_value_args & args) {
    return (args.query_heads == 24u || args.query_heads == 16u) && args.kv_heads == 2u
        && args.head_dim == 256u && args.block_budget == 512u
        && args.ratio == 4u && args.row_stride == 2051u
        && args.query_count > 0u && args.query_count <= 32u;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void kernel_qwen4exp_qsa_selected_softmax_gqa4_f32(
        constant qwen4exp_qsa_value_args & args [[buffer(0)]],
        device const int * selected_counts [[buffer(1)]],
        device const int * status [[buffer(2)]],
        device float * logits [[buffer(3)]],
        device float * denominators [[buffer(4)]],
        threadgroup float * scratch [[threadgroup(0)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_threadgroup]],
        ushort simdgroup [[simdgroup_index_in_threadgroup]],
        ushort simd_lane [[thread_index_in_simdgroup]]) {
    if (!qwen4exp_qsa_value_shape(args)
            || group.x >= args.query_heads / 8u || group.y >= 2u || group.z >= args.query_count) return;
    constexpr uint scratch_stride = 9u;
    const uint query_index = group.z;
    const uint first_head = group.y * (args.query_heads / 2u) + group.x * 4u;
    const ulong sequence_length = ulong(args.start_position) + query_index + 1u;
    const int selected_i = selected_counts[query_index];
    const bool metadata_valid = status[query_index] == 0
        && selected_i == int(args.block_budget);
    const uint id_count = metadata_valid
        ? uint(selected_i) * args.ratio + uint(sequence_length % args.ratio) : 0u;
    const ulong denominator_start = ulong(query_index) * args.query_heads + first_head;
    if (!metadata_valid || id_count == 0u || id_count > args.row_stride) {
        if (lane < 4u) denominators[denominator_start + lane] = 0.0f;
        return;
    }

    device float * logits_0 = logits
        + (ulong(query_index) * args.query_heads + first_head) * args.row_stride;
    device float * logits_1 = logits_0 + args.row_stride;
    device float * logits_2 = logits_1 + args.row_stride;
    device float * logits_3 = logits_2 + args.row_stride;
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
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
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

[[max_total_threads_per_threadgroup(256)]]
kernel void kernel_qwen4exp_qsa_selected_value_gqa12_f32(
        constant qwen4exp_qsa_value_args & args [[buffer(0)]],
        device const float * query_gate_projection [[buffer(1)]],
        device const half * value_cache [[buffer(2)]],
        device const int * token_ids [[buffer(3)]],
        device const int * selected_counts [[buffer(4)]],
        device const int * status [[buffer(5)]],
        device const float * masses [[buffer(6)]],
        device float * output [[buffer(7)]],
        device const float * denominators [[buffer(8)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_threadgroup]]) {
    if (!qwen4exp_qsa_value_shape(args) || args.query_heads != 24u
            || group.x != 0u || group.y >= 2u || group.z >= args.query_count) return;
    const uint query_index = group.z;
    const uint first_head = group.y * 12u;
    const uint sequence_length = args.start_position + query_index + 1u;
    const int selected_i = selected_counts[query_index];
    const bool metadata_valid = status[query_index] == 0
        && selected_i == int(args.block_budget);
    const uint id_count = metadata_valid
        ? uint(selected_i) * args.ratio + sequence_length % args.ratio : 0u;
    const ulong output_start = ((ulong)query_index * args.query_heads + first_head)
        * args.head_dim;
    if (!metadata_valid || id_count == 0u || id_count > args.row_stride) {
        for (uint head = 0u; head < 12u; ++head) {
            output[output_start + (ulong)head * args.head_dim + lane] = 0.0f;
        }
        return;
    }

    device const float * logits_0 = masses
        + ((ulong)query_index * args.query_heads + first_head) * args.row_stride;
    device const float * logits_1 = logits_0 + args.row_stride;
    device const float * logits_2 = logits_1 + args.row_stride;
    device const float * logits_3 = logits_2 + args.row_stride;
    device const float * logits_4 = logits_3 + args.row_stride;
    device const float * logits_5 = logits_4 + args.row_stride;
    device const float * logits_6 = logits_5 + args.row_stride;
    device const float * logits_7 = logits_6 + args.row_stride;
    device const float * logits_8 = logits_7 + args.row_stride;
    device const float * logits_9 = logits_8 + args.row_stride;
    device const float * logits_10 = logits_9 + args.row_stride;
    device const float * logits_11 = logits_10 + args.row_stride;
    const ulong id_start = (ulong)query_index * args.row_stride;
    float accumulator_0 = 0.0f;
    float accumulator_1 = 0.0f;
    float accumulator_2 = 0.0f;
    float accumulator_3 = 0.0f;
    float accumulator_4 = 0.0f;
    float accumulator_5 = 0.0f;
    float accumulator_6 = 0.0f;
    float accumulator_7 = 0.0f;
    float accumulator_8 = 0.0f;
    float accumulator_9 = 0.0f;
    float accumulator_10 = 0.0f;
    float accumulator_11 = 0.0f;
    for (uint slot = 0u; slot < id_count; ++slot) {
        const int position = token_ids[id_start + slot];
        if (position < 0
                || uint(position) >= args.cache_capacity
                || uint(position) >= sequence_length) continue;
        const ulong value_start = ((ulong)uint(position) * args.kv_heads + group.y)
            * args.head_dim;
        const float value = float(value_cache[value_start + lane]);
        accumulator_0 += value * logits_0[slot];
        accumulator_1 += value * logits_1[slot];
        accumulator_2 += value * logits_2[slot];
        accumulator_3 += value * logits_3[slot];
        accumulator_4 += value * logits_4[slot];
        accumulator_5 += value * logits_5[slot];
        accumulator_6 += value * logits_6[slot];
        accumulator_7 += value * logits_7[slot];
        accumulator_8 += value * logits_8[slot];
        accumulator_9 += value * logits_9[slot];
        accumulator_10 += value * logits_10[slot];
        accumulator_11 += value * logits_11[slot];
    }
    const ulong gate_start = ((ulong)query_index * args.query_heads + first_head)
        * args.head_dim * 2u + args.head_dim + lane;
    const ulong gate_stride = args.head_dim * 2u;
    const float gate_0 = 1.0f / (1.0f + exp(-query_gate_projection[gate_start]));
    const float gate_1 = 1.0f / (1.0f + exp(-query_gate_projection[gate_start + gate_stride]));
    const float gate_2 = 1.0f / (1.0f + exp(-query_gate_projection[gate_start + 2u * gate_stride]));
    const float gate_3 = 1.0f / (1.0f + exp(-query_gate_projection[gate_start + 3u * gate_stride]));
    const float gate_4 = 1.0f / (1.0f + exp(-query_gate_projection[gate_start + 4u * gate_stride]));
    const float gate_5 = 1.0f / (1.0f + exp(-query_gate_projection[gate_start + 5u * gate_stride]));
    const float gate_6 = 1.0f / (1.0f + exp(-query_gate_projection[gate_start + 6u * gate_stride]));
    const float gate_7 = 1.0f / (1.0f + exp(-query_gate_projection[gate_start + 7u * gate_stride]));
    const float gate_8 = 1.0f / (1.0f + exp(-query_gate_projection[gate_start + 8u * gate_stride]));
    const float gate_9 = 1.0f / (1.0f + exp(-query_gate_projection[gate_start + 9u * gate_stride]));
    const float gate_10 = 1.0f / (1.0f + exp(-query_gate_projection[gate_start + 10u * gate_stride]));
    const float gate_11 = 1.0f / (1.0f + exp(-query_gate_projection[gate_start + 11u * gate_stride]));
    const ulong denominator_start = (ulong)query_index * args.query_heads + first_head;
    const float denominator_0 = denominators[denominator_start];
    const float denominator_1 = denominators[denominator_start + 1u];
    const float denominator_2 = denominators[denominator_start + 2u];
    const float denominator_3 = denominators[denominator_start + 3u];
    const float denominator_4 = denominators[denominator_start + 4u];
    const float denominator_5 = denominators[denominator_start + 5u];
    const float denominator_6 = denominators[denominator_start + 6u];
    const float denominator_7 = denominators[denominator_start + 7u];
    const float denominator_8 = denominators[denominator_start + 8u];
    const float denominator_9 = denominators[denominator_start + 9u];
    const float denominator_10 = denominators[denominator_start + 10u];
    const float denominator_11 = denominators[denominator_start + 11u];
    output[output_start + lane] = denominator_0 > 0.0f
        ? accumulator_0 / denominator_0 * gate_0 : 0.0f;
    output[output_start + args.head_dim + lane] = denominator_1 > 0.0f
        ? accumulator_1 / denominator_1 * gate_1 : 0.0f;
    output[output_start + 2u * args.head_dim + lane] = denominator_2 > 0.0f
        ? accumulator_2 / denominator_2 * gate_2 : 0.0f;
    output[output_start + 3u * args.head_dim + lane] = denominator_3 > 0.0f
        ? accumulator_3 / denominator_3 * gate_3 : 0.0f;
    output[output_start + 4u * args.head_dim + lane] = denominator_4 > 0.0f
        ? accumulator_4 / denominator_4 * gate_4 : 0.0f;
    output[output_start + 5u * args.head_dim + lane] = denominator_5 > 0.0f
        ? accumulator_5 / denominator_5 * gate_5 : 0.0f;
    output[output_start + 6u * args.head_dim + lane] = denominator_6 > 0.0f
        ? accumulator_6 / denominator_6 * gate_6 : 0.0f;
    output[output_start + 7u * args.head_dim + lane] = denominator_7 > 0.0f
        ? accumulator_7 / denominator_7 * gate_7 : 0.0f;
    output[output_start + 8u * args.head_dim + lane] = denominator_8 > 0.0f
        ? accumulator_8 / denominator_8 * gate_8 : 0.0f;
    output[output_start + 9u * args.head_dim + lane] = denominator_9 > 0.0f
        ? accumulator_9 / denominator_9 * gate_9 : 0.0f;
    output[output_start + 10u * args.head_dim + lane] = denominator_10 > 0.0f
        ? accumulator_10 / denominator_10 * gate_10 : 0.0f;
    output[output_start + 11u * args.head_dim + lane] = denominator_11 > 0.0f
        ? accumulator_11 / denominator_11 * gate_11 : 0.0f;
}


// GQA8 chronological value reuse. One F32 accumulator per query head and
// dimension, same slot order, masses and gate/division as GQA4. No split or
// narrowing. One 256-lane threadgroup covers one KV head and query.
[[max_total_threads_per_threadgroup(256)]]
kernel void kernel_qwen4exp_qsa_selected_value_gqa8_f32(
        constant qwen4exp_qsa_value_args & args [[buffer(0)]],
        device const float * query_gate_projection [[buffer(1)]],
        device const half * value_cache [[buffer(2)]],
        device const int * token_ids [[buffer(3)]],
        device const int * selected_counts [[buffer(4)]],
        device const int * status [[buffer(5)]],
        device const float * masses [[buffer(6)]],
        device float * output [[buffer(7)]],
        device const float * denominators [[buffer(8)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_threadgroup]]) {
    if (!qwen4exp_qsa_value_shape(args) || args.query_heads != 16u
            || group.x != 0u || group.y >= 2u || group.z >= args.query_count) return;
    const uint query = group.z;
    const uint first_head = group.y * 8u;
    const uint sequence = args.start_position + query + 1u;
    const bool valid = status[query] == 0 && selected_counts[query] == int(args.block_budget);
    const uint count = valid ? args.block_budget * args.ratio + sequence % args.ratio : 0u;
    const ulong head_base = ulong(query) * args.query_heads + first_head;
    if (!valid || count == 0u || count > args.row_stride) {
        for (uint h = 0u; h < 8u; ++h) output[(head_base + h) * 256u + lane] = 0.0f;
        return;
    }
    float acc[8] = {};
    const ulong id_base = ulong(query) * args.row_stride;
    for (uint slot = 0u; slot < count; ++slot) {
        const int position = token_ids[id_base + slot];
        if (position < 0 || uint(position) >= args.cache_capacity
                || uint(position) >= sequence) continue;
        const float v = float(value_cache[(ulong(uint(position)) * 2u + group.y) * 256u + lane]);
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 8u; ++h) {
            acc[h] += v * masses[(head_base + h) * args.row_stride + slot];
        }
    }
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 8u; ++h) {
        const ulong head = head_base + h;
        const float denom = denominators[head];
        const float gate = 1.0f / (1.0f + exp(-query_gate_projection[head * 512u + 256u + lane]));
        output[head * 256u + lane] = denom > 0.0f ? acc[h] / denom * gate : 0.0f;
    }
}
