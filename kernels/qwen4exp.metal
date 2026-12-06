// Qwen3.8-Flash-Next architecture kernels.

#include <metal_stdlib>
using namespace metal;

struct hc_norm_args {
    uint branch_count;
    uint hidden_size;
    float eps;
};

struct hc_low_args {
    uint count;
    float inverse_branches;
};

struct hc_branch_args {
    uint branch_count;
    uint hidden_size;
};

inline void fn_hc_rms_norm(constant hc_norm_args & args,
        device const float * input, device const float * weight,
        device float * normalized, threadgroup float * partial,
        uint branch, uint tid, ushort simdgroup, ushort lane, uint thread_count) {
    if (branch >= args.branch_count) return;
    const ulong base = (ulong)branch * args.hidden_size;
    float sum_square = 0.0f;
    for (uint hidden = tid; hidden < args.hidden_size; hidden += thread_count) {
        const float value = input[base + hidden];
        sum_square += value * value;
    }
    sum_square = simd_sum(sum_square);
    if (lane == 0) partial[simdgroup] = sum_square;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    sum_square = lane < (thread_count + 31u) / 32u ? partial[lane] : 0.0f;
    sum_square = simd_sum(sum_square);
    const float scale = rsqrt(sum_square / float(args.hidden_size) + args.eps);
    for (uint hidden = tid; hidden < args.hidden_size; hidden += thread_count) {
        const ulong index = base + hidden;
        normalized[index] = input[index] * scale * weight[index];
    }
}

kernel void kernel_qwen4exp_hc_rms_norm_f32(
        constant hc_norm_args & args [[buffer(0)]],
        device const float * input [[buffer(1)]],
        device const float * weight [[buffer(2)]],
        device float * normalized [[buffer(3)]],
        threadgroup float * partial [[threadgroup(0)]],
        uint branch [[threadgroup_position_in_grid]],
        uint tid [[thread_position_in_threadgroup]],
        ushort simdgroup [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        uint thread_count [[threads_per_threadgroup]]) {
    fn_hc_rms_norm(args, input, weight, normalized, partial, branch, tid, simdgroup, lane, thread_count);
}

kernel void kernel_qwen4exp_hc_rms_norm_batch(
        constant hc_norm_args & args [[buffer(0)]],
        device const float * input0 [[buffer(1)]],
        device const float * input1 [[buffer(2)]],
        device const float * input2 [[buffer(3)]],
        device const float * input3 [[buffer(4)]],
        device const float * weight [[buffer(5)]],
        device float * normalized0 [[buffer(6)]],
        device float * normalized1 [[buffer(7)]],
        device float * normalized2 [[buffer(8)]],
        device float * normalized3 [[buffer(9)]],
        threadgroup float * partial [[threadgroup(0)]],
        uint2 group [[threadgroup_position_in_grid]],
        uint2 local [[thread_position_in_threadgroup]],
        ushort simdgroup [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        uint2 threads [[threads_per_threadgroup]]) {
    const uint seq = group.y;
    fn_hc_rms_norm(args, seq == 0 ? input0 : seq == 1 ? input1 : seq == 2 ? input2 : input3, weight, seq == 0 ? normalized0 : seq == 1 ? normalized1 : seq == 2 ? normalized2 : normalized3, partial, group.x, local.x, simdgroup, lane, threads.x);
}

kernel void kernel_qwen4exp_hc_low_silu_f32(
        constant hc_low_args & args [[buffer(0)]],
        device float * values [[buffer(1)]],
        uint index [[thread_position_in_grid]]) {
    if (index >= args.count) return;
    const float value = values[index] * args.inverse_branches;
    values[index] = value / (1.0f + exp(-value));
}

kernel void kernel_qwen4exp_hc_gated_mean_f32(
        constant hc_branch_args & args [[buffer(0)]],
        device const float * normalized [[buffer(1)]],
        device const float * raw_gate [[buffer(2)]],
        device float * mixed [[buffer(3)]],
        uint hidden [[thread_position_in_grid]]) {
    if (hidden >= args.hidden_size) return;
    float sum = 0.0f;
    for (uint branch = 0; branch < args.branch_count; ++branch) {
        const ulong index = (ulong)branch * args.hidden_size + hidden;
        const float gate = 1.0f / (1.0f + exp(-raw_gate[index]));
        sum += gate * normalized[index];
    }
    mixed[hidden] = sum / float(args.branch_count);
}

struct hc_packed_branch_args {
    uint n_tokens;
    uint branch_count;
    uint hidden_size;
};

kernel void kernel_qwen4exp_hc_repeat_packed_f32(
        constant hc_packed_branch_args & args [[buffer(0)]],
        device const float * embedding [[buffer(1)]],
        device float * hyper_residual [[buffer(2)]],
        uint index [[thread_position_in_grid]]) {
    const uint count = args.n_tokens * args.branch_count * args.hidden_size;
    if (index >= count) return;
    const uint hidden = index % args.hidden_size;
    const uint row = index / args.hidden_size;
    const uint token = row / args.branch_count;
    hyper_residual[index] = embedding[(ulong)token * args.hidden_size + hidden];
}

kernel void kernel_qwen4exp_hc_gated_mean_packed_f32(
        constant hc_packed_branch_args & args [[buffer(0)]],
        device const float * normalized [[buffer(1)]],
        device const float * raw_gate [[buffer(2)]],
        device float * mixed [[buffer(3)]],
        uint index [[thread_position_in_grid]]) {
    const uint count = args.n_tokens * args.hidden_size;
    if (index >= count) return;
    const uint token = index / args.hidden_size;
    const uint hidden = index % args.hidden_size;
    float sum = 0.0f;
    for (uint branch = 0; branch < args.branch_count; ++branch) {
        const ulong source = ((ulong)token * args.branch_count + branch)
            * args.hidden_size + hidden;
        const float gate = 1.0f / (1.0f + exp(-raw_gate[source]));
        sum += gate * normalized[source];
    }
    mixed[(ulong)token * args.hidden_size + hidden] =
        sum / float(args.branch_count);
}

kernel void kernel_qwen4exp_hc_inject_f32(
        constant hc_branch_args & args [[buffer(0)]],
        device const float * block_output [[buffer(1)]],
        device const float * raw_injection [[buffer(2)]],
        device float * residual [[buffer(3)]],
        uint2 index [[thread_position_in_grid]]) {
    const uint hidden = index.x;
    const uint branch = index.y;
    if (hidden >= args.hidden_size || branch >= args.branch_count) return;
    const float value = raw_injection[branch] / float(args.branch_count);
    const float injection = 2.0f / (1.0f + exp(-value));
    residual[(ulong)branch * args.hidden_size + hidden] += block_output[hidden] * injection;
}

// Fused hyper-connection combine: one threadgroup per branch computes that
// branch's injection coefficient from the F32 inject projection over the
// normalized hyper vector, then adds the block output into its residual
// branch, replacing the inject mat-vec and the injection add.
kernel void kernel_qwen4exp_hc_combine_f32(
        constant hc_branch_args & args [[buffer(0)]],
        device const float * inject_weight [[buffer(1)]],
        device const float * normalized [[buffer(2)]],
        device const float * block_output [[buffer(3)]],
        device float * residual [[buffer(4)]],
        device float * raw_injection [[buffer(5)]],
        threadgroup float * partial [[threadgroup(0)]],
        uint branch [[threadgroup_position_in_grid]],
        uint tid [[thread_position_in_threadgroup]],
        uint thread_count [[threads_per_threadgroup]],
        ushort simdgroup [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if (branch >= args.branch_count) return;
    const uint hyper = args.branch_count * args.hidden_size;
    device const float * weight = inject_weight + (ulong)branch * hyper;
    float dot = 0.0f;
    for (uint k = tid; k < hyper; k += thread_count) {
        dot += weight[k] * normalized[k];
    }
    dot = simd_sum(dot);
    if (lane == 0) partial[simdgroup] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint simdgroups = (thread_count + 31u) / 32u;
    if (simdgroup == 0) {
        float total = lane < simdgroups ? partial[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) partial[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) raw_injection[branch] = partial[0];
    const float value = partial[0] / float(args.branch_count);
    const float injection = 2.0f / (1.0f + exp(-value));
    device float * branch_residual = residual + (ulong)branch * args.hidden_size;
    for (uint hidden = tid; hidden < args.hidden_size; hidden += thread_count) {
        branch_residual[hidden] += block_output[hidden] * injection;
    }
}

kernel void kernel_qwen4exp_hc_inject_packed_f32(
        constant hc_packed_branch_args & args [[buffer(0)]],
        device const float * block_output [[buffer(1)]],
        device const float * raw_injection [[buffer(2)]],
        device float * residual [[buffer(3)]],
        uint index [[thread_position_in_grid]]) {
    const uint count = args.n_tokens * args.branch_count * args.hidden_size;
    if (index >= count) return;
    const uint hidden = index % args.hidden_size;
    const uint row = index / args.hidden_size;
    const uint branch = row % args.branch_count;
    const uint token = row / args.branch_count;
    const float value = raw_injection[(ulong)token * args.branch_count + branch]
        / float(args.branch_count);
    const float injection = 2.0f / (1.0f + exp(-value));
    residual[((ulong)token * args.branch_count + branch) * args.hidden_size + hidden]
        += block_output[(ulong)token * args.hidden_size + hidden] * injection;
}

struct qwen4exp_ple_gate_args {
    uint branch_count;
    uint hidden_size;
};

inline float qwen4exp_ple_apply_gate(
        constant qwen4exp_ple_gate_args & args,
        device const float * key,
        device const float * query,
        device const float * value,
        device float * gated,
        threadgroup float * partial,
        uint branch,
        uint tid,
        ushort simdgroup,
        ushort lane,
        uint thread_count) {
    const ulong base = (ulong)branch * args.hidden_size;
    float dot = 0.0f;
    for (uint hidden = tid; hidden < args.hidden_size; hidden += thread_count) {
        dot += key[base + hidden] * query[base + hidden];
    }
    dot = simd_sum(dot);
    if (lane == 0) partial[simdgroup] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simdgroup == 0) {
        const uint simdgroups = (thread_count + 31u) / 32u;
        const float candidate = uint(lane) < simdgroups ? partial[lane] : 0.0f;
        const float total = simd_sum(candidate);
        if (lane == 0) partial[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float score = partial[0] * rsqrt(float(args.hidden_size));
    float transformed = 0.0f;
    if (score > 0.0f) {
        transformed = sqrt(max(score, 1.0e-6f));
    } else if (score < 0.0f) {
        transformed = -sqrt(max(-score, 1.0e-6f));
    }
    const float gate = 1.0f / (1.0f + exp(-transformed));
    for (uint hidden = tid; hidden < args.hidden_size; hidden += thread_count) {
        gated[base + hidden] = value[hidden] * gate;
    }
    return gate;
}

kernel void kernel_qwen4exp_ple_gate_f32(
        constant qwen4exp_ple_gate_args & args [[buffer(0)]],
        device const float * key [[buffer(1)]],
        device const float * query [[buffer(2)]],
        device const float * value [[buffer(3)]],
        device float * gated [[buffer(4)]],
        threadgroup float * partial [[threadgroup(0)]],
        uint branch [[threadgroup_position_in_grid]],
        uint tid [[thread_position_in_threadgroup]],
        ushort simdgroup [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        uint thread_count [[threads_per_threadgroup]]) {
    if (branch >= args.branch_count) return;
    qwen4exp_ple_apply_gate(args, key, query, value, gated, partial, branch, tid, simdgroup, lane, thread_count);
}

kernel void kernel_qwen4exp_ple_gate_capture_f32(
        constant qwen4exp_ple_gate_args & args [[buffer(0)]],
        device const float * key [[buffer(1)]],
        device const float * query [[buffer(2)]],
        device const float * value [[buffer(3)]],
        device float * gated [[buffer(4)]],
        device float * branch_gates [[buffer(5)]],
        threadgroup float * partial [[threadgroup(0)]],
        uint branch [[threadgroup_position_in_grid]],
        uint tid [[thread_position_in_threadgroup]],
        ushort simdgroup [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        uint thread_count [[threads_per_threadgroup]]) {
    if (branch >= args.branch_count) return;
    const float gate = qwen4exp_ple_apply_gate(
        args, key, query, value, gated, partial, branch, tid, simdgroup, lane, thread_count);
    if (tid == 0) branch_gates[branch] = gate;
}

struct qwen4exp_ple_packed_norm_args {
    uint n_tokens;
    uint branch_count;
    uint hidden_size;
    float eps;
};

kernel void kernel_qwen4exp_ple_grouped_rms_norm_packed_f32(
        constant qwen4exp_ple_packed_norm_args & args [[buffer(0)]],
        device const float * input [[buffer(1)]],
        device const float * weight [[buffer(2)]],
        device float * output [[buffer(3)]],
        threadgroup float * partial [[threadgroup(0)]],
        uint group [[threadgroup_position_in_grid]],
        uint tid [[thread_position_in_threadgroup]],
        ushort simdgroup [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        uint thread_count [[threads_per_threadgroup]]) {
    const uint branch = group % args.branch_count;
    const uint token = group / args.branch_count;
    if (branch >= args.branch_count || token >= args.n_tokens) return;
    const ulong base = ((ulong)token * args.branch_count + branch) * args.hidden_size;
    const ulong weight_base = (ulong)branch * args.hidden_size;
    float sum_square = 0.0f;
    for (uint hidden = tid; hidden < args.hidden_size; hidden += thread_count) {
        const float value = input[base + hidden];
        sum_square += value * value;
    }
    sum_square = simd_sum(sum_square);
    if (lane == 0) partial[simdgroup] = sum_square;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    sum_square = lane < (thread_count + 31u) / 32u ? partial[lane] : 0.0f;
    sum_square = simd_sum(sum_square);
    const float scale = rsqrt(sum_square / float(args.hidden_size) + args.eps);
    for (uint hidden = tid; hidden < args.hidden_size; hidden += thread_count) {
        const ulong index = base + hidden;
        output[index] = input[index] * scale * weight[weight_base + hidden];
    }
}

struct qwen4exp_ple_packed_gate_args {
    uint n_tokens;
    uint branch_count;
    uint hidden_size;
};

kernel void kernel_qwen4exp_ple_gate_packed_f32(
        constant qwen4exp_ple_packed_gate_args & args [[buffer(0)]],
        device const float * key [[buffer(1)]],
        device const float * query [[buffer(2)]],
        device const float * value [[buffer(3)]],
        device float * gated [[buffer(4)]],
        threadgroup float * partial [[threadgroup(0)]],
        uint group [[threadgroup_position_in_grid]],
        uint tid [[thread_position_in_threadgroup]],
        ushort simdgroup [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        uint thread_count [[threads_per_threadgroup]]) {
    const uint branch = group % args.branch_count;
    const uint token = group / args.branch_count;
    if (branch >= args.branch_count || token >= args.n_tokens) return;
    const ulong base = ((ulong)token * args.branch_count + branch) * args.hidden_size;
    float dot = 0.0f;
    for (uint hidden = tid; hidden < args.hidden_size; hidden += thread_count) {
        dot += key[base + hidden] * query[base + hidden];
    }
    dot = simd_sum(dot);
    if (lane == 0) partial[simdgroup] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simdgroup == 0) {
        const uint simdgroups = (thread_count + 31u) / 32u;
        const float candidate = uint(lane) < simdgroups ? partial[lane] : 0.0f;
        const float total = simd_sum(candidate);
        if (lane == 0) partial[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float score = partial[0] * rsqrt(float(args.hidden_size));
    float transformed = 0.0f;
    if (score > 0.0f) {
        transformed = sqrt(max(score, 1.0e-6f));
    } else if (score < 0.0f) {
        transformed = -sqrt(max(-score, 1.0e-6f));
    }
    const float gate = 1.0f / (1.0f + exp(-transformed));
    const ulong value_base = (ulong)token * args.hidden_size;
    for (uint hidden = tid; hidden < args.hidden_size; hidden += thread_count) {
        gated[base + hidden] = value[value_base + hidden] * gate;
    }
}

struct qwen4exp_ple_conv_args {
    uint channels;
    uint history_len;
    uint kernel_size;
    uint dilation;
};

kernel void kernel_qwen4exp_ple_conv_epilogue_f32(
        constant qwen4exp_ple_conv_args & args [[buffer(0)]],
        device const float * input [[buffer(1)]],
        device const float * weight [[buffer(2)]],
        device float * state [[buffer(3)]],
        device const float * residual [[buffer(4)]],
        device const float * gated [[buffer(5)]],
        device float * raw_output [[buffer(6)]],
        device float * output [[buffer(7)]],
        uint channel [[thread_position_in_grid]]) {
    if (channel >= args.channels) return;
    const ulong state_base = (ulong)channel * args.history_len;
    const ulong weight_base = (ulong)channel * args.kernel_size;
    float convolution = 0.0f;
    for (uint tap = 0; tap < args.kernel_size; ++tap) {
        const uint lag = (args.kernel_size - 1u - tap) * args.dilation;
        const float value = lag == 0u
            ? input[channel]
            : state[state_base + args.history_len - lag];
        convolution += weight[weight_base + tap] * value;
    }
    raw_output[channel] = convolution;
    const float activated = convolution / (1.0f + exp(-convolution));
    output[channel] = residual[channel] + gated[channel] + activated;

    if (args.history_len > 0u) {
        for (uint slot = 0; slot + 1u < args.history_len; ++slot) {
            state[state_base + slot] = state[state_base + slot + 1u];
        }
        state[state_base + args.history_len - 1u] = input[channel];
    }
}

struct qwen4exp_ple_packed_conv_args {
    uint n_tokens;
    uint channels;
    uint history_len;
    uint kernel_size;
    uint dilation;
};

kernel void kernel_qwen4exp_ple_conv_epilogue_packed_f32(
        constant qwen4exp_ple_packed_conv_args & args [[buffer(0)]],
        device const float * input [[buffer(1)]],
        device const float * weight [[buffer(2)]],
        device float * state [[buffer(3)]],
        device const float * residual [[buffer(4)]],
        device const float * gated [[buffer(5)]],
        device float * raw_output [[buffer(6)]],
        device float * output [[buffer(7)]],
        uint channel [[thread_position_in_grid]]) {
    if (channel >= args.channels) return;
    const ulong state_base = (ulong)channel * args.history_len;
    const ulong weight_base = (ulong)channel * args.kernel_size;
    for (uint token = 0; token < args.n_tokens; ++token) {
        const ulong token_base = (ulong)token * args.channels;
        float convolution = 0.0f;
        for (uint tap = 0; tap < args.kernel_size; ++tap) {
            const uint lag = (args.kernel_size - 1u - tap) * args.dilation;
            const float value = lag == 0u
                ? input[token_base + channel]
                : state[state_base + args.history_len - lag];
            convolution += weight[weight_base + tap] * value;
        }
        raw_output[token_base + channel] = convolution;
        const float activated = convolution / (1.0f + exp(-convolution));
        output[token_base + channel] = residual[token_base + channel]
            + gated[token_base + channel] + activated;

        if (args.history_len > 0u) {
            for (uint slot = 0; slot + 1u < args.history_len; ++slot) {
                state[state_base + slot] = state[state_base + slot + 1u];
            }
            state[state_base + args.history_len - 1u] = input[token_base + channel];
        }
    }
}

struct qwen4exp_gdn_norm_args {
    uint n_heads;
    float eps;
};

inline void fn_gdn_rms_gated_body(constant qwen4exp_gdn_norm_args &args, device const float *input,
                                  device const float *weight, device const float *gate, device float *output,
                                  uint2 tgpig, uint2 tpitg, ushort tiisg) {
    constexpr uint HEAD_DIM = 128;
    constexpr uint ROWS_PER_TG = 4;
    const uint head = tgpig.x * ROWS_PER_TG + tpitg.y;
    if (head >= args.n_heads) return;

    device const float * input_head = input + (ulong)head * HEAD_DIM;
    device const float * gate_head = gate + (ulong)head * HEAD_DIM;
    device float * output_head = output + (ulong)head * HEAD_DIM;

    float sumsq = 0.0f;
    for (uint lane = tiisg; lane < HEAD_DIM; lane += 32) {
        const float value = input_head[lane];
        sumsq += value * value;
    }
    sumsq = simd_sum(sumsq);
    const float scale = 1.0f / sqrt(sumsq / float(HEAD_DIM) + args.eps);

    for (uint lane = tiisg; lane < HEAD_DIM; lane += 32) {
        const float normalized = input_head[lane] * scale * weight[lane];
        const float sigmoid_gate = 1.0f / (1.0f + exp(-gate_head[lane]));
        output_head[lane] = normalized * sigmoid_gate;
    }
}
kernel void kernel_qwen4exp_gdn_rmsnorm_sigmoid_hd128_r4_f32(
        constant qwen4exp_gdn_norm_args &args [[buffer(0)]], device const float *input [[buffer(1)]],
        device const float *weight [[buffer(2)]], device const float *gate [[buffer(3)]],
        device float *output [[buffer(4)]], uint2 tgpig [[threadgroup_position_in_grid]],
        uint2 tpitg [[thread_position_in_threadgroup]], ushort tiisg [[thread_index_in_simdgroup]]) {
    fn_gdn_rms_gated_body(args, input, weight, gate, output, tgpig, tpitg, tiisg);
}

struct qwen4exp_qsa_rope_args {
    uint head_count;
    uint head_dim;
    uint rotary_dim;
    uint position;
    float theta;
    float eps;
};

struct qwen4exp_qsa_pending_args {
    uint head_dim;
    uint slot;
};

struct qwen4exp_qsa_pool_args {
    uint ratio;
    uint head_dim;
    uint rotary_dim;
    uint block;
    float theta;
    float eps;
};

struct qwen4exp_qsa_packed_index_args {
    uint start_position;
    uint n_tokens;
    uint ratio;
    uint head_dim;
    uint rotary_dim;
    uint first_block;
    uint block_count;
    uint block_capacity;
    float theta;
    float eps;
};

struct qwen4exp_qsa_index_score_args {
    uint visible_blocks;
};

struct qwen4exp_qsa_packed_query_args {
    uint start_position;
    uint query_count;
    uint head_count;
    uint head_dim;
    uint rotary_dim;
    float theta;
    float eps;
};

struct qwen4exp_qsa_packed_score_args {
    uint start_position;
    uint query_count;
    uint ratio;
    uint block_capacity;
};

struct qwen4exp_qsa_ids_args {
    uint block_budget;
    uint visible_blocks;
    uint ratio;
    uint sequence_length;
    uint output_width;
};

struct qwen4exp_qsa_packed_ids_args {
    uint start_position;
    uint query_count;
    uint block_budget;
    uint ratio;
    uint output_width;
};

struct qwen4exp_qsa_qgate_args {
    uint head_count;
    uint head_dim;
    uint rotary_dim;
    uint position;
    float theta;
    float eps;
};

struct qwen4exp_qsa_publish_args {
    uint width;
    uint position;
};

struct qwen4exp_qsa_attention_args {
    uint query_heads;
    uint kv_heads;
    uint head_dim;
    uint id_count;
    uint row_stride;
    uint cache_capacity;
    float scale;
};

struct qwen4exp_qsa_packed_attention_args {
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

struct qwen4exp_qsa_selected_audit_args {
    uint query_count;
    uint band_ordinal;
    int expected_selected_count;
    int count_mismatch_status;
    int order_mismatch_status;
};

struct qwen4exp_qsa_selected_reset_args {
    uint query_count;
};

static inline float qwen4exp_qsa_rope_value(
        device const float * row,
        device const float * weight,
        uint lane,
        uint rotary_dim,
        uint position,
        float theta) {
    if (lane >= rotary_dim) return row[lane] * weight[lane];
    const uint half_dim = rotary_dim / 2u;
    const uint pair = lane % half_dim;
    const float frequency = pow(theta, -2.0f * float(pair) / float(rotary_dim));
    const float angle = float(position) * frequency;
    const float cosine = cos(angle);
    const float sine = sin(angle);
    if (lane < half_dim) {
        return row[pair] * weight[pair] * cosine
            - row[pair + half_dim] * weight[pair + half_dim] * sine;
    }
    return row[pair + half_dim] * weight[pair + half_dim] * cosine
        + row[pair] * weight[pair] * sine;
}


kernel void kernel_qwen4exp_qsa_norm_rope_f32(
        constant qwen4exp_qsa_rope_args & args [[buffer(0)]],
        device const float * input [[buffer(1)]],
        device const float * weight [[buffer(2)]],
        device float * output [[buffer(3)]],
        uint index [[thread_position_in_grid]]) {
    const uint width = args.head_count * args.head_dim;
    if (index >= width) return;
    const uint head = index / args.head_dim;
    const uint lane = index % args.head_dim;
    device const float * row = input + (ulong)head * args.head_dim;
    float sum_square = 0.0f;
    for (uint inner = 0u; inner < args.head_dim; ++inner) {
        const float value = row[inner];
        sum_square += value * value;
    }
    const float norm = rsqrt(sum_square / float(args.head_dim) + args.eps);
    output[index] = qwen4exp_qsa_rope_value(
        row, weight, lane, args.rotary_dim, args.position, args.theta) * norm;
}

kernel void kernel_qwen4exp_qsa_norm_rope_packed_f32(
        constant qwen4exp_qsa_packed_query_args & args [[buffer(0)]],
        device const float * input [[buffer(1)]],
        device const float * weight [[buffer(2)]],
        device float * output [[buffer(3)]],
        uint index [[thread_position_in_grid]]) {
    const uint width = args.head_count * args.head_dim;
    const ulong count = (ulong)width * args.query_count;
    if ((ulong)index >= count) return;
    const uint query = index / width;
    const uint local = index % width;
    const uint head = local / args.head_dim;
    const uint lane = local % args.head_dim;
    device const float * row = input
        + (ulong)query * width + (ulong)head * args.head_dim;
    float sum_square = 0.0f;
    for (uint inner = 0u; inner < args.head_dim; ++inner) {
        const float value = row[inner];
        sum_square += value * value;
    }
    const float norm = rsqrt(sum_square / float(args.head_dim) + args.eps);
    output[index] = qwen4exp_qsa_rope_value(
        row,
        weight,
        lane,
        args.rotary_dim,
        args.start_position + query,
        args.theta) * norm;
}

kernel void kernel_qwen4exp_qsa_write_pending_f32(
        constant qwen4exp_qsa_pending_args & args [[buffer(0)]],
        device const float * raw_key [[buffer(1)]],
        device float * pending [[buffer(2)]],
        uint lane [[thread_position_in_grid]]) {
    if (lane >= args.head_dim) return;
    pending[(ulong)args.slot * args.head_dim + lane] = raw_key[lane];
}

kernel void kernel_qwen4exp_qsa_pool_publish_f16(
        constant qwen4exp_qsa_pool_args & args [[buffer(0)]],
        device const float * pending [[buffer(1)]],
        device const float * weight [[buffer(2)]],
        device half * compressed [[buffer(3)]],
        uint index [[thread_position_in_grid]]) {
    if (index != 0u) return;
    float sum_square = 0.0f;
    for (uint lane = 0u; lane < args.head_dim; ++lane) {
        float sum = 0.0f;
        for (uint slot = 0u; slot < args.ratio; ++slot) {
            sum += pending[(ulong)slot * args.head_dim + lane];
        }
        const float rounded = float(half(sum / float(args.ratio)));
        sum_square += rounded * rounded;
    }
    const float norm = rsqrt(sum_square / float(args.head_dim) + args.eps);
    const uint position = args.block * args.ratio;
    device half * destination = compressed + (ulong)args.block * args.head_dim;
    for (uint lane = 0u; lane < args.head_dim; ++lane) {
        float sum = 0.0f;
        for (uint slot = 0u; slot < args.ratio; ++slot) {
            sum += pending[(ulong)slot * args.head_dim + lane];
        }
        const float rounded = float(half(sum / float(args.ratio)));
        float rotated = rounded * weight[lane];
        if (lane < args.rotary_dim) {
            const uint half_dim = args.rotary_dim / 2u;
            const uint pair = lane % half_dim;
            float paired_sum = 0.0f;
            for (uint slot = 0u; slot < args.ratio; ++slot) {
                paired_sum += pending[(ulong)slot * args.head_dim
                    + pair + (lane < half_dim ? half_dim : 0u)];
            }
            const float paired = float(half(paired_sum / float(args.ratio)));
            const float frequency = pow(args.theta,
                -2.0f * float(pair) / float(args.rotary_dim));
            const float angle = float(position) * frequency;
            rotated = lane < half_dim
                ? rounded * weight[lane] * cos(angle)
                    - paired * weight[pair + half_dim] * sin(angle)
                : rounded * weight[lane] * cos(angle)
                    + paired * weight[pair] * sin(angle);
        }
        destination[lane] = half(rotated * norm);
    }
}

// The scalar norm keeps the incumbent lane/slot FMA order. Only the
// independent RoPE/output lanes are parallel; publication still completes
// in this dispatch before index scoring can read the new block.
kernel void kernel_qwen4exp_qsa_pool_publish_parallel_f16(
        constant qwen4exp_qsa_pool_args & args [[buffer(0)]],
        device const float * pending [[buffer(1)]],
        device const float * weight [[buffer(2)]],
        device half * compressed [[buffer(3)]],
        uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float shared_norm;
    if (lane == 0u) {
        float sum_square = 0.0f;
        for (uint inner = 0u; inner < args.head_dim; ++inner) {
            float sum = 0.0f;
            for (uint slot = 0u; slot < args.ratio; ++slot) {
                sum += pending[(ulong)slot * args.head_dim + inner];
            }
            const float rounded = float(half(sum / float(args.ratio)));
            sum_square += rounded * rounded;
        }
        shared_norm = rsqrt(sum_square / float(args.head_dim) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane >= args.head_dim) return;
    const float norm = shared_norm;
    const uint position = args.block * args.ratio;
    float sum = 0.0f;
    for (uint slot = 0u; slot < args.ratio; ++slot) {
        sum += pending[(ulong)slot * args.head_dim + lane];
    }
    const float rounded = float(half(sum / float(args.ratio)));
    float rotated = rounded * weight[lane];
    if (lane < args.rotary_dim) {
        const uint half_dim = args.rotary_dim / 2u;
        const uint pair = lane % half_dim;
        float paired_sum = 0.0f;
        for (uint slot = 0u; slot < args.ratio; ++slot) {
            paired_sum += pending[(ulong)slot * args.head_dim
                + pair + (lane < half_dim ? half_dim : 0u)];
        }
        const float paired = float(half(paired_sum / float(args.ratio)));
        const float frequency = pow(args.theta,
            -2.0f * float(pair) / float(args.rotary_dim));
        const float angle = float(position) * frequency;
        rotated = lane < half_dim
            ? rounded * weight[lane] * cos(angle)
                - paired * weight[pair + half_dim] * sin(angle)
            : rounded * weight[lane] * cos(angle)
                + paired * weight[pair] * sin(angle);
    }
    compressed[(ulong)args.block * args.head_dim + lane] = half(rotated * norm);
}

// Q16 singleton index preparation. Independent Q-head groups use the
// incumbent serial norm once per head. The final group writes pending and,
// if requested, publishes after its own device-memory barrier.
struct fn_qsa_index_prepare_args { uint position; uint rotary_dim; float theta; float eps; uint publish; };
kernel void kernel_qwen4exp_qsa_index_prepare_qwen4(
    constant fn_qsa_index_prepare_args & args [[buffer(0)]],
    device const float * raw_query [[buffer(1)]],
    device const float * query_weight [[buffer(2)]],
    device float * query [[buffer(3)]],
    device const float * raw_key [[buffer(4)]],
    device float * pending [[buffer(5)]],
    device const float * pool_weight [[buffer(6)]],
    device half * compressed [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float shared_norm;
    if (group < 4u) {
        device const float *row = raw_query + ulong(group)*128u;
        if (lane == 0u) {
            float sum_square = 0.0f;
            for (uint inner=0u; inner<128u; ++inner) {
                const float v=row[inner]; sum_square += v*v;
            }
            shared_norm = rsqrt(sum_square / 128.0f + args.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        query[ulong(group)*128u+lane] = qwen4exp_qsa_rope_value(row,query_weight,lane,args.rotary_dim,args.position,args.theta)*shared_norm;
        return;
    }
    pending[ulong(args.position%4u)*128u+lane] = raw_key[lane];
    if (args.publish == 0u) return;
    threadgroup_barrier(mem_flags::mem_device);
    if (lane == 0u) {
        float sum_square = 0.0f;
        for (uint inner = 0u; inner < 128u; ++inner) {
            float sum = 0.0f;
            for (uint slot = 0u; slot < 4u; ++slot) {
                sum += pending[(ulong)slot * 128u + inner];
            }
            const float rounded = float(half(sum / float(4u)));
            sum_square += rounded * rounded;
        }
        shared_norm = rsqrt(sum_square / float(128u) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane >= 128u) return;
    const float norm = shared_norm;
    const uint position = (args.position/4u) * 4u;
    float sum = 0.0f;
    for (uint slot = 0u; slot < 4u; ++slot) {
        sum += pending[(ulong)slot * 128u + lane];
    }
    const float rounded = float(half(sum / float(4u)));
    float rotated = rounded * pool_weight[lane];
    if (lane < args.rotary_dim) {
        const uint half_dim = args.rotary_dim / 2u;
        const uint pair = lane % half_dim;
        float paired_sum = 0.0f;
        for (uint slot = 0u; slot < 4u; ++slot) {
            paired_sum += pending[(ulong)slot * 128u
                + pair + (lane < half_dim ? half_dim : 0u)];
        }
        const float paired = float(half(paired_sum / float(4u)));
        const float frequency = pow(args.theta,
            -2.0f * float(pair) / float(args.rotary_dim));
        const float angle = float(position) * frequency;
        rotated = lane < half_dim
            ? rounded * pool_weight[lane] * cos(angle)
                - paired * pool_weight[pair + half_dim] * sin(angle)
            : rounded * pool_weight[lane] * cos(angle)
                + paired * pool_weight[pair] * sin(angle);
    }
    compressed[(ulong)(args.position/4u) * 128u + lane] = half(rotated * norm);
}

// Main QSA preparation: one group per Q or KV head, serial-order norm
// broadcast, then exact F32 query/gate/key and F16 cache writes.
struct fn_qsa_main_prepare_args { uint position; uint rotary_dim; float theta; float eps; };
kernel void kernel_qwen4exp_qsa_main_prepare_qwen4(
    constant fn_qsa_main_prepare_args & args [[buffer(0)]],
    device const float * projected [[buffer(1)]],
    device const float * query_weight [[buffer(2)]],
    device float * query [[buffer(3)]],
    device float * gate [[buffer(4)]],
    device const float * raw_key [[buffer(5)]],
    device const float * key_weight [[buffer(6)]],
    device float * key [[buffer(7)]],
    device const float * value [[buffer(8)]],
    device half * key_cache [[buffer(9)]],
    device half * value_cache [[buffer(10)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float shared_norm;
    const bool is_query = group < 16u;
    const uint head = is_query ? group : group-16u;
    device const float * row = is_query ? projected+ulong(head)*512u : raw_key+ulong(head)*256u;
    device const float * weight = is_query ? query_weight : key_weight;
    if (lane == 0u) {
        float sum_square = 0.0f;
        for(uint inner=0u;inner<256u;++inner) {const float v=row[inner]; sum_square+=v*v;}
        shared_norm=rsqrt(sum_square/256.0f+args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint index=head*256u+lane;
    const float v=qwen4exp_qsa_rope_value(row,weight,lane,args.rotary_dim,args.position,args.theta)*shared_norm;
    if (is_query) {query[index]=v; gate[index]=row[256u+lane];}
    else {
        key[index]=v;
        const ulong dest=ulong(args.position)*512u+index;
        key_cache[dest]=half(v); value_cache[dest]=half(value[index]);
    }
}

// Publish from the pre-chunk pending slots before the following dispatch
// advances those slots to their final per-residue values.
kernel void kernel_qwen4exp_qsa_pool_publish_packed_f16(
        constant qwen4exp_qsa_packed_index_args & args [[buffer(0)]],
        device const float * pending [[buffer(1)]],
        device const float * raw_keys [[buffer(2)]],
        device const float * weight [[buffer(3)]],
        device half * compressed [[buffer(4)]],
        uint block_offset [[thread_position_in_grid]]) {
    if (block_offset >= args.block_count
            || args.ratio == 0u
            || args.head_dim == 0u
            || args.rotary_dim == 0u
            || args.rotary_dim > args.head_dim
            || (args.rotary_dim & 1u) != 0u) return;

    const ulong start = args.start_position;
    const ulong end = start + args.n_tokens;
    const ulong block = (ulong)args.first_block + block_offset;
    if (block >= args.block_capacity) return;
    const ulong block_start = block * args.ratio;
    const ulong block_end = block_start + args.ratio;
    if (block_end <= start || block_end > end) return;

    float sum_square = 0.0f;
    for (uint lane = 0u; lane < args.head_dim; ++lane) {
        float sum = 0.0f;
        for (uint slot = 0u; slot < args.ratio; ++slot) {
            const ulong source_position = block_start + slot;
            sum += source_position < start
                ? pending[(ulong)slot * args.head_dim + lane]
                : raw_keys[(source_position - start) * args.head_dim + lane];
        }
        const float rounded = float(half(sum / float(args.ratio)));
        sum_square += rounded * rounded;
    }

    const float norm = rsqrt(sum_square / float(args.head_dim) + args.eps);
    const uint position = uint(block * args.ratio);
    device half * destination = compressed + block * args.head_dim;
    for (uint lane = 0u; lane < args.head_dim; ++lane) {
        float sum = 0.0f;
        for (uint slot = 0u; slot < args.ratio; ++slot) {
            const ulong source_position = block_start + slot;
            sum += source_position < start
                ? pending[(ulong)slot * args.head_dim + lane]
                : raw_keys[(source_position - start) * args.head_dim + lane];
        }
        const float rounded = float(half(sum / float(args.ratio)));
        float rotated = rounded * weight[lane];
        if (lane < args.rotary_dim) {
            const uint half_dim = args.rotary_dim / 2u;
            const uint pair = lane % half_dim;
            const uint paired_lane = pair + (lane < half_dim ? half_dim : 0u);
            float paired_sum = 0.0f;
            for (uint slot = 0u; slot < args.ratio; ++slot) {
                const ulong source_position = block_start + slot;
                paired_sum += source_position < start
                    ? pending[(ulong)slot * args.head_dim + paired_lane]
                    : raw_keys[(source_position - start) * args.head_dim + paired_lane];
            }
            const float paired = float(half(paired_sum / float(args.ratio)));
            const float frequency = pow(args.theta,
                -2.0f * float(pair) / float(args.rotary_dim));
            const float angle = float(position) * frequency;
            rotated = lane < half_dim
                ? rounded * weight[lane] * cos(angle)
                    - paired * weight[pair + half_dim] * sin(angle)
                : rounded * weight[lane] * cos(angle)
                    + paired * weight[pair] * sin(angle);
        }
        destination[lane] = half(rotated * norm);
    }
}

kernel void kernel_qwen4exp_qsa_commit_pending_packed_f32(
        constant qwen4exp_qsa_packed_index_args & args [[buffer(0)]],
        device const float * raw_keys [[buffer(1)]],
        device float * pending [[buffer(2)]],
        uint index [[thread_position_in_grid]]) {
    if (args.ratio == 0u || args.head_dim == 0u) return;
    const ulong count = (ulong)args.ratio * args.head_dim;
    if (index >= count) return;
    const uint slot = index / args.head_dim;
    const uint lane = index % args.head_dim;
    const uint start_slot = args.start_position % args.ratio;
    const uint first = (slot + args.ratio - start_slot) % args.ratio;
    if (first >= args.n_tokens) return;
    const uint last = first
        + ((args.n_tokens - 1u - first) / args.ratio) * args.ratio;
    pending[(ulong)slot * args.head_dim + lane]
        = raw_keys[(ulong)last * args.head_dim + lane];
}

inline void fn_qsa_index_body(constant qwen4exp_qsa_index_score_args &args, device const float *query,
                              device const half *compressed_keys, device float *scores, uint group,
                              ushort simdgroup, ushort lane) {
    const uint block = group * 8u + uint(simdgroup);
    if (block >= args.visible_blocks) return;
    device const half * key = compressed_keys + (ulong)block * 128u;
    float score = 0.0f;
    for (uint head = 0u; head < 4u; ++head) {
        device const float * query_head = query + head * 128u;
        float dot = 0.0f;
        for (uint dimension = uint(lane); dimension < 128u; dimension += 32u) {
            dot += query_head[dimension] * float(key[dimension]);
        }
        dot = simd_sum(dot);
        if (lane == 0u) score += max(dot, 0.0f);
    }
    if (lane == 0u) scores[block] = score * 0.08838834764831845f;
}
kernel void kernel_qwen4exp_qsa_index_scores_4x128_f16(
        constant qwen4exp_qsa_index_score_args &args [[buffer(0)]], device const float *query [[buffer(1)]],
        device const half *compressed_keys [[buffer(2)]], device float *scores [[buffer(3)]],
        uint group [[threadgroup_position_in_grid]], ushort simdgroup [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    fn_qsa_index_body(args, query, compressed_keys, scores, group, simdgroup, lane);
}

kernel void kernel_qwen4exp_qsa_index_scores_packed_4x128_f16(
        constant qwen4exp_qsa_packed_score_args & args [[buffer(0)]],
        device const float * queries [[buffer(1)]],
        device const half * compressed_keys [[buffer(2)]],
        device float * scores [[buffer(3)]],
        device int * visible_counts [[buffer(4)]],
        uint2 group [[threadgroup_position_in_grid]],
        ushort simdgroup [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint query = group.y;
    if (query >= args.query_count || args.ratio == 0u) return;
    const uint visible = (args.start_position + query + 1u) / args.ratio;
    if (group.x == 0u && simdgroup == 0u && lane == 0u) {
        visible_counts[query] = visible <= args.block_capacity ? int(visible) : -1;
    }
    const uint block = group.x * 8u + uint(simdgroup);
    if (block >= visible || block >= args.block_capacity) return;
    device const float * query_row = queries + (ulong)query * 4u * 128u;
    device const half * key = compressed_keys + (ulong)block * 128u;
    float score = 0.0f;
    for (uint head = 0u; head < 4u; ++head) {
        device const float * query_head = query_row + head * 128u;
        float dot = 0.0f;
        for (uint dimension = uint(lane); dimension < 128u; dimension += 32u) {
            dot += query_head[dimension] * float(key[dimension]);
        }
        dot = simd_sum(dot);
        if (lane == 0u) score += max(dot, 0.0f);
    }
    if (lane == 0u) {
        scores[(ulong)query * args.block_capacity + block]
            = score * 0.08838834764831845f;
    }
}

kernel void kernel_qwen4exp_qsa_fill_block_ids_i32(
        constant qwen4exp_qsa_ids_args & args [[buffer(0)]],
        device int * selected_blocks [[buffer(1)]],
        device int * selected_count [[buffer(2)]],
        device int * status [[buffer(3)]],
        uint index [[thread_position_in_grid]]) {
    if (index != 0u) return;
    const uint count = min(args.block_budget, args.visible_blocks);
    for (uint slot = 0u; slot < args.block_budget; ++slot) {
        selected_blocks[slot] = slot < count ? int(slot) : -1;
    }
    selected_count[0] = int(count);
    status[0] = 0;
}

kernel void kernel_qwen4exp_qsa_expand_ids_i32(
        constant qwen4exp_qsa_ids_args & args [[buffer(0)]],
        device const int * selected_blocks [[buffer(1)]],
        device int * token_ids [[buffer(2)]],
        uint index [[thread_position_in_grid]]) {
    if (index != 0u) return;
    for (uint slot = 0u; slot < args.output_width; ++slot) token_ids[slot] = -1;
    uint output = 0u;
    for (uint slot = 0u; slot < args.block_budget; ++slot) {
        const int block = selected_blocks[slot];
        if (block < 0 || uint(block) >= args.visible_blocks) continue;
        const uint start = uint(block) * args.ratio;
        for (uint offset = 0u; offset < args.ratio && output < args.output_width; ++offset) {
            token_ids[output++] = int(start + offset);
        }
    }
    const uint tail_start = args.visible_blocks * args.ratio;
    for (uint position = tail_start;
            position < args.sequence_length && output < args.output_width;
            ++position) {
        token_ids[output++] = int(position);
    }
}

// Same output as kernel_qwen4exp_qsa_expand_ids_i32 (integers, exact), one
// threadgroup: thread 0 compacts the valid selected blocks (block_budget <=
// QWEN4EXP_EXPAND_PAR_MAX_BLOCKS, checked by the host), then every thread
// writes its output slots in parallel instead of one thread writing all.
constant uint QWEN4EXP_EXPAND_PAR_MAX_BLOCKS = 2048u;
inline void fn_qsa_expand_body(constant qwen4exp_qsa_ids_args &args, device const int *selected_blocks,
                               device int *token_ids, threadgroup int *valid_blocks,
                               threadgroup uint *simd_counts, threadgroup uint *shared_count, uint tid,
                               uint threads, ushort lane, ushort simd) {
    if (tid == 0u)
        shared_count[0] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Stream compaction in slot order: per round, a SIMD prefix within each
    // simdgroup plus the counts of earlier simdgroups and earlier rounds.
    for (uint round = 0u; round < args.block_budget; round += threads) {
        const uint slot = round + tid;
        const int block = slot < args.block_budget ? selected_blocks[slot] : -1;
        const bool valid = block >= 0 && uint(block) < args.visible_blocks;
        const uint flag = valid ? 1u : 0u;
        const uint lane_prefix = simd_prefix_exclusive_sum(flag);
        const uint simd_total = simd_sum(flag);
        if (lane == 0) simd_counts[simd] = simd_total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint before = shared_count[0];
        for (uint s = 0u; s < uint(simd); ++s) before += simd_counts[s];
        if (valid) valid_blocks[before + lane_prefix] = block;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint total = 0u;
            for (uint s = 0u; s < (threads + 31u) / 32u; ++s) total += simd_counts[s];
            shared_count[0] += total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint head = args.ratio == 0u ? 0u : shared_count[0] * args.ratio;
    const uint tail_start = args.visible_blocks * args.ratio;
    for (uint slot = tid; slot < args.output_width; slot += threads) {
        int value;
        if (slot < head) {
            value = valid_blocks[slot / args.ratio] * int(args.ratio) + int(slot % args.ratio);
        } else {
            const uint position = tail_start + (slot - head);
            value = position < args.sequence_length ? int(position) : -1;
        }
        token_ids[slot] = value;
    }
}
kernel void kernel_qwen4exp_qsa_expand_ids_par_i32(constant qwen4exp_qsa_ids_args &args [[buffer(0)]],
                                                   device const int *selected_blocks [[buffer(1)]],
                                                   device int *token_ids [[buffer(2)]],
                                                   uint tid [[thread_position_in_threadgroup]],
                                                   uint threads [[threads_per_threadgroup]],
                                                   ushort lane [[thread_index_in_simdgroup]],
                                                   ushort simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup int valid_blocks[QWEN4EXP_EXPAND_PAR_MAX_BLOCKS];
    threadgroup uint simd_counts[32];
    threadgroup uint shared_count[1];
    fn_qsa_expand_body(args, selected_blocks, token_ids, valid_blocks, simd_counts, shared_count, tid,
                       threads, lane, simd);
}

kernel void kernel_qwen4exp_qsa_expand_ids_packed_i32(
        constant qwen4exp_qsa_packed_ids_args & args [[buffer(0)]],
        device const int * visible_counts [[buffer(1)]],
        device const int * selected_blocks [[buffer(2)]],
        device const int * selected_counts [[buffer(3)]],
        device const int * status [[buffer(4)]],
        device int * token_ids [[buffer(5)]],
        uint index [[thread_position_in_grid]]) {
    const ulong count = (ulong)args.output_width * args.query_count;
    if ((ulong)index >= count || args.ratio == 0u) return;
    const uint query = index / args.output_width;
    const uint slot = index % args.output_width;
    const int visible_i = visible_counts[query];
    const int selected_i = selected_counts[query];
    const bool valid = status[query] == 0
        && visible_i > 0
        && selected_i >= 0
        && uint(selected_i) <= args.block_budget;
    if (!valid) {
        token_ids[index] = -1;
        return;
    }
    const uint visible = uint(visible_i);
    const uint selected = uint(selected_i);
    const uint selected_tokens = selected * args.ratio;
    if (slot < selected_tokens) {
        const uint block_slot = slot / args.ratio;
        const int block = selected_blocks[(ulong)query * args.block_budget + block_slot];
        token_ids[index] = block >= 0 && uint(block) < visible
            ? block * int(args.ratio) + int(slot % args.ratio)
            : -1;
        return;
    }
    const uint sequence_length = args.start_position + query + 1u;
    const uint tail_start = visible * args.ratio;
    const uint tail_slot = slot - selected_tokens;
    const uint tail_count = sequence_length - tail_start;
    token_ids[index] = tail_slot < tail_count
        ? int(tail_start + tail_slot)
        : -1;
}


kernel void kernel_qwen4exp_qsa_qgate_norm_rope_f32(
        constant qwen4exp_qsa_qgate_args & args [[buffer(0)]],
        device const float * projected [[buffer(1)]],
        device const float * weight [[buffer(2)]],
        device float * query [[buffer(3)]],
        device float * gate [[buffer(4)]],
        uint index [[thread_position_in_grid]]) {
    const uint width = args.head_count * args.head_dim;
    if (index >= width) return;
    const uint head = index / args.head_dim;
    const uint lane = index % args.head_dim;
    device const float * row = projected + (ulong)head * args.head_dim * 2u;
    float sum_square = 0.0f;
    for (uint inner = 0u; inner < args.head_dim; ++inner) {
        const float value = row[inner];
        sum_square += value * value;
    }
    const float norm = rsqrt(sum_square / float(args.head_dim) + args.eps);
    query[index] = qwen4exp_qsa_rope_value(
        row, weight, lane, args.rotary_dim, args.position, args.theta) * norm;
    gate[index] = row[args.head_dim + lane];
}

kernel void kernel_qwen4exp_qsa_publish_kv_f16(
        constant qwen4exp_qsa_publish_args & args [[buffer(0)]],
        device const float * key [[buffer(1)]],
        device const float * value [[buffer(2)]],
        device half * key_cache [[buffer(3)]],
        device half * value_cache [[buffer(4)]],
        uint index [[thread_position_in_grid]]) {
    if (index >= args.width) return;
    const ulong destination = (ulong)args.position * args.width + index;
    key_cache[destination] = half(key[index]);
    value_cache[destination] = half(value[index]);
}

kernel void kernel_qwen4exp_qsa_attention_logits_f16(
        constant qwen4exp_qsa_attention_args & args [[buffer(0)]],
        device const float * query [[buffer(1)]],
        device const half * key_cache [[buffer(2)]],
        device const int * token_ids [[buffer(3)]],
        device float * logits [[buffer(4)]],
        uint group [[threadgroup_position_in_grid]],
        ushort simdgroup [[simdgroup_index_in_threadgroup]],
        ushort simd_lane [[thread_index_in_simdgroup]]) {
    if (args.head_dim != 256u
            || args.kv_heads == 0u
            || args.query_heads % args.kv_heads != 0u) return;
    const uint pair = group * 8u + uint(simdgroup);
    const uint pair_count = args.query_heads * args.id_count;
    if (pair >= pair_count) return;
    const uint query_head = pair / args.id_count;
    const uint slot = pair % args.id_count;
    const int position = token_ids[slot];
    const uint output_index = query_head * args.row_stride + slot;
    if (position < 0 || uint(position) >= args.cache_capacity) {
        if (simd_lane == 0u) logits[output_index] = -INFINITY;
        return;
    }
    const uint kv_head = query_head / (args.query_heads / args.kv_heads);
    device const float * query_row = query + (ulong)query_head * args.head_dim;
    const ulong key_start = ((ulong)uint(position) * args.kv_heads + kv_head) * args.head_dim;
    float partial = 0.0f;
    for (uint dimension = uint(simd_lane); dimension < 256u; dimension += 32u) {
        partial += query_row[dimension] * float(key_cache[key_start + dimension]);
    }
    partial = simd_sum(partial);
    if (simd_lane == 0u) logits[output_index] = partial * args.scale;
}

kernel void kernel_qwen4exp_qsa_attention_softmax_value_f16(
        constant qwen4exp_qsa_attention_args & args [[buffer(0)]],
        device const float * raw_gate [[buffer(1)]],
        device const half * value_cache [[buffer(2)]],
        device const int * token_ids [[buffer(3)]],
        device float * logits [[buffer(4)]],
        device float * output [[buffer(5)]],
        threadgroup float * scratch [[threadgroup(0)]],
        uint query_head [[threadgroup_position_in_grid]],
        uint lane [[thread_position_in_threadgroup]],
        ushort simdgroup [[simdgroup_index_in_threadgroup]],
        ushort simd_lane [[thread_index_in_simdgroup]]) {
    if (query_head >= args.query_heads || args.head_dim != 256u
            || args.kv_heads == 0u
            || args.query_heads % args.kv_heads != 0u) return;
    device float * head_logits = logits + (ulong)query_head * args.row_stride;
    float local_maximum = -INFINITY;
    for (uint slot = lane; slot < args.id_count; slot += 256u) {
        local_maximum = max(local_maximum, head_logits[slot]);
    }
    local_maximum = simd_max(local_maximum);
    if (simd_lane == 0u) scratch[uint(simdgroup)] = local_maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0u) {
        const float candidate = simd_lane < 8u ? scratch[uint(simd_lane)] : -INFINITY;
        const float maximum = simd_max(candidate);
        if (simd_lane == 0u) scratch[8] = maximum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float maximum = scratch[8];

    float local_denominator = 0.0f;
    for (uint slot = lane; slot < args.id_count; slot += 256u) {
        const float mass = exp(head_logits[slot] - maximum);
        head_logits[slot] = mass;
        local_denominator += mass;
    }
    local_denominator = simd_sum(local_denominator);
    if (simd_lane == 0u) scratch[uint(simdgroup)] = local_denominator;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (simdgroup == 0u) {
        const float candidate = simd_lane < 8u ? scratch[uint(simd_lane)] : 0.0f;
        const float denominator = simd_sum(candidate);
        if (simd_lane == 0u) scratch[8] = denominator;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint kv_head = query_head / (args.query_heads / args.kv_heads);
    float accumulator = 0.0f;
    for (uint slot = 0u; slot < args.id_count; ++slot) {
        const int position = token_ids[slot];
        if (position < 0 || uint(position) >= args.cache_capacity) continue;
        const ulong value_start = ((ulong)uint(position) * args.kv_heads + kv_head) * args.head_dim;
        accumulator += float(value_cache[value_start + lane])
            * head_logits[slot];
    }
    const uint output_index = query_head * args.head_dim + lane;
    const float gate = 1.0f / (1.0f + exp(-raw_gate[output_index]));
    output[output_index] = scratch[8] > 0.0f
        ? accumulator / scratch[8] * gate
        : 0.0f;
}

kernel void kernel_qwen4exp_qsa_attention_logits_packed_f16(
        constant qwen4exp_qsa_packed_attention_args & args [[buffer(0)]],
        device const float * query [[buffer(1)]],
        device const half * key_cache [[buffer(2)]],
        device const int * token_ids [[buffer(3)]],
        device const int * selected_counts [[buffer(4)]],
        device const int * status [[buffer(5)]],
        device float * logits [[buffer(6)]],
        threadgroup ushort * staged_key [[threadgroup(0)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_threadgroup]],
        ushort simdgroup [[simdgroup_index_in_threadgroup]],
        ushort simd_lane [[thread_index_in_simdgroup]]) {
    if (args.head_dim != 256u
            || args.kv_heads == 0u
            || args.query_heads % args.kv_heads != 0u
            || args.ratio == 0u) return;
    const uint heads_per_kv = args.query_heads / args.kv_heads;
    if (heads_per_kv % 4u != 0u
            || group.x >= heads_per_kv / 4u
            || group.y >= args.kv_heads
            || group.z >= args.query_count) return;
    const uint query_index = group.z;
    const uint query_head = group.y * heads_per_kv + group.x * 4u + uint(simdgroup);
    const uint sequence_length = args.start_position + query_index + 1u;
    const int selected_i = selected_counts[query_index];
    const bool metadata_valid = status[query_index] == 0
        && selected_i == int(args.block_budget);
    const uint active_count = metadata_valid
        ? uint(selected_i) * args.ratio + sequence_length % args.ratio
        : 0u;
    const ulong query_start = ((ulong)query_index * args.query_heads + query_head)
        * args.head_dim;
    const ulong id_start = (ulong)query_index * args.row_stride;
    const ulong logit_start = ((ulong)query_index * args.query_heads + query_head)
        * args.row_stride;
    for (uint slot = 0u; slot < args.row_stride; ++slot) {
        const int position = slot < active_count ? token_ids[id_start + slot] : -1;
        const bool position_valid = metadata_valid
            && active_count <= args.row_stride
            && position >= 0
            && uint(position) < args.cache_capacity
            && uint(position) < sequence_length;
        if (!position_valid) {
            if (simd_lane == 0u) logits[logit_start + slot] = -INFINITY;
            continue;
        }
        const ulong key_start = ((ulong)uint(position) * args.kv_heads + group.y)
            * args.head_dim;
        staged_key[lane] = as_type<ushort>(key_cache[key_start + lane]);
        staged_key[lane + 128u] = as_type<ushort>(key_cache[key_start + lane + 128u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float partial = 0.0f;
        for (uint dimension = uint(simd_lane); dimension < 256u; dimension += 32u) {
            partial += query[query_start + dimension]
                * float(as_type<half>(staged_key[dimension]));
        }
        partial = simd_sum(partial);
        if (simd_lane == 0u) logits[logit_start + slot] = partial * args.scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void kernel_qwen4exp_qsa_attention_logits_packed_gqa4_f16(
        constant qwen4exp_qsa_packed_attention_args & args [[buffer(0)]],
        device const float * query [[buffer(1)]],
        device const half * key_cache [[buffer(2)]],
        device const int * token_ids [[buffer(3)]],
        device const int * selected_counts [[buffer(4)]],
        device const int * status [[buffer(5)]],
        device float * logits [[buffer(6)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort simdgroup [[simdgroup_index_in_threadgroup]],
        ushort simd_lane [[thread_index_in_simdgroup]]) {
    constexpr uint heads_per_group = 4u;
    constexpr uint slots_per_simdgroup = 8u;
    constexpr uint simdgroups_per_threadgroup = 4u;
    constexpr uint slots_per_threadgroup = slots_per_simdgroup * simdgroups_per_threadgroup;
    if (args.head_dim != 256u
            || args.kv_heads == 0u
            || args.query_heads % args.kv_heads != 0u
            || args.ratio == 0u) return;
    const uint heads_per_kv = args.query_heads / args.kv_heads;
    if (heads_per_kv % heads_per_group != 0u
            || group.y >= args.kv_heads
            || group.z >= args.query_count) return;
    const uint slot_tiles = (args.row_stride + slots_per_threadgroup - 1u)
        / slots_per_threadgroup;
    const uint head_groups = heads_per_kv / heads_per_group;
    if (group.x >= head_groups * slot_tiles) return;
    const uint head_group = group.x / slot_tiles;
    const uint slot_tile = group.x % slot_tiles;
    const uint first_head = group.y * heads_per_kv + head_group * heads_per_group;
    const uint query_index = group.z;
    const uint sequence_length = args.start_position + query_index + 1u;
    const int selected_i = selected_counts[query_index];
    const bool metadata_valid = status[query_index] == 0
        && selected_i == int(args.block_budget);
    const uint active_count = metadata_valid
        ? uint(selected_i) * args.ratio + sequence_length % args.ratio
        : 0u;
    const ulong id_start = (ulong)query_index * args.row_stride;
    const ulong query_start = ((ulong)query_index * args.query_heads + first_head)
        * args.head_dim;
    for (uint iteration = 0u; iteration < slots_per_simdgroup; ++iteration) {
        const uint slot = slot_tile * slots_per_threadgroup
            + uint(simdgroup) * slots_per_simdgroup + iteration;
        if (slot >= args.row_stride) continue;
        const int position = slot < active_count ? token_ids[id_start + slot] : -1;
        const bool position_valid = metadata_valid
            && active_count <= args.row_stride
            && position >= 0
            && uint(position) < args.cache_capacity
            && uint(position) < sequence_length;
        if (!position_valid) {
            if (simd_lane == 0u) {
                for (uint head = 0u; head < heads_per_group; ++head) {
                    const ulong output = ((ulong)query_index * args.query_heads
                        + first_head + head) * args.row_stride + slot;
                    logits[output] = -INFINITY;
                }
            }
            continue;
        }
        const ulong key_start = ((ulong)uint(position) * args.kv_heads + group.y)
            * args.head_dim;
        float partial_0 = 0.0f;
        float partial_1 = 0.0f;
        float partial_2 = 0.0f;
        float partial_3 = 0.0f;
        for (uint dimension = uint(simd_lane); dimension < 256u; dimension += 32u) {
            const float key = float(key_cache[key_start + dimension]);
            partial_0 += query[query_start + dimension] * key;
            partial_1 += query[query_start + 256u + dimension] * key;
            partial_2 += query[query_start + 512u + dimension] * key;
            partial_3 += query[query_start + 768u + dimension] * key;
        }
        partial_0 = simd_sum(partial_0);
        partial_1 = simd_sum(partial_1);
        partial_2 = simd_sum(partial_2);
        partial_3 = simd_sum(partial_3);
        if (simd_lane == 0u) {
            const ulong output = ((ulong)query_index * args.query_heads + first_head)
                * args.row_stride + slot;
            logits[output] = partial_0 * args.scale;
            logits[output + args.row_stride] = partial_1 * args.scale;
            logits[output + 2u * args.row_stride] = partial_2 * args.scale;
            logits[output + 3u * args.row_stride] = partial_3 * args.scale;
        }
    }
}

kernel void kernel_qwen4exp_qsa_attention_softmax_value_packed_f16(
        constant qwen4exp_qsa_packed_attention_args & args [[buffer(0)]],
        device const float * query_gate_projection [[buffer(1)]],
        device const half * value_cache [[buffer(2)]],
        device const int * token_ids [[buffer(3)]],
        device const int * selected_counts [[buffer(4)]],
        device const int * status [[buffer(5)]],
        device float * logits [[buffer(6)]],
        device float * output [[buffer(7)]],
        threadgroup float * scratch [[threadgroup(0)]],
        uint2 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_threadgroup]],
        ushort simdgroup [[simdgroup_index_in_threadgroup]],
        ushort simd_lane [[thread_index_in_simdgroup]]) {
    if (args.head_dim != 256u
            || args.kv_heads == 0u
            || args.query_heads % args.kv_heads != 0u
            || args.ratio == 0u
            || group.x >= args.query_heads
            || group.y >= args.query_count) return;
    const uint query_head = group.x;
    const uint query_index = group.y;
    const uint sequence_length = args.start_position + query_index + 1u;
    const int selected_i = selected_counts[query_index];
    const bool metadata_valid = status[query_index] == 0
        && selected_i == int(args.block_budget);
    const uint id_count = metadata_valid
        ? uint(selected_i) * args.ratio + sequence_length % args.ratio
        : 0u;
    const ulong output_index = ((ulong)query_index * args.query_heads + query_head)
        * args.head_dim + lane;
    if (!metadata_valid || id_count == 0u || id_count > args.row_stride) {
        output[output_index] = 0.0f;
        return;
    }
    device float * head_logits = logits
        + ((ulong)query_index * args.query_heads + query_head) * args.row_stride;
    float local_maximum = -INFINITY;
    for (uint slot = lane; slot < id_count; slot += 256u) {
        local_maximum = max(local_maximum, head_logits[slot]);
    }
    local_maximum = simd_max(local_maximum);
    if (simd_lane == 0u) scratch[uint(simdgroup)] = local_maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0u) {
        const float candidate = simd_lane < 8u ? scratch[uint(simd_lane)] : -INFINITY;
        const float maximum = simd_max(candidate);
        if (simd_lane == 0u) scratch[8] = maximum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float maximum = scratch[8];

    float local_denominator = 0.0f;
    for (uint slot = lane; slot < id_count; slot += 256u) {
        const float mass = exp(head_logits[slot] - maximum);
        head_logits[slot] = mass;
        local_denominator += mass;
    }
    local_denominator = simd_sum(local_denominator);
    if (simd_lane == 0u) scratch[uint(simdgroup)] = local_denominator;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (simdgroup == 0u) {
        const float candidate = simd_lane < 8u ? scratch[uint(simd_lane)] : 0.0f;
        const float denominator = simd_sum(candidate);
        if (simd_lane == 0u) scratch[8] = denominator;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint kv_head = query_head / (args.query_heads / args.kv_heads);
    const ulong id_start = (ulong)query_index * args.row_stride;
    float accumulator = 0.0f;
    for (uint slot = 0u; slot < id_count; ++slot) {
        const int position = token_ids[id_start + slot];
        if (position < 0
                || uint(position) >= args.cache_capacity
                || uint(position) >= sequence_length) continue;
        const ulong value_start = ((ulong)uint(position) * args.kv_heads + kv_head)
            * args.head_dim;
        accumulator += float(value_cache[value_start + lane]) * head_logits[slot];
    }
    const ulong gate_index = ((ulong)query_index * args.query_heads + query_head)
        * args.head_dim * 2u + args.head_dim + lane;
    const float gate = 1.0f / (1.0f + exp(-query_gate_projection[gate_index]));
    output[output_index] = scratch[8] > 0.0f
        ? accumulator / scratch[8] * gate
        : 0.0f;
}

kernel void kernel_qwen4exp_qsa_attention_softmax_value_packed_gqa4_f16(
        constant qwen4exp_qsa_packed_attention_args & args [[buffer(0)]],
        device const float * query_gate_projection [[buffer(1)]],
        device const half * value_cache [[buffer(2)]],
        device const int * token_ids [[buffer(3)]],
        device const int * selected_counts [[buffer(4)]],
        device const int * status [[buffer(5)]],
        device float * logits [[buffer(6)]],
        device float * output [[buffer(7)]],
        threadgroup float * scratch [[threadgroup(0)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_threadgroup]],
        ushort simdgroup [[simdgroup_index_in_threadgroup]],
        ushort simd_lane [[thread_index_in_simdgroup]]) {
    constexpr uint heads_per_group = 4u;
    constexpr uint scratch_stride = 9u;
    if (args.head_dim != 256u
            || args.kv_heads == 0u
            || args.query_heads % args.kv_heads != 0u
            || args.ratio == 0u) return;
    const uint heads_per_kv = args.query_heads / args.kv_heads;
    if (heads_per_kv % heads_per_group != 0u
            || group.x >= heads_per_kv / heads_per_group
            || group.y >= args.kv_heads
            || group.z >= args.query_count) return;
    const uint query_index = group.z;
    const uint first_head = group.y * heads_per_kv + group.x * heads_per_group;
    const uint sequence_length = args.start_position + query_index + 1u;
    const int selected_i = selected_counts[query_index];
    const bool metadata_valid = status[query_index] == 0
        && selected_i == int(args.block_budget);
    const uint id_count = metadata_valid
        ? uint(selected_i) * args.ratio + sequence_length % args.ratio
        : 0u;
    const ulong output_start = ((ulong)query_index * args.query_heads + first_head)
        * args.head_dim;
    if (!metadata_valid || id_count == 0u || id_count > args.row_stride) {
        for (uint head = 0u; head < heads_per_group; ++head) {
            output[output_start + (ulong)head * args.head_dim + lane] = 0.0f;
        }
        return;
    }

    device float * logits_0 = logits
        + ((ulong)query_index * args.query_heads + first_head) * args.row_stride;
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
            scratch[0u * scratch_stride + 8u] = denominator_0;
            scratch[1u * scratch_stride + 8u] = denominator_1;
            scratch[2u * scratch_stride + 8u] = denominator_2;
            scratch[3u * scratch_stride + 8u] = denominator_3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong id_start = (ulong)query_index * args.row_stride;
    float accumulator_0 = 0.0f;
    float accumulator_1 = 0.0f;
    float accumulator_2 = 0.0f;
    float accumulator_3 = 0.0f;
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
    }
    const ulong gate_start = ((ulong)query_index * args.query_heads + first_head)
        * args.head_dim * 2u + args.head_dim + lane;
    const ulong gate_stride = args.head_dim * 2u;
    const float gate_0 = 1.0f / (1.0f + exp(-query_gate_projection[gate_start]));
    const float gate_1 = 1.0f / (1.0f + exp(-query_gate_projection[gate_start + gate_stride]));
    const float gate_2 = 1.0f / (1.0f + exp(-query_gate_projection[gate_start + 2u * gate_stride]));
    const float gate_3 = 1.0f / (1.0f + exp(-query_gate_projection[gate_start + 3u * gate_stride]));
    denominator_0 = scratch[0u * scratch_stride + 8u];
    denominator_1 = scratch[1u * scratch_stride + 8u];
    denominator_2 = scratch[2u * scratch_stride + 8u];
    denominator_3 = scratch[3u * scratch_stride + 8u];
    output[output_start + lane] = denominator_0 > 0.0f
        ? accumulator_0 / denominator_0 * gate_0 : 0.0f;
    output[output_start + args.head_dim + lane] = denominator_1 > 0.0f
        ? accumulator_1 / denominator_1 * gate_1 : 0.0f;
    output[output_start + 2u * args.head_dim + lane] = denominator_2 > 0.0f
        ? accumulator_2 / denominator_2 * gate_2 : 0.0f;
    output[output_start + 3u * args.head_dim + lane] = denominator_3 > 0.0f
        ? accumulator_3 / denominator_3 * gate_3 : 0.0f;
}

kernel void kernel_qwen4exp_qsa_audit_selected_i32(
        constant qwen4exp_qsa_selected_audit_args & args [[buffer(0)]],
        device const int * selected_counts [[buffer(1)]],
        device const int * row_status [[buffer(2)]],
        device int * workspace_status [[buffer(3)]],
        device int * workspace_selected_count [[buffer(4)]],
        device int * audited_bands [[buffer(5)]],
        uint index [[thread_position_in_grid]]) {
    if (index != 0u || args.query_count == 0u) return;
    if (audited_bands[0] != int(args.band_ordinal)) {
        if (workspace_status[0] == 0) {
            workspace_status[0] = args.order_mismatch_status;
        }
        return;
    }
    int status = workspace_status[0];
    if (status == 0) {
        for (uint query = 0u; query < args.query_count; ++query) {
            if (row_status[query] != 0) {
                status = row_status[query];
                break;
            }
        }
    }
    if (status == 0) {
        for (uint query = 0u; query < args.query_count; ++query) {
            if (selected_counts[query] != args.expected_selected_count) {
                status = args.count_mismatch_status;
                break;
            }
        }
    }
    workspace_status[0] = status;
    workspace_selected_count[0] = selected_counts[args.query_count - 1u];
    audited_bands[0] += 1;
}

kernel void kernel_qwen4exp_qsa_reset_selected_controls_i32(
        constant qwen4exp_qsa_selected_reset_args & args [[buffer(0)]],
        device int * visible_blocks [[buffer(1)]],
        device int * selected_counts [[buffer(2)]],
        device int * selector_status [[buffer(3)]],
        uint index [[thread_position_in_grid]]) {
    if (index >= args.query_count) return;
    visible_blocks[index] = -1;
    selected_counts[index] = -1;
    selector_status[index] = -1;
}

kernel void kernel_fn_batch_gdn_rms_gate(
        constant qwen4exp_gdn_norm_args &args [[buffer(0)]], device const float *weight [[buffer(1)]],
        device const float *input0 [[buffer(2)]], device const float *input1 [[buffer(3)]],
        device const float *input2 [[buffer(4)]], device const float *input3 [[buffer(5)]],
        device const float *gate0 [[buffer(6)]], device const float *gate1 [[buffer(7)]],
        device const float *gate2 [[buffer(8)]], device const float *gate3 [[buffer(9)]],
        device float *out0 [[buffer(10)]], device float *out1 [[buffer(11)]],
        device float *out2 [[buffer(12)]], device float *out3 [[buffer(13)]],
        uint2 group [[threadgroup_position_in_grid]], uint2 local [[thread_position_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint r = group.y;
    fn_gdn_rms_gated_body(args,
                          r == 0   ? input0
                          : r == 1 ? input1
                          : r == 2 ? input2
                                   : input3,
                          weight,
                          r == 0   ? gate0
                          : r == 1 ? gate1
                          : r == 2 ? gate2
                                   : gate3,
                          r == 0   ? out0
                          : r == 1 ? out1
                          : r == 2 ? out2
                                   : out3,
                          uint2(group.x, 0), local, lane);
}

kernel void kernel_fn_batch_qsa_index(
        constant qwen4exp_qsa_index_score_args *args [[buffer(0)]], device const float *query0 [[buffer(1)]],
        device const float *query1 [[buffer(2)]], device const float *query2 [[buffer(3)]],
        device const float *query3 [[buffer(4)]], device const half *keys0 [[buffer(5)]],
        device const half *keys1 [[buffer(6)]], device const half *keys2 [[buffer(7)]],
        device const half *keys3 [[buffer(8)]], device float *score0 [[buffer(9)]],
        device float *score1 [[buffer(10)]], device float *score2 [[buffer(11)]],
        device float *score3 [[buffer(12)]], uint2 group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint r = group.y;
    fn_qsa_index_body(args[r],
                      r == 0   ? query0
                      : r == 1 ? query1
                      : r == 2 ? query2
                               : query3,
                      r == 0   ? keys0
                      : r == 1 ? keys1
                      : r == 2 ? keys2
                               : keys3,
                      r == 0   ? score0
                      : r == 1 ? score1
                      : r == 2 ? score2
                               : score3,
                      group.x, sg, lane);
}

kernel void kernel_fn_batch_qsa_expand(
        constant qwen4exp_qsa_ids_args *args [[buffer(0)]], device const int *selected0 [[buffer(1)]],
        device const int *selected1 [[buffer(2)]], device const int *selected2 [[buffer(3)]],
        device const int *selected3 [[buffer(4)]], device int *out0 [[buffer(5)]],
        device int *out1 [[buffer(6)]], device int *out2 [[buffer(7)]], device int *out3 [[buffer(8)]],
        uint r [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
        uint threads [[threads_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup int valid_blocks[QWEN4EXP_EXPAND_PAR_MAX_BLOCKS];
    threadgroup uint simd_counts[32];
    threadgroup uint shared_count[1];
    fn_qsa_expand_body(args[r],
                       r == 0   ? selected0
                       : r == 1 ? selected1
                       : r == 2 ? selected2
                                : selected3,
                       r == 0   ? out0
                       : r == 1 ? out1
                       : r == 2 ? out2
                                : out3,
                       valid_blocks, simd_counts, shared_count, tid, threads, lane, sg);
}





// The same prepared-coefficient injection, with a separate member axis.

// The same prepared-coefficient injection, with a separate member axis.
kernel void
kernel_fn_batch_hc_inject(constant hc_branch_args &args [[buffer(0)]], device const float *out0 [[buffer(1)]],
                          device const float *out1 [[buffer(2)]], device const float *out2 [[buffer(3)]],
                          device const float *out3 [[buffer(4)]], device const float *inj0 [[buffer(5)]],
                          device const float *inj1 [[buffer(6)]], device const float *inj2 [[buffer(7)]],
                          device const float *inj3 [[buffer(8)]], device float *res0 [[buffer(9)]],
                          device float *res1 [[buffer(10)]], device float *res2 [[buffer(11)]],
                          device float *res3 [[buffer(12)]], uint3 p [[thread_position_in_grid]]) {
    if (p.x >= args.hidden_size || p.y >= args.branch_count)
        return;
    const uint r = p.z;
    device const float *output = r == 0 ? out0 : r == 1 ? out1 : r == 2 ? out2 : out3;
    device const float *raw = r == 0 ? inj0 : r == 1 ? inj1 : r == 2 ? inj2 : inj3;
    device float *residual = r == 0 ? res0 : r == 1 ? res1 : r == 2 ? res2 : res3;
    const float value = raw[p.y] / float(args.branch_count);
    const float injection = 2.0f / (1.0f + exp(-value));
    residual[ulong(p.y) * args.hidden_size + p.x] += output[p.x] * injection;
}

// Native independent states: reduce a head RMS once, retaining private positions.
struct fn_qsa_batch_norm_args { qwen4exp_qsa_rope_args rope; uint gated; };
kernel void kernel_fn_batch_qsa_prepare_norm_f32(
    constant fn_qsa_batch_norm_args *args [[buffer(0)]], device const float *weight [[buffer(1)]],
    device const float *x0 [[buffer(2)]], device const float *x1 [[buffer(3)]],
    device const float *x2 [[buffer(4)]], device const float *x3 [[buffer(5)]],
    device float *y0 [[buffer(6)]], device float *y1 [[buffer(7)]],
    device float *y2 [[buffer(8)]], device float *y3 [[buffer(9)]],
    device float *g0 [[buffer(10)]], device float *g1 [[buffer(11)]],
    device float *g2 [[buffer(12)]], device float *g3 [[buffer(13)]],
    uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint r=group.y, head=group.x;
    const auto a=args[r].rope;
    device const float *x=r==0?x0:r==1?x1:r==2?x2:x3;
    device float *y=r==0?y0:r==1?y1:r==2?y2:y3;
    device float *gate=r==0?g0:r==1?g1:r==2?g2:g3;
    const bool gated=args[r].gated!=0;
    device const float *row=x+ulong(head)*a.head_dim*(gated?2u:1u);
    float ss=0.f;
    for(uint i=lane;i<a.head_dim;i+=32) ss+=row[i]*row[i];
    const float norm=rsqrt(simd_sum(ss)/float(a.head_dim)+a.eps);
    for(uint i=lane;i<a.head_dim;i+=32) {
        const ulong out=ulong(head)*a.head_dim+i;
        y[out]=qwen4exp_qsa_rope_value(row,weight,i,a.rotary_dim,a.position,a.theta)*norm;
        if(gated)gate[out]=row[a.head_dim+i];
    }
}
