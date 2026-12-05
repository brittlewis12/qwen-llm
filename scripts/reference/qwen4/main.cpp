// Same-artifact Qwen4 (qwen4exp) oracle: serial llama.cpp decode of exact token
// IDs, writing full-vocabulary logits (GLMREF01) per position and, optionally,
// named graph tensors plus PLE row indices streamed to disk (GLMCAP01).
// See README.md for formats, capture sets, and policy.
#include "../llama_oracle.hpp"

#include <cstdlib>

namespace {

std::string meta_string(const llama_model * model, const char * key) {
    char buf[256];
    const int32_t n = llama_model_meta_val_str(model, key, buf, sizeof(buf));
    if (n < 0) return {};
    return std::string(buf);
}

int64_t meta_i64(const llama_model * model, const char * key, int64_t fallback) {
    const std::string raw = meta_string(model, key);
    if (raw.empty()) return fallback;
    char * end = nullptr;
    const long long val = std::strtoll(raw.c_str(), &end, 10);
    if (!end || *end != '\0') {
        throw std::runtime_error(std::string("non-integer metadata for ") + key + ": " + raw);
    }
    return static_cast<int64_t>(val);
}

void configure_qwen4_captures(
    const llama_model * model,
    const llama_context_params & cp,
    bool use_default_captures,
    bool use_decision_captures,
    std::vector<llama_oracle::capture_request> & requests,
    std::vector<llama_oracle::expected_record> & expectations) {
    const std::string arch = meta_string(model, "general.architecture");
    if (arch != "qwen4exp") {
        throw std::runtime_error("expected general.architecture=qwen4exp, got '" + arch + "'");
    }

    const int32_t n_layer = llama_model_n_layer(model);
    const int64_t n_embd = llama_model_n_embd(model);
    const int64_t hc = meta_i64(model, "qwen4exp.hyper_connection.count", 4);
    const int64_t n_expert = meta_i64(model, "qwen4exp.expert_count", 256);
    const int64_t n_expert_used = meta_i64(model, "qwen4exp.expert_used_count", 8);
    const int64_t full_attn_interval = meta_i64(model, "qwen4exp.full_attention_interval", 4);
    const int64_t ple_ngram_size = meta_i64(model, "qwen4exp.ple.ngram_size", 3);
    const int64_t ple_heads_per_ngram = meta_i64(model, "qwen4exp.ple.heads_per_ngram", 8);
    const int64_t ple_head_dim = meta_i64(model, "qwen4exp.embedding_length_per_layer_input", 128);
    const int64_t ple_n_heads = (ple_ngram_size - 1) * ple_heads_per_ngram;
    const int64_t ple_width = ple_head_dim * ple_n_heads;

    std::vector<int32_t> qsa_layers;
    for (int32_t il = 0; il < n_layer; ++il) {
        if ((il + 1) % full_attn_interval == 0) {
            qsa_layers.push_back(il);
        }
    }

    auto upsert_request = [&](const std::string & base, int32_t layer, bool every_step) {
        for (auto & r : requests) {
            if (r.base == base && r.layer == layer) {
                r.every_step = r.every_step || every_step;
                return;
            }
        }
        requests.push_back({base, layer, every_step});
    };

    if (use_default_captures) {
        const auto extra = requests;
        requests.clear();
        // Post-FFN HC residual streams at layers 0, 1, 3, midpoint-1 (19 for 40L), and last (39 for 40L).
        std::vector<int32_t> l_last_layers = {0, 1, 3, n_layer / 2 - 1, n_layer - 1};
        std::sort(l_last_layers.begin(), l_last_layers.end());
        l_last_layers.erase(std::unique(l_last_layers.begin(), l_last_layers.end()), l_last_layers.end());
        for (int32_t il : l_last_layers) {
            if (il >= 0 && il < n_layer) {
                upsert_request("l_last", il, false);
            }
        }
        // PLE graph input row IDs (synthetic record from llm_graph_input_qwen4exp_ple::rows) and PLE intermediates.
        upsert_request("ple_rows", -1, false);
        upsert_request("ple_embd", -1, false);
        upsert_request("ple_gate", 1, false);
        upsert_request("ple_gated_value", 1, false);
        upsert_request("ple_conv_out", 1, false);
        // QSA sparse-attention selections for every QSA layer.
        for (int32_t il : qsa_layers) {
            upsert_request("indexer_top_k", il, false);
            upsert_request("indexer_sel", il, false);
        }
        upsert_request("result_norm", -1, false);
        for (const auto & r : extra) {
            upsert_request(r.base, r.layer, r.every_step);
        }
    }

    if (use_decision_captures) {
        // Every MoE layer (0..n_layer-1) and every QSA layer at EVERY step 0..count-1.
        for (int32_t il = 0; il < n_layer; ++il) {
            upsert_request("ffn_moe_logits", il, true);
            upsert_request("ffn_moe_topk", il, true);
            upsert_request("ffn_moe_weights", il, true);
        }
        for (int32_t il : qsa_layers) {
            upsert_request("indexer_score", il, true);
            upsert_request("indexer_top_k", il, true);
        }
    }

    const int32_t sel_type = (cp.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_ENABLED)
        ? static_cast<int32_t>(GGML_TYPE_F16)
        : static_cast<int32_t>(GGML_TYPE_F32);

    auto add_expectation_for = [&](const std::string & base, int32_t layer, bool every_step) {
        llama_oracle::expected_record exp;
        exp.base = base;
        exp.layer = layer;
        exp.any_layer = (layer < 0);
        exp.every_step = every_step;
        if (base == "l_last") {
            exp.ggml_type = static_cast<int32_t>(GGML_TYPE_F32);
            exp.ne = {n_embd, hc, 1, 1};
        } else if (base == "ple_rows") {
            exp.layer = -1;
            exp.any_layer = false;
            exp.ggml_type = static_cast<int32_t>(GGML_TYPE_I32);
            exp.ne = {ple_n_heads, 1, 1, 1};
        } else if (base == "ple_embd") {
            exp.layer = -1;
            exp.any_layer = false;
            exp.ggml_type = static_cast<int32_t>(GGML_TYPE_F32);
            exp.ne = {ple_width, 1, 1, 1};
        } else if (base == "ple_gate") {
            exp.ggml_type = static_cast<int32_t>(GGML_TYPE_F32);
            exp.ne = {1, hc, 1, 1};
        } else if (base == "ple_gated_value" || base == "ple_conv_out") {
            exp.ggml_type = static_cast<int32_t>(GGML_TYPE_F32);
            exp.ne = {n_embd, hc, 1, 1};
        } else if (base == "ffn_moe_logits") {
            exp.ggml_type = static_cast<int32_t>(GGML_TYPE_F32);
            exp.ne = {n_expert, 1, 1, 1};
        } else if (base == "ffn_moe_topk") {
            exp.ggml_type = static_cast<int32_t>(GGML_TYPE_I32);
            exp.ne = {n_expert_used, 1, 1, 1};
        } else if (base == "ffn_moe_weights") {
            exp.ggml_type = static_cast<int32_t>(GGML_TYPE_F32);
            exp.ne = {1, n_expert_used, 1, 1};
        } else if (base == "indexer_top_k") {
            exp.ggml_type = static_cast<int32_t>(GGML_TYPE_I32);
            exp.ne = {-1, 1, 1, 1};
        } else if (base == "indexer_score") {
            exp.ggml_type = static_cast<int32_t>(GGML_TYPE_F32);
            exp.ne = {-1, 1, 1, 1};
        } else if (base == "indexer_sel") {
            exp.ggml_type = sel_type;
            exp.ne = {-1, 1, 1, 1};
            exp.require_ne0_ge_pos_plus_1 = true;
        } else if (base == "result_norm") {
            exp.layer = -1;
            exp.any_layer = false;
            exp.ggml_type = static_cast<int32_t>(GGML_TYPE_F32);
            exp.ne = {n_embd, 1, 1, 1};
        } else {
            return;
        }
        expectations.push_back(exp);
    };

    for (const auto & req : requests) {
        if ((req.base == "indexer_top_k" || req.base == "indexer_sel" || req.base == "indexer_score") && req.layer < 0) {
            for (int32_t il : qsa_layers) {
                add_expectation_for(req.base, il, req.every_step);
            }
        } else if ((req.base == "ffn_moe_logits" || req.base == "ffn_moe_topk" || req.base == "ffn_moe_weights") && req.layer < 0) {
            for (int32_t il = 0; il < n_layer; ++il) {
                add_expectation_for(req.base, il, req.every_step);
            }
        } else {
            add_expectation_for(req.base, req.layer, req.every_step);
        }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    llama_oracle::family_config cfg;
    cfg.binary_name = "qwen4_oracle";
    cfg.log_prefix = "Qwen4 oracle";
    cfg.reference_revision = QWEN4_REFERENCE_REVISION;
    cfg.wrapper_sha256 = QWEN4_WRAPPER_SHA256;
    cfg.cmake_sha256 = QWEN4_CMAKE_SHA256;
    cfg.default_captures = "";
    cfg.checkpoint_extra = nullptr;
    cfg.max_tokens = 16384;
    cfg.enable_ple_rows_hook = true;
    cfg.configure_captures = configure_qwen4_captures;
    return llama_oracle::run(cfg, argc, argv);
}
