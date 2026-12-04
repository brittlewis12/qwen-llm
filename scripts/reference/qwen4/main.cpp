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
    std::vector<llama_oracle::capture_request> & requests,
    std::vector<llama_oracle::expected_record> & expectations) {
    const std::string arch = meta_string(model, "general.architecture");
    if (arch != "qwen4exp") {
        throw std::runtime_error("expected general.architecture=qwen4exp, got '" + arch + "'");
    }

    const int32_t n_layer = llama_model_n_layer(model);
    const int64_t n_embd = llama_model_n_embd(model);
    const int64_t hc = meta_i64(model, "qwen4exp.hyper_connection.count", 4);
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

    if (use_default_captures) {
        const auto extra = requests;
        requests.clear();
        // Post-FFN HC residual streams at layers 0, 1, 3, midpoint-1 (19 for 40L), and last (39 for 40L).
        std::vector<int32_t> l_last_layers = {0, 1, 3, n_layer / 2 - 1, n_layer - 1};
        std::sort(l_last_layers.begin(), l_last_layers.end());
        l_last_layers.erase(std::unique(l_last_layers.begin(), l_last_layers.end()), l_last_layers.end());
        for (int32_t il : l_last_layers) {
            if (il >= 0 && il < n_layer) {
                requests.push_back({"l_last", il});
            }
        }
        // PLE graph input row IDs (synthetic record from llm_graph_input_qwen4exp_ple::rows) and PLE intermediates.
        requests.push_back({"ple_rows", -1});
        requests.push_back({"ple_embd", -1});
        requests.push_back({"ple_gate", 1});
        requests.push_back({"ple_gated_value", 1});
        requests.push_back({"ple_conv_out", 1});
        // QSA sparse-attention selections for every QSA layer.
        for (int32_t il : qsa_layers) {
            requests.push_back({"indexer_top_k", il});
            requests.push_back({"indexer_sel", il});
        }
        requests.push_back({"result_norm", -1});
        requests.insert(requests.end(), extra.begin(), extra.end());
    }

    const int32_t sel_type = (cp.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_ENABLED)
        ? static_cast<int32_t>(GGML_TYPE_F16)
        : static_cast<int32_t>(GGML_TYPE_F32);

    auto add_expectation_for = [&](const std::string & base, int32_t layer) {
        llama_oracle::expected_record exp;
        exp.base = base;
        exp.layer = layer;
        exp.any_layer = (layer < 0);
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
                add_expectation_for(req.base, il);
            }
        } else {
            add_expectation_for(req.base, req.layer);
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
