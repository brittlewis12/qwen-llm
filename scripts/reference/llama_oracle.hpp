// Shared same-artifact llama.cpp oracle harness: serial decode of exact token
// IDs, writing full-vocabulary logits (GLMREF01) per position and, optionally,
// named graph tensors streamed to disk (GLMCAP01).
//
// Parameterized per model family (pinned revision, default captures, token cap,
// capture/shape expectations) while keeping GLMREF01, GLMCAP01, and manifest
// formats unchanged across families.
#pragma once

#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace llama_oracle {

struct capture_request {
    std::string base;
    int32_t layer = -1;  // -1: match any layer (or unlayered tensor); >= 0: exact layer
    bool every_step = false;  // true: capture at all steps 0..count-1 even when --steps is set
};

struct expected_record {
    std::string base;
    int32_t layer = -1;  // -1: unlayered tensor (or any layer if any_layer is true)
    bool any_layer = false;
    bool every_step = false;
    int32_t ggml_type = -1;  // -1: any supported type (F32, F16, I32)
    std::array<int64_t, 4> ne = {-1, -1, -1, -1};  // -1: any positive dim
    bool require_ne0_ge_pos_plus_1 = false;
};

struct family_config {
    const char * binary_name = "oracle";
    const char * log_prefix = "Oracle";
    const char * reference_revision = "";
    const char * wrapper_sha256 = "";
    const char * cmake_sha256 = "";
    const char * default_captures = "";
    const char * checkpoint_extra = nullptr;
    uint32_t max_tokens = 4096;
    bool enable_ple_rows_hook = false;

    // Optional family hook called after model load and context param setup.
    // May populate requests (for --capture-default / --capture-decisions) and strict expectations.
    std::function<void(
        const llama_model * model,
        const llama_context_params & cp,
        bool use_default_captures,
        bool use_decision_captures,
        std::vector<capture_request> & requests,
        std::vector<expected_record> & expectations)> configure_captures;
};

inline uint32_t parse_u32(const std::string & input) {
    if (input.empty() || input.find_first_not_of("0123456789") != std::string::npos) {
        throw std::runtime_error("expected unsigned decimal argument: " + input);
    }
    const auto value = std::stoull(input);
    if (value > UINT32_MAX) throw std::runtime_error("argument exceeds u32");
    return static_cast<uint32_t>(value);
}

inline std::vector<std::string> split_list(const std::string & list) {
    std::vector<std::string> out;
    std::stringstream stream(list);
    for (std::string item; std::getline(stream, item, ',');) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

// Parses a comma-separated list of positions and inclusive ranges (e.g. "0-3,8-10,42").
inline std::set<uint32_t> parse_step_spec(const std::string & spec, uint32_t count, const char * flag_name) {
    std::set<uint32_t> out;
    for (const auto & item : split_list(spec)) {
        const auto dash = item.find('-');
        if (dash == std::string::npos) {
            const uint32_t value = parse_u32(item);
            if (value >= count) {
                throw std::runtime_error(std::string(flag_name) + " entry beyond the token count: " + item);
            }
            out.insert(value);
        } else {
            if (item.find('-', dash + 1) != std::string::npos) {
                throw std::runtime_error(std::string("invalid range for ") + flag_name + ": " + item);
            }
            const uint32_t lo = parse_u32(item.substr(0, dash));
            const uint32_t hi = parse_u32(item.substr(dash + 1));
            if (lo > hi) {
                throw std::runtime_error(std::string("descending range for ") + flag_name + ": " + item);
            }
            if (hi >= count) {
                throw std::runtime_error(std::string(flag_name) + " range beyond the token count: " + item);
            }
            for (uint32_t v = lo; v <= hi; ++v) out.insert(v);
        }
    }
    return out;
}

inline void write_u32(std::ostream & out, uint32_t value) {
    const char bytes[] = {char(value), char(value >> 8), char(value >> 16), char(value >> 24)};
    out.write(bytes, 4);
}

inline void write_i64(std::ostream & out, int64_t value) {
    write_u32(out, static_cast<uint32_t>(static_cast<uint64_t>(value)));
    write_u32(out, static_cast<uint32_t>(static_cast<uint64_t>(value) >> 32));
}

// Splits "name-12" into ("name", 12); names without a numeric suffix get -1.
inline std::pair<std::string, int32_t> split_name(const char * raw) {
    const std::string name(raw);
    const auto dash = name.rfind('-');
    if (dash != std::string::npos && dash + 1 < name.size() &&
        name.find_first_not_of("0123456789", dash + 1) == std::string::npos) {
        return {name.substr(0, dash), static_cast<int32_t>(std::stol(name.substr(dash + 1)))};
    }
    return {name, -1};
}

inline std::string json_escape(const std::string & text) {
    std::string out;
    for (const char c : text) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out;
}

inline std::string format_shape(const std::array<int64_t, 4> & ne) {
    std::ostringstream oss;
    oss << '[' << ne[0] << ", " << ne[1] << ", " << ne[2] << ", " << ne[3] << ']';
    return oss.str();
}

inline std::string format_record_key(uint32_t step, int32_t layer, const std::string & base) {
    std::ostringstream oss;
    oss << "step=" << step << " name=" << base;
    if (layer >= 0) oss << '-' << layer;
    return oss.str();
}

struct recorded_meta {
    int32_t ggml_type = -1;
    std::array<int64_t, 4> ne = {0, 0, 0, 0};
};

struct capture_state {
    std::vector<capture_request> requests;
    std::set<std::string> any_layer_names;
    std::set<std::pair<std::string, int32_t>> exact_layer_names;
    std::set<std::string> every_step_any_names;
    std::set<std::pair<std::string, int32_t>> every_step_exact_names;
    bool enable_ple_rows_hook = false;
    bool want_ple_rows = false;
    bool want_ple_rows_every_step = false;
    std::set<uint32_t> steps;  // empty: every step
    std::ofstream out;
    uint32_t step = 0;
    uint32_t chunk_len = 1;
    uint64_t records = 0;
    std::map<std::string, uint64_t> per_name;
    // Occurrence of (step, layer, name): e.g. mHC controls run once per sub-block.
    std::map<std::tuple<uint32_t, int32_t, std::string>, uint32_t> occurrences;
    // Every recorded (step, layer, name) -> list of (type, shape) per occurrence.
    std::map<std::tuple<uint32_t, int32_t, std::string>, std::vector<recorded_meta>> seen;
    std::string error;

    void index_requests() {
        any_layer_names.clear();
        exact_layer_names.clear();
        every_step_any_names.clear();
        every_step_exact_names.clear();
        want_ple_rows = false;
        want_ple_rows_every_step = false;
        for (const auto & req : requests) {
            if (req.layer < 0) {
                any_layer_names.insert(req.base);
                if (req.every_step) every_step_any_names.insert(req.base);
            } else {
                exact_layer_names.insert({req.base, req.layer});
                if (req.every_step) every_step_exact_names.insert({req.base, req.layer});
            }
            if (req.base == "ple_rows" && req.layer < 0) {
                want_ple_rows = true;
                if (req.every_step) want_ple_rows_every_step = true;
            }
        }
    }

    bool chunk_has_filtered_step() const {
        if (steps.empty()) return true;
        for (uint32_t k = 0; k < chunk_len; ++k) {
            if (steps.count(step + k) != 0) return true;
        }
        return false;
    }

    bool is_every_step(const std::string & base, int32_t layer) const {
        return every_step_any_names.count(base) != 0 || every_step_exact_names.count({base, layer}) != 0;
    }

    bool wants_exact(const std::string & base, int32_t layer) const {
        return any_layer_names.count(base) != 0 || exact_layer_names.count({base, layer}) != 0;
    }

    bool wants_now(const std::string & base, int32_t layer) const {
        if (!wants_exact(base, layer)) return false;
        return is_every_step(base, layer) || chunk_has_filtered_step();
    }

    bool wants_ple_rows_now() const {
        if (!enable_ple_rows_hook || !want_ple_rows) return false;
        return want_ple_rows_every_step || chunk_has_filtered_step();
    }

    bool write_slice_record(
        uint32_t rec_step,
        const std::string & base,
        int32_t layer,
        ggml_type type,
        const std::array<int64_t, 4> & slice_ne,
        const char * data,
        size_t slice_nbytes) {
        const uint32_t occurrence = occurrences[{rec_step, layer, base}]++;
        write_u32(out, rec_step);
        write_u32(out, static_cast<uint32_t>(layer));
        write_u32(out, occurrence);
        write_u32(out, static_cast<uint32_t>(base.size()));
        out.write(base.data(), static_cast<std::streamsize>(base.size()));
        write_u32(out, static_cast<uint32_t>(type));
        for (int i = 0; i < 4; ++i) write_i64(out, slice_ne[i]);
        write_i64(out, static_cast<int64_t>(slice_nbytes));
        out.write(data, static_cast<std::streamsize>(slice_nbytes));
        ++records;
        ++per_name[base];
        recorded_meta meta;
        meta.ggml_type = static_cast<int32_t>(type);
        meta.ne = slice_ne;
        seen[{rec_step, layer, base}].push_back(meta);
        return true;
    }

    bool write_tensor_record(const std::string & base, int32_t layer, const ggml_tensor * tensor) {
        if (!ggml_is_contiguous(tensor)) {
            error = std::string("non-contiguous capture ") + base +
                    (layer >= 0 ? ("-" + std::to_string(layer)) : "");
            return false;
        }
        if (tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_F16 && tensor->type != GGML_TYPE_I32) {
            error = std::string("unsupported capture type for ") + base +
                    (layer >= 0 ? ("-" + std::to_string(layer)) : "");
            return false;
        }
        std::vector<char> bytes(ggml_nbytes(tensor));
        ggml_backend_tensor_get(const_cast<ggml_tensor *>(tensor), bytes.data(), 0, bytes.size());

        if (chunk_len == 1) {
            const std::array<int64_t, 4> ne = {tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3]};
            return write_slice_record(step, base, layer, tensor->type, ne, bytes.data(), bytes.size());
        }

        // Batched chunk: slice along the slowest non-trivial token axis (or flat ple_rows).
        std::array<int64_t, 4> slice_ne = {tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3]};
        const int64_t T = static_cast<int64_t>(chunk_len);
        if (base == "ple_rows" && slice_ne[1] == 1 && slice_ne[2] == 1 && slice_ne[3] == 1 && slice_ne[0] % T == 0) {
            slice_ne[0] /= T;
        } else if (slice_ne[3] == 1 && slice_ne[2] == T) {
            slice_ne[2] = 1;
        } else if (slice_ne[3] == 1 && slice_ne[2] == 1 && slice_ne[1] == T) {
            slice_ne[1] = 1;
        } else if (slice_ne[3] == T) {
            slice_ne[3] = 1;
        } else {
            error = std::string("cannot slice batched capture ") + base +
                    " with shape " + format_shape(slice_ne) + " for chunk_len=" + std::to_string(chunk_len);
            return false;
        }
        if (bytes.size() % chunk_len != 0) {
            error = std::string("batched capture byte size not divisible by chunk_len for ") + base;
            return false;
        }
        const bool all_steps_for_rec = is_every_step(base, layer);
        const size_t slice_nbytes = bytes.size() / chunk_len;
        for (uint32_t k = 0; k < chunk_len; ++k) {
            const uint32_t rec_step = step + k;
            if (!all_steps_for_rec && !steps.empty() && steps.count(rec_step) == 0) continue;
            if (!write_slice_record(rec_step, base, layer, tensor->type, slice_ne,
                                    bytes.data() + static_cast<size_t>(k) * slice_nbytes, slice_nbytes)) {
                return false;
            }
        }
        return true;
    }
};

// Extracts the PLE row-index input tensor (llm_graph_input_qwen4exp_ple::rows)
// from the ple_embd node by walking back through reshape/scale to GGML_OP_GET_ROWS.
inline const ggml_tensor * find_ple_rows_input(const ggml_tensor * ple_embd) {
    const ggml_tensor * cur = ple_embd;
    for (int depth = 0; cur != nullptr && depth < 8; ++depth) {
        if (cur->op == GGML_OP_GET_ROWS) {
            return cur->src[1];
        }
        if (cur->op == GGML_OP_RESHAPE || cur->op == GGML_OP_SCALE ||
            cur->op == GGML_OP_VIEW || cur->op == GGML_OP_CONT) {
            cur = cur->src[0];
        } else {
            break;
        }
    }
    return nullptr;
}

inline bool capture_tensor(ggml_tensor * tensor, bool ask, void * user_data) {
    auto & state = *static_cast<capture_state *>(user_data);
    const auto [base, layer] = split_name(tensor->name);
    const bool want_self = state.wants_now(base, layer);
    const bool want_rows = (base == "ple_embd" && layer == -1) && state.wants_ple_rows_now();
    const bool wanted = want_self || want_rows;
    if (ask) return wanted;
    if (!wanted) return true;
    if (!state.error.empty()) return false;
    if (want_rows) {
        const ggml_tensor * rows = find_ple_rows_input(tensor);
        if (!rows || !rows->buffer || rows->type != GGML_TYPE_I32) {
            state.error = "failed to resolve I32 ple_rows graph input from ple_embd";
            return false;
        }
        if (!state.write_tensor_record("ple_rows", -1, rows)) return false;
    }
    if (want_self) {
        if (!state.write_tensor_record(base, layer, tensor)) return false;
    }
    return true;
}

inline void validate_captures(
    const capture_state & state,
    const std::vector<expected_record> & expectations,
    uint32_t count) {
    if (state.requests.empty()) return;

    std::vector<uint32_t> all_steps(count);
    for (uint32_t s = 0; s < count; ++s) all_steps[s] = s;
    std::vector<uint32_t> filtered_steps;
    if (state.steps.empty()) {
        filtered_steps = all_steps;
    } else {
        filtered_steps.assign(state.steps.begin(), state.steps.end());
    }

    // Check every requested capture produced records on every expected step.
    for (const auto & req : state.requests) {
        const auto & req_steps = req.every_step ? all_steps : filtered_steps;
        if (req.layer >= 0) {
            for (const uint32_t s : req_steps) {
                if (state.seen.find({s, req.layer, req.base}) == state.seen.end()) {
                    throw std::runtime_error(
                        "missing requested capture record: " + format_record_key(s, req.layer, req.base));
                }
            }
        } else {
            // Unlayered request: must appear on every expected step, with a consistent layer set.
            std::set<std::pair<int32_t, size_t>> first_layers;
            bool have_first = false;
            for (const uint32_t s : req_steps) {
                std::set<std::pair<int32_t, size_t>> step_layers;
                for (const auto & [key, metas] : state.seen) {
                    if (std::get<0>(key) == s && std::get<2>(key) == req.base) {
                        step_layers.insert({std::get<1>(key), metas.size()});
                    }
                }
                if (step_layers.empty()) {
                    throw std::runtime_error(
                        "missing requested capture record: " + format_record_key(s, -1, req.base));
                }
                if (!have_first) {
                    first_layers = std::move(step_layers);
                    have_first = true;
                } else if (step_layers != first_layers) {
                    throw std::runtime_error(
                        "inconsistent layer/occurrence set across steps for capture " + req.base +
                        " at step=" + std::to_string(s));
                }
            }
        }
    }

    // Check strict per-(step, layer, name, shape, dtype) expectations.
    for (const auto & exp : expectations) {
        const auto & exp_steps = exp.every_step ? all_steps : filtered_steps;
        for (const uint32_t s : exp_steps) {
            bool matched_any = false;
            if (!exp.any_layer) {
                const auto it = state.seen.find({s, exp.layer, exp.base});
                if (it != state.seen.end()) {
                    matched_any = true;
                    for (const auto & meta : it->second) {
                        if (exp.ggml_type >= 0 && meta.ggml_type != exp.ggml_type) {
                            throw std::runtime_error(
                                "capture dtype mismatch for " + format_record_key(s, exp.layer, exp.base) +
                                ": expected ggml_type=" + std::to_string(exp.ggml_type) +
                                " got " + std::to_string(meta.ggml_type));
                        }
                        for (int d = 0; d < 4; ++d) {
                            if (exp.ne[d] >= 0 && meta.ne[d] != exp.ne[d]) {
                                throw std::runtime_error(
                                    "capture shape mismatch for " + format_record_key(s, exp.layer, exp.base) +
                                    ": expected " + format_shape(exp.ne) +
                                    " got " + format_shape(meta.ne));
                            }
                            if (meta.ne[d] <= 0) {
                                throw std::runtime_error(
                                    "non-positive capture dimension for " + format_record_key(s, exp.layer, exp.base) +
                                    ": " + format_shape(meta.ne));
                            }
                        }
                        if (exp.require_ne0_ge_pos_plus_1 && meta.ne[0] < static_cast<int64_t>(s + 1)) {
                            throw std::runtime_error(
                                "capture width too small for " + format_record_key(s, exp.layer, exp.base) +
                                ": ne[0]=" + std::to_string(meta.ne[0]) +
                                " < step+1=" + std::to_string(s + 1));
                        }
                    }
                }
            } else {
                for (const auto & [key, metas] : state.seen) {
                    if (std::get<0>(key) != s || std::get<2>(key) != exp.base) continue;
                    const int32_t layer = std::get<1>(key);
                    matched_any = true;
                    for (const auto & meta : metas) {
                        if (exp.ggml_type >= 0 && meta.ggml_type != exp.ggml_type) {
                            throw std::runtime_error(
                                "capture dtype mismatch for " + format_record_key(s, layer, exp.base) +
                                ": expected ggml_type=" + std::to_string(exp.ggml_type) +
                                " got " + std::to_string(meta.ggml_type));
                        }
                        for (int d = 0; d < 4; ++d) {
                            if (exp.ne[d] >= 0 && meta.ne[d] != exp.ne[d]) {
                                throw std::runtime_error(
                                    "capture shape mismatch for " + format_record_key(s, layer, exp.base) +
                                    ": expected " + format_shape(exp.ne) +
                                    " got " + format_shape(meta.ne));
                            }
                            if (meta.ne[d] <= 0) {
                                throw std::runtime_error(
                                    "non-positive capture dimension for " + format_record_key(s, layer, exp.base) +
                                    ": " + format_shape(meta.ne));
                            }
                        }
                        if (exp.require_ne0_ge_pos_plus_1 && meta.ne[0] < static_cast<int64_t>(s + 1)) {
                            throw std::runtime_error(
                                "capture width too small for " + format_record_key(s, layer, exp.base) +
                                ": ne[0]=" + std::to_string(meta.ne[0]) +
                                " < step+1=" + std::to_string(s + 1));
                        }
                    }
                }
            }
            if (!matched_any) {
                throw std::runtime_error(
                    "missing expected capture record: " +
                    format_record_key(s, exp.any_layer ? -1 : exp.layer, exp.base) +
                    " expected shape " + format_shape(exp.ne));
            }
        }
    }
}

inline std::vector<uint32_t> read_tokens_file(const std::string & path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open --tokens-file: " + path);
    std::vector<uint32_t> out;
    std::string tok;
    while (in >> tok) {
        out.push_back(parse_u32(tok));
    }
    if (out.empty()) throw std::runtime_error("--tokens-file contained no token IDs: " + path);
    return out;
}

inline std::string identity_line(const family_config & cfg) {
    std::ostringstream oss;
    oss << cfg.reference_revision
        << " serial n_batch=1 kv=F16 flash=off fused=defaults wrapper=" << cfg.wrapper_sha256
        << " cmake=" << cfg.cmake_sha256;
    return oss.str();
}

inline int run(const family_config & cfg, int argc, char ** argv) {
    try {
        std::vector<std::string> args(argv + 1, argv + argc);
        if (args.size() == 1 && args[0] == "--identity") {
            std::cout << identity_line(cfg) << '\n';
            return 0;
        }
        std::string captures;
        std::string capture_extra;
        bool use_default_captures = false;
        bool use_decision_captures = false;
        std::string steps;
        std::string logit_steps_spec;
        std::string backend = "metal";
        std::string tokens_file;
        uint32_t n_threads = 4;
        uint32_t n_ctx_override = 0;
        bool batched = false;
        uint32_t batch_size = 0;  // 0 = serial (n_batch = n_ubatch = 1); >0 = chunked batched prefill

        while (!args.empty() && args[0].rfind("--", 0) == 0) {
            const std::string flag = args[0];
            args.erase(args.begin());
            if (flag == "--capture-default") {
                use_default_captures = true;
                captures = cfg.default_captures ? cfg.default_captures : "";
            } else if (flag == "--capture-decisions") {
                use_decision_captures = true;
            } else if (flag == "--capture-checkpoint" && cfg.checkpoint_extra != nullptr) {
                use_default_captures = false;
                captures = std::string(cfg.default_captures ? cfg.default_captures : "") + "," + cfg.checkpoint_extra;
            } else if (flag == "--batch") {
                batched = true;
            } else if (flag == "--batch-size" && !args.empty()) {
                batch_size = parse_u32(args[0]);
                if (batch_size == 0) throw std::runtime_error("--batch-size must be >= 1");
                args.erase(args.begin());
            } else if (flag == "--n-ctx" && !args.empty()) {
                n_ctx_override = parse_u32(args[0]);
                if (n_ctx_override == 0) throw std::runtime_error("--n-ctx must be >= 1");
                args.erase(args.begin());
            } else if (flag == "--capture" && !args.empty()) {
                use_default_captures = false;
                captures = args[0];
                args.erase(args.begin());
            } else if (flag == "--capture-extra" && !args.empty()) {
                if (!capture_extra.empty()) capture_extra += ",";
                capture_extra += args[0];
                args.erase(args.begin());
            } else if (flag == "--steps" && !args.empty()) {
                steps = args[0];
                args.erase(args.begin());
            } else if (flag == "--logit-steps" && !args.empty()) {
                logit_steps_spec = args[0];
                args.erase(args.begin());
            } else if (flag == "--backend" && !args.empty()) {
                backend = args[0];
                args.erase(args.begin());
                if (backend != "metal" && backend != "cpu") {
                    throw std::runtime_error("unsupported --backend (expected metal or cpu): " + backend);
                }
            } else if (flag == "--threads" && !args.empty()) {
                n_threads = parse_u32(args[0]);
                if (n_threads == 0) throw std::runtime_error("--threads must be >= 1");
                args.erase(args.begin());
            } else if (flag == "--tokens-file" && !args.empty()) {
                tokens_file = args[0];
                args.erase(args.begin());
            } else {
                throw std::runtime_error("unknown or incomplete option " + flag);
            }
        }

        const size_t min_positional = tokens_file.empty() ? 3u : 2u;
        if (args.size() < min_positional) {
            std::ostringstream usage;
            usage << "usage: " << cfg.binary_name
                  << " [--batch | --batch-size N] [--n-ctx N] [--backend metal|cpu] [--threads N]"
                  << " [--capture NAME,... | --capture-default";
            if (cfg.checkpoint_extra != nullptr) usage << " | --capture-checkpoint";
            usage << "] [--capture-decisions] [--capture-extra NAME,...] [--steps SPEC] [--logit-steps SPEC]"
                  << " [--tokens-file PATH] MODEL OUTPUT [ID...] (1.."
                  << cfg.max_tokens << " IDs)";
            throw std::runtime_error(usage.str());
        }
        if (batched && batch_size > 0) {
            throw std::runtime_error("pass either --batch or --batch-size N, not both");
        }
        if (!tokens_file.empty() && args.size() > 2) {
            throw std::runtime_error("pass either --tokens-file or positional IDs, not both");
        }

        const std::string model_path = args[0];
        const std::string output_path = args[1];
        std::vector<uint32_t> raw_tokens;
        if (!tokens_file.empty()) {
            raw_tokens = read_tokens_file(tokens_file);
        } else {
            for (size_t i = 2; i < args.size(); ++i) {
                raw_tokens.push_back(parse_u32(args[i]));
            }
        }
        if (raw_tokens.empty()) throw std::runtime_error("no token IDs provided");
        if (raw_tokens.size() > cfg.max_tokens) {
            throw std::runtime_error("too many IDs (cap " + std::to_string(cfg.max_tokens) + ")");
        }
        const auto count = static_cast<uint32_t>(raw_tokens.size());

        auto state = std::make_unique<capture_state>();
        state->enable_ple_rows_hook = cfg.enable_ple_rows_hook;
        for (const auto & item : split_list(captures)) {
            const auto [base, layer] = split_name(item.c_str());
            state->requests.push_back({base, layer});
        }
        if (!steps.empty()) {
            state->steps = parse_step_spec(steps, count, "--steps");
            if (state->steps.empty()) throw std::runtime_error("--steps produced an empty step set");
        }
        std::set<uint32_t> logit_steps;
        if (!logit_steps_spec.empty()) {
            logit_steps = parse_step_spec(logit_steps_spec, count, "--logit-steps");
            if (logit_steps.empty()) throw std::runtime_error("--logit-steps produced an empty step set");
        }
        const bool any_capture_requested =
            use_default_captures || use_decision_captures || !state->requests.empty() || !capture_extra.empty();
        if (use_decision_captures && !cfg.configure_captures) {
            throw std::runtime_error("--capture-decisions is not supported for this model family");
        }
        if (!steps.empty() && !any_capture_requested) {
            throw std::runtime_error("--steps requires a capture set");
        }
        if (batched && any_capture_requested) {
            throw std::runtime_error("--batch does not support captures");
        }

        llama_backend_init();
        auto mp = llama_model_default_params();
        ggml_backend_dev_t no_gpu_devices[1] = {nullptr};
        if (backend == "cpu") {
            mp.devices = no_gpu_devices;
            mp.n_gpu_layers = 0;
        } else {
            mp.n_gpu_layers = -1;
        }
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(model_path.c_str(), mp), llama_model_free);
        if (!model) throw std::runtime_error("model load failed");

        const int32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        if (vocab <= 0) throw std::runtime_error("model reported non-positive vocabulary size");
        std::vector<llama_token> tokens;
        tokens.reserve(raw_tokens.size());
        for (const uint32_t id : raw_tokens) {
            if (id >= static_cast<uint32_t>(vocab)) {
                throw std::runtime_error(
                    "token ID " + std::to_string(id) + " outside model vocabulary (" + std::to_string(vocab) + ")");
            }
            tokens.push_back(static_cast<llama_token>(id));
        }

        const uint32_t effective_batch = batched ? count : (batch_size > 0 ? batch_size : 1u);
        auto cp = llama_context_default_params();
        const uint32_t min_n_ctx = std::max(256u, (count + 255u) / 256u * 256u);
        if (n_ctx_override > 0) {
            if (n_ctx_override < count) {
                throw std::runtime_error(
                    "--n-ctx (" + std::to_string(n_ctx_override) + ") < token count (" + std::to_string(count) + ")");
            }
            if (n_ctx_override < effective_batch) {
                throw std::runtime_error(
                    "--n-ctx (" + std::to_string(n_ctx_override) + ") < batch size (" + std::to_string(effective_batch) + ")");
            }
            cp.n_ctx = n_ctx_override;
        } else {
            cp.n_ctx = min_n_ctx;
            if (effective_batch > cp.n_ctx) {
                cp.n_ctx = (effective_batch + 255u) / 256u * 256u;
            }
        }
        // --batch: one llama_decode over every ID; --batch-size N: chunked decode with n_batch = n_ubatch = N.
        cp.n_batch = effective_batch;
        cp.n_ubatch = effective_batch;
        cp.n_seq_max = 1;
        cp.n_threads = static_cast<int32_t>(n_threads);
        cp.n_threads_batch = static_cast<int32_t>(n_threads);
        cp.type_k = GGML_TYPE_F16;
        cp.type_v = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.offload_kqv = (backend == "metal");
        cp.op_offload = (backend == "metal");
        cp.no_perf = true;

        std::vector<expected_record> expectations;
        if (cfg.configure_captures && any_capture_requested) {
            for (const auto & item : split_list(capture_extra)) {
                const auto [base, layer] = split_name(item.c_str());
                state->requests.push_back({base, layer, false});
            }
            cfg.configure_captures(
                model.get(), cp, use_default_captures, use_decision_captures, state->requests, expectations);
        } else if (!capture_extra.empty()) {
            for (const auto & item : split_list(capture_extra)) {
                const auto [base, layer] = split_name(item.c_str());
                state->requests.push_back({base, layer, false});
            }
        }
        state->index_requests();

        if (!state->requests.empty()) {
            state->out.open(output_path + ".captures", std::ios::binary | std::ios::trunc);
            if (!state->out) throw std::runtime_error("cannot open capture output");
            state->out.exceptions(std::ios::badbit | std::ios::failbit);
            state->out.write("GLMCAP01", 8);
            cp.cb_eval = capture_tensor;
            cp.cb_eval_user_data = state.get();
        }

        std::unique_ptr<llama_context, decltype(&llama_free)> context(
            llama_init_from_model(model.get(), cp), llama_free);
        if (!context) throw std::runtime_error("context creation failed");

        const uint32_t recorded_logit_count =
            logit_steps.empty() ? count : static_cast<uint32_t>(logit_steps.size());
        const auto want_logits_at = [&](uint32_t i) -> bool {
            return logit_steps.empty() || logit_steps.count(i) != 0;
        };

        std::ofstream output(output_path, std::ios::binary | std::ios::trunc);
        if (!output) throw std::runtime_error("cannot open output");
        output.exceptions(std::ios::badbit | std::ios::failbit);
        output.write("GLMREF01", 8);
        write_u32(output, static_cast<uint32_t>(vocab));
        write_u32(output, recorded_logit_count);
        uint32_t written_logit_rows = 0;
        const auto write_logits = [&](uint32_t i, const float * logits) {
            if (!logits) throw std::runtime_error("missing logits");
            write_u32(output, i);
            write_u32(output, static_cast<uint32_t>(tokens[i]));
            for (int32_t j = 0; j < vocab; ++j) {
                if (!std::isfinite(logits[j])) throw std::runtime_error("nonfinite reference logits");
                uint32_t bits;
                std::memcpy(&bits, &logits[j], sizeof(bits));
                write_u32(output, bits);
            }
            ++written_logit_rows;
        };

        double nll_sum = 0.0;
        uint32_t nll_count = 0;
        const auto accum_nll = [&](uint32_t i, const float * logits) {
            if (i + 1 >= count) return;
            double max_l = -INFINITY;
            for (int32_t j = 0; j < vocab; ++j) {
                const double v = static_cast<double>(logits[j]);
                if (!std::isfinite(v)) throw std::runtime_error("nonfinite reference logits");
                if (v > max_l) max_l = v;
            }
            double sum_exp = 0.0;
            for (int32_t j = 0; j < vocab; ++j) {
                sum_exp += std::exp(static_cast<double>(logits[j]) - max_l);
            }
            const double log_z = max_l + std::log(sum_exp);
            const double target_l = static_cast<double>(logits[tokens[i + 1]]);
            nll_sum += (log_z - target_l);
            ++nll_count;
        };

        const uint32_t max_chunk = batched ? count : std::min(count, effective_batch);
        auto batch = llama_batch_init(static_cast<int32_t>(max_chunk), 0, 1);
        for (uint32_t offset = 0; offset < count; offset += max_chunk) {
            const uint32_t cur_len = std::min(max_chunk, count - offset);
            state->step = offset;
            state->chunk_len = cur_len;
            batch.n_tokens = static_cast<int32_t>(cur_len);
            for (uint32_t k = 0; k < cur_len; ++k) {
                batch.token[k] = tokens[offset + k];
                batch.pos[k] = static_cast<llama_pos>(offset + k);
                batch.n_seq_id[k] = 1;
                batch.seq_id[k][0] = 0;
                batch.logits[k] = true;
            }
            if (llama_decode(context.get(), batch) != 0) throw std::runtime_error("decode failed");
            if (!state->error.empty()) throw std::runtime_error(state->error);
            for (uint32_t k = 0; k < cur_len; ++k) {
                const uint32_t i = offset + k;
                const float * row_logits = (cur_len == 1)
                    ? llama_get_logits_ith(context.get(), -1)
                    : llama_get_logits_ith(context.get(), static_cast<int32_t>(k));
                if (!row_logits) throw std::runtime_error("missing logits");
                accum_nll(i, row_logits);
                if (want_logits_at(i)) {
                    write_logits(i, row_logits);
                }
            }
        }
        llama_batch_free(batch);
        output.close();
        if (written_logit_rows != recorded_logit_count) {
            throw std::runtime_error("recorded logit row count mismatch");
        }
        if (state->out.is_open()) state->out.close();

        validate_captures(*state, expectations, count);

        std::ofstream manifest(output_path + ".manifest.json", std::ios::trunc);
        manifest.exceptions(std::ios::badbit | std::ios::failbit);
        manifest << "{\n  \"identity\": {\"revision\": \"" << cfg.reference_revision
                 << "\", \"wrapper_sha256\": \"" << cfg.wrapper_sha256
                 << "\", \"cmake_sha256\": \"" << cfg.cmake_sha256 << "\"},\n"
                 << "  \"model\": \"" << json_escape(model_path) << "\",\n"
                 << "  \"vocab\": " << vocab << ",\n"
                 << "  \"context\": {\"backend\": \"" << backend
                 << "\", \"n_ctx\": " << cp.n_ctx << ", \"n_batch\": " << cp.n_batch
                 << ", \"n_ubatch\": " << cp.n_ubatch << ", \"n_threads\": " << cp.n_threads << ", "
                 << "\"type_k\": \"f16\", \"type_v\": \"f16\", \"flash_attn\": false, \"n_seq_max\": 1, "
                 << "\"fused_ops\": \"library defaults\"},\n  \"tokens\": [";
        for (uint32_t i = 0; i < count; ++i) manifest << (i ? ", " : "") << tokens[i];
        manifest << "]";
        if (!logit_steps.empty()) {
            manifest << ",\n  \"logit_steps\": [";
            bool first_ls = true;
            for (const uint32_t s : logit_steps) {
                manifest << (first_ls ? "" : ", ") << s;
                first_ls = false;
            }
            manifest << "]";
        }
        if (!state->steps.empty()) {
            manifest << ",\n  \"capture_steps\": [";
            bool first_cs = true;
            for (const uint32_t s : state->steps) {
                manifest << (first_cs ? "" : ", ") << s;
                first_cs = false;
            }
            manifest << "]";
        }
        if (use_decision_captures) {
            manifest << ",\n  \"decision_captures_every_step\": true";
        }
        manifest << ",\n  \"capture_records\": {";
        bool first = true;
        for (const auto & [name, n] : state->per_name) {
            manifest << (first ? "" : ", ") << '"' << json_escape(name) << "\": " << n;
            first = false;
        }
        manifest << "}";
        if (nll_count > 0) {
            std::ostringstream nll_ss;
            nll_ss.precision(12);
            nll_ss << (nll_sum / static_cast<double>(nll_count));
            manifest << ",\n  \"teacher_forced_nll\": {\"count\": " << nll_count
                     << ", \"mean\": " << nll_ss.str() << "}";
        }
        manifest << "\n}\n";
        manifest.close();
        if (nll_count > 0) {
            std::cerr << cfg.log_prefix << ": teacher_forced_mean_nll="
                      << (nll_sum / static_cast<double>(nll_count))
                      << " (" << nll_count << " transitions)\n";
        }
        if (state->records) std::cerr << cfg.log_prefix << ": " << state->records << " capture records\n";
        context.reset();
        model.reset();
        llama_backend_free();
        return 0;
    } catch (const std::exception & error) {
        std::cerr << cfg.log_prefix << ": " << error.what() << '\n';
        return 1;
    }
}

}  // namespace llama_oracle
