// Same-artifact GLM-5.3-Flash oracle: serial llama.cpp decode of exact token
// IDs, writing full-vocabulary logits per position and, optionally, named
// graph tensors streamed to disk. See README.md for formats and policy.
#include "../llama_oracle.hpp"

// Per-block residuals and sub-block outputs, mHC controls, KDA/MLA internals
// and the head. The checkpoint profile adds recurrent and pooled state, which
// short-context logits cannot validate (every visible token is attended).
static const char * kDefaultCaptures =
    "hc_mixes,hc_pre,hc_post,hc_comb,hc_attn_pre,hc_attn_post,l_out,"
    "kda_q_conv,kda_k_conv,kda_v_conv,kda_g1,kda_beta,kda_scan_out,kda_g2,kda_normed,kda_out,"
    "q_absorbed,kv_cmpr,kqv_out,indexer_q,indexer_k,indexer_gate,indexer_weights,"
    "ffn_moe_out,ffn_shexp,ffn_out,result_norm";
static const char * kCheckpointExtra = "new_state,indexer_pool_k_new,indexer_pool_k";

int main(int argc, char ** argv) {
    llama_oracle::family_config cfg;
    cfg.binary_name = "glm53_oracle";
    cfg.log_prefix = "GLM oracle";
    cfg.reference_revision = GLM53_REFERENCE_REVISION;
    cfg.wrapper_sha256 = GLM53_WRAPPER_SHA256;
    cfg.cmake_sha256 = GLM53_CMAKE_SHA256;
    cfg.default_captures = kDefaultCaptures;
    cfg.checkpoint_extra = kCheckpointExtra;
    cfg.max_tokens = 4096;
    cfg.enable_ple_rows_hook = false;
    return llama_oracle::run(cfg, argc, argv);
}
