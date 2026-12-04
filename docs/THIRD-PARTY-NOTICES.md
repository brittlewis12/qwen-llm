# Third-Party Notices

## DwarfStar

`kernel_deepseek_v4_lightning_indexer_scores_f16_tiled_f32` in
`kernels/deepseek_v4.metal` adapts the 8-query by 32-row tile organization from
DwarfStar's `kernel_dsv4_indexer_scores_tiled_f32`, revision
`b0309611041655f4e45671cfd9c9886aff161406`.

`kernel_glm53_kda_decode` in `kernels/glm53_kda.metal` adapts DwarfStar's
`kernel_glm53_kda_decode` (fused conv, L2 norm, per-channel decay, delta-rule
update and gated output norm) as of revision
`0aaea5a238fb41a35106a551e73c8409dfb751ac` (file last changed in
`147109a3cc49f12e4706e9fb7f81816c79e016a8`), consuming the GGUF's
`ssm_a = -exp(A_log)` instead of `A_log`. The packed prefill kernels
`kernel_glm53_kda_prefill_{prepare,recurrence,output}` in the same file adapt
DwarfStar's kernels of the same names at that revision, with the same change.

## llama.cpp

`kernels/tensor/qwen_ffn128.metal` adapts the 128-token by 64-output by
32-K tensor topology and device activation view from llama.cpp v0.9.0
`kernel_mul_mm`, revision `c4261a74a59c5a719e8f73038e28633b08f2bea4`.
It uses this tree's Q4_K/Q6_K half dequantizers and strict device-half
operands. The upstream MIT notice is retained in the source.


`kernel_attn_flash_probe_f16_d256` and its causal block pre-pass in
`kernels/tensor/attn_flash_probe.metal` adapt the tensor flash-attention
organization from `kernel_flash_attn_ext_tensor` in
`ggml/src/ggml-metal/kernels/fa_tensor.metal`, v0.9.0 (revision
`c4261a74a59c5a719e8f73038e28633b08f2bea4`). The upstream design was introduced
in `926862e574617d5e5ab9e9c9bae317f98237f583` (PR #29570) and updated in
`6e66cb5d4e9a2b4f02820a9f3053422b92ec4d51` (PR #30491). This adaptation
packs GQA siblings into query tiles and retains a float cooperative PV
destination across the key loop.

`kernel_deepseek_v4_packed_grouped_mapped_iq2_xs_f32_mm64x32` in
`kernels/mat_mat_iq2_xs.metal` adapts the indirect 64-output by 32-route
quantized matrix topology from llama.cpp's `kernel_mul_mm_id`, revision
`6a32c29a746a2e44de463de647f9f6661eb5086b`.

`kernel_mat_mat_q8_0_fewrow_f32` in `kernels/mat_mat_q8_0_fewrow.metal`
adapts llama.cpp's few-row MMA kernel `kernel_mul_mv_mma_blk` with its Q8_0
fragment builder and `ggml_metal_op_mul_mat_mma_tiling` rule
(`ggml/src/ggml-metal/kernels/mul_mv_mma.metal`, PR #29869, revision
`a3a1c4747fdc0dcad40b3946108b89375d9a7d0e`), without batch dimensions or the
fused residual add.

`kernel_mat_mat_fewrow_gen_f32` in `kernels/mat_mat_fewrow_gen.metal` adapts
llama.cpp's generic few-row MMA kernel `kernel_mul_mv_mma_gen` and its
16-weight dequantizers for Q4_K, Q5_K, Q6_K, Q8_0, IQ2_XXS, IQ2_XS, IQ2_S,
IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS (`kernel_mul_mv_mma_gen` and the matching
`dequantize_*` functions in `ggml/src/ggml-metal/kernels/mul_mv_mma.metal`
and `dequantize.h`, PR #29869, revision
`a3a1c4747fdc0dcad40b3946108b89375d9a7d0e`; generic dispatch and the remaining
type coverage from PR #30065, revision
`988190680d5a89fce97de3c20df2c2813731fd61`), without batch dimensions, the
fused residual add, or the function-constant tiling parameters.
`kernels/fewrow_iq_tables.metalh` copies the IQ lookup tables from
`ggml/src/ggml-common.h` at the same revision. Unlike the incumbent
specialized kernels, this path dequantizes to float fragments and then
rounds them to half for the MMA; the difference is accumulation order and
rounding, not a codec change.

## MLX-Serve

`kernel_deepseek_v41_attention_score_simdgroup_qk` in
`kernels/tensor/deepseek_v41_attention_simdgroup_qk.metal` adapts the
per-SIMDgroup tensor organization and ping-pong key prefetch from MLX-Serve's
`src/plugins/deepseek_v41/kernels/attn_qk.metal`, revision
`9728a44fed7ae9d35ad18b2cc215bfc289c01162`. The adaptation retains this
runtime's F16 operands, causal row addressing, and scaled F32 score interface.

The adapted source portions are provided under the following terms:

MIT License

Copyright (c) 2026 The ds4.c authors
Copyright (c) 2023-2026 The ggml authors
Copyright (c) 2026 David Dalcu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## DeepSeek V4.1 Reference Fixtures

`scripts/reference/deepseek_v41/fixtures/` retains unmodified configuration and
inference source from `deepseek-ai/DeepSeek-V4.1-Flash-1017`, revision
`1bae0e1088993b9b82de08f59de5be5a34e42170`. These are offline test references,
not a runtime dependency. SHA256 provenance is in the adjacent `sources.json`.
The upstream MIT license, copyright (c) 2023 DeepSeek, is retained verbatim in
`scripts/reference/deepseek_v41/fixtures/LICENSE`.

## Qwen4 Tokenizer Reference Fixtures

`crates/qwen-llm/tests/fixtures/qwen4_tokenizer_ref.json` records output of the
tokenizer and chat encoder published in `Qwen/Qwen4-35B-A3B`, revision
`849378c8db0d4537b7c6731738147378729d8920` (Apache-2.0): token ids, the
pre-tokenizer pattern, special-token spellings, and rendered prompts that
include the encoder's tool-instruction text verbatim. It was produced by
`scripts/reference/generate_qwen4_tokenizer_fixtures.py`, which runs the
upstream `tokenization_qwen4.py` and `encoding_qwen4.py` unmodified and pins
their SHA256 digests. No upstream source is copied into this repository; the
fixture is an offline test reference, not a runtime dependency.

## oMLX mechanism reference

`kernels/glm_index_reuse.metal` is an independent classic SIMD-matrix
implementation of cross-query key reuse, informed by
[`omlx/patches/glm_moe_dsa/indexer_nax.py:54-195`](https://github.com/jundot/omlx/blob/624cff0e23519ba46a4d5ed2802c2c236ad1a9ac/omlx/patches/glm_moe_dsa/indexer_nax.py#L54)
(revision `624cff0e23519ba46a4d5ed2802c2c236ad1a9ac`, Apache-2.0).
No upstream shader code is copied. Its dot arithmetic and head reduction come
from this project's incumbent `lightning_indexer_scores_f16_matrix_impl<32>`.
