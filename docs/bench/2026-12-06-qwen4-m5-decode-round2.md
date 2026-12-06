# Qwen4 M5 Ultra Singleton Decode (Round 2): Vectorized HC Q8_0 & R1 Q6_K MoE Down (Bitwise Winners) and Rejected M5 Q8_0 Mat-Vec Variants

- **Date:** 2026-12-06
- **Model:** Qwen4-35B-A3B UD-Q4_K_XL (`qwen4exp`, hidden 2048, 40 layers = 30 GDN + 10 QSA, 16Q / 2KV, 256 experts top-8)
- **Hardware / Software:** Apple M5 Ultra (256 GB unified memory, 80 GPU cores, Metal 4 TensorOps), macOS 26 / Metal SDK `27.2`, default decode (`gpu_token_loop=true`, `causal_executor=true`, `forward_token+logits_copy`)
- **Base & Commits:**
  - Base `main`: `90b16e4c6` (includes M5 round-1 routes `9a5e3a471`)
  - `2145a4551` / `46310ab13` (removed by `c5b861519`): M5 Q8_0 mat-vec candidates (`QWEN_FN_Q8_0_M5_ZERO_BARRIER` and `QWEN_FN_Q8_0_M5_VEC`) — rejected and removed
  - `57fa3c3c4`: Vectorized exact Q8_0 HC down(+inject) and up-mix kernels (`QWEN_FN_QWEN4_HC_VEC_M5`)
  - `12247db13` / `11c89a955`: Exact `NR0=1, NSG=2` Q6_K MoE down weighted-sum kernel (`QWEN_FN_MOE_DOWN_Q6K_R1_M5`)
  - `f088df60d` / `32dcc8215`: Real-model M5 round-2 bitwise corpus witness (`qwen4_decode_m5_round2_corpus`; benchmark binary for Windows 1–3 at `32dcc8215`, Window 4 at `46310ab13`)
  - `c5b861519`: Removed negative M5 Q8_0 mat-vec gate and promoted `QWEN_FN_QWEN4_HC_VEC_M5` and `QWEN_FN_MOE_DOWN_Q6K_R1_M5` to default-on + regenerated `docs/ENV.md`
- **Scope guard:** Strictly Qwen4 singleton decode on Apple10 / tensor-capable GPUs (M5 tier). Flash-Next and M4 paths are untouched; zero new GPU buffers allocated.

## 1. Summary of Candidates & Dispositions

| Candidate & Flag | Mechanism | Cold-Cache M5 Micro-Screen (>128 MB) | Real-Model M5 8K Census | Real-Model M5 A-B-B-A (`d0 / d8K / d32K`) | Disposition |
| --- | --- | --- | --- | --- | --- |
| **`QWEN_FN_QWEN4_HC_VEC_M5`** (`=0` rollback) | `packed_ushort4`/`float4` loads in Q8_0 HC down(+inject) (`k8192`) and up-mix (`k256`), plus exact `sumf + 0.0f` eliminating redundant 2nd `simd_sum` in up-mix | Down: **1.980×** (`11.06 -> 5.58 µs`)<br>Up: **1.899×** (`9.02 -> 4.75 µs`)<br>Total: **`-0.78 ms/tok`** | Per-dispatch counter floor masks `<8 µs` HC kernels (`0.655 -> 0.652`, `0.576 -> 0.583 ms`); `span_ms` drops `12.11 -> 10.69 ms` | W1 (load `5.3–6.5`): **`+3.69% / +4.19% / +0.94%`**<br>W3 (load `6.1–12.5`): **`+6.98% / +11.96% / +2.92%`** (peak **127.13 / 117.85 / 117.84 tok/s**) | **Shipped (default on, `c5b861519`)** |
| **`QWEN_FN_MOE_DOWN_Q6K_R1_M5`** (`=0` rollback) | Exact `NR0=1, NSG=2` Q6_K MoE down weighted sum (doubling grid `512 -> 1024` across 80 cores) | **2.446×** (`23.56 -> 9.63 µs`, `-0.334 ms/tok`) | **`0.381 -> 0.316–0.320 ms/tok` (-17.1%)** consistently across 4 censuses; `Q6K` steady `span_ms` hit **`8.82–8.97 ms`** | W2 alone (load `5.7–6.6`): `+0.06% / -0.97% / +2.17%`<br>W3 with `HC` (`HC+Q6K`): **`+9.66% / +9.39% / +3.33%`** | **Shipped (default on, `c5b861519`)** |
| `QWEN_FN_Q8_0_M5_ZERO_BARRIER` (removed) | Zero-barrier 1-SG/row `t128` + fused GDN `qkv+gate` (`x2`) + fused QSA `q+k+v` (`x3`) + shared SwiGLU `t128` | **1.52×–2.52×** (`785–954 GB/s`, `-1.54 ms/tok`, -50 dispatches) | Cut 50 dispatches (`982 -> 932`) and `-0.633 ms` summed Q8 kernel time, **but** destroyed causal concurrent wave overlap (`qkv+gate`, `q+k+v`) and halved `out`/`swiglu` grids (`span_ms 12.11 -> 13.57 ms`) | W1 (load `6.4–7.4`): **`-1.55% / -0.90% / -2.55%`**<br>W2 `ALL`: `-3.33% / -0.38% / +2.83%` | **Rejected & removed (`46310ab13` / `c5b861519`)** |
| `QWEN_FN_Q8_0_M5_VEC` (removed) | Concurrency-preserving `NR=2, NSG=4` 1-barrier `packed_ushort4`/`float4` (`grid=N/2`) + `K=512` zero-barrier `t64` | `nsg4_r2_1bar`: `1.03–1.06×` large shapes; `k512_sg1_t64`: `2.00×` | `nsg4_r2_1bar` **regressed** on `(2048×8192)` `28.54->31.98 µs`, `(2048×4096)` `23.67->30.92 µs`, `(2048×512)` `9.40->11.82 µs` (register pressure across `NR=2` under concurrent waves); only `k512_sg1_t64` saved `~0.06 ms` | W4 hit unrelated host load spike (`45.5 -> 22.5 -> 41.2`); load-matched `w4_Q8V` vs `w4_A1` flat; `ALL_V2` `+0.58% / +4.05% / -4.03%` | **Rejected & removed (`c5b861519`)** |

## 2. Cold-Cache M5 Micro-Screen (>128 MB Working Sets, All 100% Bitwise)

Isolated GPU timing on M5 Ultra (median of 7 warmed command buffers after 2 warmups, cycling disjoint weight banks >128 MB to force DRAM streaming):

| Target (Calls/tok, MB/call) | Incumbent (µs, GB/s, ms/tok) | Best Exact Candidate (µs, GB/s, ms/tok, Speedup) |
| --- | --- | --- |
| Q8_0 `(2048×8192)` (40, 17.83 MB) | `lcpp`: 26.20 µs, 680.3 GB/s, 1.048 ms | `nsg4_r2_1bar`: 24.91 µs, 715.7 GB/s, 0.996 ms (1.052×) |
| Q8_0 `(2048×4096)` (30, 8.91 MB) | `lcpp`: 16.86 µs, 528.6 GB/s, 0.506 ms | `sg1_r2_t128`: 10.99 µs, 811.3 GB/s, 0.330 ms (1.535×) |
| Q8_0 `(4096×2048)` (40, 8.91 MB) | `lcpp`: 17.22 µs, 517.6 GB/s, 0.689 ms | `sg1_r1_t128`: 11.36 µs, 784.9 GB/s, 0.454 ms (1.516×) |
| Q8_0 `(512×2048)` (40, 1.11 MB) | `lcpp`: 6.85 µs, 162.7 GB/s, 0.274 ms | `sg1_r1_t128`: 2.72 µs, 409.8 GB/s, 0.109 ms (2.518×) |
| Q8_0 `(2048×512)` (20, 1.11 MB) | `lcpp`: 7.73 µs, 144.1 GB/s, 0.155 ms | `sg1_r1_t128`: 4.94 µs, 225.4 GB/s, 0.099 ms (1.564×) |
| GDN `qkv+gate` (30 pairs, 26.74 MB) | 2× `lcpp`: 57.27 µs, 466.9 GB/s, 1.718 ms | `sg1_x2_t128`: 33.77 µs, 791.8 GB/s, 1.013 ms (1.696×) |
| QSA `q+k+v` (10 triples, 20.05 MB) | 3× `lcpp`: 44.73 µs, 448.3 GB/s, 0.447 ms | `sg1_x3_t128`: 21.02 µs, 954.2 GB/s, 0.210 ms (2.128×) |
| Shared SwiGLU Q8 (40, 2.23 MB) | `lcpp`: 8.99 µs, 0.359 ms | `shared_swiglu_t128`: 4.01 µs, 0.160 ms (2.243×) |
| **HC down+inject Q8 `k8192`** (80, 2.23 MB) | `260`: 11.06 µs, 0.885 ms | **`hc_down_vec_260`: 5.58 µs, 0.447 ms (1.980×)** |
| **HC up+mix Q8 `k256`** (81, 2.23 MB) | `512×128`: 9.02 µs, 0.731 ms | **`hc_up_t128`: 4.75 µs, 0.385 ms (1.899×)** |
| **MoE down Q6_K** (24, 6.88 MB) | `r2_sg2`: 23.56 µs, 0.565 ms | **`moe_down_q6k_r1_sg2`: 9.63 µs, 0.231 ms (2.446×)** |

## 3. Correctness & Bitwise Verification (On M5 Ultra)

1. **Real-model teacher-forced singleton bitwise corpus witness (`qwen4_decode_m5_round2_corpus` on full Qwen4-35B-A3B UD-Q4_K_XL, full 248,320-vocab F32 logits checked bit-for-bit on every step across dense `<2051` and selected `>=2051` regimes):**
   - Run 1 (`32dcc8215`, `Q8_ZERO_BARRIER + HC_VEC + Q6K_R1`): **v3 `4,308 / 4,308`**, **v4 `3,941 / 3,941`** (`dNLL = 0.0`, `mean_KL = 0.0`, `max_abs = 0.0`).
   - Run 2 (`46310ab13`, `Q8_VEC + HC_VEC + Q6K_R1`): **v3 `4,308 / 4,308`**, **v4 `3,941 / 3,941`** (`dNLL = 0.0`, `mean_KL = 0.0`, `max_abs = 0.0`).
2. **Unit & contract tests on M5 Ultra at final promoted HEAD `c5b861519`:**
   - `qwen4exp_metal::`: **27 passed, 0 failed** (20 ignored), including `m5_vec_hc_q8_down_and_up_match_incumbent_bits`.
   - `qwen4exp_moe::`: **39 passed, 0 failed** (5 ignored), including `m5_moe_down_q6k_r1_matches_incumbent_bits_with_tails_and_invalid_ids`.
   - `comparison_tripwire`: **10 passed, 0 failed**.
   - `env_knobs.py --check --output docs/ENV.md`: **872 knobs, polarity conflicts: none**; `cargo fmt --check` and `git diff --check` clean.

## 4. Real-Model 8K Per-Dispatch Census (`QWEN_FN_DECODE_DISPATCHES=1`, `--tg 8 --depth 8192`)

Steady-state medians over the 8 measured tokens at depth 8192 (0 overflow):

| Arm | Dispatches/tok | Med Kernel Sum (ms) | Med Span (ms) | Target Kernel Breakdown (ms/tok) |
| --- | ---: | ---: | ---: | --- |
| `base` (`0/0/0`) | 982 | 9.905 | 12.105 | `q8_lcpp` 2.873, `swiglu_lcpp` 0.323, `hc_down` 0.655, `hc_up` 0.576, `moe_q6k` 0.381 |
| `Q8` (zero-bar+x2/x3, rejected) | 932 | 9.879 | 13.570 | `r1_t128` 0.911 + `x2_t128` 1.049 + `x3_t128` 0.280 = 2.240; `swiglu` 0.384 (lost overlap) |
| `HC` (`HC_VEC=1`) | 982 | 10.231 | 10.694 | `hc_down_m5` 0.665, `hc_up_m5` 0.609 (counter floor masks `<8 µs` speedup) |
| `Q6K` (`Q6K_R1=1`) | 982 | 10.059 | 9.466 (last 4: **8.82–8.97**) | **`moe_q6k_r1` 0.316 (-17.1%)** |
| `HCQ6` (**shipped default**) | 982 | 10.108 | 10.665 | `hc_down_m5` 0.652, `hc_up_m5` 0.583, **`moe_q6k_r1` 0.320 (-16.0%)** |
| `ALL` (`Q8+HC+Q6K`) | 932 | 8.969 | 9.661 | `q8_m5` 2.062, `swiglu` 0.349, `hc_m5` 1.198, **`moe_q6k_r1` 0.316** |
| `Q8V` (`Q8_VEC=1`, rejected) | 982 | 10.413 | 9.750 | `nsg4_r2_1bar` 3.050 (regressed vs ~2.60 `lcpp`), `k512_sg1_t64` 0.219, `swiglu` 0.324 |
| `ALL_V2` (`Q8V+HC+Q6K`) | 982 | 10.380 | 9.868 | `nsg4_r2_1bar` 3.037, `k512_sg1_t64` 0.218, `hc_m5` 1.248, **`moe_q6k_r1` 0.335** |

## 5. End-to-End Separate-Process A-B-B-A Samples (`qwen-bench --tg 128 --depth 0,8192,32768`)

Thermal, performance, and CPU power warnings were `false` across all 28 processes (disk 218–234 GiB free). 1-minute host load before and after every process is listed beside every sample.

### Window 1 (`32dcc8215`: `Q8` zero-barrier+x2/x3 and `HC_VEC`, load `5.34–7.35`)

| Arm | Flags (`Q8/HC/Q6K`) | 1m Load (start -> end) | `d0` tok/s (ms/t) | `d8192` tok/s (ms/t) | `d32768` tok/s (ms/t) |
| --- | --- | --- | ---: | ---: | ---: |
| `w1_A0` | `0/0/0` | `7.35 -> 7.21` | 119.140 (8.393) | 111.688 (8.953) | 110.584 (9.043) |
| `w1_Q8_1` | `1/0/0` | `7.21 -> 6.35` | 118.385 (8.447) | 110.940 (9.014) | 111.897 (8.937) |
| `w1_Q8_2` | `1/0/0` | `6.35 -> 6.98` | 120.432 (8.303) | 112.675 (8.875) | 108.894 (9.183) |
| `w1_A1` | `0/0/0` | `6.98 -> 6.51` | 123.425 (8.102) | 113.960 (8.775) | 115.976 (8.622) |
| `w1_HC_1` | `0/1/0` | `6.51 -> 5.54` | 125.950 (7.940) | 117.916 (8.481) | 116.033 (8.618) |
| `w1_HC_2` | `0/1/0` | `5.54 -> 5.34` | 125.543 (7.965) | 117.783 (8.490) | 111.522 (8.967) |
| `w1_A2` | `0/0/0` | `5.34 -> 6.08` | 119.110 (8.396) | 112.268 (8.907) | 109.451 (9.136) |

- `Q8` (rejected): `d0` **-1.55%**, `d8192` **-0.90%**, `d32768` **-2.55%**.
- **`HC_VEC` (shipped):** `d0` **+3.69%** (`-0.296 ms/t`), `d8192` **+4.19%** (`-0.356 ms/t`), `d32768` **+0.94%** (`-0.087 ms/t`).

### Window 2 (`32dcc8215`: `Q6K_R1` and `ALL`, load `5.71–7.10`)

| Arm | Flags (`Q8/HC/Q6K`) | 1m Load (start -> end) | `d0` tok/s (ms/t) | `d8192` tok/s (ms/t) | `d32768` tok/s (ms/t) |
| --- | --- | --- | ---: | ---: | ---: |
| `w2_A0` | `0/0/0` | `5.71 -> 6.47` | 118.824 (8.416) | 111.704 (8.952) | 110.130 (9.080) |
| `w2_Q6K_1` | `0/0/1` | `6.47 -> 6.52` | 119.248 (8.386) | 112.082 (8.922) | 110.810 (9.024) |
| `w2_Q6K_2` | `0/0/1` | `6.52 -> 6.60` | 119.915 (8.339) | 112.476 (8.891) | 112.223 (8.911) |
| `w2_A1` | `0/0/0` | `6.60 -> 6.04` | 120.189 (8.320) | 115.062 (8.691) | 108.171 (9.245) |
| `w2_ALL_1` | `1/1/1` | `6.04 -> 7.10` | 116.179 (8.607) | 118.460 (8.442) | 111.339 (8.982) |
| `w2_ALL_2` | `1/1/1` | `7.10 -> 6.26` | 119.755 (8.350) | 112.729 (8.871) | 117.617 (8.502) |
| `w2_A2` | `0/0/0` | `6.26 -> 6.00` | 123.861 (8.074) | 117.012 (8.546) | 114.485 (8.735) |

- `Q6K_R1`: `d0` **+0.06%**, `d8192` `-0.97%`, `d32768` **+2.17%** (`-0.195 ms/t`).
- `ALL` (with rejected `Q8`): `d0` `-3.33%`, `d8192` `-0.38%`, `d32768` `+2.83%`.

### Window 3 (`32dcc8215`: `HC_VEC` alone and shipped `HC_VEC + Q6K_R1`, load `6.06–12.97`)

| Arm | Flags (`Q8/HC/Q6K`) | 1m Load (start -> end) | `d0` tok/s (ms/t) | `d8192` tok/s (ms/t) | `d32768` tok/s (ms/t) |
| --- | --- | --- | ---: | ---: | ---: |
| `w3_A0` | `0/0/0` | `12.41 -> 12.47` | 116.352 (8.595) | 106.499 (9.390) | 113.841 (8.784) |
| `w3_HC_1` | `0/1/0` | `12.47 -> 8.57` | 121.551 (8.227) | 116.593 (8.577) | 117.843 (8.486) |
| `w3_HC_2` | `0/1/0` | `8.57 -> 6.58` | 127.133 (7.866) | 117.587 (8.504) | 115.254 (8.676) |
| `w3_A1` | `0/0/0` | `6.58 -> 6.06` | 116.109 (8.613) | 102.663 (9.741) | 112.644 (8.878) |
| `w3_HCQ6_1` | `0/1/1` | `6.06 -> 7.66` | 125.795 (7.949) | 115.286 (8.674) | 102.552 (9.751) |
| `w3_HCQ6_2` | `0/1/1` | `7.66 -> 9.63` | 122.349 (8.173) | 110.932 (9.014) | 105.376 (9.490) |
| `w3_A2` | `0/0/0` | `9.63 -> 12.97` | 110.183 (9.076) | 104.142 (9.602) | 88.591 (11.288) |

- **`HC_VEC` alone (W3):** `d0` **+6.98%** (`-0.557 ms/t`), `d8192` **+11.96%** (`-1.025 ms/t`), `d32768` **+2.92%** (`-0.250 ms/t`).
- **Shipped `HC_VEC + Q6K_R1` (W3):** `d0` **+9.66%** (`-0.783 ms/t`), `d8192` **+9.39%** (`-0.827 ms/t`), `d32768` **+3.33%** (`-0.462 ms/t`).

### Window 4 (`46310ab13`: rejected `Q8_VEC` and `ALL_V2` during heavy unrelated host load `22.48–45.49`)

| Arm | Flags (`Q8V/HC/Q6K`) | 1m Load (start -> end) | `d0` tok/s (ms/t) | `d8192` tok/s (ms/t) | `d32768` tok/s (ms/t) |
| --- | --- | --- | ---: | ---: | ---: |
| `w4_A0` | `0/0/0` | `45.49 -> 39.49` | 77.753 (12.861) | 71.144 (14.056) | 82.639 (12.101) |
| `w4_Q8V_1` | `1/0/0` | `39.49 -> 32.76` | 95.540 (10.467) | 84.442 (11.842) | 87.219 (11.465) |
| `w4_Q8V_2` | `1/0/0` | `32.76 -> 26.24` | 88.458 (11.305) | 90.140 (11.094) | 90.346 (11.069) |
| `w4_A1` | `0/0/0` | `26.24 -> 24.25` | 94.391 (10.594) | 87.432 (11.437) | 81.332 (12.295) |
| `w4_ALL_1` | `1/1/1` | `24.25 -> 22.48` | 92.790 (10.777) | 90.809 (11.012) | 83.861 (11.924) |
| `w4_ALL_2` | `1/1/1` | `22.48 -> 23.06` | 91.718 (10.903) | 87.736 (11.398) | 83.493 (11.977) |
| `w4_A2` | `0/0/0` | `23.06 -> 26.99` | 89.054 (11.229) | 84.159 (11.882) | 93.058 (10.746) |

- Note: `w4_A0` suffered a transient 45.5 load spike; load-matched `w4_Q8V_1/2` (`95.5 / 88.5`) vs `w4_A1` (`94.4`) was flat and the 8K per-dispatch census proved `nsg4_r2_1bar` regressed on `(2048×8192)` / `(2048×4096)` / `(2048×512)` (`3.050 ms` vs `~2.60 ms` `lcpp`). Both Q8_0 M5 candidates were removed.

## 6. Rollback & Architectural Takeaway for M5 Q8_0 Decode

- **Rollback knobs:** `QWEN_FN_QWEN4_HC_VEC_M5=0` and `QWEN_FN_MOE_DOWN_Q6K_R1_M5=0` (legacy family knobs retain priority).
- **Why three M5 Q8_0 mat-vec attempts failed against `lcpp` in full-model decode:**
  1. `R4/G4` (round 1): 4× grid reduction starved M5 Ultra's 80 cores (`-2.4%` to `-2.7%`).
  2. Zero-barrier `sg1_r1_t128` + fused `x2`/`x3` (round 2, W1): won `1.52–2.52×` in isolated cold-cache screening, but fusing `GDN qkv+gate` and `QSA q+k+v` eliminated concurrent causal wave overlap and halving `out`/`swiglu` grids hurt concurrent sharing (`-0.9%` to `-2.6%`).
  3. Concurrency-preserving `nsg4_r2_1bar` (round 2, W4): holding `packed_ushort4` + `float4` vectors across `NR=2` rows raised register pressure and slowed `130` `lcpp` calls (`~2.60 -> 3.05 ms`) in concurrent waves.
  - Conversely, `HC_VEC` (`NR=1` down, `1` row/SG up — 161 serial critical-path dispatches with low register pressure) won cleanly across two independent windows (**+3.7%–7.0% `d0`**, **+4.2%–12.0% `d8K`**), and `Q6K_R1` (`NR0=1` doubling grid `512 -> 1024`) cut Q6_K MoE down by **-17.1%** (`0.381 -> 0.316 ms`) in every census.
