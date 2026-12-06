# Qwen4 append floor: exact-order F32 MMA for 2..511-row projections (M4 Max)

Qwen4-35B-A3B UD-Q4_K_XL, M4 Max, base `90b16e4c6` (L35). Questions from the L35 diagnosis: why a
packed command costs ~128 ms at 5 rows, whether the generation header can be taken without a second
command. Candidate commits: `64e8b5014` (route), `fe422e228` (pipelined kernels), `70291bc72` (direct
block output, reverted in `9899ae144`). Release `qwen` binaries per window; `qwen run` windows use a
fresh process per sample, serve windows a fresh server per arm. Shared host, load average 1.3 to 5.5,
thermal level 0 to 2 (per-window samples at the end).

## 1. Where the row-independent floor was

`QWEN4EXP_PACKED_PREFILL_PROFILE=1` showed 3.8 ms per post-PLE layer at 23 rows. A dispatch census at 8
rows (1,566 dispatches per command) showed what ran, by shape: **180 dispatches of the generic
`kernel_mat_mat_f32_f32`** (HC injection K8192/N4, 80; GDN controls K2048/N32, 60; router K2048/N256, 40)
each launched with 4 to 256 single-simdgroup threadgroups walking K in a sequential 32-wide loop,
0.3 to 0.6 ms apiece. The exact-order `small_f32_mma` kernels that replace this tile at M4 (bitwise,
qualified in 2026-12-05 for HC inject, GDN controls and router) were gated to **512..2048 rows**, so
every header, short tool result and tail ran the slow tile.

A name-based dispatch-skip ablation (GPU ms of one 8-token command, 3 interleaved reps) pointed at the same
place: skipping the generic F32 tile saved 66.1 of 108.5 ms. **Treat those deltas as upper bounds:**
skipping a producer leaves stale data, which changes MoE routing and so the experts' bandwidth (later
ablations of elementwise kernels were confounded the same way). The numbers that count are the real A-B
runs below.

Baseline skip ablation (`QWEN4EXP_L38_SKIP` substring on the bound pipeline name; local diagnostic, not
committed):

| skipped | rep 1 | rep 2 | rep 3 | median | vs base |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 126.1 | 108.5 | 108.3 | 108.5 | +0.0 |
| f32mm | 42.4 | 36.7 | 42.7 | 42.4 | -66.1 |
| copy | 107.8 | 103.1 | 102.2 | 103.1 | -5.4 |
| q8mm | 105.0 | 106.4 | 107.8 | 106.4 | -2.1 |
| hc | 98.9 | 100.7 | 102.2 | 100.7 | -7.8 |
| moe | 85.9 | 85.2 | 87.5 | 85.9 | -22.6 |
| gdn | 95.5 | 87.4 | 87.6 | 87.6 | -20.9 |
| bf16 | 107.9 | 102.0 | 106.5 | 106.5 | -2.0 |

## 2. The change: `QWEN_FN_M4_SMALL_ROWS_MMA` (default on, 0 restores)

On non-tensor, pre-Apple10 devices (M4), `small_f32_mma::try_encode` now also qualifies **2..511 rows** for
HC injection (N4, K128-aligned, excluding Flash-Next H10240), GDN controls (N8..64) and the router
(N256..512, excluding Flash-Next H2560/E512), still F32 operands with linear K-order accumulation. Two new
kernels serve these rows (`kernel_qwen4exp_small_f32_mma_k128_s4_rows`, 8 or more rows, partial-tile
shift as the existing `_tail`; `_rows_tiny`, 2 to 7 rows, query rows staged through threadgroup memory
with zero padding so nothing reads past the view). Both are software-pipelined: the next 128-wide weight
panel is fetched into registers while the current one feeds the matrix operations, and a panel's sixteen
query fragments are loaded before its sixteen dependent multiply-accumulates. The 512..2048-row routes and
kernels are untouched; M5 (tensor ops) and Apple10 are unchanged (not run).

**Exactness: bitwise.**

- Kernel test (`m4_small_rows_mma_is_bitwise_the_scalar_ordered_generic_tile`): K/N of the three
  families (8192/4, 2048/32, 2048/256) at 30 widths from 2 to 511, every output bit equal to the generic
  tile, offset guards intact, rollback and refusals (1 row, Flash-Next shapes) asserted.
- Real model (`qwen4_small_rows_f32_mma_append_exactness`, ignored, native): the same corpus prefix run in
  ragged commands of 2 to 511 rows with the routes off and on, every row's full-vocabulary logits
  compared. v3 (4,200 rows, 53 commands) and v4 (3,942 rows, 53 commands): **0 differing rows** after
  each kernel version (digests `904464d11fcd5b9f` and `24e722dc39ad89b2`).
- Serve: four agent sessions (two arms each way) send the same requests with the same token counts every
  turn, and 24 greedy cold requests are identical text, before and after (tables below).

## 3. Timings

### 3.1 One command, `qwen run --raw-prompt`, GPU ms (`prefill_gpu_ms`), interleaved, 5 reps

Main (A) against the first candidate (B, route only, previous 512 gate kernels reused), then that
candidate (A) against the pipelined kernels (B). Medians, A to B: 3 tokens 131.3 to 93.6 then 96.0 to 79.7;
8 tokens 107.9 to 74.5 then 72.7 to 57.5; 24 tokens 153.6 to 112.1 then 109.4 to 94.1; 100 tokens 211.4
to 166.9 then 166.7 to 151.8; 400 tokens 446.0 to 376.0 then 374.8 to 359.3. Cumulative against main: 3
tokens -51.6 ms, 8 tokens -50.4, 24 tokens -59.5, 100 tokens -59.6, 400 tokens -86.7.

Main (A) against route only (B):

| prompt tokens | arm | rep 1 | rep 2 | rep 3 | rep 4 | rep 5 | median |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | A | 131.9 | 131.3 | 133.7 | 130.4 | 131.0 | 131.3 |
| 3 | B | 93.3 | 93.8 | 93.6 | 94.2 | 93.3 | 93.6 |
| 8 | A | 116.8 | 107.9 | 113.2 | 106.1 | 107.7 | 107.9 |
| 8 | B | 75.2 | 74.5 | 69.4 | 74.9 | 71.5 | 74.5 |
| 24 | A | 158.7 | 153.8 | 153.6 | 151.8 | 150.8 | 153.6 |
| 24 | B | 115.3 | 112.1 | 110.3 | 108.4 | 113.2 | 112.1 |
| 100 | A | 218.5 | 216.5 | 210.6 | 211.4 | 207.7 | 211.4 |
| 100 | B | 170.3 | 166.9 | 165.8 | 168.8 | 164.3 | 166.9 |
| 400 | A | 450.1 | 446.2 | 441.3 | 444.7 | 446.0 | 446.0 |
| 400 | B | 378.6 | 372.2 | 369.7 | 376.0 | 378.5 | 376.0 |

Route only (A) against pipelined (B):

| prompt tokens | arm | rep 1 | rep 2 | rep 3 | rep 4 | rep 5 | median |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | A | 95.9 | 99.0 | 96.0 | 94.4 | 99.3 | 96.0 |
| 3 | B | 79.8 | 80.1 | 79.7 | 78.6 | 78.3 | 79.7 |
| 8 | A | 75.5 | 68.8 | 76.5 | 70.1 | 72.7 | 72.7 |
| 8 | B | 57.5 | 57.7 | 54.5 | 56.3 | 61.2 | 57.5 |
| 24 | A | 107.4 | 108.3 | 110.8 | 119.7 | 109.4 | 109.4 |
| 24 | B | 94.0 | 95.6 | 94.1 | 95.0 | 93.7 | 94.1 |
| 100 | A | 164.0 | 169.4 | 166.7 | 168.6 | 166.1 | 166.7 |
| 100 | B | 154.7 | 151.8 | 152.7 | 151.8 | 150.3 | 151.8 |
| 400 | A | 375.8 | 377.6 | 372.6 | 373.8 | 374.8 | 374.8 |
| 400 | B | 359.3 | 362.9 | 361.4 | 359.3 | 357.9 | 359.3 |

### 3.2 Stage profile before and after (`QWEN4EXP_PACKED_PREFILL_PROFILE=1 qwen run`, GPU ms, two runs each)

| 23 tokens | main | new | per layer main | per layer new |
| --- | ---: | ---: | ---: | ---: |
| total | 154.6 | 97.3 | | |
| 38 post-PLE layers | 143.8 | 89.6 | 3.78 | 2.36 |
| layers 0-1 | 9.9 | 6.9 | | |
| attention HC read | 0.55 | 0.54 | 0.27 | 0.27 |
| mixer | 1.42 | 1.16 | 0.71 | 0.58 |
| mixer bridge + attention combine | 1.25 | 0.15 | 0.62 | 0.08 |
| FFN HC read | 0.55 | 0.54 | 0.28 | 0.27 |
| MoE | 2.54 | 2.29 | 1.27 | 1.15 |
| MoE bridge + FFN combine | 1.24 | 0.16 | 0.62 | 0.08 |
| MoE router | 0.15 | 0.02 | | |

| 82 tokens | main | new | per layer main | per layer new |
| --- | ---: | ---: | ---: | ---: |
| total | 202.7 | 145.9 | | |
| 38 post-PLE layers | 184.9 | 131.2 | 4.87 | 3.45 |
| MoE router | 0.22 | 0.03 | | |

(Stage details are the profiler's two sampled layers; the bridge stages held the HC injection projection.)
What remains per layer at 23 rows (2.36 ms): MoE 1.15 (routed gate/up 0.54 and down 0.42 are the experts'
weight reads, which grow with the distinct experts touched, not a floor), mixer 0.58, the two HC reads
0.54, bridge combines 0.16.

### 3.3 Serve append probe (`scripts/bench/qwen4_append_probe.py`, effort off), ABBA, every request

Arms: Qa1/Qa2 = main (with the L35 diagnostics), Qb1/Qb2 = this branch. The first seven requests carry the same prompts in
all four runs (same token counts, because the arithmetic is bitwise). `prefill_ms`, paired saving of the
two B runs against the two A runs: **45 tokens 112 ms, 22: 106, 93: 111, 123: 106, 209: 111, 373: 115, 468: 91**.
Intercept of `prefill_ms` against append tokens (up to 1,200): 301 and 308 ms (A), 193 and 190 ms (B),
**-112 ms**. The 5-token generation-header command: 130.1 and 131.0 ms mean (A, 21 each), 85.1 and 78.7
ms (B). Load before the windows 5.5, 4.8, 2.4, 1.9 (1 min), thermal 0, 0 to 2, 2 to 1, 1 to 0.

Qa1 (main):

| request | matched | append | main GPU ms | header tokens | header GPU ms | prefill ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 13338 | 10929 | 5 | 129 | 11236 |
| 2 | 13472 | 45 | 198 | 5 | 128 | 342 |
| 3 | 13541 | 22 | 156 | 5 | 129 | 290 |
| 4 | 13637 | 93 | 239 | 5 | 129 | 373 |
| 5 | 13830 | 123 | 277 | 5 | 128 | 410 |
| 6 | 14028 | 209 | 361 | 5 | 128 | 494 |
| 7 | 14320 | 373 | 525 | 5 | 129 | 662 |
| 8 | 15092 | 468 | 615 | 5 | 129 | 763 |
| 9 | 0 | 18017 | 15861 | 5 | 127 | 16111 |
| 10 | 18416 | 1697 | 1660 | 5 | 129 | 1838 |
| 11 | 20512 | 2955 | 2959 | 5 | 131 | 3148 |
| 12 | 23866 | 27 | 169 | 5 | 129 | 318 |
| 13 | 24292 | 29 | 173 | 5 | 130 | 324 |
| 14 | 24699 | 37 | 178 | 5 | 131 | 324 |
| 15 | 24933 | 60 | 224 | 5 | 132 | 374 |
| 16 | 25238 | 111 | 268 | 5 | 128 | 415 |
| 17 | 25550 | 247 | 404 | 5 | 127 | 552 |
| 18 | 26041 | 404 | 571 | 5 | 128 | 721 |
| 19 | 26674 | 593 | 625 | 5 | 128 | 777 |
| 20 | 27548 | 1421 | 1410 | 5 | 137 | 1582 |
| 21 | 29204 | 2917 | 3237 | 5 | 147 | 3434 |

Qb1 (new):

| request | matched | append | main GPU ms | header tokens | header GPU ms | prefill ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 13338 | 11223 | 5 | 84 | 11504 |
| 2 | 13472 | 45 | 147 | 5 | 79 | 241 |
| 3 | 13541 | 22 | 103 | 5 | 78 | 185 |
| 4 | 13637 | 93 | 180 | 5 | 75 | 260 |
| 5 | 13830 | 123 | 215 | 5 | 78 | 310 |
| 6 | 14028 | 209 | 302 | 5 | 82 | 389 |
| 7 | 14320 | 373 | 461 | 5 | 83 | 558 |
| 8 | 15092 | 468 | 603 | 5 | 93 | 715 |
| 9 | 0 | 18017 | 17327 | 5 | 85 | 17549 |
| 10 | 18416 | 1697 | 1764 | 5 | 92 | 1887 |
| 11 | 20512 | 2955 | 3087 | 5 | 88 | 3222 |
| 12 | 23866 | 27 | 117 | 5 | 85 | 216 |
| 13 | 24292 | 29 | 132 | 5 | 85 | 233 |
| 14 | 24699 | 37 | 139 | 5 | 86 | 241 |
| 15 | 24933 | 60 | 168 | 5 | 84 | 270 |
| 16 | 25238 | 111 | 221 | 5 | 85 | 322 |
| 17 | 25550 | 247 | 374 | 5 | 85 | 478 |
| 18 | 26041 | 404 | 519 | 5 | 89 | 627 |
| 19 | 26674 | 593 | 649 | 5 | 91 | 760 |
| 20 | 27548 | 1421 | 1482 | 5 | 93 | 1602 |
| 21 | 29204 | 2917 | 2922 | 5 | 86 | 3054 |

Qb2 (new):

| request | matched | append | main GPU ms | header tokens | header GPU ms | prefill ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 13338 | 11278 | 5 | 86 | 11541 |
| 2 | 13472 | 45 | 135 | 5 | 77 | 226 |
| 3 | 13541 | 22 | 104 | 5 | 76 | 184 |
| 4 | 13637 | 93 | 180 | 5 | 78 | 263 |
| 5 | 13830 | 123 | 227 | 5 | 76 | 320 |
| 6 | 14028 | 209 | 296 | 5 | 79 | 380 |
| 7 | 14320 | 373 | 450 | 5 | 79 | 535 |
| 8 | 15092 | 468 | 541 | 5 | 79 | 642 |
| 9 | 0 | 18017 | 15582 | 5 | 81 | 15768 |
| 10 | 18416 | 1697 | 1504 | 5 | 80 | 1615 |
| 11 | 20512 | 2955 | 2689 | 5 | 79 | 2822 |
| 12 | 23866 | 27 | 121 | 5 | 79 | 216 |
| 13 | 24292 | 29 | 122 | 5 | 80 | 219 |
| 14 | 24699 | 37 | 118 | 5 | 78 | 211 |
| 15 | 24933 | 60 | 153 | 5 | 80 | 247 |
| 16 | 25238 | 111 | 208 | 5 | 79 | 302 |
| 17 | 25550 | 247 | 344 | 5 | 77 | 440 |
| 18 | 26041 | 404 | 483 | 5 | 78 | 579 |
| 19 | 26674 | 593 | 590 | 5 | 77 | 688 |
| 20 | 27548 | 1421 | 1272 | 5 | 77 | 1377 |
| 21 | 29204 | 2917 | 2596 | 5 | 77 | 2728 |

Qa2 (main):

| request | matched | append | main GPU ms | header tokens | header GPU ms | prefill ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 13338 | 11239 | 5 | 131 | 37509 |
| 2 | 13472 | 45 | 188 | 5 | 130 | 349 |
| 3 | 13541 | 22 | 157 | 5 | 131 | 291 |
| 4 | 13637 | 93 | 238 | 5 | 130 | 372 |
| 5 | 13830 | 123 | 287 | 5 | 127 | 432 |
| 6 | 14028 | 209 | 363 | 5 | 129 | 497 |
| 7 | 14320 | 373 | 525 | 5 | 131 | 662 |
| 8 | 15092 | 468 | 625 | 5 | 130 | 776 |
| 9 | 15555 | 2462 | 2297 | 5 | 128 | 2454 |
| 10 | 18416 | 1697 | 1471 | 5 | 130 | 1638 |
| 11 | 20236 | 5887 | 5065 | 5 | 139 | 5262 |
| 12 | 26522 | 27 | 178 | 5 | 131 | 326 |
| 13 | 26592 | 21 | 164 | 5 | 140 | 309 |
| 14 | 27012 | 38 | 185 | 5 | 131 | 334 |
| 15 | 27449 | 61 | 212 | 5 | 143 | 372 |
| 16 | 27909 | 112 | 283 | 5 | 129 | 429 |
| 17 | 28217 | 247 | 413 | 5 | 128 | 566 |
| 18 | 28610 | 404 | 566 | 5 | 129 | 714 |
| 19 | 29166 | 593 | 607 | 5 | 129 | 757 |
| 20 | 29885 | 1421 | 1276 | 5 | 128 | 1435 |
| 21 | 31430 | 2917 | 2592 | 5 | 129 | 2768 |

### 3.4 Serve agent session (`qwen4_agent_session.py`, 12 requests, effort high), ABBA

All four sessions produce identical `input_tokens` and `output_tokens` per turn (the same conversation, as
exact arithmetic requires). `prefill_ms` per turn; turns 1 to 12 append 13,337 down to 107 tokens.
Savings follow the row gate: appends under 512 tokens gain the header and body floors (turn 12, 107 tokens:
433 and 437 to 310 and 310), appends of 512 to 2,048 tokens only the header command (turns 8 to 10:
about -50 ms), and larger commands are unchanged. Turns 2 to 12 total 21.9 s (A, both) against 21.6 and
20.9 s (B) with the final kernels, -0.7 s (-3.1%) of prefill, about 0.5% of a 130 s session.

Final binary (Ta = main, Tb = this branch):

| turn | append tokens | Ta1 prefill ms | Tb1 prefill ms | Tb2 prefill ms | Ta2 prefill ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 13337 | 11243 | 11131 | 11116 | 11210 |
| 2 | 2316 | 2312 | 2195 | 2187 | 2312 |
| 3 | 4522 | 4227 | 4268 | 4098 | 4226 |
| 4 | 4352 | 4108 | 4278 | 3972 | 4093 |
| 5 | 1936 | 1857 | 1854 | 1800 | 1851 |
| 6 | 2291 | 2346 | 2321 | 2238 | 2352 |
| 7 | 2398 | 2476 | 2386 | 2346 | 2477 |
| 8 | 664 | 816 | 752 | 768 | 816 |
| 9 | 572 | 720 | 678 | 670 | 735 |
| 10 | 742 | 874 | 822 | 836 | 884 |
| 11 | 1790 | 1744 | 1702 | 1704 | 1756 |
| 12 | 107 | 433 | 310 | 310 | 437 |
| total | | 33156 | 32698 | 32046 | 33149 |
| turns 2-12 | | 21913 | 21567 | 20930 | 21938 |

Route-only binary (Sa = main, Sb = route only; the session of the previous window, same prompts):

| turn | append tokens | Sa1 prefill ms | Sb1 prefill ms | Sb2 prefill ms | Sa2 prefill ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 13337 | 11920 | 11530 | 11390 | 11320 |
| 2 | 2316 | 2569 | 2414 | 2313 | 2364 |
| 3 | 4522 | 4770 | 4553 | 4398 | 4374 |
| 4 | 4352 | 4642 | 4318 | 4271 | 4239 |
| 5 | 1936 | 2024 | 2014 | 1905 | 1898 |
| 6 | 2291 | 2483 | 2486 | 2403 | 2370 |
| 7 | 2398 | 2746 | 2503 | 2456 | 2504 |
| 8 | 664 | 857 | 818 | 789 | 819 |
| 9 | 572 | 764 | 727 | 705 | 727 |
| 10 | 742 | 944 | 916 | 864 | 887 |
| 11 | 1790 | 2010 | 1938 | 1826 | 1774 |
| 12 | 107 | 434 | 342 | 342 | 423 |
| total | | 36163 | 34559 | 33662 | 33699 |
| turns 2-12 | | 24243 | 23029 | 22273 | 22379 |

Window conditions (1 min load, thermal, free memory) are in the run log at the end of the packet.

## 4. The second command (generation header after the boundary snapshot)

Question: can the boundary snapshot be taken without a second packed command for the header?

1. **Merging the header into the body's last command is not bitwise.** `qwen4_header_split_versus_merged_exactness`
   (ignored, native, v3): header as its own command against the last rows of the body's last command,
   every row's full-vocabulary logits compared. Bodies of 300, 700 and 1,500 rows: 0 differing rows for
   both a 4-token and a 5-token header. Bodies of 2,100 and 3,000 rows (past the dense QSA frontier at 2,051
   positions): **4 differing rows for the 4-token header** (the header rows themselves; serve's effort-high
   header is 4 tokens) and 0 for the 5-token header. Some selected-attention work is row-count dependent at
   that width, which is why the split keeps "header arithmetic" identical on the cold, live and restored paths.
2. **The state at the boundary is not available inside a merged command (from the code and the dispatch
   census, not tested).** The snapshot needs the GDN recurrent and convolution state after the boundary row
   (the packed scan is one dispatch over all rows and leaves only its final state), the PLE history, and
   the QSA pending index-key block, which the header rows would reset if they complete a block. KV rows
   and published compressed keys are prefixes and would come free. Getting the rest means splitting the GDN scan at the boundary with a state copy between
   the two parts and recording the pending block: a new exact-order design, not a gate, and (1) already
   shows the merged arithmetic differs for 4-token headers. Not attempted.
3. What did change: the header command costs 130 to 80 ms (above) and the body command loses its floor, so the
   second command's remaining cost is the ~58 ms 8-row floor (MoE expert reads, mixer, two HC reads per layer).

## 5. Negative result: direct block output (`70291bc72`, reverted `9899ae144`)

Reading the block's own output tensor in the packed HC combine instead of copying it into the bridge
(two copy dispatches per layer; `QWEN4EXP_PACKED_DIRECT_BLOCK_OUTPUT=0` restored them). Bitwise (identical
overall row digests with the knob on and off on v3 and v4: `904464d11fcd5b9f`, `24e722dc39ad89b2`). `qwen run` GPU
ms, off to on, medians of 5: 3 tokens 79.0 to 78.3, 8 tokens 59.3 to 57.9, 24 tokens 96.7 to 96.2, 100
tokens 152.8 to 151.4, 400 tokens 359.0 to 358.0, inside the run-to-run spread (the 5.7 ms the copy skip
suggested was the confounded ablation). Removed.

| prompt tokens | arm | rep 1 | rep 2 | rep 3 | rep 4 | rep 5 | median |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | A | 77.7 | 78.9 | 79.0 | 80.3 | 80.7 | 79.0 |
| 3 | B | 78.1 | 78.8 | 76.5 | 79.5 | 78.3 | 78.3 |
| 8 | A | 56.0 | 58.1 | 59.7 | 59.7 | 59.3 | 59.3 |
| 8 | B | 57.9 | 57.0 | 60.1 | 62.1 | 56.0 | 57.9 |
| 24 | A | 95.5 | 98.5 | 94.9 | 96.7 | 101.8 | 96.7 |
| 24 | B | 96.9 | 93.2 | 99.5 | 91.6 | 96.2 | 96.2 |
| 100 | A | 154.5 | 151.1 | 150.6 | 152.8 | 153.1 | 152.8 |
| 100 | B | 150.5 | 151.4 | 155.6 | 154.2 | 150.0 | 151.4 |
| 400 | A | 359.0 | 360.3 | 360.2 | 359.0 | 358.0 | 359.0 |
| 400 | B | 358.4 | 356.9 | 358.0 | 358.0 | 357.1 | 358.0 |

## 6. Ablations used while diagnosing (local diagnostic, uncommitted)

After the route (pipelined binary), same method; deltas are upper bounds for the reason in section 1:

| skipped | rep 1 | rep 2 | rep 3 | median | vs base |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 74.7 | 73.1 | 73.0 | 73.1 | +0.0 |
| mma | 38.9 | 41.1 | 40.5 | 40.5 | -32.6 |
| q8mm | 69.6 | 70.3 | 66.8 | 69.6 | -3.5 |
| copy | 65.7 | 66.6 | 67.0 | 66.6 | -6.5 |
| hcsmall | 64.2 | 62.6 | 67.8 | 64.2 | -8.9 |
| moe_route | 53.4 | 51.4 | 54.2 | 53.4 | -19.8 |
| moe_experts | 55.3 | 50.2 | 53.6 | 53.6 | -19.5 |
| moe_other | 74.0 | 70.4 | 72.1 | 72.1 | -1.0 |
| gdn_scan | 73.8 | 71.1 | 75.1 | 73.8 | +0.6 |
| gdn_other | 75.4 | 74.8 | 76.3 | 75.4 | +2.3 |

| skipped | rep 1 | rep 2 | rep 3 | median | vs base |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 58.0 | 57.6 | 57.1 | 57.6 | +0.0 |
| mma | 36.8 | 38.2 | 39.2 | 38.2 | -19.4 |
| topk | 36.9 | 38.6 | 41.6 | 38.6 | -19.1 |
| bucket | 39.0 | 38.2 | 39.1 | 39.0 | -18.7 |
| swiglu | 46.2 | 43.4 | 45.6 | 45.6 | -12.0 |
| mdown | 50.5 | 49.8 | 52.5 | 50.5 | -7.2 |
| hclow | 53.4 | 54.2 | 55.9 | 54.2 | -3.5 |
| hcinj | 57.7 | 58.4 | 60.9 | 58.4 | +0.8 |
| hcmean | 46.1 | 47.6 | 43.6 | 46.1 | -11.6 |
| hcnorm | 45.5 | 48.6 | 49.0 | 48.6 | -9.1 |
| copy | 48.9 | 55.5 | 51.9 | 51.9 | -5.7 |
| q8mm | 55.3 | 58.7 | 54.4 | 55.3 | -2.3 |
| wsum | 59.4 | 60.1 | 57.3 | 59.4 | +1.8 |
| silumul | 60.4 | 59.4 | 59.4 | 59.4 | +1.8 |
| axpy | 59.7 | 59.9 | 59.2 | 59.7 | +2.0 |

## 7. Not measured

- M5: the route is gated to non-tensor, pre-Apple10 devices; M5's HC injection, GDN controls and router use
  other routes and were not touched or run.
- Appends of 512 to 2,048 rows still pay the header command's floor once and the main command's HC/MoE/
  mixer floors; the next candidates are the two HC reads per layer (0.54 ms, five dispatches each) and the
  mixer. The generation-header split itself (section 4) stays.
- A dedicated (unloaded) machine; the thermal level reached 2 in two serve windows.

## 8. Window log

Route-only campaign (probes Pa/Pb, sessions Sa/Sb, greedy Xa/Xb); load average 1/5/15 min, thermal level, free memory percentage:

```
Pa1 start 07:18:37 loadavg={ 9.85 5.04 5.13 } thermal=0 free_pct=88%
Pa1 end 07:20:03 loadavg={ 3.48 4.19 4.80 } thermal=0 free_pct=60%
Pb1 start 07:20:04 loadavg={ 3.44 4.17 4.78 } thermal=0 free_pct=88%
Pb1 end 07:21:34 loadavg={ 3.37 3.83 4.59 } thermal=0 free_pct=60%
Pb2 start 07:21:35 loadavg={ 3.42 3.84 4.58 } thermal=0 free_pct=88%
Pb2 end 07:23:04 loadavg={ 1.90 3.27 4.29 } thermal=0 free_pct=60%
Pa2 start 07:23:05 loadavg={ 1.91 3.25 4.28 } thermal=0 free_pct=88%
Pa2 end 07:24:54 loadavg={ 2.33 3.07 4.09 } thermal=0 free_pct=60%
Sa1 serve-start 07:24:55 loadavg={ 2.33 3.07 4.09 } thermal=0 free_pct=88%
Sa1 r1 before 07:24:56 loadavg={ 2.22 3.03 4.07 } thermal=0 free_pct=68%
Sa1 r1 after 07:26:07 loadavg={ 2.01 2.82 3.91 } thermal=0 free_pct=60%
Sb1 serve-start 07:26:08 loadavg={ 2.01 2.82 3.91 } thermal=0 free_pct=88%
Sb1 r1 before 07:26:10 loadavg={ 2.01 2.82 3.91 } thermal=0 free_pct=68%
Sb1 r1 after 07:27:19 loadavg={ 2.68 2.81 3.81 } thermal=0 free_pct=60%
Sb2 serve-start 07:27:20 loadavg={ 2.68 2.81 3.81 } thermal=0 free_pct=88%
Sb2 r1 before 07:27:21 loadavg={ 2.63 2.80 3.80 } thermal=0 free_pct=68%
Sb2 r1 after 07:28:30 loadavg={ 1.37 2.41 3.58 } thermal=0 free_pct=60%
Sa2 serve-start 07:28:31 loadavg={ 1.42 2.40 3.57 } thermal=0 free_pct=88%
Sa2 r1 before 07:28:32 loadavg={ 1.42 2.40 3.57 } thermal=0 free_pct=68%
Sa2 r1 after 07:29:40 loadavg={ 1.70 2.32 3.46 } thermal=0 free_pct=59%
```

Final campaign (probes Qa/Qb, sessions Ta/Tb, greedy Ya/Yb):

```
Qa1 start 08:13:04 loadavg={ 5.51 6.16 5.04 } thermal=0 free_pct=88%
Qa1 end 08:14:55 loadavg={ 4.80 5.58 4.93 } thermal=0 free_pct=60%
Qb1 start 08:14:56 loadavg={ 4.80 5.58 4.93 } thermal=0 free_pct=88%
Qb1 end 08:16:43 loadavg={ 2.40 4.43 4.56 } thermal=2 free_pct=60%
Qb2 start 08:16:44 loadavg={ 2.40 4.43 4.56 } thermal=2 free_pct=88%
Qb2 end 08:18:26 loadavg={ 1.91 3.66 4.24 } thermal=1 free_pct=59%
Qa2 start 08:18:27 loadavg={ 1.91 3.66 4.24 } thermal=1 free_pct=88%
Qa2 end 08:20:23 loadavg={ 2.63 3.34 4.03 } thermal=0 free_pct=60%
Ta1 serve-start 08:20:24 loadavg={ 2.63 3.34 4.03 } thermal=0 free_pct=88%
Ta1 r1 before 08:20:25 loadavg={ 2.63 3.34 4.03 } thermal=0 free_pct=67%
Ta1 r1 after 08:21:34 loadavg={ 1.34 2.84 3.79 } thermal=0 free_pct=60%
Tb1 serve-start 08:21:35 loadavg={ 1.34 2.84 3.79 } thermal=0 free_pct=88%
Tb1 r1 before 08:21:36 loadavg={ 1.34 2.84 3.79 } thermal=0 free_pct=67%
Tb1 r1 after 08:22:44 loadavg={ 2.53 2.85 3.71 } thermal=1 free_pct=60%
Tb2 serve-start 08:22:45 loadavg={ 2.53 2.85 3.71 } thermal=1 free_pct=88%
Tb2 r1 before 08:22:46 loadavg={ 2.53 2.85 3.71 } thermal=1 free_pct=67%
Tb2 r1 after 08:23:54 loadavg={ 1.95 2.59 3.54 } thermal=1 free_pct=60%
Ta2 serve-start 08:23:55 loadavg={ 1.95 2.59 3.54 } thermal=1 free_pct=88%
Ta2 r1 before 08:23:56 loadavg={ 1.95 2.59 3.54 } thermal=1 free_pct=67%
Ta2 r1 after 08:25:05 loadavg={ 2.07 2.46 3.41 } thermal=1 free_pct=60%
```

## 9. Route-only probe samples (appendix)

Same method as 3.3 on the route-only binary (Pa = main, Pb = route only, ABBA). The same-size requests: header command 130 (A) to about 97-126 ms (B, rising within the run), small appends about -60 to -78 ms.

Pa1:

| request | matched | append | main GPU ms | header tokens | header GPU ms | prefill ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 13338 | 10973 | 5 | 132 | 11258 |
| 2 | 13472 | 45 | 188 | 5 | 130 | 332 |
| 3 | 13541 | 22 | 158 | 5 | 131 | 293 |
| 4 | 13637 | 93 | 239 | 5 | 131 | 375 |
| 5 | 13830 | 123 | 276 | 5 | 130 | 424 |
| 6 | 14028 | 209 | 362 | 5 | 130 | 497 |
| 7 | 14320 | 373 | 525 | 5 | 131 | 662 |
| 8 | 15092 | 468 | 615 | 5 | 131 | 765 |
| 9 | 15555 | 2462 | 2314 | 5 | 128 | 2469 |
| 10 | 18416 | 1697 | 1491 | 5 | 130 | 1653 |
| 11 | 20236 | 5887 | 5197 | 5 | 129 | 5379 |
| 12 | 26522 | 27 | 167 | 5 | 130 | 312 |
| 13 | 26592 | 21 | 161 | 5 | 130 | 296 |
| 14 | 27012 | 38 | 197 | 5 | 131 | 344 |
| 15 | 27449 | 61 | 212 | 5 | 129 | 355 |
| 16 | 27909 | 112 | 268 | 5 | 130 | 415 |
| 17 | 28217 | 247 | 404 | 5 | 130 | 550 |
| 18 | 28610 | 404 | 566 | 5 | 129 | 713 |
| 19 | 29166 | 593 | 593 | 5 | 129 | 742 |
| 20 | 29885 | 1421 | 1277 | 5 | 129 | 1435 |
| 21 | 31430 | 2917 | 2607 | 5 | 130 | 2780 |

Pb1:

| request | matched | append | main GPU ms | header tokens | header GPU ms | prefill ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 13338 | 11408 | 5 | 104 | 11673 |
| 2 | 13472 | 45 | 159 | 5 | 96 | 272 |
| 3 | 13541 | 22 | 117 | 5 | 94 | 215 |
| 4 | 13637 | 93 | 198 | 5 | 97 | 300 |
| 5 | 13830 | 123 | 241 | 5 | 100 | 356 |
| 6 | 14028 | 209 | 362 | 5 | 111 | 479 |
| 7 | 14320 | 373 | 528 | 5 | 109 | 644 |
| 8 | 15092 | 468 | 628 | 5 | 115 | 764 |
| 9 | 15555 | 2462 | 2722 | 5 | 108 | 2859 |
| 10 | 18416 | 1697 | 1941 | 5 | 117 | 2092 |
| 11 | 20236 | 5887 | 6153 | 5 | 117 | 6325 |
| 12 | 26522 | 27 | 162 | 5 | 111 | 295 |
| 13 | 26592 | 21 | 125 | 5 | 104 | 234 |
| 14 | 27012 | 38 | 191 | 5 | 114 | 326 |
| 15 | 27449 | 61 | 216 | 5 | 112 | 357 |
| 16 | 27909 | 112 | 292 | 5 | 117 | 438 |
| 17 | 28217 | 247 | 456 | 5 | 121 | 601 |
| 18 | 28610 | 404 | 655 | 5 | 121 | 804 |
| 19 | 29166 | 593 | 788 | 5 | 126 | 943 |
| 20 | 29885 | 1421 | 1737 | 5 | 120 | 1903 |
| 21 | 31430 | 2917 | 3440 | 5 | 114 | 3610 |

Pb2:

| request | matched | append | main GPU ms | header tokens | header GPU ms | prefill ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 13338 | 13375 | 5 | 106 | 13660 |
| 2 | 13472 | 45 | 157 | 5 | 98 | 272 |
| 3 | 13541 | 22 | 125 | 5 | 100 | 230 |
| 4 | 13637 | 93 | 219 | 5 | 109 | 332 |
| 5 | 13830 | 123 | 263 | 5 | 109 | 389 |
| 6 | 14028 | 209 | 336 | 5 | 100 | 442 |
| 7 | 14320 | 373 | 526 | 5 | 110 | 642 |
| 8 | 15092 | 468 | 636 | 5 | 120 | 778 |
| 9 | 14688 | 3329 | 3391 | 5 | 103 | 3528 |
| 10 | 18416 | 1697 | 1850 | 5 | 113 | 1997 |
| 11 | 20288 | 5887 | 5839 | 5 | 114 | 6014 |
| 12 | 26312 | 29 | 124 | 5 | 95 | 233 |
| 13 | 26740 | 29 | 133 | 5 | 102 | 249 |
| 14 | 26852 | 30 | 132 | 5 | 100 | 244 |
| 15 | 27281 | 61 | 188 | 5 | 101 | 305 |
| 16 | 27741 | 112 | 245 | 5 | 105 | 367 |
| 17 | 28063 | 247 | 386 | 5 | 106 | 508 |
| 18 | 28508 | 404 | 562 | 5 | 111 | 691 |
| 19 | 29054 | 593 | 646 | 5 | 111 | 778 |
| 20 | 29790 | 1421 | 1508 | 5 | 108 | 1647 |
| 21 | 31445 | 2917 | 3015 | 5 | 109 | 3168 |

Pa2:

| request | matched | append | main GPU ms | header tokens | header GPU ms | prefill ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 13338 | 11609 | 5 | 137 | 11903 |
| 2 | 13472 | 45 | 188 | 5 | 127 | 330 |
| 3 | 13541 | 22 | 156 | 5 | 128 | 288 |
| 4 | 13637 | 93 | 241 | 5 | 128 | 374 |
| 5 | 13830 | 123 | 291 | 5 | 133 | 429 |
| 6 | 14028 | 209 | 386 | 5 | 136 | 528 |
| 7 | 14320 | 373 | 562 | 5 | 140 | 708 |
| 8 | 15092 | 468 | 681 | 5 | 147 | 850 |
| 9 | 0 | 18017 | 16881 | 5 | 136 | 17133 |
| 10 | 18416 | 1697 | 1753 | 5 | 153 | 1941 |
| 11 | 20512 | 2955 | 3039 | 5 | 143 | 3225 |
| 12 | 23866 | 27 | 173 | 5 | 136 | 322 |
| 13 | 24292 | 29 | 184 | 5 | 130 | 329 |
| 14 | 24699 | 37 | 183 | 5 | 131 | 328 |
| 15 | 24933 | 60 | 223 | 5 | 134 | 372 |
| 16 | 25238 | 111 | 298 | 5 | 140 | 456 |
| 17 | 25550 | 247 | 437 | 5 | 145 | 598 |
| 18 | 26041 | 404 | 640 | 5 | 153 | 813 |
| 19 | 26674 | 593 | 681 | 5 | 153 | 858 |
| 20 | 27548 | 1421 | 1554 | 5 | 153 | 1738 |
| 21 | 29204 | 2917 | 3121 | 5 | 148 | 3309 |

