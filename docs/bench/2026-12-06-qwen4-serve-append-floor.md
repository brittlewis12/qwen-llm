# Qwen4 serve: the fixed per-request prefill cost, and snapshot relief under host-memory pressure (M4 Max)

Qwen4-35B-A3B UD-Q4_K_XL, single-flight `qwen serve` (`--max-context-tokens 98304`), release
build of main `ef96c2106`. The measuring binaries differ from main by diagnostics (the
`serve prefill:` debug line carries `encode_cpu_ms`, `completion_wait_ms`, `gpu_ms` and
`total_wall_ms`; kept) and, for section 3 only, a local patch (a `QWEN_SERVE_FN_SCALAR_TAIL_MAX`
knob, default 0 = main's behaviour) that was **removed before landing**. Debug lines need `RUST_LOG=warn,qwen_diag=debug`. Shared host, load average 1.4 to
3.5 at the run boundaries (the run table in section 3 lists them), thermal level 0 to 2.

## 1. What the fixed cost is

Every qwen4exp request that continues a conversation runs **two packed commands**: the body up
to the transcript boundary, then, after the boundary snapshot is captured, the 4 to 5 token
generation header as its own command (this split keeps the header's arithmetic identical on cold,
live and restored paths). A packed command has a GPU floor of about **128 ms on this machine
however few rows it carries**. Encode CPU is 1.3 to 3 ms and GPU time is 94 to 100% of the
completion wait in all 66 commands of the two runs below, so it is not planning, encoding or
snapshot work. The L33 fit `244 ms + 1.19 ms/token` is these two floors plus snapshot capture.

Evidence: the 12-request agent session of L33 (effort high) on current main. The cold
13,337-token prompt now takes 11.23 s (1,188 tok/s; L33 measured 13.9 s on the older binary).
`append` includes the 4 to 5 header tokens; times are GPU milliseconds from `serve prefill:`.

| turn | matched | append | main cmds | main GPU ms | header tokens | header GPU ms | prefill ms | capture ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 13337 | 8 | 10947 | 4 | 130 | 11226 | 54 |
| 2 | 13572 | 4669 | 3 | 4012 | 4 | 127 | 4180 | 64 |
| 3 | 18798 | 4438 | 3 | 4161 | 4 | 126 | 4325 | 75 |
| 4 | 23470 | 272 | 1 | 451 | 4 | 138 | 604 | 44 |
| 5 | 23808 | 2463 | 2 | 2529 | 4 | 137 | 2692 | 61 |
| 6 | 26761 | 4222 | 3 | 4222 | 4 | 137 | 4412 | 149 |
| 7 | 31713 | 1660 | 1 | 1812 | 4 | 147 | 1985 | 3 |
| 8 | 33597 | 2065 | 2 | 2467 | 4 | 132 | 2628 | 67 |
| 9 | 35730 | 1525 | 1 | 1522 | 4 | 143 | 1679 | 78 |
| 10 | 37527 | 467 | 1 | 685 | 4 | 141 | 842 | 60 |
| 11 | 38118 | 1281 | 1 | 1407 | 4 | 156 | 1586 | 62 |
| 12 | 40684 | 901 | 1 | 1030 | 4 | 154 | 1205 | 76 |

Controlled sweep `P1` (`scripts/bench/qwen4_append_probe.py`: effort off, tool results of scheduled size, same prompt); the header
command is 126 to 131 ms at 13K to 36K of context:

| request | matched | append | main GPU ms | header tokens | header GPU ms | header serial ms | prefill ms | capture ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 13338 | 10931 | 5 | 129 | - | 11216 | 49 |
| 2 | 13497 | 45 | 187 | 5 | 128 | - | 329 | 18 |
| 3 | 13602 | 37 | 173 | 5 | 129 | - | 306 | 19 |
| 4 | 13693 | 50 | 195 | 5 | 128 | - | 328 | 20 |
| 5 | 13800 | 65 | 217 | 5 | 131 | - | 353 | 19 |
| 6 | 13889 | 108 | 267 | 5 | 128 | - | 400 | 20 |
| 7 | 14031 | 190 | 342 | 5 | 128 | - | 475 | 21 |
| 8 | 14272 | 459 | 610 | 5 | 129 | - | 747 | 21 |
| 9 | 14823 | 2347 | 2180 | 5 | 128 | - | 2337 | 49 |
| 10 | 17236 | 3371 | 2909 | 5 | 128 | - | 3060 | 5 |
| 11 | 20686 | 5887 | 5088 | 5 | 129 | - | 5258 | 6 |
| 12 | 26726 | 29 | 166 | 5 | 130 | - | 310 | 0 |
| 13 | 26861 | 35 | 175 | 5 | 129 | - | 318 | 0 |
| 14 | 26975 | 53 | 200 | 5 | 132 | - | 335 | 0 |
| 15 | 27113 | 99 | 247 | 5 | 129 | - | 380 | 0 |
| 16 | 27611 | 112 | 268 | 5 | 129 | - | 411 | 0 |
| 17 | 27851 | 473 | 632 | 5 | 128 | - | 776 | 0 |
| 18 | 28378 | 787 | 748 | 5 | 128 | - | 884 | 0 |
| 19 | 29564 | 594 | 595 | 5 | 129 | - | 743 | 0 |
| 20 | 30281 | 2819 | 2591 | 5 | 129 | - | 2752 | 0 |
| 21 | 33499 | 2917 | 2728 | 5 | 129 | - | 2896 | 0 |

**Why a 5-row command costs 128 ms.** Packed-prefill stage profile (`QWEN4EXP_PACKED_PREFILL_PROFILE=1
qwen run`, one command from an empty session, GPU ms):

| prompt tokens | total | bootstrap layers 0-1 | 38 post-PLE layers | tail | per layer |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 23 | 154.2 | 9.9 | 143.5 | 0.8 | 3.78 |
| 82 | 202.5 | 17.0 | 184.6 | 0.8 | 4.86 |

Per-layer detail (the profiler's detail scope samples two layers; ms per layer):

| stage | 23 tokens | 82 tokens |
| --- | ---: | ---: |
| block.moe | 1.28 | 1.89 |
| block.mixer | 0.70 | 1.08 |
| mixer bridge + attention combine | 0.63 | 0.60 |
| moe bridge + ffn combine | 0.62 | 0.60 |
| attention HC | 0.27 | 0.30 |
| ffn HC | 0.27 | 0.30 |

Rows 23 to 82 add 1.1 ms per layer, all in moe and mixer. The bridge-combine and HC stages cost
1.7 ms per layer whatever the rows, 65 ms of every packed command, against 12 to 14 ms for a
whole decode step: the floor is a chain of small dependent dispatches, not weight streaming and
not CPU work. Shortening that chain (fusing the bridge-combine and HC stages) is where a
bitwise-neutral reduction would come from; this lane did not attempt it.

**Per-request accounting** (D, requests 2 to 12): header command 126 to 156 ms (mean 140), main
command floor about 125 ms (main GPU time against tokens in `P1`: 24 tokens 166 ms, 60 tokens
217 ms, 103 tokens 267 ms, 185 tokens 342 ms), snapshot capture 3 to 149 ms (mean 67). About 330
ms before the first token of every tool-result turn, 42% of it the header command.

## 2. Depth: appends at 13 to 41K against cold from empty

Every command of at least 1,500 tokens (GPU rate by mean context depth) from `D`, `P1`, `Q0a`,
`Q0b`, `Q8a`, `Q8b`; the knob only moves the 5-token header, so these are one arithmetic:

| mean depth | tokens | commands | GPU ms | ms/token | tok/s | run |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 6,666 | 13,333 | 8 | 10,926 | 0.819 | 1,220 | Q0a |
| 6,666 | 13,333 | 8 | 10,931 | 0.820 | 1,220 | P1 |
| 6,666 | 13,333 | 8 | 10,947 | 0.821 | 1,218 | D |
| 6,666 | 13,333 | 8 | 11,309 | 0.848 | 1,179 | Q8a |
| 6,666 | 13,333 | 8 | 12,145 | 0.911 | 1,098 | Q0b |
| 6,666 | 13,333 | 8 | 12,526 | 0.939 | 1,064 | Q8b |
| 15,904 | 4,665 | 3 | 4,012 | 0.860 | 1,163 | D |
| 15,994 | 2,342 | 2 | 2,180 | 0.931 | 1,074 | P1 |
| 15,994 | 2,342 | 2 | 2,181 | 0.931 | 1,074 | Q0a |
| 15,994 | 2,342 | 2 | 2,534 | 1.082 | 924 | Q0b |
| 17,310 | 1,684 | 1 | 1,647 | 0.978 | 1,023 | Q8a |
| 17,310 | 1,684 | 1 | 1,818 | 1.080 | 926 | Q8b |
| 18,919 | 3,366 | 2 | 2,909 | 0.864 | 1,157 | P1 |
| 18,919 | 3,366 | 2 | 2,975 | 0.884 | 1,131 | Q0a |
| 18,919 | 3,366 | 2 | 3,252 | 0.966 | 1,035 | Q0b |
| 21,015 | 4,434 | 3 | 4,161 | 0.938 | 1,066 | D |
| 21,179 | 5,882 | 3 | 5,619 | 0.955 | 1,047 | Q8a |
| 21,179 | 5,882 | 3 | 6,149 | 1.045 | 957 | Q8b |
| 23,627 | 5,882 | 3 | 5,088 | 0.865 | 1,156 | P1 |
| 23,627 | 5,882 | 3 | 5,413 | 0.920 | 1,087 | Q0a |
| 23,627 | 5,882 | 3 | 5,645 | 0.960 | 1,042 | Q0b |
| 25,038 | 2,459 | 2 | 2,529 | 1.029 | 972 | D |
| 28,870 | 4,218 | 3 | 4,222 | 1.001 | 999 | D |
| 28,998 | 2,814 | 2 | 2,880 | 1.023 | 977 | Q8a |
| 28,998 | 2,814 | 2 | 3,109 | 1.105 | 905 | Q8b |
| 31,688 | 2,814 | 2 | 2,591 | 0.921 | 1,086 | P1 |
| 31,688 | 2,814 | 2 | 2,770 | 0.984 | 1,016 | Q0a |
| 31,688 | 2,814 | 2 | 2,849 | 1.013 | 988 | Q0b |
| 32,541 | 1,656 | 1 | 1,812 | 1.094 | 914 | D |
| 33,406 | 5,806 | 3 | 5,865 | 1.010 | 990 | Q8a |
| 33,406 | 5,806 | 3 | 6,188 | 1.066 | 938 | Q8b |
| 34,628 | 2,061 | 2 | 2,467 | 1.197 | 836 | D |
| 34,955 | 2,912 | 2 | 2,728 | 0.937 | 1,067 | P1 |
| 34,955 | 2,912 | 2 | 2,736 | 0.939 | 1,064 | Q0b |
| 34,955 | 2,912 | 2 | 2,892 | 0.993 | 1,007 | Q0a |
| 36,490 | 1,521 | 1 | 1,522 | 1.001 | 999 | D |

The depth effect is real and gentle: the GPU rate is 1,220 tok/s over 0 to 13K (three runs
within 0.2%), 1,040 to 1,160 at 16 to 24K and 840 to 1,090 at 29 to 36K, roughly 0.005 ms per
token per 1K of context (QSA selection and K/V reads grow with depth). The same command varies up
to 15% between runs (Q8b and Q0b ran at thermal level 2). Per-request throughput is lower than
these GPU rates because of the floors and the capture: a 1,500-token append is 1,520 ms of GPU
plus a 140 ms header plus 67 ms of capture, which with the older binary's rates is most of the
L33 gap between 843 and 961 tok/s.

## 3. Serial header: measured saving, not bitwise, not shipped

("Knob 0" and "knob 8" below mean the patch off and N = 8.) A local patch ran segments of at most N tokens (N = 8 here) as serial token steps
(`forward_token`) instead of one packed command (single-flight path only). The 5-token header takes 65 to 87 ms serial (mean 69.8 ms over
21 requests, 13.9 ms per token at depth) against 126 to 131 ms packed.

Interleaved ABBA on four fresh servers in one campaign (A = knob 0, B = knob 8), 20 requests each
(ten tool-result sizes, two cycles). The first six requests carry the same prompts in all four
runs; from request 7 the sampled outputs differ between the arms (the model emitted different
calls, itself a symptom of the arithmetic change), so only these six are paired. `prefill_ms`:

| append tokens (with header) | knob 0 a | knob 0 b | knob 8 a | knob 8 b | saving of means |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 45 | 334 | 330 | 272 | 277 | 57.5 ms |
| 37 | 311 | 305 | 243 | 252 | 60.5 ms |
| 50 | 331 | 334 | 264 | 285 | 58.0 ms |
| 65 | 351 | 358 | 284 | 307 | 59.0 ms |
| 108 | 402 | 407 | 336 | 368 | 52.5 ms |
| 190 | 481 | 488 | 412 | 461 | 48.0 ms |

Mean saving 55.9 ms of 336 ms (17%). Intercepts of `prefill_ms` against tokens for appends up to
1,200 tokens: 299 and 298 ms (knob 0), 236 and 252 ms (knob 8). Over a 12-request session about
0.7 s of 130 s.

**Exactness: not bitwise.** Greedy (temperature 0, effort off, 96 output tokens) cold requests
over 24 distinct prompts of 112 to 2,453 tokens on three fresh servers (knob 0, knob 8, knob 0).
Knob 0 reproduces itself on 24 of 24. Knob 8 changes **5 of 24** outputs, the first at character 4
to 364 of about 500:

| prompt | input tokens | knob 0 run b | knob 8 |
| ---: | ---: | --- | --- |
| 0 | 142 | identical to run a | identical |
| 1 | 337 | identical to run a | identical |
| 2 | 539 | identical to run a | identical |
| 3 | 715 | identical to run a | **differs from char 84** of 567 |
| 4 | 1584 | identical to run a | identical |
| 5 | 2204 | identical to run a | **differs from char 364** of 485 |
| 6 | 123 | identical to run a | identical |
| 7 | 259 | identical to run a | **differs from char 310** of 507 |
| 8 | 427 | identical to run a | identical |
| 9 | 783 | identical to run a | identical |
| 10 | 1629 | identical to run a | identical |
| 11 | 2305 | identical to run a | identical |
| 12 | 143 | identical to run a | identical |
| 13 | 272 | identical to run a | identical |
| 14 | 468 | identical to run a | identical |
| 15 | 762 | identical to run a | **differs from char 63** of 460 |
| 16 | 1568 | identical to run a | identical |
| 17 | 2242 | identical to run a | identical |
| 18 | 112 | identical to run a | identical |
| 19 | 237 | identical to run a | identical |
| 20 | 495 | identical to run a | identical |
| 21 | 888 | identical to run a | identical |
| 22 | 1503 | identical to run a | identical |
| 23 | 2453 | identical to run a | **differs from char 4** of 481 |

Packed and serial arithmetic differ in the last bits (the runtime's own packed-versus-scalar tests
allow 2e-3 on hidden state and 5e-3 on logits), and a one-in-five greedy divergence at 96 tokens
is too large to ship for 0.5% of a session, and no KL or perplexity gate was run, so the patch
was dropped; the numbers stay as the evidence. The levers that remain are the second packed
command per turn (the header split exists to keep the header's arithmetic identical on cold,
live and restored paths) and the row-independent floor itself (section 1), not the header's
arithmetic.

Run conditions (loadavg / thermal / free memory before and after the run, `memory_pressure`):

| run | patch | load before | thermal | free |
| --- | --- | --- | --- | --- |
| Q0a | off | 3.24 / 3.73 / 4.52 | 0 | 88% to 60% |
| Q8a | on (N = 8) | 2.17 / 3.35 / 4.31 | 0 then 2 | 88% to 60% |
| Q8b | on (N = 8) | 3.47 / 3.44 / 4.28 | 2 | 88% to 60% |
| Q0b | off | 3.42 / 3.41 / 4.19 | 2 then 1 | 88% to 60% |

Probe runs, every request (`header GPU ms` is the packed header, `header serial ms` the serial
tail; request 1 is the cold 13K prompt):

Q0a (knob 0):

| request | matched | append | main GPU ms | header tokens | header GPU ms | header serial ms | prefill ms | capture ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 13338 | 10926 | 5 | 132 | - | 11217 | 49 |
| 2 | 13497 | 45 | 188 | 5 | 132 | - | 334 | 19 |
| 3 | 13602 | 37 | 176 | 5 | 130 | - | 311 | 19 |
| 4 | 13693 | 50 | 197 | 5 | 130 | - | 331 | 20 |
| 5 | 13800 | 65 | 216 | 5 | 130 | - | 351 | 19 |
| 6 | 13889 | 108 | 268 | 5 | 129 | - | 402 | 22 |
| 7 | 14031 | 190 | 344 | 5 | 131 | - | 481 | 23 |
| 8 | 14272 | 459 | 613 | 5 | 131 | - | 752 | 7 |
| 9 | 14823 | 2347 | 2181 | 5 | 130 | - | 2337 | 35 |
| 10 | 17236 | 3371 | 2975 | 5 | 130 | - | 3130 | 6 |
| 11 | 20686 | 5887 | 5413 | 5 | 129 | - | 5586 | 0 |
| 12 | 26726 | 29 | 167 | 5 | 130 | - | 312 | 0 |
| 13 | 26861 | 35 | 176 | 5 | 131 | - | 323 | 0 |
| 14 | 26975 | 53 | 200 | 5 | 129 | - | 333 | 0 |
| 15 | 27113 | 99 | 248 | 5 | 131 | - | 382 | 0 |
| 16 | 27611 | 112 | 268 | 5 | 131 | - | 415 | 0 |
| 17 | 27851 | 473 | 649 | 5 | 130 | - | 796 | 0 |
| 18 | 28378 | 787 | 794 | 5 | 130 | - | 932 | 0 |
| 19 | 29564 | 594 | 645 | 5 | 148 | - | 815 | 0 |
| 20 | 30281 | 2819 | 2770 | 5 | 140 | - | 2943 | 0 |
| 21 | 33499 | 2917 | 2892 | 5 | 137 | - | 3072 | 0 |

Q8a (knob 8):

| request | matched | append | main GPU ms | header tokens | header GPU ms | header serial ms | prefill ms | capture ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 13338 | 11309 | 5 | - | 73 | 11537 | 51 |
| 2 | 13497 | 45 | 188 | 5 | - | 71 | 272 | 18 |
| 3 | 13602 | 37 | 174 | 5 | - | 67 | 243 | 19 |
| 4 | 13699 | 50 | 196 | 5 | - | 66 | 264 | 19 |
| 5 | 13787 | 65 | 215 | 5 | - | 66 | 284 | 20 |
| 6 | 13876 | 108 | 267 | 5 | - | 66 | 336 | 20 |
| 7 | 14011 | 190 | 343 | 5 | - | 65 | 412 | 21 |
| 8 | 14255 | 911 | 857 | 5 | - | 66 | 930 | 22 |
| 9 | 15213 | 1177 | 1108 | 5 | - | 87 | 1205 | 6 |
| 10 | 16468 | 1689 | 1647 | 5 | - | 68 | 1739 | 29 |
| 11 | 18238 | 5887 | 5619 | 5 | - | 73 | 5768 | 78 |
| 12 | 24213 | 18 | 149 | 5 | - | 77 | 239 | 90 |
| 13 | 24273 | 21 | 150 | 5 | - | 65 | 218 | 53 |
| 14 | 24402 | 53 | 198 | 5 | - | 65 | 278 | 32 |
| 15 | 24495 | 53 | 203 | 5 | - | 66 | 272 | 40 |
| 16 | 24603 | 201 | 369 | 5 | - | 66 | 439 | 39 |
| 17 | 24908 | 473 | 682 | 5 | - | 68 | 769 | 34 |
| 18 | 25478 | 787 | 831 | 5 | - | 70 | 922 | 16 |
| 19 | 26325 | 1163 | 1183 | 5 | - | 68 | 1264 | 38 |
| 20 | 27591 | 2819 | 2880 | 5 | - | 72 | 2994 | 94 |
| 21 | 30503 | 5811 | 5865 | 5 | - | 82 | 6034 | 118 |

Q8b (knob 8):

| request | matched | append | main GPU ms | header tokens | header GPU ms | header serial ms | prefill ms | capture ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 13338 | 12526 | 5 | - | 72 | 12753 | 49 |
| 2 | 13497 | 45 | 198 | 5 | - | 66 | 277 | 19 |
| 3 | 13602 | 37 | 184 | 5 | - | 66 | 252 | 19 |
| 4 | 13699 | 50 | 216 | 5 | - | 67 | 285 | 19 |
| 5 | 13787 | 65 | 237 | 5 | - | 67 | 307 | 19 |
| 6 | 13876 | 108 | 297 | 5 | - | 68 | 368 | 20 |
| 7 | 14011 | 190 | 390 | 5 | - | 68 | 461 | 20 |
| 8 | 14255 | 911 | 1056 | 5 | - | 72 | 1135 | 21 |
| 9 | 15213 | 1177 | 1328 | 5 | - | 73 | 1412 | 24 |
| 10 | 16468 | 1689 | 1818 | 5 | - | 72 | 1913 | 27 |
| 11 | 18238 | 5887 | 6149 | 5 | - | 72 | 6285 | 69 |
| 12 | 24213 | 18 | 153 | 5 | - | 66 | 232 | 30 |
| 13 | 24273 | 21 | 154 | 5 | - | 67 | 223 | 30 |
| 14 | 24402 | 53 | 231 | 5 | - | 68 | 311 | 30 |
| 15 | 24495 | 53 | 239 | 5 | - | 69 | 311 | 32 |
| 16 | 24603 | 201 | 438 | 5 | - | 69 | 512 | 33 |
| 17 | 24908 | 473 | 784 | 5 | - | 72 | 872 | 34 |
| 18 | 25478 | 787 | 942 | 5 | - | 74 | 1034 | 35 |
| 19 | 26325 | 1163 | 1288 | 5 | - | 75 | 1375 | 36 |
| 20 | 27591 | 2819 | 3109 | 5 | - | 70 | 3220 | 41 |
| 21 | 30503 | 5811 | 6188 | 5 | - | 72 | 6330 | 98 |

Q0b (knob 0):

| request | matched | append | main GPU ms | header tokens | header GPU ms | header serial ms | prefill ms | capture ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 13338 | 12145 | 5 | 137 | - | 12441 | 50 |
| 2 | 13497 | 45 | 188 | 5 | 126 | - | 330 | 18 |
| 3 | 13602 | 37 | 174 | 5 | 127 | - | 305 | 19 |
| 4 | 13693 | 50 | 201 | 5 | 128 | - | 334 | 19 |
| 5 | 13800 | 65 | 224 | 5 | 130 | - | 358 | 19 |
| 6 | 13889 | 108 | 273 | 5 | 129 | - | 407 | 20 |
| 7 | 14031 | 190 | 351 | 5 | 131 | - | 488 | 20 |
| 8 | 14272 | 459 | 650 | 5 | 137 | - | 795 | 21 |
| 9 | 14823 | 2347 | 2534 | 5 | 133 | - | 2683 | 50 |
| 10 | 17236 | 3371 | 3252 | 5 | 136 | - | 3413 | 30 |
| 11 | 20686 | 5887 | 5645 | 5 | 134 | - | 5830 | 74 |
| 12 | 26726 | 29 | 166 | 5 | 128 | - | 310 | 33 |
| 13 | 26861 | 35 | 176 | 5 | 128 | - | 318 | 34 |
| 14 | 26975 | 53 | 197 | 5 | 127 | - | 329 | 36 |
| 15 | 27113 | 99 | 248 | 5 | 128 | - | 381 | 5 |
| 16 | 27611 | 112 | 283 | 5 | 132 | - | 432 | 42 |
| 17 | 27851 | 473 | 688 | 5 | 137 | - | 842 | 40 |
| 18 | 28378 | 787 | 813 | 5 | 141 | - | 962 | 38 |
| 19 | 29564 | 594 | 660 | 5 | 147 | - | 828 | 54 |
| 20 | 30281 | 2819 | 2849 | 5 | 131 | - | 3020 | 44 |
| 21 | 33499 | 2917 | 2736 | 5 | 141 | - | 2919 | 124 |

## 4. Snapshot admission under host-memory pressure

**Intended behaviour.** `capture_snapshot_impl` admits a capture against Metal headroom, the host
ceiling, host availability and the process limit (`snapshot_capture_admission`, `serve/mod.rs`).
A denial for process or host-availability headroom evicts cached snapshots by rank for the
deficit and re-checks once (`admit_snapshot_capture_for`, `memory_relief.rs`), shared by every
family. Host availability is `free + (inactive - anonymous)` pages (`host_budget.rs`), a
deliberately conservative figure that credits only free pages and a lower bound on inactive file
pages.

**What the logs show.** 34 relief events in this lane's logs (`D`, `P1`, `Q0a`, `Q8a`, `Q0b`,
`G1`, `G2`; the five runs of the L33 report and the exactness runs had none, the pilot runs of
L33 had 14): **17 admitted, 17 denied**, and in 12 of the 17 denials the host reading did not
move at all (change under 0.3 MB) although 326 to 1,167 MB of snapshots had been released (at
least the deficit in 15 of the 17 denials; the other two released everything evictable):

| run | released | requested (deficit) | retry |
| --- | ---: | ---: | --- |
| D | 1 entry 326 MB | 153.8 MB | denied, deficit 153.8 MB (+0.00 MB) |
| D | 1 entry 439 MB | 351.9 MB | denied, deficit 368.6 MB (+16.70 MB) |
| D | 1 entry 550 MB | 251.1 MB | admitted |
| D | 2 entries 1339 MB | 966.9 MB | admitted |
| D | 1 entry 721 MB | 513.4 MB | admitted |
| D | 1 entry 819 MB | 682.3 MB | admitted |
| D | 1 entry 854 MB | 800.2 MB | admitted |
| P1 | 1 entry 326 MB | 312.1 MB | denied, deficit 312.1 MB (+0.00 MB) |
| P1 | 1 entry 377 MB | 328.7 MB | denied, deficit 328.7 MB (+0.00 MB) |
| P1 | 1 entry 423 MB | 418.2 MB | denied, deficit 418.0 MB (-0.21 MB) |
| P1 | 1 entry 429 MB | 455.9 MB | denied, deficit 455.9 MB (-0.02 MB) |
| Q0a | 1 entry 326 MB | 75.3 MB | denied, deficit 75.3 MB (+0.00 MB) |
| Q0a | 1 entry 362 MB | 79.6 MB | denied, deficit 79.6 MB (+0.00 MB) |
| Q0a | 1 entry 366 MB | 100.3 MB | denied, deficit 115.0 MB (+14.68 MB) |
| Q0a | 1 entry 429 MB | 544.0 MB | denied, deficit 559.6 MB (+15.61 MB) |
| Q8a | 2 entries 692 MB | 521.1 MB | denied, deficit 512.3 MB (-8.78 MB) |
| Q8a | 2 entries 838 MB | 755.8 MB | denied, deficit 753.5 MB (-2.29 MB) |
| Q8a | 2 entries 1114 MB | 746.0 MB | admitted |
| Q8a | 1 entry 578 MB | 318.7 MB | admitted |
| Q8a | 1 entry 579 MB | 57.4 MB | admitted |
| Q8a | 2 entries 1167 MB | 624.5 MB | denied, deficit 624.5 MB (+0.00 MB) |
| Q8a | 1 entry 590 MB | 213.5 MB | admitted |
| Q0b | 1 entry 326 MB | 110.9 MB | denied, deficit 110.9 MB (+0.00 MB) |
| Q0b | 1 entry 423 MB | 111.0 MB | denied, deficit 111.0 MB (+0.00 MB) |
| Q0b | 1 entry 590 MB | 209.4 MB | admitted |
| Q0b | 1 entry 634 MB | 624.0 MB | admitted |
| Q0b | 2 entries 1289 MB | 648.3 MB | admitted |
| Q0b | 1 entry 664 MB | 654.3 MB | admitted |
| Q0b | 2 entries 1387 MB | 830.7 MB | admitted |
| G1 | 2 entries 765 MB | 378.2 MB | denied, deficit 378.2 MB (+0.00 MB) |
| G1 | 1 entry 550 MB | 381.1 MB | admitted |
| G1 | 1 entry 718 MB | 319.2 MB | admitted |
| G2 | 3 entries 1315 MB | 903.1 MB | admitted |
| G2 | 1 entry 718 MB | 34.6 MB | denied, deficit 34.6 MB (+0.00 MB) |


**Why the retry does not see the release.** Two instrumented runs. `G1` sampled `vm_stat` every
0.2 s next to the server (relief for the failed event happens at 0.00 s; the preceding ladder
capture of 819 MB shows as the +816 MB anonymous step at -0.17 s):

| s from denial | free MB | inactive MB | anonymous MB | free + inactive - anonymous MB |
| ---: | ---: | ---: | ---: | ---: |
| -2.47 | 160 | 41605 | 41766 | -0 |
| -2.26 | 165 | 41605 | 41766 | 4 |
| -2.06 | 787 | 40990 | 39701 | 2076 |
| -1.84 | 783 | 40990 | 39701 | 2072 |
| -1.64 | 787 | 40990 | 39701 | 2076 |
| -1.43 | 781 | 40990 | 39701 | 2069 |
| -1.21 | 781 | 40990 | 39702 | 2069 |
| -1.01 | 792 | 40992 | 39739 | 2045 |
| -0.80 | 788 | 40994 | 39739 | 2043 |
| -0.59 | 788 | 40996 | 39738 | 2045 |
| -0.39 | 792 | 40997 | 39738 | 2051 |
| -0.17 | 68 | 41461 | 40554 | 974 |
| +0.03 | 64 | 41462 | 40554 | 971 |
| +0.24 | 65 | 43259 | 40802 | 2521 |
| +0.46 | 67 | 41784 | 40787 | 1064 |
| +0.67 | 68 | 41784 | 40787 | 1064 |
| +0.88 | 69 | 41784 | 40787 | 1066 |
| +1.08 | 69 | 41785 | 40793 | 1061 |
| +1.30 | 787 | 41065 | 40074 | 1777 |

After the release (765 MB, two entries) system-wide anonymous memory and free pages stayed flat
for 1.3 s and only then fell by 719 MB. `G2` (a throwaway build that logged the host figure
around each release) shows both cases. A successful event: figure 453 MB before, 1,721 MB
immediately after (+1,268 MB for 1,315 MB released). A failed event, 718 MB released: 1,401.7
MB before, 1,401.7 MB immediately after, unchanged at +50, +250 and +500 ms, 2,575 MB at +1,000
ms and 1,751 MB at +1,500 ms.

The release itself is immediate and correct (entries are dropped when evicted, held entries are
pinned, a plain Rust `Vec` of 800 MB returns to the free list within the same millisecond on this
host). The state of the host explains the rest: swap 7.1 of 8 GB used, the compressor holding
44.6 GB logical with no new compressions during the runs, 41 GB each of inactive and anonymous
pages, free pages between 64 and 800 MB, and another process on the host allocating and freeing
1.4 GB blocks every few seconds. In that regime pages freed by one process are claimed by
others' faults before the next reading, so a retry made milliseconds later sees no change, and the
figure then swings by 1 GB or more within 0.2 s on its own. This is the most consistent reading of
the data, not a proven one.

**Verdict.** Admission is doing what it is built to do: when the host has no spare memory the
process gives back what it can and does not grow. It is not a defect of the eviction, and the
reuse path (live session) is unaffected. The cost is that a failed relief shrinks the cache by
one or two snapshots without admitting the replacement, so a divergent request finds less cached
and pays a cold prefill (about 11 s at 13K tokens). The cache held 2.6 to 3.5 GB (up to five
ladder entries) in `G1` while the host had about 1 GB to spare.

**Options (policy; not changed here).**

1. *Status quo*, documented. `docs/SERVE.md` now says that host-availability relief can evict
   without admitting.
2. *Credit the released bytes in the retry* (footprint-neutral replacement): admits the 15 denials
   above that released at least the deficit. Not recommended: on a host with swap nearly exhausted it asks the kernel to take
   back pages it just handed to others, which is the thrash the gate exists to prevent.
3. *No eviction for host-availability denials* (keep it for the process limit, where it is
   exact): the cache keeps its old snapshots, gives up the 17 admissions that relief won.
4. *A smaller cache on shared hosts* (`--snapshot-cache` or the `auto` budget, which is 34 GB
   here): the cache, not the live session, is the memory that the gate keeps asking back.

**Recommendation: 1 now, and 4 as operator guidance for shared machines;** revisit 3 only with
a pressure repro on a dedicated host. The denial warning now carries `host_remaining_bytes` and
`required_bytes`, so the next occurrence shows the host figure directly (in `G1`: 978 MB remaining
against 819 MB entry plus 512 MiB headroom).

## 5. Not measured

- M5: the floor is dispatch-latency bound and the serve owner scheduler runs different commands
  there; no M5 run was made and the patch did not cover the owner path.
- A reduction of the floor itself (bridge-combine and HC stage fusion); a KL gate for the serial
  header; a dedicated (unloaded) machine; contexts above 41K.
- The explanation of the unchanged host reading in section 4 is a hypothesis (it fits G1, G2 and
  the 34 events; the host could not safely be pushed into that state on demand).
