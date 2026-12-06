# Qwen4 agent-session trace through `qwen serve` (M4 Max)

Where a realistic multi-turn, tool-using session spends its wall time. Qwen4-35B-A3B
UD-Q4_K_XL, release `qwen`, main `1f2f25f7a`, `qwen serve --max-context-tokens 98304
--max-tokens 4096`, single-flight (the M4 default), snapshot cache at its default
sizing, `RUST_LOG=warn,qwen_diag=info` and `QWEN_SERVE_TTFT_TIMING=1`. No engine code
changed. Client: `scripts/bench/qwen4_agent_session.py`; times below come from the
server's `serve phases:` / `serve stats:` / `serve ttft timing:` lines joined to the
client records, one row per request.

## Session shape

- **Prompt.** `instructions` is a coding-agent policy (tone, tool policy, task and
  safety rules) plus `README.md` in full and the first 24,000 characters of
  `docs/SERVE.md` (42,080 characters in all), and 12 tool schemas (read_file, write_file,
  edit_file, multi_edit, grep, glob, list_dir, bash, web_fetch, web_search,
  todo_write, task; 8.7 KB of JSON). With the first user question the official
  Qwen4 chat encoder counts **13,337 tokens** at effort `high`; the server's
  `input_tokens` for turn 1 is 13,337 in every run.
- **Turns.** 12 requests, one investigation question about this repository's serve
  code. The read-only tools run for real between requests (ripgrep sorted by path,
  file reads with line numbers, a restricted shell; each result capped at 20,000
  characters). Reasoning and function-call items are replayed into the next
  request. The model chose 1 to 3 calls per turn (r1 to r3: 10 grep, 9 read_file, 1
  list_dir). Tool results per turn (turns 1 to 11) run 921 to 14,223 characters (largest single
  result 10,828); the appends they cause run 272 to 4,669 tokens, with five turns
  above 2,000 tokens. Turn 12 starts the final answer and stops at the
  3,000-token `max_output_tokens` (`incomplete`); r1 to r3 never reach a second
  user turn.
- **Request.** `/v1/responses`, `stream: true`, `reasoning.effort: high`,
  `max_output_tokens: 3000`, release sampling preset (no sampling fields),
  `x_qwen: {seed: 4000 + turn, stats: true}`.
- **Runs.** r1: fresh server, cold. r2: same server right after r1 (warm snapshot
  cache, new session with the same system prompt). r3: fresh server, cold. r1 to r3
  sent byte-identical conversations (same token counts every turn). r4, r5: the
  `--drop-reasoning` variant (a client that does not send reasoning items back),
  r4 on a fresh server and r5 on the same server after it. r4 and r5 differ from
  turn 3 on (the model's output changed once the restored-snapshot path ran).
- **Machine.** Shared with two other lanes. Load average before each run
  (1 / 5 / 15 min), thermal level (0 nominal) and free memory:

| run | load before | thermal before / after | free memory before / after |
| --- | --- | --- | --- |
| r1 | 10.77 / 6.68 / 5.86 | 0 / 2 | 68% / 58% |
| r2 | 7.70 / 6.98 / 6.11 | 2 / 1 | 58% / 59% |
| r3 | 3.87 / 6.10 / 5.91 | 0 / 1 | 68% / 60% |
| r4 | 9.58 / 6.04 / 5.79 | 0 / 0 | 68% / 59% |
| r5 | 5.69 / 5.57 / 5.63 | 0 / 2 | 59% / 60% |

## Where the time goes (r1 to r3, 12 requests each)

| | r1 cold | r2 warm | r3 cold |
| --- | ---: | ---: | ---: |
| server wall, 12 requests | 140.0 s | 125.3 s | 133.3 s |
| prefill (append tokens) | 46.0 s (32.8%), 37,300 tok | 33.8 s (27.0%), 25,009 | 42.9 s (32.2%), 37,300 |
| decode (7,296 generated tokens) | 92.5 s (66.1%) | 90.0 s (71.8%) | 89.1 s (66.9%) |
| snapshot capture | 0.84 s (0.6%) | 0.86 s | 0.68 s |
| enqueue (accept to queue) | 0.29 s | 0.31 s | 0.26 s |
| everything else in the request | 0.36 s | 0.35 s | 0.34 s |
| client gap between requests (tools) | 5.77 s | 5.43 s | 1.28 s |

- **Decode is two thirds of the wall time, and it is reasoning.** 7,296 generated
  tokens at 78.8 / 81.1 / 81.9 tok/s (per-turn range 69.5 to 87.6). Turns 11 and 12
  (1,286 and 3,000 tokens) are 52 to 56 s, 39 to 42% of the session; turns 1 to
  10 are 80.4 / 70.2 / 77.8 s with prefill 42.6 / 31.1 / 40.1 s of it.
- **Prefill is the other third and almost all of it is new tokens.** Reuse worked on
  every turn: `matched_tokens` equals the previous request's input plus its output
  minus one on all 33 follow-up turns of r1 to r3 (the one token is the last sampled
  token, whose state is not yet written). Nothing the model said is ever
  re-prefilled; the appends are the tool results and the template tokens around
  them. Without reuse the 12 requests would be 361,078 prompt tokens; at the cold
  rate of 962 tok/s that is at least 375 s of prefill against 46 s measured.
- **Host overhead is noise.** Accept to enqueue is 16 to 36 ms per request (a 40K
  token conversation is rendered in about 5 ms), snapshot capture 0 to 203 ms (mean
  66 ms), the rest of the request outside prefill and decode 12 to 118 ms. Together
  1.1 to 1.2% of wall. The client sees the server's wall within 0.4 to 5.5 ms per
  request, and the client gap between requests is tool execution (ripgrep over a
  loaded checkout, 0.3 ms to 4.4 s).
- **TTFT.** When the model reasons, the first stream byte arrives 28 to 339 ms after
  prefill ends (median 81 ms, 27 turns), so TTFT is prefill time: 13.9 s on the cold first
  request, 1.2 to 5.9 s on later ones. When the model answers with only a tool
  call (turns 4, 8 and 10 in r1) nothing is visible until the call is complete,
  because the span is judged whole at output end; TTFT then equals the request
  wall (1.5 to 3.8 s).
- **A new session with the same system prompt skips the cold prefill.** r2 turn 1
  restored the 12,291-token prompt snapshot (restore 280 ms), prefilled the other
  1,046 tokens and finished in 4.75 s against 16.75 / 16.81 s cold, TTFT 1.78 s
  against 13.95 / 13.97 s. The rest of r2 equals r1 turn for turn.

## Prefill cost as the append grows

Appends of turns 2 to 12, r1 to r3 plus the small appends of r4 and r5 (n = 44):
**prefill_ms = 244 + 1.19 x tokens**, i.e. 843 tok/s as the asymptote at 18 to
41 K of context, and a fixed ~0.25 s per request. The cold 13.3 K prefill from empty
runs at 961, 962 and 976 tok/s (r3, r1, r4); the 1,100 to 1,400 tok/s of the 512 to 4K kernel runs is
not what an agent sees at depth. Per-request rates (turns 2 to 12 of r1 to r3) run 352 to 417 tok/s for appends
under 300 tokens (3 turns), 509 to 746 for 300 to 1,000 (6), 754 to 842 for 1,000
to 2,000 (9) and 681 to 899 above 2,000 (15).

The fixed part matters for the very frequent short turns: a 22-token append took
317 ms (69 tok/s) and 44 tokens 366 ms; one decode step is 12 ms, so below roughly
25 appended tokens a batch prefill is no faster than decoding them. Across a
12-turn session the fixed cost is about 3 s of 130 (2 to 3%). Not investigated;
it is the first place to look for the layer-sliced prefill's per-request cost
(`layer_slices` and `layer_gpu_ms` are in the `serve prefill:` lines).

## Variant: a client that drops reasoning (r4, r5)

Dropping the reasoning items makes the re-rendered history differ from the live
session at every turn where the model reasoned. The server fell back to the
transcript-boundary snapshot (`reuse_source=snapshot_ram`, restore 52 to 84 ms) and
re-prefilled only that turn's reasoning: 240 and 249 tokens on turns 2 and 3 of r4,
one token (the usual one) from turn 4 on, because after turn 2 the model stopped
reasoning once its history held none (r4 and r5 emit reasoning only in turns 1 and
2), so there was nothing further to drop. The cost is about 0.3 s per reasoning
turn, not a re-prefill of the conversation. With reasoning dropped the model
thought far less (r4: 2,695 tokens generated against 7,296; r5 1,232) and r4 gave
a 4,364-character answer at turn 11, so r4 turn 12 answers the follow-up question
(the only run that reached a second user turn). Session wall time is 78.7 s and
38.3 s and prefill is the larger share (57.5% and 58.3%). Per-turn numbers are below; r4
and r5 are different conversations from turn 3, so only their shape should be
compared with r1 to r3.

## Observations that need a decision, not a fix here

- **Snapshot admission can switch the snapshot cache off on a busy host.** Two
  earlier pilot runs of this session (tools not yet deterministic, excluded from the
  tables) ran while other lanes held memory: 28 snapshot captures were denied by
  `HostAvailabilityHeadroom` (deficits of 0.1 to 0.8 GB for 0.4 to 0.9 GB payloads)
  and 14 `memory relief` events released one or two cached entries each without
  allowing the capture that asked for it. Reuse stayed correct (live session), but
  nothing was left in the cache for a divergent request, and each denied capture
  evicted entries it did not replace. In the five reported runs, with 58 to 68% free
  memory, there were no denials. This is the existing admission design reacting to
  a shared host, not a defect found in the session path; it is recorded because a
  second agent sharing the server would lose its prefix on a busy machine.
- **Output cap.** Turn 12 of r1 to r3 (the start of the final answer) was cut at the
  3,000-token cap; a longer cap adds decode time only (about 12 ms per token).

## What was not measured

- Concurrent clients (single-flight on this machine), a second session interleaving
  with the first, or sessions beyond 41.6 K tokens of context.
- Other reasoning efforts, the 512-token append case in isolation, and a dedicated
  (unloaded) machine; load average was 2 to 12 throughout.
- Quality of the model's answers; the session is a timing workload.

## Per-turn numbers

Columns: `input` is prompt tokens, `matched` tokens reused, `append` tokens
prefilled this request (`input - matched`), `prefill ms` excludes snapshot capture,
TTFT is accept to first stream byte at the server, `wall` is accept to finished,
`enqueue` accept to queued, `other` is wall minus prefill, decode, capture and
enqueue, `client gap` is the time since the previous request ended (tool time).

**r1**

| turn | input | matched | append | reuse | prefill ms | prefill tok/s | out tok | decode ms | decode tok/s | TTFT ms | wall ms | enqueue ms | capture ms | other ms | client gap ms | tool result chars |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 13337 | 0 | 13337 | cold | 13866 | 962 | 236 | 2793 | 84.5 | 13947 | 16745 | 21 | 53 | 12 | 0 | 14223 |
| 2 | 18241 | 13572 | 4669 | live_session | 5684 | 822 | 558 | 6669 | 83.7 | 5781 | 12462 | 21 | 73 | 15 | 775 | 13932 |
| 3 | 23236 | 18798 | 4438 | live_session | 5548 | 800 | 235 | 2875 | 81.7 | 5704 | 8589 | 27 | 123 | 16 | 4441 | 921 |
| 4 | 23742 | 23470 | 272 | live_session | 687 | 396 | 67 | 765 | 87.6 | 1540 | 1550 | 22 | 59 | 18 | 85 | 7937 |
| 5 | 26271 | 23808 | 2463 | live_session | 3423 | 719 | 491 | 6116 | 80.3 | 3493 | 9657 | 26 | 41 | 51 | 1 | 12303 |
| 6 | 30983 | 26761 | 4222 | live_session | 5653 | 747 | 731 | 8796 | 83.1 | 5795 | 14622 | 22 | 115 | 36 | 113 | 5578 |
| 7 | 33373 | 31713 | 1660 | live_session | 2186 | 760 | 225 | 2780 | 80.9 | 2259 | 5056 | 21 | 49 | 20 | 93 | 6281 |
| 8 | 35662 | 33597 | 2065 | live_session | 2796 | 739 | 69 | 891 | 77.4 | 3823 | 3833 | 29 | 95 | 22 | 3 | 5488 |
| 9 | 37255 | 35730 | 1525 | live_session | 1880 | 811 | 273 | 3324 | 82.1 | 1954 | 5296 | 23 | 47 | 21 | 0 | 1155 |
| 10 | 37994 | 37527 | 467 | live_session | 918 | 509 | 125 | 1554 | 80.4 | 2554 | 2565 | 23 | 49 | 20 | 252 | 4187 |
| 11 | 39399 | 38118 | 1281 | live_session | 1594 | 803 | 1286 | 15820 | 81.3 | 1672 | 17514 | 24 | 51 | 24 | 0 | 3479 |
| 12 | 41585 | 40684 | 901 | live_session | 1731 | 521 | 3000 | 40164 | 74.7 | 1841 | 42110 | 25 | 81 | 109 | 5 | - |
| total | | | 37300 | | 45965 | 811 | 7296 | 92547 | 78.8 | | 139999 | 285 | 838 | 364 | 5767 | 75484 |

**r2**

| turn | input | matched | append | reuse | prefill ms | prefill tok/s | out tok | decode ms | decode tok/s | TTFT ms | wall ms | enqueue ms | capture ms | other ms | client gap ms | tool result chars |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 13337 | 12291 | 1046 | snapshot_ram | 1439 | 727 | 236 | 2958 | 79.8 | 1779 | 4750 | 31 | 203 | 118 | 0 | 14223 |
| 2 | 18241 | 13572 | 4669 | live_session | 6083 | 768 | 558 | 6984 | 79.9 | 6238 | 13239 | 22 | 130 | 21 | 2136 | 13932 |
| 3 | 23236 | 18798 | 4438 | live_session | 5765 | 770 | 235 | 2944 | 79.8 | 5877 | 8841 | 21 | 88 | 22 | 2413 | 921 |
| 4 | 23742 | 23470 | 272 | live_session | 772 | 352 | 67 | 963 | 69.5 | 1829 | 1840 | 36 | 53 | 16 | 142 | 7937 |
| 5 | 26271 | 23808 | 2463 | live_session | 3619 | 681 | 491 | 6144 | 79.9 | 3691 | 9859 | 26 | 43 | 26 | 0 | 12303 |
| 6 | 30983 | 26761 | 4222 | live_session | 5823 | 725 | 731 | 9026 | 81.0 | 5911 | 14955 | 31 | 54 | 21 | 48 | 5578 |
| 7 | 33373 | 31713 | 1660 | live_session | 2202 | 754 | 225 | 2775 | 81.1 | 2282 | 5072 | 29 | 48 | 18 | 438 | 6281 |
| 8 | 35662 | 33597 | 2065 | live_session | 2644 | 781 | 69 | 901 | 76.6 | 3675 | 3685 | 23 | 100 | 16 | 0 | 5488 |
| 9 | 37255 | 35730 | 1525 | live_session | 1824 | 836 | 273 | 3340 | 81.7 | 1897 | 5253 | 23 | 47 | 18 | 0 | 1155 |
| 10 | 37994 | 37527 | 467 | live_session | 900 | 519 | 125 | 1690 | 74.0 | 2668 | 2679 | 24 | 46 | 19 | 246 | 4187 |
| 11 | 39399 | 38118 | 1281 | live_session | 1563 | 820 | 1286 | 15750 | 81.7 | 1640 | 17411 | 23 | 51 | 23 | 1 | 3479 |
| 12 | 41585 | 40684 | 901 | live_session | 1208 | 746 | 3000 | 36498 | 82.2 | 1236 | 37759 | 25 | 0 | 27 | 0 | - |
| total | | | 25009 | | 33842 | 739 | 7296 | 89974 | 81.1 | | 125341 | 314 | 864 | 346 | 5427 | 75484 |

**r3**

| turn | input | matched | append | reuse | prefill ms | prefill tok/s | out tok | decode ms | decode tok/s | TTFT ms | wall ms | enqueue ms | capture ms | other ms | client gap ms | tool result chars |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 13337 | 0 | 13337 | cold | 13883 | 961 | 236 | 2834 | 83.3 | 13966 | 16808 | 22 | 53 | 16 | 0 | 14223 |
| 2 | 18241 | 13572 | 4669 | live_session | 5192 | 899 | 558 | 6683 | 83.5 | 5275 | 11971 | 23 | 58 | 15 | 882 | 13932 |
| 3 | 23236 | 18798 | 4438 | live_session | 5135 | 864 | 235 | 2874 | 81.8 | 5227 | 8113 | 25 | 65 | 14 | 227 | 921 |
| 4 | 23742 | 23470 | 272 | live_session | 652 | 417 | 67 | 771 | 86.9 | 1479 | 1489 | 22 | 30 | 14 | 24 | 7937 |
| 5 | 26271 | 23808 | 2463 | live_session | 3049 | 808 | 491 | 6042 | 81.3 | 3110 | 9190 | 22 | 36 | 40 | 0 | 12303 |
| 6 | 30983 | 26761 | 4222 | live_session | 4972 | 849 | 731 | 8906 | 82.1 | 5081 | 14008 | 22 | 84 | 23 | 28 | 5578 |
| 7 | 33373 | 31713 | 1660 | live_session | 1992 | 833 | 225 | 2793 | 80.5 | 2055 | 4894 | 16 | 45 | 48 | 35 | 6281 |
| 8 | 35662 | 33597 | 2065 | live_session | 2522 | 819 | 69 | 914 | 75.5 | 3565 | 3579 | 21 | 94 | 28 | 1 | 5488 |
| 9 | 37255 | 35730 | 1525 | live_session | 1811 | 842 | 273 | 3370 | 81.0 | 1886 | 5276 | 21 | 52 | 22 | 0 | 1155 |
| 10 | 37994 | 37527 | 467 | live_session | 897 | 521 | 125 | 1470 | 85.0 | 2445 | 2451 | 24 | 47 | 15 | 83 | 4187 |
| 11 | 39399 | 38118 | 1281 | live_session | 1559 | 822 | 1286 | 15750 | 81.7 | 1629 | 17433 | 16 | 52 | 56 | 1 | 3479 |
| 12 | 41585 | 40684 | 901 | live_session | 1209 | 745 | 3000 | 36698 | 81.8 | 1298 | 38043 | 28 | 58 | 49 | 1 | - |
| total | | | 37300 | | 42870 | 870 | 7296 | 89106 | 81.9 | | 133254 | 261 | 675 | 342 | 1282 | 75484 |

**r4**

| turn | input | matched | append | reuse | prefill ms | prefill tok/s | out tok | decode ms | decode tok/s | TTFT ms | wall ms | enqueue ms | capture ms | other ms | client gap ms | tool result chars |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 13337 | 0 | 13337 | cold | 13665 | 976 | 236 | 2887 | 81.7 | 13748 | 16643 | 23 | 49 | 19 | 0 | 14223 |
| 2 | 18103 | 13333 | 4770 | snapshot_ram | 5293 | 901 | 245 | 2930 | 83.6 | 5427 | 8370 | 24 | 71 | 52 | 200 | 2728 |
| 3 | 19198 | 18099 | 1099 | snapshot_ram | 1384 | 794 | 95 | 1152 | 82.5 | 2652 | 2664 | 24 | 57 | 48 | 63 | 11134 |
| 4 | 22519 | 19292 | 3227 | live_session | 3693 | 874 | 39 | 535 | 72.9 | 4287 | 4297 | 23 | 33 | 13 | 31 | 20053 |
| 5 | 28500 | 22557 | 5943 | live_session | 6900 | 861 | 110 | 1360 | 80.9 | 8368 | 8379 | 23 | 80 | 15 | 0 | 12456 |
| 6 | 32942 | 28609 | 4333 | live_session | 5536 | 783 | 57 | 746 | 76.4 | 6397 | 6407 | 23 | 91 | 11 | 0 | 2447 |
| 7 | 33801 | 32998 | 803 | live_session | 1097 | 732 | 74 | 843 | 87.8 | 2015 | 2025 | 24 | 46 | 15 | 0 | 2275 |
| 8 | 34621 | 33874 | 747 | live_session | 1053 | 710 | 203 | 2330 | 87.1 | 3457 | 3470 | 23 | 44 | 21 | 32 | 12562 |
| 9 | 38559 | 34823 | 3736 | live_session | 4440 | 841 | 48 | 660 | 72.7 | 5250 | 5260 | 25 | 117 | 18 | 1 | 416 |
| 10 | 38757 | 38606 | 151 | live_session | 492 | 307 | 65 | 745 | 87.2 | 1320 | 1330 | 24 | 52 | 18 | 28 | 3827 |
| 11 | 39813 | 38821 | 992 | live_session | 1314 | 755 | 1456 | 17218 | 84.6 | 1511 | 18629 | 26 | 53 | 18 | 0 | - |
| 12 | 41312 | 41268 | 44 | live_session | 366 | 120 | 67 | 790 | 84.9 | 1250 | 1260 | 23 | 53 | 28 | 0 | 5109 |
| total | | | 39182 | | 45233 | 866 | 2695 | 32195 | 83.7 | | 78734 | 284 | 746 | 275 | 356 | 87230 |

**r5**

| turn | input | matched | append | reuse | prefill ms | prefill tok/s | out tok | decode ms | decode tok/s | TTFT ms | wall ms | enqueue ms | capture ms | other ms | client gap ms | tool result chars |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 13337 | 12291 | 1046 | snapshot_ram | 1305 | 801 | 236 | 2785 | 84.7 | 1432 | 4226 | 21 | 76 | 38 | 0 | 14223 |
| 2 | 18103 | 17429 | 674 | snapshot_ram | 1015 | 664 | 245 | 2928 | 83.7 | 1186 | 4125 | 22 | 108 | 52 | 1173 | 2728 |
| 3 | 19198 | 18103 | 1095 | snapshot_ram | 1381 | 793 | 97 | 1203 | 80.6 | 2695 | 2707 | 22 | 79 | 22 | 186 | 2790 |
| 4 | 20283 | 19294 | 989 | live_session | 1262 | 784 | 105 | 1286 | 81.6 | 2603 | 2614 | 22 | 30 | 14 | 28 | 18 |
| 5 | 20409 | 20387 | 22 | live_session | 317 | 69 | 58 | 644 | 90.0 | 1013 | 1023 | 21 | 27 | 14 | 27 | 1224 |
| 6 | 20857 | 20466 | 391 | live_session | 791 | 494 | 33 | 362 | 91.0 | 1206 | 1215 | 21 | 27 | 14 | 151 | 1030 |
| 7 | 21219 | 20889 | 330 | live_session | 690 | 478 | 72 | 802 | 89.8 | 1546 | 1555 | 22 | 27 | 14 | 1 | 1756 |
| 8 | 21818 | 21290 | 528 | live_session | 812 | 650 | 63 | 702 | 89.7 | 1574 | 1585 | 22 | 30 | 18 | 23 | 6127 |
| 9 | 23820 | 21880 | 1940 | live_session | 2252 | 862 | 114 | 1390 | 82.0 | 3701 | 3712 | 22 | 34 | 16 | 0 | 14006 |
| 10 | 28261 | 23933 | 4328 | live_session | 5138 | 842 | 55 | 711 | 77.3 | 5970 | 5981 | 22 | 98 | 12 | 1 | 7947 |
| 11 | 30790 | 28315 | 2475 | live_session | 3120 | 793 | 43 | 585 | 73.5 | 3777 | 3787 | 23 | 42 | 17 | 0 | 10566 |
| 12 | 34535 | 30832 | 3703 | live_session | 4258 | 870 | 111 | 1376 | 80.7 | 5780 | 5791 | 23 | 116 | 17 | 0 | 20 |
| total | | | 17521 | | 22341 | 784 | 1232 | 14775 | 83.4 | | 38321 | 263 | 694 | 248 | 1591 | 62435 |
