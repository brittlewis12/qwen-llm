# Qwen4 at 64K and 128K tokens (and 256K, 512K): needles, prefill, decode, memory (M4 Max, 128 GB)

Qwen4-35B-A3B UD-Q4_K_XL, release `qwen` built from main `116892cef`, M4 Max 128 GB, shared host (load
average 1.0 to 3.5 at the run boundaries, thermal level 0 to 2, swap 7.1 of 8 GiB used by other work).
No engine code changed. Needle prompts: the L13 method (v2 registry fixture, an archived draft with a
different code, a distractor record at the end, the released non-thinking transition) generated at
exactly 32,768, 65,536, 131,072 and 262,144 tokens (524,285 for 512K) with the fact at 6%, 50% and 94% of the
prompt, two fixtures (records P-28 and W-57). `qwen run --raw-prompt ... --temp 0 --seed 42
--max-tokens 64` (512K: `--user -` from stdin with `--no-thinking`, the prompt exceeds the argument limit;
`--max-context-tokens` raised to fit). Tools: `scripts/bench/qwen4_needles.py`, `scripts/bench/qwen4_long_session.py`.

## 1. Needles

All 20 runs return the exact JSON for the ratified record: early, middle and late placement, both
fixtures, at 32K, 64K and 128K, plus one at 256K and one at 512K. No allocation failure, admission
refusal, NaN symptom or wrong-record answer. Prefill and decode are the run's own `qwen4exp stats`; peak
footprint is `/usr/bin/time -l` (the 24 GiB of weights are file-backed and not in it).

| prompt | found | prompt tokens | prefill s | prefill tok/s | decode tok/s (gen) | encode CPU ms | peak footprint GiB | max RSS GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| needle-131072-early-f0 | yes | 131072 | 125.8 | 1042 | 62.2 (21) | 353 | 4.64 | 1.05 |
| needle-131072-early-f1 | yes | 131072 | 125.4 | 1045 | 62.4 (21) | 364 | 4.64 | 1.05 |
| needle-131072-late-f0 | yes | 131072 | 125.7 | 1043 | 62.3 (21) | 364 | 4.64 | 1.04 |
| needle-131072-late-f1 | yes | 131072 | 127.1 | 1031 | 60.8 (21) | 388 | 4.64 | 1.06 |
| needle-131072-middle-f0 | yes | 131072 | 131.2 | 999 | 64.5 (21) | 367 | 4.64 | 1.01 |
| needle-131072-middle-f1 | yes | 131072 | 125.6 | 1043 | 62.8 (21) | 369 | 4.64 | 1.05 |
| needle-262144-middle-f0 | yes | 262144 | 284.0 | 923 | 53.8 (21) | 716 | 7.22 | 1.06 |
| needle-32768-early-f0 | yes | 32768 | 28.4 | 1154 | 69.5 (21) | 101 | 2.70 | 1.03 |
| needle-32768-early-f1 | yes | 32768 | 28.6 | 1145 | 67.9 (21) | 114 | 2.70 | 1.04 |
| needle-32768-late-f0 | yes | 32768 | 29.1 | 1127 | 68.7 (21) | 107 | 2.70 | 1.04 |
| needle-32768-late-f1 | yes | 32768 | 28.4 | 1154 | 67.3 (21) | 105 | 2.70 | 1.03 |
| needle-32768-middle-f0 | yes | 32768 | 28.3 | 1157 | 65.8 (21) | 103 | 2.70 | 0.99 |
| needle-32768-middle-f1 | yes | 32768 | 29.5 | 1110 | 70.6 (21) | 104 | 2.70 | 0.99 |
| needle-524288-middle-f0 | yes | 524285 | 713.4 | 735 | 41.2 (21) | 1491 | 12.40 | 1.04 |
| needle-65536-early-f0 | yes | 65536 | 60.4 | 1084 | 66.8 (21) | 194 | 3.35 | 1.05 |
| needle-65536-early-f1 | yes | 65536 | 59.2 | 1107 | 66.2 (21) | 202 | 3.35 | 1.04 |
| needle-65536-late-f0 | yes | 65536 | 60.1 | 1090 | 67.9 (21) | 189 | 3.35 | 1.04 |
| needle-65536-late-f1 | yes | 65536 | 58.9 | 1113 | 66.3 (21) | 187 | 3.35 | 1.05 |
| needle-65536-middle-f0 | yes | 65536 | 58.9 | 1112 | 67.6 (21) | 200 | 3.34 | 1.04 |
| needle-65536-middle-f1 | yes | 65536 | 61.4 | 1067 | 66.9 (21) | 192 | 3.35 | 1.05 |

First run after the weights had left the page cache (64K middle f1, not in the table): prefill 76.1 s
with 7.2 s of encode CPU (weights' first GPU use, `weights_first_use=true`); the same shape warm is
58.9 to 61.4 s with 187 to 202 ms of encode CPU. Every table row is a warm run except the first 128K
(middle f0, 131.2 s, thermal level 2 at its start).

Window log (start/end, 1 min load, thermal):

```
needle-32768-early-f0 start 08:51:24 load={ 1.91 2.30 3.38 } thermal=0
needle-32768-early-f0 end 08:51:53 rc=0 load={ 1.86 2.26 3.32 } thermal=0
needle-65536-early-f0 start 08:51:53 load={ 1.86 2.26 3.32 } thermal=0
needle-65536-early-f0 end 08:52:54 rc=0 load={ 2.88 2.49 3.34 } thermal=2
needle-32768-middle-f1 start 08:52:54 load={ 2.88 2.49 3.34 } thermal=2
needle-32768-middle-f1 end 08:53:24 rc=0 load={ 2.62 2.46 3.29 } thermal=2
needle-65536-middle-f1 start 08:53:24 load={ 2.62 2.46 3.29 } thermal=2
needle-65536-middle-f1 end 08:54:26 rc=0 load={ 2.43 2.44 3.22 } thermal=2
needle-32768-late-f0 start 08:54:26 load={ 2.43 2.44 3.22 } thermal=2
needle-32768-late-f0 end 08:54:56 rc=0 load={ 3.46 2.68 3.29 } thermal=2
needle-65536-late-f0 start 08:54:56 load={ 3.46 2.68 3.29 } thermal=2
needle-65536-late-f0 end 08:55:57 rc=0 load={ 3.38 2.86 3.31 } thermal=1
needle-32768-early-f1 start 08:55:57 load={ 3.38 2.86 3.31 } thermal=1
needle-32768-early-f1 end 08:56:26 rc=0 load={ 2.64 2.73 3.25 } thermal=1
needle-65536-early-f1 start 08:56:26 load={ 2.64 2.73 3.25 } thermal=1
needle-65536-early-f1 end 08:57:26 rc=0 load={ 1.71 2.43 3.10 } thermal=1
needle-32768-middle-f0 start 08:57:26 load={ 1.71 2.43 3.10 } thermal=1
needle-32768-middle-f0 end 08:57:55 rc=0 load={ 1.95 2.43 3.08 } thermal=1
needle-65536-middle-f0 start 08:57:55 load={ 1.95 2.43 3.08 } thermal=1
needle-65536-middle-f0 end 08:58:54 rc=0 load={ 1.44 2.17 2.93 } thermal=1
needle-32768-late-f1 start 08:58:54 load={ 1.44 2.17 2.93 } thermal=1
needle-32768-late-f1 end 08:59:23 rc=0 load={ 1.71 2.17 2.91 } thermal=1
needle-65536-late-f1 start 08:59:23 load={ 1.71 2.17 2.91 } thermal=1
needle-65536-late-f1 end 09:00:23 rc=0 load={ 1.14 1.92 2.76 } thermal=1
needle-131072-early-f0 start 09:01:59 load={ 2.31 2.09 2.73 } thermal=0
needle-131072-early-f0 end 09:04:06 rc=0 load={ 1.36 1.81 2.53 } thermal=1
needle-131072-late-f1 start 09:04:06 load={ 1.36 1.81 2.53 } thermal=1
needle-131072-late-f1 end 09:06:14 rc=0 load={ 2.25 1.85 2.44 } thermal=1
needle-131072-middle-f1 start 09:06:14 load={ 2.25 1.85 2.44 } thermal=1
needle-131072-middle-f1 end 09:08:20 rc=0 load={ 1.54 1.68 2.28 } thermal=1
needle-131072-early-f1 start 09:08:20 load={ 1.54 1.68 2.28 } thermal=1
needle-131072-early-f1 end 09:10:26 rc=0 load={ 1.94 1.72 2.20 } thermal=1
needle-131072-late-f0 start 09:10:26 load={ 1.94 1.72 2.20 } thermal=1
needle-131072-late-f0 end 09:12:32 rc=0 load={ 1.34 1.54 2.06 } thermal=1
needle-262144-middle-f0 start 09:12:32 load={ 1.34 1.54 2.06 } thermal=1
needle-262144-middle-f0 end 09:17:17 rc=0 load={ 1.85 1.72 1.99 } thermal=0
needle-131072-middle-f0 start 08:45:44 load={ 1.19 3.42 4.19 } thermal=2
needle-131072-middle-f0 end 08:47:56 rc=0 load={ 0.96 2.58 3.74 } thermal=1
needle-524288-middle-f0 start 09:22:31 load={ 1.87 1.77 1.91 } thermal=0
needle-524288-middle-f0 end 09:34:26 rc=0 load={ 1.64 2.04 1.97 } thermal=0
```

## 2. Prefill speed against depth

Mean over the samples above (every sample is in the table): **32K 28.7 s (1,141 tok/s, 6 runs), 64K 59.8 s
(1,096, 6), 128K 126.8 s (1,034, 6), 256K 284.0 s (923, 1), 512K 713.4 s (735, 1)**. For scale, the
13K cold prefill of the L33 session is 1,188 tok/s and packed prefill at 512 to 4K runs 1,100 to 1,400. The rate falls
smoothly; no cliff, and encode CPU grows linearly (101 ms at 32K, 353 to 388 ms at 128K, 1.5 s at 512K) and
stays under 0.3% of the prefill. Prefill time against context N (in thousands of tokens) fits
**t = 0.8434 N + 0.000967 N^2 seconds** within 1.3% at all five sizes (28.7, 59.4, 127.2, 287.6, 708.1 s
against measured 28.7, 59.8, 126.8, 284.0, 713.4): a linear term (about 0.84 ms per token of
MoE, GDN and projection work) plus attention over the growing context, so the cost of one more token is about
0.84 + 0.0019 x (context in K tokens) ms.
Incremental cost per token between sizes: 0.95 ms (32 to 64K), 1.00 (64 to 128K), 1.21 (128 to 256K), 1.64
(256 to 512K).

## 3. Decode at depth

A 21-token needle reply under-reports decode (clock ramp): 68.3, 67.0, 62.5, 53.8, 41.2 tok/s at 32K,
64K, 128K, 256K, 512K. The long-generation turn of the serve sessions (about 700 tokens, effort off,
greedy) is the steadier figure: **84.4 tok/s at 40K, 81.6 at 73K, 75.2 at 139K, 63.2 at 270K** (11.9, 12.3,
13.3, 15.8 ms/token, about +0.017 ms per 1K tokens of context; L33's agent session measured 78 to 84 tok/s at
13 to 41K). Sessions below, every turn (status `incomplete` means the output cap was reached):

| depth | turn | input tokens | matched | append | prefill ms | capture ms | out tokens | decode tok/s | status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 32K | 1 | 32768 | 0 | 32768 | 27781 | 111 | 21 | 68.9 | completed |
| 32K | 2 | 32823 | 32788 | 35 | 203 | 40 | 4 | 69.1 | completed |
| 32K | 3 | 33415 | 32826 | 589 | 684 | 41 | 91 | 66.1 | completed |
| 32K | 4 | 36156 | 33505 | 2651 | 2496 | 97 | 160 | 79.9 | incomplete |
| 32K | 5 | 40067 | 36315 | 3752 | 3451 | 54 | 120 | 79.2 | completed |
| 32K | 6 | 40225 | 40186 | 39 | 245 | 46 | 697 | 84.4 | completed |
| 64K | 1 | 65536 | 0 | 65536 | 58227 | 224 | 21 | 62.5 | completed |
| 64K | 2 | 65591 | 65556 | 35 | 220 | 79 | 5 | 67.1 | completed |
| 64K | 3 | 66184 | 65595 | 589 | 720 | 77 | 94 | 63.6 | completed |
| 64K | 4 | 68928 | 66277 | 2651 | 2664 | 167 | 160 | 75.3 | incomplete |
| 64K | 5 | 72839 | 69087 | 3752 | 3651 | 89 | 160 | 76.3 | incomplete |
| 64K | 6 | 73038 | 72998 | 40 | 248 | 93 | 700 | 81.6 | incomplete |
| 128K | 1 | 131072 | 0 | 131072 | 123997 | 434 | 21 | 60.5 | completed |
| 128K | 2 | 131127 | 131092 | 35 | 225 | 157 | 64 | 60.7 | incomplete |
| 128K | 3 | 131780 | 131190 | 590 | 791 | 190 | 79 | 59.7 | completed |
| 128K | 4 | 134509 | 131858 | 2651 | 3542 | 336 | 160 | 44.7 | incomplete |
| 128K | 5 | 138420 | 134668 | 3752 | 4098 | 235 | 121 | 69.7 | completed |
| 128K | 6 | 138579 | 138540 | 39 | 252 | 188 | 693 | 75.2 | completed |
| 256K | 1 | 262144 | 0 | 262144 | 284508 | 1020 | 21 | 51.0 | completed |
| 256K | 2 | 262199 | 262164 | 35 | 245 | 348 | 41 | 51.9 | completed |
| 256K | 3 | 262828 | 262239 | 589 | 952 | 362 | 83 | 51.8 | completed |
| 256K | 4 | 265561 | 262910 | 2651 | 3682 | 347 | 160 | 58.0 | incomplete |
| 256K | 5 | 269472 | 265720 | 3752 | 5066 | 387 | 135 | 59.2 | completed |
| 256K | 6 | 269645 | 269606 | 39 | 279 | 379 | 700 | 63.2 | incomplete |

Reading the table: with the live session every follow-up reuses exactly the previous request
(`matched` is the previous input plus output minus one, as in L33), so a short append at depth costs
the L35 floor plus attention: **35 tokens 203, 220, 225, 245 ms; 589 tokens 684, 720, 791, 952 ms; 2,651 tokens
2,496, 2,664, 3,542, 3,682 ms; 3,752 tokens 3,451, 3,651, 4,098, 5,066 ms at 33K, 65K, 131K, 262K**. The
single slow decode turn (128K turn 4, 44.7 tok/s, 160 tokens) was not reproduced elsewhere and is not
explained (it coincides with a 336 ms capture).

## 4. Memory, admission and serve limits

`qwen run` capacity probe (a 11-token prompt, `--max-context-tokens N`): the session is admitted at every
capacity up to the model's declared 1,048,576 tokens; 2,097,152 is refused cleanly ("exceeds model
context 1048576"), and `qwen serve` without `--max-context-tokens` refuses to start naming the flag.

| `--max-context-tokens` | session required GiB | aggregate required GiB | session observed GiB | idle peak footprint GiB |
| ---: | ---: | ---: | ---: | ---: |
| 32768 | 1.26 | 23.74 | 0.74 | 1.36 |
| 65536 | 1.90 | 24.38 | 1.39 | 2.00 |
| 131072 | 3.19 | 25.67 | 2.68 | 3.29 |
| 262144 | 5.77 | 28.25 | 5.26 | 5.87 |
| 524288 | 10.93 | 33.41 | 10.42 | 11.02 |
| 1048576 | 21.24 | 43.73 | 20.73 | 21.34 |

The session grows at 21.2 KiB per token (F16 K/V 20 KiB, compressed index keys 0.625 KiB), as the bring-up
arithmetic says; with the weights (22.5 GiB) and the GPU PLE banks (10.7 GiB, priced separately at startup)
a 1M session is about 54.5 GiB before the packed-prefill scratch, which is what a 1M prefill adds
(`session_required` is 3.19 GiB at 128K idle and 4.53 GiB for the 128K prompt: the packed-prefill scratch adds
1.35 GiB). Measured peak footprints of the long runs: 3.35 GiB (64K), 4.64 (128K), 7.22 (256K), 12.40
(512K) over the file-backed weights.

Serve at depth (`qwen serve --max-context-tokens N --max-tokens 4096`, snapshot cache `auto`):

```
d64 serve memory: family=qwen4exp ple_bank_price_bytes=11520258240 metal_allocated_before_price_bytes=27272462336
d64 serve limits: family=qwen4exp max_context_tokens=75000 default_max_tokens=4096 snapshot_cache_bytes=34359738368 snapshot_cache_source=auto physical_bytes=137438953472 metal_recommended_bytes=126701535232 metal_resident_bytes=38792720576 snapshot_half_life_secs=600 snapshot_idle_ttl_secs=3600 snapshot_max_age_secs=86400
d128 serve memory: family=qwen4exp ple_bank_price_bytes=11520258240 metal_allocated_before_price_bytes=28647849984
d128 serve limits: family=qwen4exp max_context_tokens=140000 default_max_tokens=4096 snapshot_cache_bytes=34359738368 snapshot_cache_source=auto physical_bytes=137438953472 metal_recommended_bytes=126701535232 metal_resident_bytes=40168108224 snapshot_half_life_secs=600 snapshot_idle_ttl_secs=3600 snapshot_max_age_secs=86400
ctx1m serve memory: family=qwen4exp ple_bank_price_bytes=11520258240 metal_allocated_before_price_bytes=47875031040
ctx1m serve limits: family=qwen4exp max_context_tokens=1048576 default_max_tokens=4096 snapshot_cache_bytes=33653122976 snapshot_cache_source=auto physical_bytes=137438953472 metal_recommended_bytes=126701535232 metal_resident_bytes=59395289280 snapshot_half_life_secs=600 snapshot_idle_ttl_secs=3600 snapshot_max_age_secs=86400
```

Snapshots are the memory that grows with depth: a ladder checkpoint is 1.41 GB at 63.5K tokens, 2.79 GB at
129K, 5.6 GB at 262K (21.6 KiB per token). The default ladder budget is 8 GiB (`ladder=(n, bytes, 8589934592)`),
so up to about 400K tokens fit one entry, and nothing beyond; at 128K two entries fit (5.7 GB) and at
256K one. Serve process peak RSS (3 s samples, snapshots included): 7.2 GB (33K), 11.3 GB (64K), 16.3 GB (128K),
13.4 GB (256K). At 128K and 256K the host-availability relief of L35 fires on every capture (`memory relief ...
released_entries=1 released_bytes=5.6e9` at 256K, six times), evicting the previous snapshot for the new
one while the host has swap nearly full; no capture was denied and no request was refused. Reuse stayed
exact (live session).

## 5. What 256K and 1M need on this Mac

- **Memory fits.** 1M tokens admits at startup (session 21.2 GiB, aggregate 43.7 GiB plus the 10.7 GiB PLE
  banks, `metal_resident_bytes` 59.4 GB of the 126.7 GB recommended working set; the snapshot cache `auto`
  budget drops from 34.4 to 33.7 GB). The measured peak footprint of a 512K prefill is 13.3 GiB; 1M should
  add the same 21 KiB per token.
- **Time is the limit.** The fit above extrapolates a 1M prefill to about **1,880 s (31 min)** and, from
  the decode points, about 29 ms/token (about 34 tok/s) at 1M. Both extrapolate beyond the largest measured size
  (512K prefill, 270K long decode); the prefill model held within 1.3% at 5 sizes, the decode line has four.
- **Snapshots stop being useful beyond about 400K tokens** unless `QWEN_SERVE_CHECKPOINT_LADDER_MIB` is raised
  (a 512K checkpoint is 11 GB against the 8 GiB default; a 1M one is 22 GB), and relief will evict each
  capture's predecessor on a busy host. Live-session reuse needs no snapshot.
- **Appends at 270K cost** 0.95 s (589 tokens) to 5.1 s (3,752 tokens), 39% to 47% above the same appends at 33K.

## 6. Not measured

- The M5 confirmation (optional in the brief; neon was not used).
- Teacher-forced NLL against the serial path at depth (the corpora are 4.3K tokens; serial prefill at 128K would
  take 28 minutes of decode steps). Quality at depth is the needle result: 20 of 20 correct, early to late,
  two fixtures. Recall of facts other than one 40-token registry line, reasoning over long documents and
  multi-needle tasks were not tested.
- Decode after a 512K or 1M prefill beyond the 21-token reply; a prefill at 1M.
- The unexplained single slow turn at 128K (section 3).
