# DeepSeek V4.1 exact late-4K publication re-measurement — 2026-12-14

Status: promoted default-on (`QWEN_V41_PUBLICATION_4K=0` rollback) at `09932b907` on branch `perf/v41-publication-4k` (base `1a431ba84`). Decision basis: 100% bitwise exact across all signatures and rounds; in-process GPU-time A/B positive in `2/2` blocks at both `pp49152` (`-700 ms`, `+4.23%`) and `pp131072` (`-2.04 s` mean / `-1.93 s` median, `+4.42%` / `+4.16%`); wall and served gates confounded by cold Engram SSD I/O on a shared host (`~/ghost`). Prior unresolved observations (Nov 12 unpurged served BA `0.8797x` and Stage 2 single warm-weight cross-process pair `0.7811x`) remain retained below.

## Build and artifact

- Hardware: M5 Ultra (256 GiB, Apple10, Metal 4.1 compiler `32023.922`, SDK `27.2`).
- Artifact: `~/models/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf` (155.22 GB, 4 shards) + `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` (110.60 GB).
- Release binaries (`mbx build --offline --locked --release -p qwen-cli --bin qwen --bin qwen-bench`, `build-info` status `match`, `build_dirty=false`, commit `cca986949`):
  - `qwen` SHA256: `1880952164c878c69890266a6b51f5639ef9309817d6a132cc11f0a1e4e3f5a7`
  - `qwen-bench` SHA256: `7435376a62e85b43d4498a9424d64d55cf2ca37618caeb0c934976e4e03ce219`
- Exactness probe (`--profile iter --features perf-ablations`):
  - `v41_prefill_census` SHA256: `ac2414e8a2f021af3356bb40600838d37a87fbf076471344c36891a8b7547083`
- Raw artifacts: `metagross:~/qwen-runs/2026-12-14-v41-pub4k/`.

## Exactness gate (M5 Ultra)

Paired `v41_prefill_census` (`paired-publication-4k`, `QWEN_V41_PUBLICATION_4K` 0 vs 1, uncycled repo corpus `corpus.txt`) comparing full endpoint logits (`blake3`), entire stored snapshot payload (`diagnostic_digest()`), and following teacher step (`blake3`):

| Witness | Endpoint logits (blake3) | Stored snapshot payload | Following teacher step (blake3) | Dispatch witness | Result |
| --- | --- | --- | --- | --- | --- |
| 4K@40K Full (`40960..45056`, all 40 layers) | `9ff14e2f...de16048a` | `093856f5...07db6184` | `dfbccfe8...5874da30` | — | **Bitwise exact** |
| 48K CED root (`0..49152`, chunk `40960..45056`) | `0a9b64b0...275e6c46` | `8ce25871...a779b001` | `323537fa...42a4c82c` | `51,085 -> 1,943` dispatches (`overflow=0`), `compress_rows_exact`: `0 -> 4` | **Bitwise exact** |

Both arms match identically on all three signatures with no tolerance or canonicalization.

## Native cold wall protocol

- Command: `qwen-bench suite -m <MODEL> --pp N --depth 0 --runs 1 --seed 1 -o json` with `QWEN_V41_PREFILL_EXECUTION=shrinking_ced`, `QWEN_V41_PUBLICATION_4K=0|1`, separate processes, interleaved `AB / BA / AB`, nice `0` verified via `ps -o nice=` on every arm.
- Engram purge: `scripts/bench/invalidate_file_cache.py` (`msync(MS_INVALIDATE)`) on `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` before every arm, requiring `msync_rc == 0` and `resident_pages_after == 0`.
- Process disk reads: `proc_pid_rusage(..., RUSAGE_INFO_V2)` peak `ri_diskio_bytesread` polled at 50 ms.
- Thermal/lease: every pair ran inside one `<=15m` `with-metal-lease --task v41-pub4k` hold; settled to pressure `<=1` for 60 continuous seconds before each arm (plus up to 90 s preference for `0` at 128K); accepted `0–1`, aborted immediately at `>=2`. Expected `~/ghost` shadPS4 workload and concurrent Metal lanes (`v41-1214-smoke`, `v41-f16-producer`) remained active and untouched.

### Default-warmup 128K thermal abort finding

`qwen-bench suite --pp 131072 --depth 0 --runs 1` (without `--no-warmup`) executes **three** consecutive 131,072-token prefills in one process (`model warm-up pp131072` + `tg16` + `row warmup pp131072` + timed `pp131072`, ~150 s continuous 80-core GPU load). Both default-warmup attempts hit thermal pressure `2` during the second warmup pass (before the timed rep started) and were aborted:

- Attempt 1 (`pub=0`, `thermal=1/2/2`, `load=30.45->28.50`): aborted at `144.5 s`, `disk_read=251.941 GB`.
- Attempt 2 (`pub=0`, `thermal=0/2/2`, `load=28.78->31.59`): aborted at `128.1 s`, `disk_read=222.855 GB`.

In addition, default warmup populates the Engram page cache twice before the timed repetition begins. Note as a methodology finding: `qwen-bench suite --pp 131072` (without `--no-warmup`) runs three full 131,072-token prefills per process (`model warm-up pp131072`, row warmup `pp131072`, and timed `pp131072`), which both heats the SoC into thermal pressure 2 under shared load and pre-warms any purged file cache twice before timing. Therefore, the 128K ABBA pairs were run with `--no-warmup` (one 131,072-token cold prefill directly against the purged Engram companion). Because the 155.22 GB GGUF shards are lazily paged on first prefill touch, `--no-warmup` also pulls GGUF shard reads into the timed window (`222.83–222.85 GB` total per arm), making absolute times slower than the warm-weight Nov 12 standing (`2,700 tok/s`).

## Native cold wall results

### `pp32768` (inactive control: `0/8` chunks past 32K, default warmup)

Reference point (Nov 12 standing): `2,891.25 tok/s` (`11,333.5 ms`).

| Pair (Order) | `pub=0` ms (tok/s) | `pub=1` ms (tok/s) | Ratio (`pub0/pub1`) | Disk read GB (`pub0` / `pub1`) | Thermal (`pub0` / `pub1`) | Load 1m (`pub0` / `pub1`) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 1 (`AB`) | 12,873.81 (2,545.32) | 11,507.05 (2,847.65) | `1.11878x` (+11.88%) | 179.626 / 40.924 | 1/1/1 / 1/1/1 | 42.3->36.2 / 33.7->33.1 |
| 2 (`BA`) | 13,146.12 (2,492.60) | 13,763.10 (2,380.86) | `0.95517x` (-4.48%) | 23.349 / 180.517 | 1/1/1 / 1/1/1 | 41.5->30.4 / 52.0->55.4 |
| 3 (`AB`) | 11,058.60 (2,963.12) | 11,079.00 (2,957.67) | `0.99816x` (-0.18%) | 178.647 / 178.629 | 1/1/1 / 1/1/1 | 25.4->22.5 / 21.8->25.3 |
| **Mean** | **12,359.51 (2,651.24)** | **12,116.38 (2,704.44)** | **`1.02007x` (+2.01%)** | — | max `1` | — |

- Geometric pair ratio: `1.02174x`; positive pairs: **`1/3`** (do not agree in sign).
- In Pair 3 (lowest load, symmetric 178.6 GB reads), both arms beat the Nov 12 standing (`2,963 / 2,958 tok/s`) and match within `0.18%`.

### `pp131072 --no-warmup` (active target: `24/32` chunks past 32K, single cold pass)

Reference point (Nov 12 warm-weight standing): `2,699.61 tok/s` (`48,552 ms`).

| Pair (Order) | `pub=0` ms (tok/s) | `pub=1` ms (tok/s) | Ratio (`pub0/pub1`) | Disk read GB (`pub0` / `pub1`) | Thermal (`pub0` / `pub1`) | Load 1m (`pub0` / `pub1`) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 1 (`AB`) | 108,412.75 (1,209.01) | 95,937.43 (1,366.22) | `1.13004x` (+13.00%) | 222.831 / 222.847 | 0/1/1 / 1/1/1 | 22.9->48.9 / 46.5->42.5 |
| 2 (`BA`) | 71,996.32 (1,820.54) | 83,070.39 (1,577.84) | `0.86669x` (-13.33%) | 222.832 / 222.847 | 0/1/1 / 1/1/1 | 27.2->24.2 / 45.1->51.7 |
| 3 (`AB`) | 83,837.87 (1,563.40) | 75,419.13 (1,737.91) | `1.11163x` (+11.16%) | 222.847 / 222.847 | 0/1/1 / 0/1/1 | 36.3->27.9 / 28.3->24.3 |
| **Mean (3 pairs)** | **88,082.31 (1,488.06)** | **84,808.98 (1,545.50)** | **`1.03860x` (+3.86%)** | — | max `1` | — |

- Geometric pair ratio: `1.02874x`; positive pairs: **`2/3`** (do **not** agree in sign).
- Diagnostic Pair 4 (`BA`, attempted for 2-AB/2-BA order balance): pos 0 (`pub=1`, `load=19.7->23.9`, `thermal=0/1/1`) completed at `91,969.50 ms` (`1,425.17 tok/s`, `disk_read=222.847 GB`); pos 1 (`pub=0`, `load=33.3->31.2`, `thermal=1/2/2`) aborted on thermal pressure `2` at `102.1 s` (`disk_read=188.213 GB`). Retained in raw JSONL, excluded from the 3-pair summary.

## Interpretation and recommendation

1. **Order/paging confound dominates `--no-warmup` 128K:** In all three retained `pp131072 --no-warmup` pairs, **position 1 was 11.2%–15.4% faster than position 0 regardless of arm** (`AB` +13.00%, `BA` -13.33%, `AB` +11.16%). Balanced AB+BA subsets yield `0.9896x` (Pairs 1–2) and `0.9816x` (Pairs 2–3). Every arm paged `222.84 GB` (155.22 GB GGUF weights + ~67.6 GB purged Engram) inside the timed window while host 1-minute load ranged `20–52`. That ±12 s SSD/host-load variance completely masks the expected ~3.6 s (`24 chunks × ~150 ms/chunk`) compute/dispatch savings.
2. **Recommendation on a purged served stage:** **Do not run a purged served stage yet based on these `qwen-bench suite` walls alone.** Exactness is confirmed bitwise on current main, and the Nov 12 warm-weight native walls (`+2.52%` 48K CED root, `+5.53%` 4K@40K Full, `3/3` positive each) remain unrefuted, but today's `pp131072` native protocol was confounded by 155 GB of cold GGUF paging inside `--no-warmup` and thermal-2 aborts under default 3×128K warmup. Before spending a served campaign, either:
   - run a **symmetric-GGUF-warmed, Engram-purged** native 128K ABBA (4 balanced pairs, e.g. warming weights on a tiny `pp4096` before purging Engram, matching the Nov 13 `25c69d4cd` symmetric-weight-warmup pattern) during a quieter load window to confirm the ~3.6 s (~7%) win cleanly at `pp131072`, or
   - proceed directly to `scripts/bench/v41_prefill_serve_pair.py` (which already warms GGUF weights symmetrically before purging Engram) only if the lead wants to settle the Nov 12 unpurged 48K BA regression directly.

## Stage 2: warmed-weights, purged-Engram `pp131072 --no-warmup` (4 balanced pairs `AB BA BA AB`)

Single continuous Metal lease hold (`with-metal-lease --task v41-pub4k --for 45m`, same `cca986949` `qwen-bench` binary SHA `7435376a...`, `build-info` status `match`, nice `0` verified on all 8 arms). Before every arm: (1) read all 4 GSQ GGUF shards via `cat shard1..4 > /dev/null` and verified `mincore` residency (`100.0%` across all 4 shards immediately after `cat` on every arm); (2) purged only the Engram companion with `invalidate_file_cache.py` (`resident_pages_after == 0`); (3) settled thermal pressure `<= 1` for 60 continuous seconds; then re-checked `mincore` shard residency right before launching `qwen-bench suite --pp 131072 --depth 0 --runs 1 --seed 1 --no-warmup -o json`. Validity rule: any arm whose timed process `disk_read` exceeds `80 GB` (indicating GGUF shards were evicted) invalidates its pair and is excluded from averages. Raw data: `metagross:~/qwen-runs/2026-12-14-v41-pub4k/results-pp131072-warmed.jsonl`.

| Pair (Order) | Status | `pub=0` ms (tok/s) | `pub=1` ms (tok/s) | Ratio (`pub0/pub1`) | Warm `cat` s / GB (`pub0` / `pub1`) | Shard res before launch (`pub0` / `pub1`) | Timed disk GB (`pub0` / `pub1`) | Thermal (`pub0` / `pub1`) | Load 1m (`pub0` / `pub1`) |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | --- | --- |
| 1 (`AB`) | **VALID** | 51,424.61 (2,548.82) | 65,839.08 (1,990.79) | `0.78107x` (-21.89%, -14.41 s) | 7.5s / 0.00 / 7.5s / 0.00 | 100.0% / 100.0% | 68.329 / 68.105 | 0/0/0 / 0/0/0 | 5.6->6.5 / 6.9->13.0 |
| 2 (`BA`) | INVALID (>80 GB) | 75,074.51 (1,745.89) | 66,345.13 (1,975.61) | — | 7.8s / 0.00 / 7.7s / 0.00 | 0.0% / 25.5% | 222.669 / 183.134 | 0/0/0 / 0/0/0 | 9.2->9.5 / 9.6->9.7 |
| 3 (`BA`) | INVALID (>80 GB) | 93,022.24 (1,409.04) | 72,643.16 (1,804.33) | — | 8.2s / 0.00 / 8.4s / 0.00 | 0.0% / 0.0% | 222.669 / 222.669 | 0/0/0 / 0/0/0 | 28.0->27.6 / 9.2->10.2 |
| 4 (`AB`) | INVALID (>80 GB) | 92,497.28 (1,417.04) | 94,395.95 (1,388.53) | — | 10.8s / 0.00 / 13.8s / 0.00 | 0.0% / 25.4% | 222.670 / 222.670 | 0/1/1 / 1/1/1 | 34.0->51.3 / 52.7->55.2 |

### Stage 2 findings

- **Valid pairs:** **`1/4`** (Pair 1 `AB` only; Pairs 2–4 invalidated by timed `disk_read` = `183.1–222.7 GB > 80 GB`).
- **Valid-pair result (unbalanced `n=1`):** `pub=0` **`51,424.61 ms`** (`2,548.82 tok/s`, `68.329 GB`, `1,022` pageins) vs `pub=1` **`65,839.08 ms`** (`1,990.79 tok/s`, `68.105 GB`, `4` pageins) — ratio **`0.78107x`** (`-21.89%`, `-14.41 s`), **`0/1` positive**. Mean and geometric mean over the 1 valid pair are both `0.78107x`; no balanced multi-pair mean/geomean can be formed because Pairs 2–4 were invalid.
- **Does the `~3.6 s / ~7%` expectation hold?** **No — not confirmed.** The single valid pair went strongly negative (`-14.41 s`, `-21.89%`) even with `100.0%` shard residency (`4` pageins on `pub=1`), matching Engram disk reads (`68.33` vs `68.11 GB`), and thermal `0/0/0`; host 1-minute load doubled during `pub=1` (`6.9 -> 13.0`) as `~/ghost` compilation/sweeps ramped up, and cannot be separated from any kernel/runtime effect with `n=1`.
- **Why Pairs 2–4 lost shard residency despite `cat`:** `mincore` confirmed `100.0%` shard residency immediately after `cat` on all 8 arms, but residency dropped from `100.0%` to `25.5%` / `0.0%` **during the 60-second thermal settle before launch** (while `~/ghost` Rust/C++ builds and Node sweeps pushed host load from `9` to `55` and macOS reclaimed inactive file-backed UBC pages). Even under an exclusive 45-minute Metal lease, warming 155 GB of shards *before* a 60-second idle settle does not survive macOS page reclamation on this shared host; future runs should settle thermal *before* `cat`-warming the shards immediately prior to launch.

## Stage 3: in-process interleaved `ABBA BAAB` cold root A/B (`v41_root_prefill_ab`)

Added `perf-ablations`-only thread-local override `publication_4k_override()` / `publication_4k_scope()` (consulted before the latched `QWEN_V41_PUBLICATION_4K` env flag; non-`perf-ablations` builds unchanged), `DiskEngram::clear_row_cache()`, and `crates/qwen-llm/examples/v41_root_prefill_ab.rs` (`required-features = ["perf-ablations"]`). Built release on M5 Ultra at `e7dc70946` (`v41_root_prefill_ab` SHA256 `fbc182bdb7d20139ab61b791ec8fd95a889093b36d32619338c727a81edcc45a`).

Protocol: load the model once (`shrinking_ced`, P4 4 GiB storage plan, `QWEN_V41_ENGRAM_ROW_CACHE_MB=0`, verified `nice=0`), pre-compile `compress_rows_exact`, fault the 155 GB backbone weights once with an untimed `pp4096` pass (`21.99 s`, `151.09 GB`, `141,112` pageins), then run 8 rounds in balanced `ABBA BAAB` order on fresh cold sessions (`synthetic_prompt_ids`, seed 1). Before every round: settle thermal `<=1` for 20 s (abort at `>=2`), purge the Engram companion in-process via `cache_probe::invalidate_file_cache` (`purge_pages_after == 0`), clear the in-process row cache, and verify bitwise endpoint logits (`blake3`) on every round. Held one `with-metal-lease --task v41-pub4k --for 45m` lease. Raw data: `metagross:~/qwen-runs/2026-12-14-v41-pub4k/inproc-pp49152.jsonl`.

### `pp49152` (48K cold root, 8 rounds `ABBA BAAB`)

| Round | Block (Order) | Arm (`pub4k`) | Wall ms (tok/s) | GPU ms | `Wall - GPU` ms | Disk read GB | Pageins | Thermal | Load 1m | Bitwise |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 0 | 0 (`ABBA`) | A (`0`) | 29,709.95 (1,654.40) | 17,654.88 | 12,055.08 | 32.838 | 3 | 0->0 | 30.4->30.1 | exact |
| 1 | 0 (`ABBA`) | B (`1`) | 31,278.07 (1,571.45) | 17,155.03 | 14,123.04 | 32.845 | 0 | 0->1 | 26.7->27.3 | exact |
| 2 | 0 (`ABBA`) | B (`1`) | 27,443.31 (1,791.04) | 16,251.83 | 11,191.48 | 32.838 | 0 | 1->1 | 24.2->26.4 | exact |
| 3 | 0 (`ABBA`) | A (`0`) | 32,718.65 (1,502.26) | 16,655.17 | 16,063.48 | 32.915 | 0 | 1->1 | 27.0->34.4 | exact |
| 4 | 1 (`BAAB`) | B (`1`) | 36,193.49 (1,358.03) | 16,845.19 | 19,348.30 | 33.729 | 0 | 1->1 | 32.4->32.8 | exact |
| 5 | 1 (`BAAB`) | A (`0`) | 34,965.29 (1,405.74) | 17,302.65 | 17,662.64 | 33.787 | 0 | 1->1 | 29.0->33.3 | exact |
| 6 | 1 (`BAAB`) | A (`0`) | 32,828.80 (1,497.22) | 17,193.49 | 15,635.32 | 36.598 | 0 | 1->1 | 29.8->27.9 | exact |
| 7 | 1 (`BAAB`) | B (`1`) | 32,930.46 (1,492.60) | 16,201.98 | 16,728.48 | 35.632 | 0 | 1->1 | 26.4->30.0 | exact |

All 8 rounds produced the identical endpoint Blake3 hash `a18e9290c0adee9cfc2a1dc42743b8bec1e0e62a5e9b53e557c8fb49e53ef406`, `execution_shrinking_ced = true`, `thermal <= 1`, and `pageins = 0` on rounds 1–7 (`32.84–36.60 GB` Engram-only disk reads, confirming zero backbone weight eviction).

### Stage 3 summary and noise-floor stop

- **Per-arm wall medians & within-arm spread `(max - min) / median`:**
  - Arm A (`pub=0`): median **`32,773.73 ms`** (`1,499.74 tok/s`), mean `32,555.68 ms`, range `29,710.0–34,965.3 ms`, spread **`16.04%`**.
  - Arm B (`pub=1`): median **`32,104.27 ms`** (`1,531.01 tok/s`), mean `31,961.33 ms`, range `27,443.3–36,193.5 ms`, spread **`27.26%`**.
- **Paired wall ratios by block (`A_mean / B_mean`):**
  - Block 0 (`ABBA`): `31,214.30 / 29,360.69 ms` = **`1.06313x`** (`+1,853.6 ms`)
  - Block 1 (`BAAB`): `33,897.05 / 34,561.98 ms` = **`0.98076x`** (`-664.9 ms`)
  - Overall wall: median ratio **`1.02085x`** (`+669.5 ms`), mean ratio `1.01860x`, block geomean `1.02112x`; **`1/2` blocks positive** (sign does **not** agree on wall).
- **GPU-time decomposition (clean signal underneath SSD/host noise):**
  - Arm A `gpu_ms` median **`17,248.07 ms`** (range `16,655–17,655 ms`, spread `5.80%`); Arm B `gpu_ms` median **`16,548.51 ms`** (range `16,202–17,155 ms`, spread `5.76%`).
  - GPU speedup: **`1.04227x` (`-699.6 ms`, `+4.23%`)**, with **`2/2` blocks positive** (Block 0: `17,155.0 / 16,703.4 ms = 1.0270x`; Block 1: `17,248.1 / 16,523.6 ms = 1.0438x`). This matches the Nov 12 isolated publication-chain reduction (`~167 ms/chunk × 4 late chunks = ~668 ms`).
  - Meanwhile `wall_ms - gpu_ms` (exposed host + SSD read/decode of 33–37 GB purged cold Engram under host load `24–34`) swung from **`11.19 s` to `19.35 s` (`8.16 s` range)**, driving the `16–27%` within-arm wall spread.
- **Early stop:** Because 48K within-arm wall spread (`16.04%` / `27.26%`) exceeded the `~3%` noise-floor threshold, the campaign stopped after `pp49152` without running `pp131072` per protocol.

## Stage 4: generic `env_flag!` override, 128K `--engram warm` GPU confirmation, and default-on promotion

Moved the `perf-ablations` thread-local override into `crate::env_flag!` (`override_bool` / `scope_bool` / `scope_bools`, `83d19c332`; `const fn -> None` zero-cost stub in production builds) and removed the bespoke `publication_4k_override`/`publication_4k_scope`. Extended `v41_root_prefill_ab` (`179434994`) with `--engram warm|purge`, repeatable `--knob ENV_NAME`, and GPU-time as the primary metric. Built release on M5 Ultra at `179434994` (`v41_root_prefill_ab` SHA256 `4a5fa869370a854f29d8e21e296cbfef82ba940bdf257fc404c12682253a685d`).

### `pp131072 --engram warm` (128K cold root, 8 rounds `ABBA BAAB`, single `45m` lease)

Pre-settled thermal to `<= 1` for 60 s (`100.3 s` wait), ran one untimed full `pp131072` warmup pass (`95.23 s` wall, `50,253.97 ms` GPU, `78.59 GB` disk read, `0` pageins), then 8 rounds (`settle_s = 45`, `QWEN_V41_ENGRAM_ROW_CACHE_MB=0`, verified `nice = 0`). Raw data: `metagross:~/qwen-runs/2026-12-14-v41-pub4k/inproc-pp131072-warm.jsonl`.

| Round | Block (Order) | Arm (`pub4k`) | GPU ms (GPU tok/s) | Wall ms (wall tok/s) | Disk read GB | Pageins | Thermal | Load 1m | Bitwise |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| 0 | 0 (`ABBA`) | A (`0`) | 47,713.81 (2,747.05) | 93,651.79 (1,399.57) | 70.390 | 0 | 1->1 | 44.9->41.4 | exact |
| 1 | 0 (`ABBA`) | B (`1`) | 46,708.93 (2,806.14) | 109,791.23 (1,193.83) | 83.875 | 0 | 1->1 | 43.5->38.7 | exact |
| 2 | 0 (`ABBA`) | B (`1`) | 46,910.18 (2,794.11) | 102,649.01 (1,276.89) | 84.491 | 0 | 1->1 | 37.9->45.3 | exact |
| 3 | 0 (`ABBA`) | A (`0`) | 48,801.78 (2,685.80) | 89,764.41 (1,460.18) | 80.795 | 0 | 1->1 | 36.9->35.7 | exact |
| 4 | 1 (`BAAB`) | B (`1`) | 45,951.52 (2,852.40) | 76,074.51 (1,722.94) | 75.326 | 0 | 1->1 | 27.4->24.2 | exact |
| 5 | 1 (`BAAB`) | A (`0`) | 49,040.56 (2,672.73) | 84,828.44 (1,545.14) | 77.222 | 0 | 1->1 | 26.2->23.2 | exact |
| 6 | 1 (`BAAB`) | A (`0`) | 46,989.18 (2,789.41) | 71,241.38 (1,839.83) | 86.191 | 0 | 1->1 | 26.5->20.4 | exact |
| 7 | 1 (`BAAB`) | B (`1`) | 44,826.01 (2,924.02) | 59,871.88 (2,189.21) | 65.044 | 0 | 1->0 | 16.1->15.1 | exact |

- **Bitwise witness:** **8/8 rounds exact** (`logit_hash = 4d745e415748885a09a428fca337ae4f3f59dd6e603948f7f03fbf3deba209f5`), `pageins = 0` on all 8 rounds, `execution_shrinking_ced = true`, thermal `<= 1` throughout.
- **Primary metric — GPU time (`gpu_ms`):**
  - Arm A (`pub=0`): median **`48,257.79 ms`** (`2,716.08 GPU tok/s`), mean **`48,136.33 ms`**, spread **`4.25%`**.
  - Arm B (`pub=1`): median **`46,330.22 ms`** (`2,829.08 GPU tok/s`), mean **`46,099.16 ms`**, spread **`4.50%`**.
  - Ratios (`A / B`): median **`1.04161x`** (`+4.16%`, **`-1,927.6 ms`**), mean **`1.04419x`** (`+4.42%`, **`-2,037.2 ms`**), block geomean **`1.04431x`** (`+4.43%`).
  - Block sign agreement: **`2/2` blocks positive (`sign_agrees = true`)** — Block 0 (`ABBA`): `48,257.79 / 46,809.55 ms = 1.03094x` (`-1,448.2 ms`); Block 1 (`BAAB`): `48,014.87 / 45,388.77 ms = 1.05786x` (`-2,626.1 ms`).
- **Secondary metric — wall time (`wall_ms`):**
  - Arm A median `87,296.42 ms` (mean `84,871.51 ms`, spread `25.67%`); Arm B median `89,361.76 ms` (mean `87,096.66 ms`, spread `55.86%`); median ratio `0.97689x`, block geomean `0.99558x` (`1/2` blocks positive: Block 0 `0.8634x` at load `37–45`, Block 1 `1.1480x` at load `15–27`).
  - Even with `--engram warm`, `155 GB` resident weights + `78 GB` Engram + `12 GB` scratch (~245 GB / 256 GB RAM) caused `65–86 GB` of Engram `pread` disk reads per round under `~/ghost` memory/load pressure, so wall time tracked host load (`109.8 s -> 59.9 s` as load fell `45 -> 15`) while GPU time remained steady (`4.25% / 4.50%` spread) and cleanly isolated the `2/2`-block speedup.
- **Promotion:** Promoted `QWEN_V41_PUBLICATION_4K` default-on (`=0` rollback) at `09932b907` with unchanged M5 Ultra device/shape qualification and regenerated `docs/ENV.md`.
