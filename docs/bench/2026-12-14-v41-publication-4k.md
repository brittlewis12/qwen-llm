# DeepSeek V4.1 exact late-4K publication re-measurement — 2026-12-14

Status: restored behind default-off `QWEN_V41_PUBLICATION_4K=1` on branch `perf/v41-publication-4k` (base `1a431ba84`, measurement build `cca986949`). Bitwise exactness passes on all signatures; purged native `qwen-bench suite` walls do **not** establish sign agreement at `pp131072` under cold GGUF paging + shared-host load (`2/3` positive, order-dominated ±13% swing).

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

In addition, default warmup populates the Engram page cache twice before the timed repetition begins. Therefore, the 128K ABBA pairs were run with `--no-warmup` (one 131,072-token cold prefill directly against the purged Engram companion). Because the 155.22 GB GGUF shards are lazily paged on first prefill touch, `--no-warmup` also pulls GGUF shard reads into the timed window (`222.83–222.85 GB` total per arm), making absolute times slower than the warm-weight Nov 12 standing (`2,700 tok/s`).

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
