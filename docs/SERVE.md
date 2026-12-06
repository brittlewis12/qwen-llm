# qwen serve — contract and program

This document defines the `qwen serve` contract as implemented; gate records
follow.

Evidence base: S0 packet
(`docs/bench/2026-08-18-facade-s0-render-prefix-stability/`) and the S1/S2/S3
gate records under `docs/bench/`.

## Scope

Private, single-box engine serving local clients over loopback.

K2 Horizon dense 7B has separate raw-string and marker/template-qualified native chat/tools
`/v1/responses` subsets: see [K2 Horizon Raw Profile](#k2-horizon-raw-profile)
and [K2 Horizon Native Chat Format](#k2-horizon-native-chat-format). It does not inherit the
Qwen/DeepSeek chat, reasoning, tools, snapshots, or long-context capabilities.

Operating goals, in order:

1. **Foundations that hold** — durable continuity across restarts,
   honest behaviour when busy, and DeepSeek V4 that is actually usable.
2. **Concurrency / batch-serving responsiveness** (continuous batching).
3. **Long-context performance stability.**

## Program arc (decision record)

| Unit              | Contents                                                                                                                                                                                                                                                                     | Consumer                                    | Gate                                                                                                                                                                                                                                  |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| S0                | Prefix-stability falsifier                                                                                                                                                                                                                                                   | measurement                                 | DONE — see packet RESULTS                                                                                                                                                                                                             |
| S1                | Resident serial server, Open Responses subset, no tools                                                                                                                                                                                                                      | the game (thin HTTP client)                 | Functional evidence passed, but not the literal full gate: client was 187 lines versus `<150`, and the `<150 ms` TTFT gate failed at 186 ms. Conformance was 6/6 in scope and cancellation measured 24 ms — docs/bench/2026-08-18-serve-s1-gates/ |
| S2                | Tool items (XML-parameter form from the template oracle), exact declared/allowed-tool enforcement, continuation rendering                                                                                                                                                    | OpenCode via stock `@ai-sdk/open-responses` | Provider gate: 10/10 requests checkpoint-hit (94–100% restored), 5/5 turns tool-called. `allowed_tools` subsequently landed. Production evidence: a 5 h overnight run — `docs/bench/2026-08-19-s2-agent-gate/` |
| S3                | Pre-opened (headless) reasoning support, DeepSeek V4 family backend, DFlash drafter integration. `encrypted_content` is **not** implemented.                                                                                                                                    | OpenCode, DS4 clients                       | Core cells 1–5 passed: warm snapshot hits, CLI byte identity including CJK/emoji, 91% reasoning replay restore, clean headless partition, fail-closed behavior. Live cells 6–9 still require rerun — docs/bench/2026-08-19-s3-ds4-gate/ |

## Remaining program

**F1 — Durable continuity: implemented for Qwen and DS4 (2026-09-23), GPU
validated (2026-09-24: a 1.51 GB 27B snapshot, larger than the write queue,
persisted at shutdown and restored after restart in 862 ms).** See
[Durable snapshots](#durable-snapshots-cross-restart-warmth) for the behavior
and flags. Since 2026-09-26 Qwen also publishes the latest continuation
boundary after 30 s idle, so a crash after an idle period keeps the session
(27B Q8, 66K: restored from disk after SIGKILL). A crash before the first
idle publication still loses what was only in RAM.

**F2 — Per-family publication policy (the one F1 implements).** Publication
cost is not uniform, and this decides the policy:

| model | KV per token | snapshot at 133 k |
| --- | ---: | ---: |
| DeepSeek V4 | 6.9 KB | 0.94 GB |
| Qwen3.6 35B A3B | 20.5 KB | 2.7 GB |
| Qwen3.8 27B | 93 KB | 12.4 GB |

DeepSeek V4 can afford DwarfStar-style periodic writes during
generation plus a shutdown flush. A dense 27B cannot: 12 GB per turn is
unwritable, so Qwen families get **publish on graceful shutdown and idle
only** until content-addressed delta chains exist (S0 F6 — consecutive
snapshots share nearly all their bytes). Both halves are implemented
(idle since 2026-09-26). The 12.4 GB row above overstates today's F16
cache: the 27B's 16 attention layers hold 64 KiB per token, so 133K is about
9 GB (4.5 GB measured at 66K).

**F3 — Honest behaviour when busy: implemented, live rerun pending.** Serve
executes one request at a time for single-flight backends. Without Lens,
the acceptor holds up to
`QWEN_SERVE_QUEUE_DEPTH` connections (default 8: the executing one plus those
waiting, run in arrival order); a connection beyond that depth, or any
connection with `QWEN_SERVE_QUEUE_DEPTH=1`, fails fast with
`503 Service Unavailable`, `Retry-After: 1`, and a `server_busy` envelope
instead of waiting silently in the listen backlog. Connections still queued at
shutdown receive the same busy response. The Lens/control acceptor keeps its
own execution gate. DeepSeek V4.1 and supported M5 GLM Fast/Half and Flash-Next serving
keep several requests in flight by default (see the continuous batching
sections below); queue depth still bounds active plus waiting connections.

**F4 — DeepSeek V4 tool support: implemented.** DS4 serve renders declared
tools with the 0731 chat template (`render_ds4.rs`, pinned against the
template's `tools_chat_one_round` case) and parses DSML tool calls into
Responses `function_call` items.

**F5 — Memory admission: implemented, live rerun pending.** Qwen requests are
priced before execution; a process-memory shortfall first evicts unpinned RAM
snapshots (keeping the one the request restores) and re-checks once. Every lane
maps a memory refusal by kind (`serve/transport_memory.rs`, 2026-10-07): memory
pressure is `503` `server_busy` / `memory_admission_denied`; a missing process
signal is `500` `memory_signal_unavailable`, an invalid working-set signal `500`
`memory_signal_invalid`, and an overflowing size `500` `memory_size_overflow`.
GLM and K2 session refusals follow the same table; geometry, poisoning and GPU
failures stay `500` `server_error`. A stream that already sent its headers
reports the same code in `response.failed`. Qwen and DS4 boundary
capture is memory-admitted and best-effort: denial or capture failure skips the
snapshot while the request continues. Both caches are byte-bounded; DS4 session
construction returns ownership on failure so residency remains recoverable.

**F6 — Concurrency / continuous batching.** The owner-loop contract is
family-neutral: bounded request admission, one decode round over ready members,
chunked prefill between rounds, nonblocking output, and isolated cancellation.
[DeepSeek V4.1](#deepseek-v41-continuous-batching) and supported
[M5 GLM Fast/Half](#glm-53-flash-continuous-batching) and
[M5 Flash-Next](#flash-next-continuous-batching) enable it by default.
Qwen/DS4 remain serial.

**F7 — Long-context performance stability.** Measured overnight
(2026-08-20, 27B Q8): decode fell 14.5 → 8.4 tok/s from 31 k → 133 k, and
restore grew to ~1.5 s. Resolved by the 2026-08-22 attention retune:
serve on 27B Q8 now decodes 14.0 tok/s at 66 k (engine 14.0; 12.2 at
128 k, 1.59x llama.cpp), with or without a drafter loaded (PERF-LOG
2026-09-26). Cold prefill (≈176 tok/s at 64 k) is now the long-session
cost; snapshot reuse is its lever.

Also open: selector `emit_completion` telemetry (k3 R1.4), and fresh execution
of S3 live cells 6–9 (LRU eviction, DS4 cancellation/heartbeat, DS4 TTFT @8k,
memory envelope). Engine optimization candidates live in `docs/PERF-ROADMAP.md`.

## Parked, with reasons

- **WebSocket transport / connection-local continuation.** Optional in
  the spec. On loopback, posting 133 k of history costs ~16–23 ms of
  tokenization and ~1 ms of bandwidth against a ~1.5 s restore and tens
  of seconds of generation. Its value is skipping that restore by
  holding session state on the connection, which requires the server to
  stay up between turns.
- **`previous_response_id` stored mode** — same reasoning.
- **`encrypted_content` opaque reasoning** — the S2 capture showed plain
  reasoning content already replays verbatim through the stock provider,
  so this is hardening, not a requirement.
- **CC (chat-completions) shim, items npm provider, `/responses/compact`,
  installers** — no consumer on this box.
- **`tool_choice` `required` / `none` / forced-function** — unused.

## Current behaviour

Start the server with:

```sh
qwen serve -m MODEL [--addr 127.0.0.1:8737] [--max-tokens N] \
  [--max-context-tokens N] [--snapshot-cache-mib auto|MIB] [--drafter GGUF] \
  [--snapshot-idle-ttl-secs 3600] [--snapshot-max-age-secs 86400] \
  [--snapshot-half-life-secs 600] [--durable-snapshot-dir PATH|off] \
  [--durable-snapshot-max-mib auto|MIB] [--durable-snapshot-min-tokens 1024] \
  [--durable-idle-publish-secs 30] [--durable-shutdown-secs 30] \
  [--lens-data-dir PATH] [--web-root web/dist]
# Qwen: without --max-context-tokens the admission ceiling is the smaller of the
# 262,144 hard default and the GGUF's declared context length; --drafter is
# accepted for ordinary dense and MoE targets. Optional speculation state is
# memory-admitted per request; failed admission falls back to serial decode.
# Native Flash-Next/GLM-5.3-Flash also accept --drafter, but always cold-prefill
# with matched_tokens=0 and no snapshot restore or publication. Sampled decode
# requires a DFlash2 selector. No-drafter serial/cache paths are unchanged.
# DeepSeek V4 additionally requires --max-context-tokens (startup-fixed forward budget)
# Muse Glimmer and Qwen3.8-Flash-Next require both --max-context-tokens and
# --max-tokens (resident session capacity is fixed at load); admitted capacity
# may extend through the model's declared context.
# K2 requires explicit --max-context-tokens (within checkpoint context) and
# --max-tokens. GLM-5.3-Flash requires both too (device memory admits the
# session at startup and names the capacity that fits). Muse and K2 keep no
# snapshots: --snapshot-cache-mib accepts only auto or 0, the expiry flags
# only their default or 0, and --snapshot-half-life-secs only its default.
```

**Durable diagnostic workbench.** `--lens-data-dir PATH` enables saved Lens history
on every serving family. Qualified ordinary House
Qwen3.6/3.8 deployments accept messages, typed assistant prefills and explicit
sampling; other deployments can read history without claiming native execution
support. `--web-root web/dist` independently serves the prebuilt Bun client;
Rust never invokes Bun. Supported passive heads offer plain original-forward
readouts; explicit registered fitted assets enable fitted heads and directions.
Scoped ordered interventions, retained source/full scores and whole-site before/after
pairs are recovered. Compatible saved diagnostics remain inspectable.
Ordinary `/v1/responses` remains available, sharing one execution reservation.
Accepted native jobs survive client disconnect; history reads never run inference.
See [Lens Workbench](LENS-WEB.md) for limits, overload, recovery and qualification.
This job directory is separate from reusable model snapshots.

**Snapshot cache policy (Qwen and DS4).** Both RAM caches share one policy
(`qwen_llm::snapshot_policy`), logged on the `serve limits:` line:

- **Budget.** `auto` (default) = min(25% of physical RAM, 50% of the Metal
  recommended working set left after the model loads), at least 1 GiB; an
  integer is MiB, taken verbatim (0 disables capture).
- **Eviction** when over budget removes the entry with the lowest
  `score * reusable_tokens / bytes`, where a hit adds 1 to a score that decays
  with `--snapshot-half-life-secs` (ties: older access). `0` is exact LRU.
- **Expiry.** Entries unused for `--snapshot-idle-ttl-secs` or older than
  `--snapshot-max-age-secs` are dropped (0 disables each), lazily on lookup and
  insert and from the idle admission loop, so memory is returned while idle.
- **Pins.** The request's transcript entry is pinned while its completed
  boundary is inserted; pinned bytes count against the budget, so a completed
  boundary that would need to evict it is skipped.
- **Memory pressure.** A capture denied for process-footprint headroom evicts
  by the same rank for the deficit and re-checks once. Metal-headroom denials
  are not retried: snapshots are CPU arenas, invisible to the Metal signal.
  Host-availability denials (free plus inactive file pages, a conservative
  figure) take the same eviction and re-check. On a host with no spare memory
  other processes can claim the released pages before the re-check, so the
  capture is still denied and the cache has shrunk; serving continues and live
  session reuse is unaffected. The denial warning logs `host_remaining_bytes`
  and `required_bytes` (PERF-LOG 2026-12-06 serve append entry).

### Conversation checkpoint ladder

GLM-5.3 Fast, DeepSeek V4.1 and Flash-Next retain checkpoints of long live
conversation extensions. The default-on ladder observes an existing committed
full chunk/call strictly before a long segment's endpoint; it never adds
execution splits. V4.1 accepts ready FullForward and exact shrinking-CED
states; provisional CED yields cannot publish snapshots. Its whole-request
planner finishes at the retained Ready ladder cut before continuing the body
and generation header.
Flash-Next uses its existing runtime snapshot identity. For GLM, exact
token-prefix keys and a separate `fast_trajectory_checkpoint_v1` namespace
(shared cut, workspace rows, operand precision and lineage) authorize restore.
This reproduces the captured live trajectory exactly; it does not relabel Fast's
partition-dependent arithmetic as a cold-canonical execution. The existing
canonical guards remain in place.

Up to five optional points per conversation family are thinned to preserve
spaced older history. The live tip and recent transcript/completed coverage
remain available. Flash-Next keeps its healthy completed tip in the resident
workspace and copies it into RAM on branch departure. The deepest pair also survives an older-message fork, so
returning to the deeper branch keeps its hot tip. Superseded turn-tip snapshots
are pruned where an older anchor
covers them; a budget too small for coverage preserves the legacy fallback.
Small shared-system snapshots keep their existing cache policy. A family is
identified by its first user turn because the stateless API has no conversation
id; this affects retention only, never restore compatibility. The auxiliary
ceiling is `QWEN_SERVE_CHECKPOINT_LADDER_MIB` (`auto`: 8192 MiB), also capped at
half the existing snapshot-cache budget. These are entries in that cache, not
additional memory entitlement. Expiry, process-memory admission, pinning and
pressure eviction still apply; denied copies leave the execution schedule
unchanged. Small extensions do not add interior copies (V4.1 uses the
scheduler's actual call width, including the rollback's 512-row calls). At least
4096 matching-prefix tokens separate optional retained points. V4.1 and
Flash-Next promote already captured turn tips as history advances, with no
second payload copy. Tip promotion/pruning runs after decode; `retention_ms`
reports that housekeeping separately, outside the first-token path. When a GLM request has no full command, it may instead
capture its committed endpoint after decode, outside the first-token path. This
keeps coverage advancing through many short appends; its separate
`ladder_tip_capture_ms` reports the remaining per-turn completion cost.
`QWEN_SERVE_CHECKPOINT_LADDER=0` (or a zero auxiliary budget) restores the
previous capture and lookup paths. Drafting paths continue to skip snapshot
publication and reuse.

### Idle residency (no-copy families)

Metal wires no-copy weights only while commands use them, and unwires them
about 2 s after the GPU goes idle (observed on macOS; not an API
guarantee). The next request then pays to re-wire every page it touches.
`--idle-residency-secs SECS` (or `QWEN_SERVE_IDLE_RESIDENCY_SECS`) keeps a
family's no-copy weights wired for that long after each request, using
ordinary keep-alive commands: 500 ms pulses that mark the weights used. It
is not a residency set.

- **Window.** It opens at the first activity: a successful warm-up or the
  first request that began GPU compute work (other families), so a pulse
  never faults in a cold model. It reopens when such a request finishes,
  even if its client aborted it after submission. A request is judged by
  the compute work it began: the backend snapshots the process's
  compute-encoder count when the request starts and compares it when the
  connection finishes. This is a proxy for submission; an encoder
  abandoned before its command buffer commits still counts. A server-side
  failure (5xx, including GPU and command-buffer faults, memory-admission
  refusals, and tool-output failures found after generation) closes the
  window at once, so no pulse follows a fault. These never open or renew
  it:
  - model lists, malformed or refused requests, and disconnects;
  - memory-admission refusals and session or runner allocation failures;
  - a cancellation before the first command;
  - the keep-alive pulses themselves (a snapshot left unmatched when the
    server goes idle is dropped before any pulse).

  Blit-only work does not count. `RUST_LOG=info,qwen_diag=debug` logs
  each finish (`finished compute_encoders=N window=renewed|unchanged|closed`);
  `scripts/reference/serve_residency_poll_check.py` checks polling, a
  refusal, a completed request and a client abort after submission
  against those lines.
  V4.1 continuous batching measures each synchronous scheduler quantum instead
  of overlapping HTTP requests. Its snapshot is consumed before the next
  quantum or a connection completion, so late completions cannot renew the
  window. Raw native failures close it even when client cancellation masks the
  HTTP error. Pulses still run only when the owner has no active connections.
- **Default and bounds.** Default 60 s, except V4.1 defaults to 0 (opt-in).
  An explicit flag wins over the environment, which wins over the family default;
  0 disables. V4.1's [measured idle benefit and expiry](bench/2026-10-30-v41-serve-controls/README.md)
  cover one frozen workload, not a global default-policy qualification.
- **Safety.**
  - Pulsing is suspended while the host reports memory pressure of
    warning or worse. It resumes on the next idle tick after the pressure
    clears, within the same window and with no cooldown, and an
    already-submitted pulse is not cancelled. A host that cannot report
    pressure counts as unpressured (logged once). This is suspension, not
    protection against re-pinning under oscillating pressure.
  - It stops for the server's lifetime on any pulse failure, including a
    pulse still running after 10 s.
  - The last pulse settles at shutdown.
  - A 1 GiB kill check recovered wired memory after SIGKILL between pulses
    and with a command in flight
    (`docs/bench/2026-10-05-residency-kill-check/`).
- **Eligible families.** Every family whose serve weights are no-copy GGUF
  windows: GLM-5.3-Flash, K2 Horizon, DeepSeek V4, DeepSeek V4.1, Muse Glimmer
  and Qwen3.8-Flash-Next. Ordinary Qwen is also eligible when its selected storage
  mode maps the GGUF weights. Each backend names its buffers (`retained_buffers()`).
  - Flash-Next's CPU-read PLE table stays in the page cache, outside the
    pulse.
  - V4.1's disk Engram likewise stays outside the pulse; only unique retained
    expert-bank and dense-weight GGUF buffers are named. Forward-owned,
    Metal-allocated F16 preweight caches are intentionally excluded, like other
    copied weights. Idle-window expiry stops GGUF pulsing; it does not free
    those model-owned caches or change their allocation policy.
- **Refused.** Ordinary Qwen with copied weights still refuses a nonzero
  value because its Metal allocations stay wired anyway. With mapped weights,
  the backend pulses the retained GGUF buffers through the same idle lifecycle.

### Durable snapshots (cross-restart warmth)

Qwen (3.5/3.6/3.8 dense and MoE) and DeepSeek V4 keep warm prefixes across
restarts in a disk tier under the RAM cache. DeepSeek V4.1 uses automatic
exact-prefix RAM snapshots and has no durable tier. Flash-Next, Muse Glimmer,
K2 and GLM-5.3-Flash also have no durable tier: an explicit
`--durable-snapshot-*` value is
refused at startup (`--durable-snapshot-dir off` is accepted), and the default
logs that the tier does not apply. Muse and K2 reuse their live session
instead of snapshots, so they refuse snapshot settings they cannot honour: a
positive `--snapshot-cache-mib`, a non-zero non-default
`--snapshot-idle-ttl-secs` or `--snapshot-max-age-secs`, and any
`--snapshot-half-life-secs` change (0 is LRU ranking, not off). The budget
accepts `auto` or 0, the expiries their default or 0, and the half-life
only its default. Values are judged, not flag presence: an explicit default
is accepted like omission.

- **Flags.** `--durable-snapshot-dir PATH|off` (default
  `~/.cache/qwen-llm/serve-checkpoints`; each family uses its own subdirectory
  `qwen/` or `deepseek_v4/`, and so its own budget). `--durable-snapshot-max-mib
  auto|MIB`: `auto` = min(64 GiB, 10% of that volume's free space), `0` disables.
  `--durable-snapshot-min-tokens 1024`: shorter prefixes are neither written nor
  looked up. The resolved plan is logged as a `serve durable:` line at startup.
- **Stores.** Qwen uses `DurableCheckpointStore` (QWENCKP v1 blobs) and DS4
  `DeepSeekV4CheckpointStore`: staged temp file, fsync, decode-verify, flock,
  hard-link publish, corrupt-blob self-heal, and LRU-by-mtime eviction to the
  byte budget (a disk hit touches mtime). Disk ranking is plain LRU, not the
  RAM frecency. Publishers serialize on `writer.lock`; each sizes its record
  exactly, then requires record + 2 GiB free on the volume, evicting its
  oldest blobs if other activity filled the disk and refusing (logged) before
  writing if that is not enough. A publication that may not evict (Qwen's
  ranked shutdown writes) is refused instead, for the volume reserve and the
  budget alike, under the writer lock. A valid record already at the final
  key has its directory fsync'd before it is reported as existing, so one
  left by a failed post-link sync is never acknowledged as durable. Lookups never wait more than ~100 ms on a
  publisher (a busy store is a logged miss), skip and keep records they cannot
  use (`unusable_skipped`), and each publish sweeps one other model's
  directory for staging files a crash left behind.
- **Identity.** Records are keyed by the model's strong content identity (the
  CLI's `checkpoint_identity`: full ordered GGUF hash, or Hugging Face sidecar
  SHA-256s, cached under the store's `identity/`). It resolves on a background
  thread over a second open of the loaded files (checked to be the same inodes
  and timestamps). **The first start on a model hashes every shard** (seconds for
  a 16 GB 27B; roughly a minute or more for ~97 GB DS4, disk-bound) unless
  sidecars exist; later starts hit the identity cache. Until it resolves the
  durable tier is inactive; `serve durable: ... tier active after N ms` marks the
  switch. DS4 sessions bind a process-local stand-in identity until then; RAM
  hits captured under it are re-attributed to the strong identity afterwards.
- **Writes** all happen on one background thread with a byte-bounded queue
  (a quarter of the RAM budget, clamped to 1–16 GiB); one snapshot larger than
  that goes alone when the queue is idle (long-context sessions); otherwise a
  snapshot that does not fit is dropped with a once-only warning, and the
  request path never waits on encoding or fsync. Entries leaving RAM are
  queued as soon as a capture or lookup releases them.
  - *Qwen* (dense snapshots are GBs). Nothing is written per request.
    - **Idle publication:** once no request has arrived for
      `--durable-idle-publish-secs` (default 30, 0 = off; any request, even a
      failed one, restarts the clock), the latest completed request's
      transcript boundary is written. DS4 has no idle publication (it writes
      as it captures) and refuses values other than the default and 0 while
      its tier is on.
      - The transcript boundary is what every later turn reuses. The
        completed boundary only extends when the next prompt re-renders the
        turn exactly, so after a restart just that turn's tokens re-prefill.
      - If the target left RAM, the ranked entries are tried best first and
        the first one not already on disk or in flight is written.
      - It happens once per idle period, only when the writer is empty, and
        only with memory headroom for the write's second copy (the staged
        decode check); otherwise it is deferred and logged.
      - Agent loops send requests seconds apart, so this is usually one
        write per human turn (1-9 GB each for long 27B sessions). A restart
        or crash after it keeps the session.
    - **Spill:** an entry is written when it leaves RAM through budget
      eviction or idle/age expiry, unless its record is known to be on disk
      (see below). It is queued only with memory headroom for its write's
      decode copy; otherwise it is dropped (`spill dropped
      reason=memory_headroom`) and its payload freed.
    - **Graceful shutdown** (SIGINT/SIGTERM): one shared budget,
      `--durable-shutdown-secs` (default 30; was 10).
      - Jobs already queued finish first, then the continuation target, then
        the other ranked entries, one write at a time.
      - A ranked write never evicts a record, the target's among them. The
        store refuses it under its writer lock, before staging, when it would
        fit only by eviction (store budget or volume free-space reserve), and
        it is logged as `no_room`.
      - Each write is logged as `serve durable: ... shutdown write
        role=target|ranked outcome=published|already_on_disk|failed|
        timed_out|no_room`. The summary reports `target=` and, checked
        again at the end, `target_on_disk=`.
      - A write already running is not cancelled at the deadline.
    - Writes are acknowledged by the writer before an entry is marked
      durable. Marking uses payload identity, so an equivalent replacement is
      never marked.
    - A write is skipped only when this process has validated the record:
      its own write was acknowledged, or it was promoted from disk. The
      record must also still be on disk as a regular file of the exact
      record size. Otherwise it is written, and the store itself validates
      or repairs any record already there.
    - A job already in flight is not queued again, matched by payload or by
      record name (length, mode, digest), even before the model identity
      resolves.
    - Memory:
      - Memory-pressure evictions are not spilled (that memory is needed
        now), and they skip entries also held by a write or restore in
        flight, because evicting those frees nothing.
      - Each queued write reserves one decoded copy (its snapshot size: the
        staged decode check, or validation of a record already at its key,
        in any integrity mode) from enqueue until the writer acknowledges
        it. Request admission (prefill and decode), snapshot capture,
        promotion, spills and idle publication all count it; spills and
        idle publication also require headroom for their own copy. While the
        copy is resident the memory signals count it too, which errs toward
        refusing.
    - Measured on 27B Q8 at 66K:
      - The idle write of the 66,110-token transcript boundary took 5.5 s,
        2.1 s of it for the staged decode check.
      - After SIGKILL, the restart restored it from disk and prefilled 152
        tokens: 13.0 s wall vs 381 s cold.
      - A later SIGTERM, in 11.9 s, wrote the new target and one ranked
        entry and reported the disk-promoted entry as `already_on_disk`
        (`target_on_disk=true persisted=3`).
      - Sessions above ~100K are not yet measured.
  - *DS4* (small snapshots): every captured prompt/completed boundary is written
    behind as it is captured; shutdown waits up to `--durable-shutdown-secs`
    for the queue.
- **Reads.** Before the RAM lookup, a disk record strictly longer than the best
  RAM match is looked up (longest first; each candidate is gated by the strict
  RAM budget and the capture memory admission before it is read), decoded, and
  promoted into the RAM cache; the request then restores it like any RAM hit.
  Restored tokens count in `matched_tokens`/`cached_tokens` and `restore_ms`, and
  the `serve phases:` line reports `restore_source=ram|disk|none`.

The listener rejects every resolved non-loopback address and is bound before
the model loads, so an unresolvable or busy address fails startup immediately;
connections that arrive during the load wait in the backlog and are answered
once the accept loop starts. Request bodies are
limited to 16 MiB. The whole request read has a 30 s absolute deadline; the
socket read timeout is 35 s so it cannot preempt that mapping, and writes have a
30 s timeout. Accepted connections set `TCP_NODELAY`: every SSE event is a small
flushed write, and Nagle plus delayed ACKs could otherwise hold tokens for tens
of milliseconds on a real network such as a laptop agent reaching the M5 over a
LAN. A platform refusal of the option is non-fatal and logged at debug level.
For an optional trace,
prepare a private directory rather than using a predictable shared `/tmp` name:

```sh
trace_dir="${XDG_CACHE_HOME:-$HOME/.cache}/qwen-llm/traces"
install -d -m 700 "$trace_dir"
qwen serve -m MODEL --trace-sse "$trace_dir/serve-$(date +%Y%m%d-%H%M%S).jsonl"
```

- **Residency:** model loads once; the process is the warm tier. S0's F2
  finding makes this the TTFT mechanism (per-process paging floor is
  5–8 s on A3B even with checkpoint hits; `load_ms` does not cover
  first-touch). Warm prefixes survive a restart through the
  [durable tier](#durable-snapshots-cross-restart-warmth) for Qwen and DS4
  (closing k3 review, D3); the process remains the fastest tier. The finite
  default Qwen context ceiling is 262,144 tokens; an omitted limit sizes each
  request to need without making the ceiling unbounded. Muse keeps one fixed
  resident session and resets it between requests by default; its separate
  live-prefix opt-in reports reused tokens without snapshot restores.
  Its synthesized system prompt is stamped with the current
  UTC date for each request; when callers provide `instructions` or a system
  item, that explicit system text owns any date policy instead.
- **Speculative decode (`--drafter`):** opt-in on `qwen run` and `qwen serve`
  for ordinary Qwen dense/MoE, Qwen3.8-Flash-Next, and GLM-5.3-Flash.
  Native Flash-Next/GLM-Flash sampled decoding requires a DFlash2 selector;
  native heads without a selector are greedy-only. Ordinary Qwen retains its
  deterministic-proposal sampling path too. Muse Glimmer, full GLM, and other
  families remain unsupported.
  Native Flash-Next/GLM-Flash use packed target verification, family-specific
  rollback, and scalar replay of retained inputs when needed. Packed arithmetic
  is not a promise of bit-identical serial output, even for greedy decoding.
  These native paths make no acceleration claim until measured against the
  corresponding no-drafter path.
  Native drafter serving cold-prefills every request, reports
  `matched_tokens=0` (zero cached input tokens), and neither restores nor
  publishes snapshots: target-only snapshots do not contain the drafter's
  conditioning features. Reusing healthy workspace storage is not prefix reuse.
  Omitting `--drafter` preserves each family's existing serial/cache behavior.
- **Ordinary Qwen speculation and backoff:** a request
  speculates after a cold prefill or when a restored RAM-cache entry carries a
  compatible target-hidden capture tail. Missing or malformed tails fall back
  to serial decode while refreshing the tail for the next turn. Greedy requests
  use target-verified accept-prefix;
  sampled DFlash2 requests sample the selector's sparse top-16 distribution
  and use maximal coupling against the packed target distribution. The packed
  forward is numerically close to, but not bit-identical with, serial
  token-major arithmetic. The per-request
  `serve phases:` line reports `decode_path=dflash|serial`, with a
  `serve dflash:` line carrying acceptance and backoff counters.
  Greedy repeated exact-prompt requests also reuse one bounded completion as
  target-verified proposals, saving drafter work. This is on by default;
  `QWEN_DFLASH_PREFIX_REPLAY=0` restores the previous path. Sampled requests
  never use completion replay. The ordinary-Qwen backend retains at most 4096
  tokens and reserves 53 KiB for history, clone and replacement; pressure drops
  this optional cache before prefix snapshots or request refusal. Prefix
  snapshots continue to cover prefill. See the
  [charged serving packet](bench/2026-11-08-knob-finish/replay.md).
  `QWEN_DFLASH_OFF_CTX=<tokens>` overrides the default 16,384-token hard stop
  for explicit long-context canaries. Above the default boundary, admission
  backs off on low acceptance or dense exact fallback and prices recovery probes
  conservatively; the override is not a default-on long-context promotion.
  DFlash starts only after the required full-prompt or trailing SWA window has
  been captured and the target sequence is at prompt length. The old 25-token performance run is
  retracted: its short-prompt serial-tail path did not seed prompt hiddens, so it
  cannot support a DFlash performance or output-equivalence claim. The corrected
  path has since passed scoped GPU validation: release 27B prefill and
  packed-verify gates passed (24-token final-logit cosine 1.0, minimum hidden
  cosine 0.999998, and packed verify 16/16 argmax with minimum cosine 1.0), and a
  live cold 19-token Qwen3.8-27B Q8_0 + DFlash2 Q8_0 request logged
  `decode_path=dflash` and matched serial output (`orange`, EOS after two
  generated tokens). This is correctness evidence for that cell, not a revived
  performance claim or blanket output-equivalence claim. Optional DFlash
  admission prices prompt capture, drafter session, verify scratch, and
  layer-major scratch; allocation, capture, or seeding failure restarts or falls
  back to serial generation rather than rejecting an otherwise viable request.
- **Determinism scope (F7):** no serve surface promises temp-0 byte
  identity across differing checkpoint-restore topologies; transcripts
  are byte-deterministic conditional on restore partitioning.
- **Stats contracts (frozen):** the stderr `qwen_diag` line carries
  `version=serve_stats_v1`; the `x_qwen` response echo's field names
  `matched_tokens`, `restore_ms`, `prompt_tokens` are frozen;
  `usage.input_tokens_details.cached_tokens` reports tokens restored
  from checkpoints.
- **Serial generation, fail-fast admission.** `std::net`, one request in
  flight (DeepSeek V4.1 opt-in exception: `QWEN_SERVE_V41_MAX_ACTIVE`, see
  [continuous batching](#deepseek-v41-continuous-batching)); the acceptor
  rejects connections beyond its queue immediately with `503` and
  `Retry-After: 1`. HTTP/1.1 with
  `Connection: close`; hand-rolled request parse (loopback threat model;
  request bodies are `Content-Length` JSON).
- **Implemented families: Qwen3.5/3.6/3.8, Qwen3.8-Flash-Next, DeepSeek V4,
  Muse Glimmer, and K2 Horizon raw/native-format chat and tools. DeepSeek V4.1
  has its own text-generation backend and automatic exact-prefix RAM snapshots.
  DS4 runs its own session and snapshot stack
  (`serve/backend_ds4.rs`) with a startup-fixed forward budget and a
  serve-owned snapshot cache (`serve/snapshot_cache.rs`; DS4 has no
  engine-side RAM prefix cache). Flash-Next (`serve/backend_qwen4exp.rs`, since 2026-09-17) holds
  one text-session workspace sized at load: the Qwen3.8 contract (effort levels,
  thinking, tools).
  Absent sampling fields take the release `generation_config.json` (temperature
  1.0, top-p 0.95, top-k 20, min-p 0; a fresh seed) at every effort, `no_thinking`
  included, and are echoed (see the wire subset's sampling defaults).
  Without a drafter, a healthy resident workspace continues when the prompt
  extends its entire consumed token key; the final sampled, unforwarded token
  is excluded from that key. Other requests use immutable exact-prefix RAM
  checkpoints or reset and cold-prefill. Completed state is copied on branch
  departure, and failures/aborts return a reset workspace. State-only cache hits
  require a strictly shorter prefix; an exact hit must carry its own endpoint
  logits. `QWEN_SERVE_FN_TURNS=0` restores the prior lifecycle and captures.
  A raw state snapshot holds only state later tokens
  read — 36 GDN conv+delta states, PLE conv and n-gram history, and per QSA
  layer its pending index-key block, `n/4` compressed index keys, and `n` F16
  K/V rows: `118,063,104 + 24,576·n + 3,072·⌊n/4⌋` bytes (≈113 MiB + 24.75
  KiB/token; ≈0.95 GB at 32K). `--snapshot-cache-mib` configures the Qwen,
  Flash-Next, DS4 and GLM-5.3-Flash caches (default `auto`; see the cache
  policy above). DeepSeek V4.1 uses automatic exact-prefix RAM snapshots with no
  durable tier. Muse
  reuses its one live session's longest common token prefix by default (no
  snapshots; `QWEN_MUSE_PREFIX_REUSE=0` disables).
  K2 keeps one live session and reuses its longest common token prefix (see
  [K2 Horizon Raw Profile](#k2-horizon-raw-profile)); it ignores the snapshot
  budget and has no drafter. Its supported chat format separates
  reasoning and final answers without inheriting another family's parser.
- **Stdout is never written.** All diagnostics via the existing stderr
  tracing surface; per-request `qwen_diag` stats line retained and
  extended with `matched_tokens` and `restore_ms` (the S2/S3 gates are
  defined on this log, never on "the session completed").
- **Opt-in asynchronous SSE trace:** `--trace-sse PATH` appends one JSON object per line
  for each `/v1/responses` request, plus each streamed response's heartbeat,
  event (including its exact JSON `data` payload), and terminal `[DONE]` marker.
  Every record has a `trace_request_id`, allocated before JSON decoding and shared
  by that request's records; it is separate from the response's protocol ID.
  It is disabled by default and may contain prompts, tool definitions, and
  generated text. The file is opened append-only with `O_NOFOLLOW|O_CLOEXEC`,
  using nonblocking open so a FIFO cannot hang startup; it must be a regular file
  owned by the current user and is forced to mode 0600.
  One background writer serves all request subscribers. Its queue holds at most
  eight records (not a byte budget); a full queue or writer failure disables
  tracing for all subscribers rather than blocking serving. Records retain their
  per-request order; records from different requests may interleave. Trace loss
  does not alter response bytes, and this optional log is not durable job history.
  Shutdown gives the writer 250 ms to drain, then detaches it so a stalled
  filesystem cannot hold process exit; queued trace events may be lost in that
  case.

## HTTP Ownership And Admission

Serving still admits one ordinary HTTP connection at a time, except DeepSeek
V4.1 with `QWEN_SERVE_V41_MAX_ACTIVE` above 1 (below and
[continuous batching](#deepseek-v41-continuous-batching)). A CPU worker owns
request reading, family-profile parsing/rendering, output partitioning and response
writing. GLM-5.3 Flash and DeepSeek V4.1 also tokenize the rendered full prompt
there with the same checked encoder; `QWEN_SERVE_WORKER_TOKENIZE=0` restores
owner-side tokenization. The resident backend remains on its original owner
thread, including K2's borrowed model/session. There is no additional service,
worker-pool option or multi-request queue. Busy connections still receive a
pre-header 503; readiness does not reopen until generation and response cleanup
have both finished.

The prepared request and prompt are shared without deep copies. Generated bytes
cross a two-slot channel in chunks of at most 4096 bytes. Backpressure waits are
cancellation-aware, not scheduling-dependent immediate refusals. Each original
piece is acknowledged only after downstream processing completes, so the owner
cannot overlap its next model step with processing that piece. Nonstream collection
preserves its original per-piece allocation/grouping. Streaming deltas may be
split differently; concatenated text, UTF-8, reasoning/tools, usage and terminal
semantics are preserved. Exact delta boundaries are not a compatibility promise.

The incremental CPU allowance is the worker's configured 2 MiB stack plus 32 KiB
for channel/producer/consumer chunks and metadata. This is conservative, not a
total request/output memory budget or pre-spawn admission: the worker, parsed
request and channels already exist when generation admission runs. Existing
whole-response collection and record-count-only tracing retain their limitations.
Qwen includes the allowance alongside durable reservations in initial admission,
optional-tail fallback and snapshot-eviction retry. Muse and Flash-Next check CPU
headroom before binding resident runners. K2 also includes it in combined admission
when allocating a fresh/replacement session. DS4 checks before and after fresh
session construction, restoring residency on a returned post-construction refusal;
this does not price or qualify the construction peak. A reported zero process
budget retains the runtime's omitted-budget convention, not proof of headroom.

A backend that keeps several requests in flight (`GenerationBackend::max_active`
above 1; today only V4.1 when opted in) gets a separate owner loop on the plain
acceptor; every other backend keeps the loop above unchanged. It holds up to
`max_active` connections, polls each without blocking, hands prepared requests
to the backend's scheduler (`submit`) and advances them in bounded `pump`
quanta, admitting at most one waiting connection per pass in arrival order.
Its piece channel is eight chunks deep and is never acknowledged per piece:
the owner queues output and sends without waiting, and a request whose client
has not drained earlier output is parked by its scheduler instead of blocking
the others. The worker's reserve prices the deeper channel plus one queued
piece. The owner parks for at most the 10 ms transport poll when nothing can
progress; workers wake it when they submit a request or drain output. On
shutdown every submitted request completes before workers are stopped
(started ones abort, unstarted ones get `503 server_busy`), queued
connections get the busy response, and each admitted connection still
produces exactly one completion.

Worker exit signals cancellation independently of activity accounting. Owner work
retains activity until it unwinds, and each handled connection produces exactly
one completion callback. CPU preparation and response writing inhibit idle
publication. Stop/error paths wake socket and channel waits and join the HTTP
worker; after acceptance stops and activity settles, the owner runs the backend's
existing bounded shutdown. Synchronous generation observes process signals at its
cooperative checkpoints, including bridge waits. This does not imply preemption of
an in-flight Metal command. The optional trace writer retains its separate 250 ms
detach-on-stall policy.

The bridge has CPU protocol, ownership, cancellation and admission-policy coverage.
An isolated CPU subprocess also verifies real SIGTERM during observed bridge
backpressure while the client stays connected and unread: generation aborts,
one completion callback runs, workers settle, and the listener closes before
backend shutdown. The fixture checks the termination error and exits through the
test harness; it does not qualify the production CLI's signal-derived exit code.
Live Metal pressure, performance, cache continuity and model-backed signal/durable
shutdown remain pending. This earlier ordinary-bridge milestone does not establish
Lens qualification. The subsequent [durable baseline slice](LENS-WEB.md) adds
concurrent history/native routes and the capability-gated Bun browser client.

## DeepSeek V4.1 continuous batching

On by default. `QWEN_SERVE_V41_MAX_ACTIVE=N` (positive, read at startup;
default 4) keeps up to N V4.1 requests in flight on the model owner, and
`QWEN_SERVE_V41_LIVE_STATES` (default 4) keeps that many idle conversations
resident. With `QWEN_SERVE_V41_MAX_ACTIVE=1` there is no scheduler and serving
is exactly the serial path above: same outputs, stats and tests. With N > 1
(`serve/backend_v41/scheduler.rs`) the server first runs one plain and one
batched throwaway decode step at startup, so the batched kernels' pipelines
(about 9 s to compile on M5 Ultra) are ready before the first request:

- **Scheduling.** Each owner pass reaps requests whose client or the server
  stopped, delivers queued output to parked clients, starts at most one waiting
  request (arrival order), then runs either one prefill call for the oldest
  prefilling request or one decode step over every unparked decoding request,
  sharing service time while both wait. Every decoding request advances one token per
  `Forward::step_batch` call (plain `step`, with the request's own
  cancellation, when only one decodes). Requests run the serial phases
  unchanged (tokenize, cuts, admission, live/snapshot/cold take, prefill,
  the `decode_serial` token lifecycle via a per-token cursor, phases, commit
  only after success). Connections beyond N wait in the
  `QWEN_SERVE_QUEUE_DEPTH` queue, which still bounds active plus waiting.
- **Prefill under load.** `QWEN_SERVE_V41_PREFILL_FAIR` defaults on. Keep
  serial's `V41_PREFILL_ROWS` ceiling (4096), cold and large-live CED planning,
  mandatory checkpoint cuts and short-append header folding while other
  requests decode. One native call remains nonpreemptible. After a mixed-load
  prefill quantum, runnable decoders receive a service-time budget measured
  against the prefill's elapsed time. `QWEN_SERVE_V41_DECODE_PERCENT` sets the
  decode target (default 10%, integer 1..=90); at target `p`, a prefill costing
  `t` earns `t * p / (100-p)` of decode service, capped at one second. Decode
  steps run until that budget is spent, then prefill resumes. Single-kind
  service earns no credit. This is a throughput/latency balance, not a token
  deadline or preemption guarantee. `QWEN_SERVE_V41_PREFILL_FAIR=0` restores
  the previous alternation of one decode step with a 512-row loaded Full
  call, including its CED-start restriction and prefill partition.
- **Layer-sliced prefill (opt-in).** `QWEN_SERVE_V41_LAYER_SLICE_MS` stays
  **0** pending the append-I/O lane: the sustained three-agent A/B did not
  move the worst serve gap consistently, and the remaining multi-second stalls
  look like append I/O. Opt in with **200** and
  `QWEN_SERVE_V41_LAYER_SLICE_MIN_MS` (default 500, minimum predicted original
  append wall); appends above the threshold are split at layer boundaries and
  runnable decoders service the peers between slices. `=0` is the exact
  rollback to the incumbent native calls and decode-percentage policy.
- **Arithmetic.** `step_batch` runs each layer's dense projections once over
  all sequences: the FFN shared expert, the q_a/kv rank pair, q_b, output_a
  and output_b, the Engram projections and the head (skinny Q5_K/Q8_0
  kernels: F32 rounding differs from `step`). The router and routed experts
  also run once over all sequences, bitwise per sequence.
  `QWEN_V41_BATCH_SHARED=0` with `QWEN_V41_BATCH_ATTN=0`,
  `QWEN_V41_BATCH_HEAD=0` and `QWEN_V41_BATCH_ENGRAM=0` restores bitwise
  per-sequence steps. Under the scheduling rollback a prompt
  prefilled under load is split into different calls than it would be alone,
  which can change its rounding and therefore the generated text at
  temperature 0; its stats report `prefill_loaded_calls > 0`. Determinism is
  therefore conditional on batch composition and prefill partition, as F7
  already conditions it on restore partitioning.
- **Causal waves.** On measured M5 layouts a batched decode step of two or
  three sequences encodes each layer as resource-dependency waves instead of
  per-sequence encoder cuts; kernels, dispatch arithmetic and values are
  unchanged. `QWEN_V41_BATCH_CAUSAL_EXECUTOR=0` restores native cuts, and
  `QWEN_V41_BATCH_CAUSAL_MIN_WIDTH=3` restores the width-3-only gate. Width 4
  keeps the native path.
- **Failure isolation.** A batched step never receives a request's
  cancellation flag, only the process-shutdown flag; each request's own
  disconnect or cancellation is checked between steps and drops that request
  alone. Members are checked first (ready, below capacity); an unready member
  steps alone and fails alone. A batch the engine refuses before touching any
  state (for example its scratch admission) falls back to per-request steps.
  A batch that fails after it started has poisoned every member, so every
  member fails with a 500 naming the batched step; no poisoned state is kept.
- **Slow clients.** Output is queued and delivered without waiting (no
  per-piece acknowledgement). A request whose client has not drained its
  earlier output leaves the batch (parked) until it catches up and is aborted
  after 30 s, the socket write timeout. Others keep decoding.
- **Memory.** Each request is admitted as in the serial path, against current
  memory signals that include the other requests' resident states, and its
  caller reserve is increased by the reserves of requests already in flight.
  The engine admits each batch's scratch before touching any state. A
  prefill call's scratch is admitted for its actual rows, up to the normal
  4096-row ceiling (512 under rollback). Optional CED may decline before
  mutation and retain Full. N live states plus idle ones (below) must fit: pair N with
  `--max-context-tokens` and the snapshot budget accordingly; refusal is the
  usual typed 503.
- **Idle live sessions.** `QWEN_SERVE_V41_LIVE_STATES` (default 4; 1 is the
  single live session) keeps up to that many idle states for exact-prefix reuse,
  least recently used released first; `QWEN_SERVE_V41_LIVE_STATE_MIB`
  optionally caps their estimated bytes. A request takes the compatible idle
  state with the longest exact prefix; in-flight states are never pooled;
  only ready Full or exact CED states of successful requests are kept. Memory
  relief releases snapshots first, then idle states the admitting request
  could not take. With one state, relief stays snapshots-only as before.
- **Stats.** With N > 1, `x_qwen.phases.batch` adds `max_active`, `queue_ms`
  (owner submission to start), `parked_ms`, `stepped_transitions`,
  `width_max`, `width_mean`, `batched_transitions` (steps shared with at least
  one other request), `prefill_loaded_rows` and `prefill_loaded_calls`.
  `prefill_fair` and `decode_percent` identify the service policy (the latter
  is null under rollback). `prefill_loaded_calls` counts reduced calls, so
  fair prefilling reports zero even while decode work is interleaved.
  `transition_ms` counts each shared step's wall time; `prefill_ms` and
  `decode_ms` are wall clock and include other requests' interleaved work.
  Existing fields are unchanged.

Historical measurements below use the October 28 scheduler and smaller
roots. The November 8 concurrency standing and subsequent policy measurements
are in [PERF-LOG](PERF-LOG.md).

Measured (M5 Ultra, GSQ IQ2_XS, snapshots off, greedy, 2026-10-28): three
concurrent requests (two 320-token, one 200-token streamed, short prompts)
took 16.27/16.29 s serially and 13.81/13.70 s with N = 3 (1.18-1.19x), every
output byte-identical to the serial arm, mean batch width 2.98. Earlier, with
only the shared expert batched, the same workload took 16.1 s serially, 15.9 s
with N = 3 and `QWEN_V41_BATCH_SHARED=0`, and 14.9 s with N = 3 (1.08x; a
three-wide step was 39.7 ms against 14.7 ms per serial token, 1.11x decode). Mean completion latency rose from 11.0 s (5.9/11.0/16.1) to 14.8 s:
all three were admitted at once and decoded together (mean width 2.98)
instead of the later two waiting for their predecessors.
All outputs were byte-identical to the serial arm, including a 2.2K-token prompt
prefilled in seven 512-row calls under load; that prompt's prefill took 4.9 s
against 3.9 s in one call, so a mix with long prompts gained little (17.7 s
against 18.2 s). A client that disconnected mid-stream was dropped alone; the
other two requests finished.

Multi-turn agents (same machine, snapshots on, 2026-10-28): three agents ran
three turns each concurrently (greedy, 128 output tokens per turn, each later
turn resending the conversation plus a ~1K-token tool-style message), on a
freshly started server with no client warm-up. With the defaults (four in
flight, four live sessions) the arms took 21.56/21.57 s; with one of each,
26.89/26.94 s (1.25x). Later turns reused each agent's live session
(~1,020 new tokens prefilled in 512-row calls under load) instead of restoring
the snapshot at the generation-header cut (~1,150 tokens). Repeat arms were
byte-identical, but the batched transcripts differ from the serial ones: under
load, batched rounding and the 512-row prefill partition change greedy
continuations. Before the startup warm-up, the first batched requests of a
process waited ~9 s for pipeline compilation; the warm-up took 0.8-6.8 s
before listening.

Limits: one owner thread; no preemption of a running prefill call; a
waiting request is admitted only when fewer than N are active; no survivor
recovery after a post-start batch failure.

## Flash-Next continuous batching

On M5, `QWEN_SERVE_FN_MAX_ACTIVE` defaults to **4**. **`=1` restores the
original serial owner and single live session.** M4 and DFlash remain serial.
`QWEN_SERVE_FN_LIVE_STATES` (default 4, range 1..=4) bounds idle causal states;
active requests are never evicted. The longest compatible exact live prefix
wins, otherwise the existing checkpoint ladder supplies a restore. Under memory
pressure, optional snapshots are released before unused idle states; active
states retain their normal admission and prefill geometry. Refusals are typed
503s.

The common owner driver handles admission, slow-client parking, cancellation,
peer failures and exactly-once completion. Prefill yields at its original native
command boundaries, preserving header/transcript cuts and frontier geometry.
It keeps its normal admitted row capacity under load. After a mixed-load prefill
command, decoding earns measured service credit at
`QWEN_SERVE_FN_DECODE_PERCENT` (default 10, range 1..=90); commands remain
nonpreemptible. No fixed 512-row reblocking is introduced.

**Layer-sliced prefill.** `QWEN_SERVE_FN_LAYER_SLICE_MS` defaults to **200**:
an append whose predicted original prefill wall exceeds
`QWEN_SERVE_FN_LAYER_SLICE_MIN_MS` (default 500) is split at layer boundaries
with the original row partition, and one ready-peer decode round runs between
slices. Smaller appends, scalar frontier tails and models too shallow to cut
(under 16 layers) keep the native command and decode-credit path. The slice
boundaries follow the model's layer count (Flash-Next 48, Qwen4 40) and the
predicted wall is the model's own measured packed-command cost: 225 ms + 0.42
ms/row for Flash-Next and 122 ms + 0.60 ms/row for Qwen4 (see
[the Qwen4 price](bench/2026-12-05-qwen4-layer-slice-price.md)). Slicing only
changes scheduling, never outputs.
`QWEN_SERVE_FN_LAYER_SLICE_MS=0` is the exact rollback to the incumbent
commands and decode-percentage policy; `QWEN_SERVE_FN_LAYER_SLICE_MIN_MS=0`
slices every eligible appended request. Cancellation between slices discards
the partial session and keeps snapshots/checkpoints consistent.

`QWEN_SERVE_FN_NATIVE_BATCH=0` keeps the fair owner while using ordinary
member forwards. The native path shares HC, exact Q6 projections and the Q6 head;
GDN/QSA causal state and routed experts remain private. Startup warms an
independent step before listening. Unsupported heads or scratch admission keep
the ordinary group seam.

`x_qwen.phases.batch` reports logical scheduler widths and fair-prefill service.
`decode_impl` distinguishes ordinary member forwards from native shared work.
Width greater than one alone does not establish that GPU work was shared.
The M5 qualification measured 1.10x aggregate throughput with per-agent p95
TTFT falling from 55.4/43.8/15.4 to 14.6/2.9/4.3 seconds; all 14 response
bodies were identical. See [PERF-LOG](PERF-LOG.md) for the protocol and checks.

## GLM-5.3-Flash continuous batching

On supported M5 devices and the qualified Fast/Half weight geometry,
`QWEN_SERVE_GLM_MAX_ACTIVE` defaults to **4**. **`=1` restores the original
serial owner path and single live session.** `QWEN_SERVE_GLM_LIVE_STATES`
(default 4) bounds idle conversations retained for exact-prefix reuse. Both
startup limits accept 1..=4. M4, unsupported layouts, F32 startup precision
and DFlash serving keep the serial path. Startup warms one batched and one
plain throwaway decode before accepting requests.

- **Scheduling.** One owner thread admits at most one waiting request per
  pass. Ready requests decode together. `QWEN_SERVE_GLM_PREFILL_FAIR` defaults
  on: retain each request's admitted normal prefill geometry (normally 2048
  rows), including its mandatory cuts, while other requests decode. After a
  mixed-load prefill call costing `t`, decoders earn `t * p / (100-p)` of
  measured service, capped at one second. `QWEN_SERVE_GLM_DECODE_PERCENT`
  selects `p` (default 10, integer 1..=90). Single-kind service earns no
  credit. Calls remain nonpreemptible; larger quanta improve throughput and
  can increase streaming gaps. `QWEN_SERVE_GLM_PREFILL_FAIR=0` restores
  512-row calls alternating with one decode round. Members of a multi-member
  decode step are sampled on persistent worker threads
  (`QWEN_SERVE_GLM_SAMPLE_WORKERS`, default `max_active - 1`; `0` restores
  owner-serial sampling). Tokens, RNG streams, errors and publication order
  are unchanged. A client
  whose earlier output has not drained is parked outside decode batches;
  after 30 seconds without draining it is aborted alone. Queue depth still
  bounds active plus waiting connections.
- **Layer-sliced prefill.** `QWEN_SERVE_GLM_LAYER_SLICE_MS` defaults to
  **200**: an append whose predicted original prefill wall exceeds
  `QWEN_SERVE_GLM_LAYER_SLICE_MIN_MS` (default 500) is split at layer
  boundaries with the original row partition, and one ready-peer decode round
  runs between slices. Smaller appends keep the whole-row-chunk path.
  `QWEN_SERVE_GLM_LAYER_SLICE_MS=0` is the exact rollback to whole-row chunks
  and the original decode-percentage policy;
  `QWEN_SERVE_GLM_LAYER_SLICE_MIN_MS=0` slices every appended request.
- **Arithmetic and state.** Batched dense Q6/Q8 projections use few-row MMA
  with F32 dequantized weights and activations; summation differs from plain
  decode. Routed experts retain the native F32 token-grid arithmetic.
  `QWEN_GLM53_BATCH_PROJECTIONS` defaults on for qualified Q6 output tiles,
  cooperative F32 router members and packed MLA views. It preserves the
  per-output arithmetic and removes redundant projections/copies;
  `=0` restores the previous projection/copy policies.
  `QWEN_GLM53_BATCH_SELECTION=0` restores per-member sparse selection;
  `QWEN_GLM53_BATCH_KDA=0` restores per-member KDA dispatches. These controls
  reuse admitted scratch and keep each session's persistent state separate.
  Set all three to zero to compare against the preceding batch implementation.
  `QWEN_GLM53_BATCH_EXPERT_ROWS` defaults on for the qualified batched
  IQ2_S gate/up and IQ3_S down geometries. Four output channels share each
  activation-fragment load, retaining the per-channel F32 FMA chain and
  route rejection. `=0` restores the original token-grid kernels. Ordinary
  one-member decode and Exact/F32 mode routing remain unchanged. Every
  sequence owns its KDA/conv state, MLA cache, pending indexer ring and sparse
  selection. One-member rounds are ordinary `forward`. Exact and F32 members
  take individual steps. Greedy text may differ at near ties; determinism
  depends on batch membership and the loaded prefill partition.
- **Cache and memory.** Existing checkpoint cuts, admission, namespaces and
  canonical/trajectory distinctions remain. The default keeps normal chunk
  geometry; scheduling rollback can change Fast rounding and canonical
  eligibility by subdividing those chunks. The
  longest compatible idle exact prefix wins; in-flight sessions are never
  pooled. Snapshot relief precedes releasing unused idle sessions before a
  pressure refusal. All states and the small batch logits workspace are
  admitted normally; no expanded weight cache is created. Match context and
  snapshot budgets to the active plus idle state limits.
- **Failure isolation.** Cancellation is checked outside the shared GPU
  step. An invalid/unready member steps alone. A batch declined before state
  mutation falls back to individual steps; a started batch failure fails all
  affected members, retaining no poisoned session. Other requests continue.
  Shutdown aborts active requests and returns the existing busy envelope for
  requests that never started.
- **Stats.** `x_qwen.phases.batch` reports active limit, queue/park time,
  maximum and mean step width, batched transitions, loaded-prefill calls,
  the prefill ceiling, fair policy and decode service target.
  Shared step time is the per-sequence interval, not divided by batch width.
  The usual usage and cached-token counts retain their meaning.

## K2 Horizon Raw Profile

K2 dense 7B supports completion-style raw text on `POST /v1/responses`, not a
new `/v1/completions` endpoint. Choose an unused loopback address:

A checkpoint with supported markers, stops, and template also supports [HTTP chat](#k2-horizon-native-chat-format)
and local `qwen run --user/--messages`. Raw strings never opt into templating:
their EOS-only stop set and literal output contract below are unchanged.

```sh
qwen serve -m "$QWEN_MODEL_SEARCH_PATH/K2-Horizon-7B-Q8_0.gguf" \
  --addr 127.0.0.1:8795 --max-context-tokens 256 --max-tokens 8
```

Both limits must be explicit for resident memory planning and the response default.
Capacity must be positive and fit the checkpoint's declared context and actual
device/memory admission; the default output limit is 1..=capacity. There is no
K2-specific 256-forward/response or 7168-context cap. Drafters fail startup;
a snapshot budget is ignored with a stderr note. K2 config, runtime storage plan, native
tokenizer, and EOS metadata are checked before listener binding or Metal setup.
The normal production lease and memory gate apply; listener binding still
precedes weight loading so busy addresses fail cheaply.

```json
{
  "model": "K2-Horizon-7B-Q8_0",
  "input": "The capital of France is",
  "max_output_tokens": 8,
  "stream": false
}
```

The model ID is the filename stem, as returned by `GET /v1/models`. Input must be
a nonempty string. The family parser retains it explicitly and applies no chat
template; native tokenizer NFC normalization and special-token recognition still
apply. Native BOS insertion defaults on. For already serialized input, use
`"x_k2":{"add_special_tokens":false}`; there is no authored-token deduplication.
For example, that option with input
`"<|ifm|begin_of_text|>The capital of France is"` matches the plain example's IDs.

Accepted fields are `model`, `input`, `stream`, `max_output_tokens`, `temperature`,
`top_p`, `store`, `truncation`, `x_qwen`, and `x_k2` only:

- Omitted `max_output_tokens` uses the explicit startup default. The full
  `prompt_tokens + max_output_tokens - 1` budget must fit capacity; no truncation.
- Sampling defaults are the K2-Horizon card's (temperature 1.0, top-p 0.95;
  top-k and min-p off; a fresh seed per request), raw and chat alike.
  `x_qwen` accepts only `seed`, `top_k`, `min_p`, and `stats`.
- `x_k2` accepts only boolean `add_special_tokens`; other families reject that
  extension. If supplied, `store` must be false and `truncation` must be `"disabled"`.
- In raw mode, message/item arrays, token-ID arrays, instructions, tools, reasoning/history,
  previous-response controls, and unknown fields fail, including null-valued
  unsupported fields. Accepted fields cannot be null either. The whitelist uses
  the existing parsed JSON representation; it adds no duplicate-key guarantee.

EOS 1 is the only stopping token: sampled/countable, but never emitted or forwarded.
The final non-EOS budget token is emitted without an extra forward. JSON and SSE
both emit literal protocol text: think/tool/IFM marker strings are not stripped,
partitioned, or executed. Incremental UTF-8 assembly preserves split characters;
invalid bytes or a final incomplete sequence use replacement characters. This is
not a byte-preserving binary HTTP format. Budget exhaustion uses the ordinary
incomplete-response terminal semantics, not an EOS success.
An over-budget nonstream request returns HTTP 400. If SSE headers have already
been sent before backend tokenization, the same refusal is a `response.failed`
event after HTTP 200, with no generated text or request-session allocation.

The model and one capacity-sized session stay resident; each request gets a fresh
sampler. Full attention truncates at any token, so each request (raw or chat)
reuses the longest common token prefix of the session's consumed history (prompt
plus forwarded outputs of the last successful request), capped to recompute the
final prompt row, rewinds the session in O(1), and prefills only the suffix. No
snapshots. History is taken before the session moves and republished only on
success, so any abort or error clears it and the retry starts from zero; a
poisoned session is discarded and recreated. A late HTTP write failure after
success keeps history, which is sound because it is exactly what the session
committed. Prefill appends run in spans that are whole multiples of the model's
prefill chunk (at least 64 tokens) with cancellation ticks between spans. By
default every admitted weight dtype (Q4_K/Q5_K/Q6_K/Q8_0/F16/BF16/F32) uses the
general batched prefill: 256-token commands with tiled mat-mat projections and
row-parallel norm/RoPE/KV store/causal attention (chunk shrinks under memory
admission; the load logs `k2 prefill: mode=... reason=...` on `qwen_diag`).
`QWEN_K2_PREFILL=q8_lcpp` selects the bitwise-serial-equal Q8 lcpp lineage
(32-token commands; load fails if the weights are not all Q8_0), and
`QWEN_K2_PREFILL=serial` one command per token. A fresh serve prefill runs
the same command partition as `qwen run`. Reused tokens are
reported as `cached_tokens`/`matched_tokens` with `restore_ms=0`.
`QWEN_K2_PREFIX_REUSE=0` (or `false`/`no`) disables reuse. Warm and fresh
prefill are token-identical but can differ numerically (different chunk
partitions reorder tiled projection accumulation), so this carries no bitwise
or sampled-exact claim. The borrowing
backend stays on the accept-loop thread without self-referential/leaked model
storage. `x_qwen.stats` is opt-in; the response echo has no tools/reasoning and
disables parallel tool calls.

Validation covers CPU wire/UTF-8/EOS controls and actual-Q8 borrowed-backend
JSON/SSE, BOS, abort isolation, and requested-capacity boundaries on ephemeral sockets.
Admission bounds are distinct from the lengths covered by numerical fixtures.
Numerical evidence covers the pinned final Q8_0-weight checkpoint with F16 KV on
M4 Max, including the frozen v2 holdout; it does not qualify F16 weights or every
compatible intermediate checkpoint. Serial online attention retains the full
history without a context-sized score buffer. Numerical fixtures above predate
the general batched prefill (GPU validation pending; gated by
`k2_general_batched_prefill_matches_serial_*`). Beyond 256 visible positions,
attention merges fixed-size
online summaries in registers to reduce accumulation error without dropping history.
Stored F16 KV is unchanged; compact KV is not enabled. At 524288 positions the
logical cache alone is 72 GiB; declared context does not promise that it fits a
particular device or is economical to run.
This is not sustained-service, full-context, tool, or cross-checkpoint
numerical qualification. Test reproduction is in
[`scripts/reference/k2/README.md`](../scripts/reference/k2/README.md); development
evidence remains in `archive/K2-HORIZON-PLAN-2026-10-08.md` and `archive/K2-HORIZON-REVIEW-2026-10-05.md`.

## K2 Horizon Native Chat Format

Array `input` selects the native IFM renderer when its markers each encode as
one token, the EOS and IFM end marker are available, and the embedded template
matches the supported K2 chat format. The template SHA identifies the format
variant reproduced by the native renderer. A failed check emits a diagnostic
and leaves raw string input available. Chat eligibility does not authenticate
the weights or establish whether they were chat-tuned; select a suitable file.
Profile details are documented in `CLI-UX.md#k2-horizon-native-chat-format`.

```json
{
  "model": "K2-Horizon-7B-Q8_0",
  "input": [{"role":"user","content":"What is 2+2? Answer briefly."}],
  "reasoning": {"effort":"low"},
  "max_output_tokens": 128,
  "stream": true
}
```

Use adequate server capacity and output defaults for reasoning workloads. The raw
profile's residency, sampling, cancellation, and no-truncation policies also apply.
Chat additionally accepts string `instructions` and `reasoning` containing only
`effort` (`high` default, `medium`, or `low`). Native BOS is mandatory; false
`x_k2.add_special_tokens` is rejected. Chat stops at EOS 1 or `im_end` 250019.

History permits one leading system (or `instructions`, not both), user and
assistant messages, and must end in a user turn. Message content is a string or
`input_text`/`output_text` parts matching the role. An assistant's reasoning
item directly precedes it, with string content or `reasoning_text` parts; an
assistant without one renders with empty reasoning, like every family (see
"Missing reasoning is empty reasoning"; the native renderer and its upstream
oracle still require the explicit field, which serve supplies). Generic replayed reasoning uses IFM's canonical `reasoning`
alias (high/base history tag); the request effort controls only the new suffix.
Completed response items can be replayed verbatim, including string IDs, completed
status, empty reasoning `summary`, and empty output-text `annotations`. Nonempty
summaries/annotations and incomplete history are rejected rather than discarded.
Developer roles, multimodal data, unsupported fields and null controls are rejected
before transcript normalization. Nonempty tools select the extension below. K2
wire JSON rejects duplicate keys and nesting beyond 128; typed containers and
number lexemes are preserved, including Serde-internal-looking object keys. These
are parser safety rules, not inference-context limits; other families are unchanged.

JSON and SSE separate `reasoning` and final `message` items. Generation begins in
preopened reasoning; the first exact `</ifm|think>`, `</ifm|think_fast>` or
`</ifm|think_faster>` switches to final text. Effort is the requested prompt control,
not a promise that the emitted close matches it. An optional matching opener at
byte zero is removed. Tool-looking, Qwen and later IFM markers remain literal in
ordinary no-tools chat. Empty reasoning still emits a completed
reasoning item so history can be replayed. Budget exhaustion inside reasoning is
incomplete, never an answer; EOS before its close is a protocol failure. Abort
discards ambiguous buffered delimiter/UTF-8 bytes and never synthesizes completion.
Unlike vLLM's K2 parser, this no-tools subset does not use tool-call markers as
fallback boundaries or reinterpret unterminated reasoning as visible text.

Leased actual-Q8 and Q4_K_M checks cover all efforts, short incomplete reasoning, completed
low-effort answers, stop-aware raw-prefix parity, JSON/SSE equality, CLI answer
parity, and fresh sessions after cancellation. These are wiring/termination checks,
not reasoning-quality, sustained-service, tool, or full-context qualification.
Total output-token usage includes stop tokens; the existing shared
`reasoning_tokens: 0` detail is not a measured per-channel token count.

## K2 Horizon Tools

Verified final Q8_0/Q4_K_M chat accepts standard flat function definitions in
`tools`, `function_call` history with JSON-string `arguments`, and matching
`function_call_output` items. Tool outputs may be strings, objects or arrays;
objects/arrays render as native JSON data, not multimodal content. Every
pending ID needs exactly one result. Results may arrive out of order and render in original call
order. IDs remain wire metadata, not tokens inserted into the IFM prompt.
A call group replayed without reasoning opens an assistant turn with empty
reasoning; its parallel calls attach to it.

```json
{
  "model": "K2-Horizon-7B-Q4_K_M",
  "input": [{"role":"user","content":"Call lookup_code with key orbital."}],
  "tools": [{"type":"function","name":"lookup_code","parameters":{
    "type":"object","properties":{"key":{"type":"string"}},"required":["key"]
  }}],
  "reasoning": {"effort":"low"},
  "x_k2": {"tool_call_format":"json"},
  "max_output_tokens": 512
}
```

`x_k2.tool_presentation_format` accepts `markdown` (default), `xml`, or `json`;
`x_k2.tool_call_format` accepts `xml` (default), `json`, or `xml_typed`. The response
echo records these requested formats. Only omitted/`auto` tool choice and
omitted/`true` parallel calls are supported: the native template has no forced,
disabled, named or narrowed choice control. `strict: true` is rejected; schema
presentation is not constrained generation or complete argument validation.
Empty tools normalize to ordinary chat without tool-format echoes or marker parsing.

JSON and SSE publish completed `function_call` items with stable per-response call
IDs. Append the response's `output` items and caller-owned results to `input` for
continuation. qwen never runs the tool. Calls publish only after a whole terminal
block is valid; incomplete or malformed blocks never leak partial calls. A closed
valid call at the output budget may publish while the overall response stays
`incomplete`; EOS before closure fails. Cancellation drops pending calls.

XML is IFM's verbatim tagged text, not entity-escaped XML. Types must be unambiguous
under the definitions; use JSON for ambiguous values. Requested typed XML may
accept a fully valid untyped XML block when the model omits labels, but never
contradictory labels, mixed malformed structure, trailing text or ambiguous types.
The strict library dialect parser remains strict. No arbitrary token cap or
heuristic reasoning closure is introduced; buffering uses a checked byte bound
derived from output budget and native tokenizer piece size.

Actual Q4 checks exercise call -> caller-supplied result -> final answer in all
three requested formats through CLI, HTTP JSON and SSE. They demonstrate product
wiring, not universal tool reliability, schema compliance or answer quality.
Reproduction: `scripts/reference/k2/README.md`.

## GLM-5.3-Flash Verified Chat And Tools

For Maya conversation reuse, the current practical recipe is:

```sh
qwen serve -m /path/to/GLM-5.3-Flash-Maya-M-IQ2_S-00001-of-00003.gguf \
  --addr 127.0.0.1:8797 --max-context-tokens 32768 --max-tokens 2048
```

Keep default Fast Half and automatic workspace/RAM cache selection; replay
reasoning, assistant messages and tool results with stable shared instructions.
The [Maya reuse screen](bench/2026-10-12-glm-maya-agent-reuse/README.md) records
live and shared-prefix snapshot reuse, startup/request timings and the unfinished
C task. Fast return can now restore a compatible document checkpoint as well as
the shared prefix, then prefill the remaining suffix. Snapshots remain in RAM
only while the server is running.

The [64K-capacity repository run](bench/2026-10-12-glm-maya-repository-context/README.md)
used `--max-context-tokens 65536 --max-tokens 4096` with the same defaults and
admitted 2048 workspace rows. A 41,420-token prompt completed; its follow-up
reused 43,032 tokens live and prefilled 106. Only a 51-token shared snapshot was
captured, so this does not demonstrate document-snapshot restoration. Both
answers completed but contained material factual errors; the packet records
corrections, not a quality pass. Startup and first-delta/first-answer timings are
reported separately. The subsequent
[document-checkpoint comparison](bench/2026-10-12-glm-document-checkpoint/README.md)
reused 41,011 tokens on an edited final question with identical logits and output.
That mechanism is now default under the existing cache controls.

For UD:

```sh
qwen serve -m GLM-5.3-Flash-UD-IQ3_XXS-00001-of-00004.gguf \
  --max-context-tokens 16384 --max-tokens 2048
```

Startup admits the artifact, requires its chat profile (embedded template
digest pinned to the upstream or unsloth GGUF template, every marker a single
released token, the released stops), and refuses to serve otherwise: there is
no raw serve lane. Before listening it admits the session against device
memory (a refusal names the `--max-context-tokens` that fits), prefetches the
retained windows, loads, and runs a two-token warm-up prefill so the first
request is not charged the weights' first GPU use (`serve startup:` logs
`load_ms` and `warm_up_ms`).

Requests use the shared Open Responses parser; the pinned
`glm53_flash_chat_v2` renderer (`crates/qwen-llm/src/glm5_next_chat.rs`)
renders them. The body is decoded once, losslessly
(`qwen_llm::tool_schema::decode_json`, as for K2): a literal
`"$serde_json::private::Number"` key in a tool schema or replayed arguments
stays an ordinary key (serde's arbitrary-precision `Value` would read it as a
number), and a duplicate key anywhere is a 400 rather than silently
collapsed. `qwen run --messages` documents decode the same way.

- `input` string is one user message; items are system/developer (or
  `instructions`), user and assistant messages with `reasoning` items,
  `function_call` and `function_call_output` items, ending in a user turn or
  tool results. Tools are below.
- `reasoning.effort` is `low`, `high` or `max` (default `max`, the
  template's); anything else is a 400 on `reasoning.effort`, where the
  template would silently use Max. The template always opens reasoning:
  `x_qwen.no_thinking: true` is refused, `x_qwen.thinking: true` is a no-op.
- History renders as generated. The template keeps past reasoning by
  default; an assistant without a reasoning item renders with empty
  reasoning, never through the template's inline `</think>` split.
  `x_qwen.history_thinking: "strip"` is the template's own `clear_thinking`
  (reasoning at or before the last user turn dropped). `template_style` is
  refused at startup and per request, as for K2 and Muse.
- Sampling defaults are the release `generation_config.json`: temperature
  1.0, top-p 0.95, top-k and min-p off, a fresh seed; `max_output_tokens` defaults
  to `--max-tokens` and must be within capacity.
- `x_qwen.prefill_lineage` chooses how the prompt is read: `"fast"` (the
  default: batched, ~190 tok/s, with small numerical drift from
  token-by-token decoding) or `"exact"` (the decode kernels per row, ~40
  tok/s, matching token-by-token decoding; for evaluations and reproducible
  comparisons; `docs/bench/2026-10-07-glm53-natural-reuse/`). The live
  session is reused only by requests of its own lineage; a change starts a
  fresh session. The `serve phases:` line reports `lineage=`. Every other
  family refuses the field.

Output partitions on the pre-opened reasoning: bytes are a `reasoning` item
until the first `</think>`, then the `message`. Stops are `<|endoftext|>`,
`<|user|>` and `<|observation|>`. Budget exhaustion inside reasoning is
incomplete; a stop before `</think>` is a protocol failure.

**Tools.** Function tools follow the template's own format; serve renders
and parses it, and never runs a tool.

- **Definitions.** They render in request order as one `<|system|>` tools
  block of `{"name", "description", "parameters"}` objects (Python `tojson`).
  `strict: true` is refused (no constrained decoding). So are
  `defer_loading: true` and any key other than `type`, `name`,
  `description`, `parameters` and `strict`: upstream would hide deferred
  functions and print other keys, which the shared parser does not keep.
  `tool_choice` is `auto` or `allowed_tools` (shared rules below).
  Generated calls to functions outside `allowed_tools`, and extra calls when
  `parallel_tool_calls` is false, are suppressed from the response, not
  prevented by decoding.
- **History.**
  - A replayed `function_call` becomes its assistant turn's
    `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value>…</tool_call>`:
    string values are written verbatim, others through `tojson`, and
    `arguments` must be a JSON object without duplicate keys (decoded
    losslessly).
  - `function_call_output` items render under one `<|observation|>` as
    `<tool_response>…</tool_response>`, in call order.
  - Each call needs exactly one output before the next turn.
  - Renders are byte-exact against the template oracle's tool cases
    (`crates/qwen-llm/tests/fixtures/glm53_chat_hf.json`).
- **Output.** After `</think>`, visible text is released until the first
  `<tool_call>`. The block is buffered within `max_output_tokens` × the
  longest decoded token × 3 bytes, and calls are published together as
  `function_call` items when the turn stops (`<|observation|>`).
  - Each argument's outer type comes from the declared schema (`type`,
    `enum`, `const`, `anyOf`/`oneOf`/`allOf`, local `$ref`). This is not
    full JSON Schema validation.
    - Every object schema that applies to the arguments constrains each
      argument, and they intersect: `parameters` itself, each target along
      its `$ref` chain (the root's own `properties` still apply), and each
      `allOf` member. Root `anyOf`/`oneOf` members unite.
    - A definition whose schema could not type some argument is refused
      with a 400 when the request arrives. That covers a non-string,
      unresolvable or remote `$ref` anywhere in that walk or in a declared
      property, and malformed `properties` or combinators. So is a schema
      that needs more than 65,536 visits (shared references fanned out
      along many paths).
    - A schema that admits no string: the value must decode losslessly as
      JSON of an admitted, renderable type.
    - A schema that admits a string: the text is the string, unless it also
      decodes as another admitted type (`3` under `{}` or `["string",
      "integer"]`). The template writes both identically, so such a call is
      refused as ambiguous; declare a narrower schema.
  - Memory: the block is capped at its byte bound and admitted before it
    grows. Its capacity grows in 64 KiB steps, and each step must find
    process headroom for the block's whole outstanding peak at the new
    capacity, less what it already holds. That peak is 256 bytes per block
    byte. It covers the text, the parsed values with their container
    overhead, the serialized arguments kept and embedded in events and the
    response, and, when not streaming, the collected output pieces (one
    allocation each).
    - Counting allocators measure it over container-heavy shapes (arrays
      nested to the decoder's 128-level limit are the worst).
    - Through serve's real handler, the peak above a run without a block
      is about 149 bytes per block byte when streaming (with or without an
      SSE trace) and 205 when not streaming with one-byte pieces. The
      theoretical worst is about 225.
    - Sources: `crates/qwen-cli/src/serve/http/tests/tool_block_memory_tests.rs`
      and `crates/qwen-llm/tests/glm53_tool_block_peak.rs`.
    - Headroom is read afresh at every step and once more before the
      parse, so an earlier step reserves nothing. A failed check ends the
      turn: `503` `memory_admission_denied` under memory pressure, or `500`
      `memory_signal_unavailable` when the process budget signal is
      unavailable (a reported zero means no limit and admits).
    - When not streaming, the partition runs after generation, so the
      check prices the block's parse and publication but cannot stop the
      collection itself. Collecting other output is not priced (map #14).
    - Nothing is reserved upfront at the worst case (the longest piece is
      512 bytes; the 99.9th percentile is 52).
    - A partition failure found after generation (this refusal, or an
      ill-typed call) reaches the model owner as a server-side failure.
  - Text after a call, an undeclared function, a repeated key or an
    ill-typed value is a server error, never text.
  - A block still open at the token limit is incomplete with no call.
  - A tool marker inside reasoning stays reasoning.
- **Live session.** A tool loop extends the live session: the model ends
  the call turn by sampling `<|observation|>`, which opens the results.
  Live, UD-IQ3_XXS, effort low
  (`docs/bench/2026-10-05-glm53-tools/serve-tool-loop.json`):
  - the first turn returned `get_weather {"city":"Paris","days":2}`;
  - the replayed call and output reused 218 of 236 tokens (401 ms
    prefill vs 1.5 s cold), and the answer used the output;
  - JSON and SSE behaved alike.
- **`qwen run --messages`.** A document with a nonempty `tools` list prints
  one Responses JSON object, `function_call` items included, instead of
  streaming text.

**Idle residency.** On by default (60 s; see
[Idle residency](#idle-residency-no-copy-families)). Without it, a request
after a pause pays ~1 s to re-wire GLM's 109.5 GiB: a 27-token prefill takes
1.6-1.7 s instead of 0.6 s. The window opens after the warm-up.

**Drafter mode.** `--drafter DRAFTER.gguf` opts into native packed verification
with rollback/scalar replay. Sampled requests require a DFlash2 selector.
Every drafter request cold-prefills with `matched_tokens=0`, no live-prefix
reuse, and no snapshot restore or publication. The live-session and snapshot
contracts below describe the unchanged no-drafter path, not drafter mode.
There is no bit-identical serial-output or acceleration claim for drafter mode.

**Live session (without a drafter).** The one resident session is reused when
a request's prompt strictly extends exactly the tokens it consumed; otherwise
a snapshot may restore a shared prefix or document checkpoint (below), or the healthy,
compatible session resets and prefills from the start. Reset retains workspace and cache allocations,
clears recurrent state and pending pooling rings, and publishes position zero;
it is not secure erasure of invisible cache tails. Incompatible arithmetic or
geometry still requires a new session. A replayed conversation extends: the
model ends a turn by sampling `<|user|>`, the next turn's opener, and the
renderer writes history back byte-for-byte when the client replays the
reasoning and answer items. Re-tokenization that differs from the sampled tokens, a changed
effort or system message, `strip`, or whitespace the template strips from an
answer all fall back to fresh logical state. Every client-caused refusal
(budget, capacity, input) precedes the session, so the cache survives it. A
cancellation during prefill keeps the committed chunks (a retry of the same
prompt resumes from them); an abort during decode or any engine failure
clears the session. `QWEN_GLM_PREFIX_REUSE=0` disables token-prefix reuse (live
session and snapshots), not reuse of reset storage. Reset reports zero cached
tokens and does not change the request's arithmetic policy.

**Snapshots (without a drafter).** GLM keeps a RAM snapshot cache under
`--snapshot-cache-mib` (default `auto`) and the shared expiry and eviction flags;
there is no durable tier. A snapshot holds the session's recurrent and attention state
at a committed position: about 0.14 GiB fixed plus ~11.7 KiB per token
(0.27 GiB at an 11K-token instructions-and-tools prefix). The renderer
records two boundaries while it renders: the end of the shared prefix (the
effort line, the tools block and leading system messages) and the start of
the generation header; serve verifies each against the prompt's tokens. A
request splits at the boundaries selected by its execution schedule
whether its lookup hits or misses, the cache is full or capture is denied,
and captures the state at each cut when it is new and admitted. A later
request restores the longest compatible snapshot when it reaches past the
live session's extension (`usage.cached_tokens` reports it); entries are
compatible only within one prefill lineage and cache origin. Live reuse wins
ties. Fast document checkpoints observe existing full-chunk boundaries; they do
not introduce another execution split.

- Exact (`x_qwen.prefill_lineage: "exact"`) cuts at both boundaries. Packed
  Exact equals token-by-token decoding, so a restored request equals a cold
  run bit for bit. On by default whenever the cache has a budget.
- Fast snapshots are on by default (`QWEN_GLM_FAST_SNAPSHOTS=0`
  turns them off): the execution schedule `fast_shared_split_v1` keeps one
  explicit cut at the shared prefix. Fast's prefill depends on
  where chunks start, so a split request equals a miss on the same split,
  not an unsplit cold run. Against the unsplit Fast it replaces, the split
  showed no detectable quality change on the #12 cohort; the preregistered
  comparison against Exact was inconclusive on one arm
  (`docs/bench/2026-10-08-glm53-fast-split-quality/`; decision in PERF-LOG
  2026-10-08). Shared snapshots still end at the request's verified cut and
  require canonical execution from zero. Without a verified cut, Fast neither
  restores nor captures snapshots.
- Fast also retains an optional **document checkpoint** at the last existing
  full chunk strictly before the prompt endpoint, after the shared cut.
  `fast_chunk_checkpoint_v1` is a cache origin, not an execution schedule.
  Lookup requires the same verified shared cut, rows, precision and matching
  token prefix. Proven full chunks after that cut preserve same-cold-schedule
  equality; partial chunks or decoded history cannot regain publication
  provenance merely by ending aligned. Prefill cancellation can retain valid
  committed provenance; decode invalidates live publication, not older cached
  snapshots. A read-only postcommit hook captures state without an extra head
  calculation or changes to chunks, precision or workspace allocation.
  Capture denial skips the optional checkpoint and preserves the request.
  All Fast precision settings use the existing `QWEN_GLM_PREFIX_REUSE`,
  `QWEN_GLM_FAST_SNAPSHOTS` and cache-budget controls; no new knob. Exact and
  serial execution are unchanged. [Evidence](bench/2026-10-12-glm-document-checkpoint/README.md).
- The [conversation ladder](#conversation-checkpoint-ladder) separately publishes
  actual live-trajectory checkpoints at existing committed commands. These use
  `fast_trajectory_checkpoint_v1`; they never satisfy or seed the canonical
  `ChunkOrigin` proof above. Lookup requires the same verified shared cut,
  frozen rows, precision, lineage and exact token prefix. Live state wins ties.
  Restore is exact relative to the captured trajectory; the older cold-canonical
  equality evidence below applies to the original namespaces.
- Fast operand precision (`QWEN_GLM_FAST_PRECISION`, read at startup and
  shown as `fast_precision=` in the startup limits line): `half` (default)
  stages quantized matrix operands in half precision; `dense_f32` runs the
  dense projections on F32-operand tiles; `f32` also the routed experts.
  On the six frozen natural cases these cut the mean KL against Exact by
  30% and 50%, at about +5% and +13-17% on a fresh 2,048-token prompt
  (`docs/bench/2026-10-09-glm53-fast-f32-operands/`). Every setting keeps
  the bitwise properties above; one server uses one precision, and the
  engine refuses to restore a snapshot of another.

A memory-pressure refusal of the transport allowance or of a new session
releases cached snapshots (except one being restored) and retries once.

The `serve phases:` line reports `reuse_source=live|snapshot|none`,
`restore_ms`, `boundary_ms` (CPU time verifying the cuts), `snapshot_schedule`, `cuts`, each cut's capture outcome
(`captured`, `present`, `ineligible`, `denied`, `failed`, `noncanonical`),
`snapshot_capture_ms` and the cache's bytes and entries. `restore_origin`
distinguishes `fast_trajectory_checkpoint_v1`, `fast_chunk_checkpoint_v1`,
`fast_shared_split_v1`, `exact_v1`
and `none`. Document capture adds `checkpoint_target` (0 if ineligible),
`checkpoint_captures` and `checkpoint_capture_ms`; that time is already included
in `snapshot_capture_ms`. Private test JSON uses `chunk_*` for these three fields.

Default, unforced `gpu_chunk_checkpoint_cancel_resume` passes under Metal
validation: shared cut 13, committed 2061, target 4109, prompt 4112; resume
publishes the checkpoint and restore reads the last three tokens with identical
logits, greedy bytes and termination, leaving no pins held. Injected denial at
test workspace cap 8 also preserves output and width; this is not an actual
memory-pressure experiment. The initial private real-document A/B and primitive
state oracles are recorded in the evidence linked above.

Checked under `MTL_DEBUG_LAYER=1` on UD-IQ3_XXS with a 1,173-token shared
prefix (`serve::backend_glm5_next::tests::gpu_snapshots_continue_the_captured_trajectory`):
Exact misses capture both cuts and equal a cold run; a second conversation
restores the shared prefix and an identical retry restores its transcript,
both equal to cold runs bit for bit (logits and bytes); Fast hits equal
a miss on the same split, as does a full cache; Fast entries never serve an
Exact request; a split prefill cancelled after its first chunk resumes onto
the same schedule with the uninterrupted run's logits, in both lineages; a
Fast request ignores another request's shorter shared cut and equals its own miss;
a live session cancelled just after a cut continues into a longer prefix
without publishing a Fast snapshot; a Fast request without boundaries
neither restores nor captures; denied captures keep the splits; and a
continued live request's transcript capture cannot evict the shared entry it
passed.

Checked under `MTL_DEBUG_LAYER=1` on UD-IQ3_XXS
(`serve::backend_glm5_next::tests::gpu_live_session_extends_resumes_and_resets`):
cold bytes equal the run lane's; a replayed turn reuses the whole history;
under the Exact packed lineage a warm continuation's output bytes, and the
logits at the join, equal a cold run's bit for bit; a two-chunk prompt
cancelled between chunks resumes with the cold run's bytes; aborts after
prefill, on the first piece and after several forwards clear the session and
their retries equal an uninterrupted run; over-capacity is refused with no
ticks and the history kept; JSON and SSE carry the reasoning item and the
answer. A new session is admitted together with the request's transport
allowance. These are wiring and cache-correctness checks, not
reasoning-quality or sustained-service qualification.

## Qwen4-35B-A3B chat and tools

Qwen4 has its own release identity (`qwen info` reports `release:
qwen4_35b_a3b`) and its own protocol; it never renders through the Qwen3.8
contract. The identity is read from the file: architecture `qwen4exp`,
`tokenizer.ggml.pre = "qwen4"` on the Qwen vocabulary, the control tokens the
framing ids name (`<think>` 248068, `</think>` 248069, `<tool_call>` 248058,
`</tool_call>` 248059, `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`), EOS
`<|im_end|>`, the SHA-256 of the published (compatibility-only) chat template,
and the reference geometry. A name is not evidence. Any other `qwen4exp` file
keeps refusing `run --user/--messages`, reasoning flags, serve and Lens; raw
input is unchanged. Efforts are `xhigh`, `high` (default), `low` and `off`
(`--no-thinking`, `x_qwen.no_thinking`); the generation-config sampling preset
(temperature 1.0, top-p 0.95, top-k 20, min-p 0) applies at every effort and
there are no penalties.

**Rendering.** `qwen4_chat` renders segments, scaffolding tokenized with special
tokens recognized and every piece of message data without, so a tool result
that spells `</tool_call>` or a user turn that spells `<|im_end|>` stays data.
Serve maps `instructions` and the head system/developer item to a system turn,
reasoning items to `reasoning_content`, replayed calls and results to the
encoder's tool turns (results reordered to call order), and
`reasoning.effort` to the four levels. `off` with `x_qwen.thinking`, `high`
with `no_thinking`, and any other effort spelling are 400s on
`reasoning.effort`. `x_qwen.history_thinking: strip` drops reasoning before the
last user turn. Prompt ids are exact: nothing is recovered by encoding text.

**Output.** Generated ids travel with their pieces (including across the owner
and HTTP worker bridge) into `qwen4_chat::ResponseParser`; the text-level
partition is not used, and framing follows control ids only. Tool calls follow
the Qwen3.x convention: the span from the first `<tool_call>` to the end of the
output is judged whole when the output ends, any deviation yields zero calls
and the entire span stays visible text (no salvage), and calls outside the
request's tools are suppressed by the response stream as for every family. A
budget or stop cut inside a call is the same deviation: the partial span is
visible text and the status follows the stop reason (`incomplete` for the
budget). Where the id-framed parser differs from the text parser: a repeated
parameter key keeps the last value and the call stays valid; calls may follow
each other directly (the Qwen4 encoder's own form) or with whitespace between;
non-whitespace text between or after calls is a deviation. Argument values are
coerced by the request's tool schema (strings stay strings). Whitespace at a
channel's tail is held and dropped at a boundary (a call, the end of reasoning,
the end of output), and a whitespace-only channel never opens an item. The
tool span is bounded by the request's `OutputByteCeiling`.

**Prefill, memory and concurrency.** Prefill and decode paths follow the
engine's admission for the file's dtypes. The GPU PLE banks are shared no-copy
mappings of the table (about 10.7 GiB for IQ4_NL) registered on the first GPU
token loop; serve prices that registration into the signals its automatic
snapshot byte limit reads (`serve memory: ... ple_bank_price_bytes=`). On an
Apple10 GPU with `QWEN_SERVE_FN_MAX_ACTIVE` above one, Qwen4 joins the owner
scheduler (see Flash-Next continuous batching) once the engine admits native
batched decode for its dtypes (`QWEN_SERVE_FN_NATIVE_BATCH=0` runs ordinary
member forwards and needs no admission); token ids travel with each piece from
the owner to the HTTP side, so every member's parser sees ids. Otherwise serve
is single-flight and concurrent clients queue behind the request in flight; a
startup line records the reason (`serve batch: family=qwen4exp max_active=1
native=false reason=...`).
Measured on the M5 (loaded) at temperature 0, concurrent members' outputs equal
their solo outputs, tool calls parse, and four clients reach 74.7 tok/s
aggregate against 66.2 single-flight (see
[the record](bench/2026-12-05-qwen4-serve-concurrency.md)).

**Prefix reuse.** The server keeps the model's own ids; the encoder strips
outer whitespace from reasoning and content when a client replays the turn. The
model writes tight output almost always (no outer whitespace in 207 sampled
generations, 47 of them at temperature 1.6), and then the replayed history is
token-for-token the consumed history: a follow-up reuses the whole previous
turn (273 input tokens, 251 matched; 401, 374). When turn 1 did write outer
whitespace (two sampled cases, a leading space in content), the live state is
not a prefix of the re-rendered prompt and reuse falls back to the transcript
boundary snapshot taken before turn 1's generation header: 25 of 90 and 25 of 83
tokens matched, so the previous assistant turn and the new user turn are
prefilled serially. The cost is paid once: the follow-up captures its own
prompt, which already holds the stripped history, so the third turn matched 123
of 141 and 110 of 128.

Limits: a mid-conversation system or developer item is refused by the shared
item parser (head only); there is no Qwen4 drafter; the owner scheduler is not
used (see above); `x_qwen.template_style` is refused (Qwen4 defines no house
departures from its encoder).

## Wire subset (Open Responses)

This section describes the Qwen/DeepSeek/Muse chat profiles; K2's narrower raw and
verified-chat contracts and GLM's text chat are specified separately above.

The parser, Qwen capability binding, and prompt renderer are one shared pure
module. `qwen-lens --open-responses FILE|-` uses that same path for offline
readout/intervention prompts and records renderer-authored role, reasoning, and
tool-channel spans. Lens does not emulate HTTP routing or response filtering:
its `--model` and sampler flags remain authoritative, so request sampling fields
and narrowed `allowed_tools` fail closed there.

`POST /v1/responses` accepting. For Qwen and DS4, omitted
`max_output_tokens` defaults to 65536 unless overridden with `--max-tokens` at
startup. Muse requires an explicit startup default:

- Supported non-null fields are type-checked strictly. Known standard controls
  outside this subset (including `max_tool_calls`, `text`, `metadata`, and
  `stream_options`) fail closed rather than being silently ignored. Other
  unknown fields are ignored; request, `reasoning`, and `x_qwen` scopes log each
  unknown name once, while input-item and tool-object extras are silently
  normalized away. Unknown item/content types fail closed.
- `model` — must equal the loaded model id; else `model_not_found`.
- `input` — string (one user message) or item array in the subset:
  `message` (roles `system`|`developer` (system-equivalent, documented
  mapping)|`user`|`assistant`, content string or `input_text` parts),
  `reasoning` (plain `content`; `encrypted_content` is unsupported).
  **Item-sequence validation,
  not turn grammar** (review defect 1: the spec's `input` is an item
  list; stock AI SDK traffic legally contains consecutive user
  messages and, in S2, interleaved tool items): system/developer/
  `instructions` at head only, `reasoning` items must immediately
  precede their assistant message or function call, and the final item must be
  a `user` message or `function_call_output`. Unknown item _types_ →
  `invalid_request`; unknown _fields_ are
  ignored (top-level request fields logged once per name; `id`/`status`
  on replayed input items accepted and ignored).
- `instructions` — optional system text (exclusive with a system item).
- `max_output_tokens`, `temperature`, `top_p` — standard.
- Sampling defaults: every sampling field a request omits (`temperature`,
  `top_p`, `x_qwen.top_k`, `x_qwen.min_p`, `x_qwen.seed`) takes the loaded
  release's published preset, decided by release identity
  (`qwen/release_identity.rs` detects, `qwen/release_sampling.rs` decides) and
  echoed in the response; `qwen info -m MODEL --json` reports it under `sampling`.
  Qwen3.x releases use temperature 1.0 / top-k 20 / top-p 0.95, except
  Qwen3.5-27B and Qwen3.5-122B-A10B at 0.6; DeepSeek V4 0731 uses 1.0 / top-p
  1.0; Muse, K2, GLM and Flash-Next use their releases' presets. No seed is
  hard-coded: an omitted `x_qwen.seed` is drawn fresh per request and echoed
  by `x_qwen.stats`, so a response can be reproduced by sending it back.
  Converter-written `general.sampling.*` header keys are not consulted (tests
  cross-check them). `qwen run` applies the same defaults and reports a drawn
  seed on stderr; `--requests-jsonl` keeps its fixed `--seed` default.
- `reasoning.effort` — validated Qwen3.8 identities accept `none`, `low`,
  `medium`, and `xhigh`; absent defaults to `xhigh`. It is rejected on generic
  Qwen identities. DS4 applies its separate renderer rules. Muse accepts
  `low`, `medium`, `high`, and `xhigh`, defaulting to `high`.
- `x_qwen` extension object — `seed`, `top_k`, and `min_p` are generation
  controls for every served family. `no_thinking` renders the released
  preclosed suffix on any identified Qwen release (Qwen3.5/3.6/3.8), the same
  rule as `qwen run --no-thinking`; `thinking: true` requests the released
  `<think>\n` opener on templates whose default is no-thinking (Qwen3.5) and
  is a no-op where thinking is already the default. DS4 uses
  `reasoning.effort` instead, while Muse directs callers to effort `low`.
  `template_style: "house" | "upstream"` overrides the deployment's
  `--template-style` for this request (identified Qwen releases and DS4 only;
  refused elsewhere). `history_thinking: "preserve" | "strip"` overrides
  either style's history-reasoning rule on Qwen; DS4 refuses `strip`, and
  `preserve` matters there only under `upstream` in a thinking tier. This is
  a documented implementor extension.
- `stream` — SSE when true, single JSON response otherwise.
- `store` — `false`, `null`, or absent; `true` → `invalid_request`.
- `previous_response_id` — → error code `previous_response_not_found`.
- `truncation` — only `"disabled"` (default). The engine already fails
  closed on context overflow (S0 F3); serve maps that to the spec error
  instead of a process exit.
- `tools` — uniquely named function tools are supported on identified Qwen
  releases (Qwen3.5/3.6/3.8), DeepSeek V4 (DSML), and Muse Glimmer's ATEM
  protocol; known definition fields have strict types, and `strict:true` is
  rejected because schema enforcement is unsupported. Hosted tool types fail
  closed. Definitions render into the selected family tool block, byte-pinned
  to its renderer contract. An unidentified Qwen release refuses tools and
  replayed tool turns with code `tools_require_known_release` — the same
  family rule as `qwen run --messages`, advertised by `qwen info -m MODEL --json`
  under `capabilities.input.tools`.
  Function names must match `[A-Za-z0-9_.-]{1,64}` (the grammar `qwen run
  --messages` admits); replay `call_id` values are limited to 64 bytes.
- `tool_choice` — `"auto"` (default) or an `allowed_tools` object.
  `allowed_tools` accepts only mode `"auto"`, requires a non-empty unique list
  of declared function names, and defines the exact executable set. Narrowing
  is enforced as a hard constraint on emitted calls while
  leaving rendered bytes identical, so prompt prefixes and their
  checkpoints stay valid across tool-menu changes (the spec's
  cache-preserving intent, test-pinned). Enforcement is post-generation:
  a suppressed call has already consumed tokens and remains in the
  completed-turn checkpoint key, so that continuation will not hit.
  `required`, `none`, and forced-function are not implemented.
- Replayed `function_call_output` items must link by unique `call_id` to every
  call in the immediately preceding call batch; unknown, duplicate, or missing
  links fail closed. Argument delta/done events carry that same `call_id`.
- `/responses/compact` — not implemented (404); compaction is outside the
  S1–S4 arc and revisits with the WebSocket transport question.
- `x_qwen.stats: true` — echoes `{matched_tokens, restore_ms,
prompt_tokens, seed}` into the response object (`seed` is the effective
  one, drawn when the request chose none), so thin clients (the game)
  get per-request checkpoint stats without correlating server stderr
  (review R4). `usage` is always populated (agent clients budget on
  it).

Provenance notes: `top_k`/`min_p` pass through normal sampling semantics;
`no_thinking` is identity-gated to the validated `qwen run` surface;
`stream: false` exists for the stock provider's `doGenerate` path in S2,
not for S1's consumer.

Output items: `reasoning` (when the model emits thinking) then `message` with
`output_text`, followed by typed function calls when present. Qwen/DS4 use the
`</think>` seam; Muse parses exact `to=self`, `to=user`, and ATEM recipient
segments from generated bytes. Family parsers own all model syntax, so ATEM or
Qwen-looking text in another family's visible response cannot become a call.
Muse rejects undeclared recipients, malformed controls, invalid UTF-8, and tool
values that cannot be rendered back into ATEM history without changing
structure; partial controls and calls are discarded on truncation or abort.
Truncated thinking (S0 F4) yields `reasoning` with `status:
"incomplete"` and `response.status = "incomplete"` with
`incomplete_details.reason = "max_output_tokens"`.

Response envelopes truthfully echo normalized, validated `instructions`, `tools`,
`tool_choice`, `reasoning`, `parallel_tool_calls`, sampling values, and output
limit rather than emitting fixed placeholders.

Streaming events: `response.created`, `response.in_progress`,
`response.output_item.added`, `response.content_part.added`,
`response.reasoning.delta|done` (the gate-5 contract), plus one
`response.reasoning_text.delta` compatibility alias per reasoning delta for the
stock AI SDK provider, `response.output_text.delta|done`,
`response.content_part.done`, `response.output_item.done`,
`response.completed|incomplete|failed`, terminal `[DONE]`. Tool turns
add `function_call` output items with
`response.function_call_arguments.delta|done` (S2). **Every
event carries a monotonic `sequence_number`** (review defect 4 — the
conformance suite asserts ordering; retrofitting into a hand-rolled SSE
writer later costs more). One SSE comment heartbeat (`: ping`) is written
immediately, then idle heartbeats are attempted between prefill chunks; this is
not a `>=1 Hz` guarantee because a chunk may run longer than one second.
Parse, validation, model-id, and render failures occur before SSE and return an
HTTP error. Backend failures after SSE begins emit `response.failed` with the
spec error envelope; disconnect/write failures cannot emit a terminal event.

`GET /v1/models` returns the single loaded model (trivial, ships in S1
because client model-pickers probe it).

## Render and checkpoint contract

- Items→tokens rendering reuses the existing family renderers
  (messages.rs); the S1 tree adds golden byte fixtures asserting
  prefix-stability across turn append, including the future
  tool-continuation shape (designed now, wired in S2), and documenting
  the intentional divergence points per family.
- Reasoning items render into the think block for the preserve-mode
  families; assistant `message` content containing inline `<think>` is
  rejected (`invalid_request`) — reasoning travels as items, never
  inline (F1: verbatim echo is what makes preserve reuse exact, and
  items make echo structural).
- Qwen serve snapshots the **transcript boundary**: the last `<|im_start|>`,
  where the generation header begins. Qwen templates re-render a prior
  assistant turn differently from the generation suffix the model consumed
  (`<think>\n` versus a preclosed `<think>\n\n</think>`, or reasoning dropped by
  the client), so prompt-end and completed snapshots stop prefixing the next
  request one token after `<think>`, and a hybrid's recurrent state cannot be
  rewound to recover. Prefill stops at the boundary, captures, then finishes
  the header. Without it, thinking-mode chat and tool loops whose client drops
  reasoning reused 0 tokens on every turn. A captured transcript boundary
  replaces the prompt-end capture (an exact resend re-prefills only the header),
  and the transcript entry is pinned while the completed boundary is inserted
  (skipped if it cannot fit beside it). A resend or regeneration that restores
  exactly at the transcript boundary treats the restored entry the same way
  (phases: `transcript_restored=true`), so its captures cannot evict it.
  On ordinary Qwen with a DFlash drafter loaded, the capture window starts a
  few columns early so the transcript snapshot also carries the drafter's window
  ending at the boundary, then rebases onto the full-prompt window; restored thinking turns
  keep speculating (27B + DFlash2, turn 2: 1559/1628 tokens reused, 1.83 s vs
  8.41 s before, greedy output unchanged). Without a drafter, Flash-Next keeps
  the same body/header arithmetic split and pinning. Reused 512..2048-row
  appends fitting packed scratch, with a terminal header of at most eight tokens,
  capture the actual post-header state and its logits instead of the transcript
  cut. An exact retry can then use the cached head without replaying the header;
  a changed header or replay that drops reasoning may need an earlier ladder
  checkpoint. Head bytes count
  toward the cache budget. `QWEN_SERVE_FN_ENDPOINT=0` restores pre-header
  checkpoints; `QWEN_SERVE_FN_LIVE=0` restores reset/restore and eager completed
  copies. These controls are read at backend creation. On M5 with the tensor
  library available, captures of at least 256 MiB use up to eight temporary CPU
  workers, all joined before the immutable checkpoint is published. Bytes,
  capture points and cache accounting are unchanged. The independent
  `QWEN_SERVE_FN_PARALLEL_CAPTURE=0` restores serial copies; M4 and the ordinary
  native snapshot API retain serial copying. Flash-Next drafter mode always
  cold-prefills without snapshots. DS4 captures prompt and completed boundaries and
  skips a completed boundary with no transition or a truncation inside open
  reasoning. Eligible boundaries enter the **RAM** prefix cache (8–42 ms each
  per S0). Evidence: PERF-LOG 2026-09-23 transcript-boundary entry.
  Capture is best-effort and admitted against cache bytes plus Metal/process
  headroom; denial or failure is logged and generation continues. Both family
  caches enforce the configured byte budget.
  Prompt remainders (fresh, or after a restore) prefill one token at a time
  only up to 12 tokens on dense and 20 on MoE; anything longer is chunked.
  Both paths are correct for every model; the limit is where serial stops
  being cheaper (M4 Max, 2026-09-23: ~41-48 ms per serial token on 27B vs a
  ~390-640 ms chunk floor; ~10-11 ms vs ~170-300 ms on 35B-A3B). The old fixed
  48 made 20-47 token remainders 2-3x slower. Restored 7-32-token remainders
  on the 27B dense geometry (Qwen3.5/3.6/3.8, any weight dtype, greedy or
  sampled, no drafter) prefill in one packed block when its scratch price fits
  128 MiB, otherwise chunked; packed is bitwise equal to the chunked plan. The
  phases line reports `prefill_path=serial_tail|chunked|single_chunk|exact`
  and `prefill_chunk=N`. Chunked prefill on any Qwen MoE uses 2048-token
  chunks for prompts over 1,024 tokens (4096 for the pinned 122B-A10B profile)
  when memory admission passes; dense models use 1024. A declined larger chunk
  is logged with its reason (PERF-LOG 2026-09-24 auto prefill chunk entry).
  **Fresh cache misses** of 19-48 prompt tokens on the same 27B dense geometry
  use bounded single-chunk prefill by default, for greedy requests without a
  drafter. Template and LM-head dtype do not gate this operation. The same
  128 MiB scratch cap and admitted general fallback apply. This avoids serial
  transcript/header segments even when the overall request already plans packed
  scratch. `QWEN_SERVE_FRESH_PACKED=0` rolls back; `1` or unset enables it;
  invalid values disable it. Packed versus serial state is numerical, not
  universally bitwise. Current Q8/Q4 paired serving and continuation checks
  support the bounded default; no universal first-request timing or sampled
  distribution guarantee. See PERF-LOG's 2026-10-12 short-prefill entry.
  Muse defaults to fresh packed prefill in superchunks of up to128 tokens
  with a16-token packing quantum, followed by a scalar remainder. By default
  it reuses the exact consumed-token prefix of the last
  completed backend generation in its resident session, without snapshot copies
  (`QWEN_MUSE_PREFIX_REUSE=0`, `false` or `no` disables). It always
  recomputes at least the final prompt row, reports only actually reused tokens
  as cached/matched, and keeps `restore_ms=0`. Capacity rejection preserves the
  prior history; history is taken before the session moves and republished only
  on success, so any abort or error clears it. A late transport/framing failure
  after backend success retains history, which is sound: it is exactly what the
  session consumed. GPU poison remains
  fail-stop. This is one serial resident history, not durable or cross-process
  caching; it does not accelerate fresh prompts or per-token decode. Evidence:
   `docs/bench/2026-09-08-muse-live-prefix/RESULT.md`.
   Muse Q8_0 on unified Apple M4 Max defaults to optimized matrix prefill and
   split decode. `QWEN_SERVE_MUSE_MATRIX_PREFILL=0` and
   `QWEN_SERVE_MUSE_SPLIT_DECODE=0` independently roll back to original math.
   Each accepts only unset/`0`/`1`, is resolved once at startup, and keeps the
   existing model-context/capacity and device admission checks. Unset or `1`
   permits only qualified execution; BF16 and other devices retain original math.
   Matrix prefill uses tiled full128 chunks and online packed remainders; scalar
   tails remain. Split decode admits 528 KiB scratch and requires 1024 visible KV positions. CLI-only math variables remain
   independent. Native ATEM, sampling, reasoning and terminal-token accounting do not change. Token-prefix identity
   is exact, but changed chunk boundaries and generated-versus-prompt history
   make optimized warm/reset arithmetic numerical, not bitwise or sampled-exact.
   Diagnostics report resolved options, planned tiled/online token counts, and
   actual generation transitions; planned counts are not dispatch measurements.
  Serve's durable tier (see
  [Durable snapshots](#durable-snapshots-cross-restart-warmth)) spills Qwen
  entries on eviction/expiry and shutdown rather than publishing per turn.
  Live cache-pressure behavior remains part of the S3 rerun.
- **Replay-fidelity coverage (review R6):** render→items→render byte
  identity is asserted by unit tests (`render.rs` split/render inverse,
  `tool_parse.rs` `qwen36_raw_echo_identity`, `render_ds4.rs` preserved
  history round-trip) rather than by a JSON fixture case.
- Tool-continuation golden fixtures are **written before the renderer**
  (review R3), so the renderer is fit to the fixture, never the reverse.
- Release identity: the renderer contract follows the Qwen release
  (3.5/3.6/3.8) identified from the GGUF's name metadata (`general.name`,
  `basename`, `base_model.0.name`, `base_model.0.repo_url`, `license.link`)
  plus the Qwen3.x tokenizer gate (`gpt2`/`qwen35`/248320 tokens);
  `qwen4exp` architecture implies the Qwen3.8 contract; `deepseek4` implies
  the V4-Flash-0731 encoder contract. The GGUF's `tokenizer.chat_template`
  is never consulted: per supported release there is one correct contract
  — the full-capability one (tools, thinking, effort where the release has
  them) — and embedded-template variance across repacks reflects
  simplification, not intent (local DS4 repacks embed three different
  templates: Unsloth-patched 0731, upstream 0731, and the pre-0731
  original). Until 2026-09-17 the digest selected the release and refused
  unknown digests, which rejected derivatives whose template differed by a
  no-op. For an identified
  release the renderer follows the released Jinja byte for byte (oracle fixture
  `tests/fixtures/qwen36_chat_template_oracle_v1.json`): content is trimmed,
  the generation suffix is always `<think>\n` or the preclosed block, and
  preserved reasoning replays as `<think>\n{reasoning}\n</think>\n\n{content}`.
  Qwen3.6 thinks unless `x_qwen.no_thinking`; Qwen3.5's released default is
  no-thinking (its template has no `preserve_thinking` at all, so preserve is
  a serve policy there). Documented divergences: a second system item is
  rejected rather than merged, and Qwen3.5 preserves history reasoning in both
  thinking and no-thinking sessions (a serve policy; the template strips it
  before the last user query). Trimming
  follows Python `str.strip()`. An unidentified release (no version token in
  any name field, conflicting versions, or a foreign tokenizer) keeps the
  legacy generic ChatML contract (bare suffix, verbatim content) rather than
  guessing, logs a startup warning, and reports `capabilities.template`
  `{status: unknown, reason, fields_consulted}` in `qwen info -m MODEL --json`.
  `qwen run`, `qwen-lens`, `qwen-bench`, and `qwen-census` render through the
  same code.
- Tools on pinned templates render the way every released client feeds
  `tool | tojson`: the OpenAI-shaped `{"type": "function", "function": {...}}`
  object with Python's `", "`/`": "` separators (Transformers and llama.cpp
  agree), numbers in Python float repr (`10000000000.0`, `1e-07`), and
  replayed call arguments follow each template's own value rule: Qwen3.6
  passes non-container scalars through Jinja `string` (`True`/`None`),
  Qwen3.5 and Qwen3.8 pass every non-string through `tojson` (`true`/`null`).
  Every rule is pinned by the per-template jinja2 oracle fixtures. The released `last_query_index` rule applies:
  assistant turns after the final user query keep their think block (empty
  if no reasoning) even under strip. An unidentified release refuses tools
  (`tools_require_known_release`); the compact flat form
  `serve_tool_render_fixtures_v1.json` once froze for it was serve-invented
  and is superseded (2026-09-07). Function names on every lane match
  `[A-Za-z0-9_.-]{1,64}` — dotted names are released-protocol shapes
  (Qwen3.6 oracle `fs.list`, Muse ATEM namespaces).
- Preserve/strip rendering policy: preserve is the default for the validated
  Qwen3.6 identity (Amendment 1 of S0; economics measured in S0 G2), and strip remains available there via `x_qwen`. Validated Qwen3.8 and
  Flash-Next follow their released template, which preserves by default:
  plain and tool turns alike replay their reasoning (until 2026-09-25 plain
  turns always rendered the empty block and dropped it).
  DS4 rejects strip mode; under house style it renders each past turn as
  generated (see below). Muse rejects strip mode and preserves structured ATEM
  reasoning/tool history.
- **Missing reasoning: one predictable rendering per family.** Clients may
  replay history without its reasoning items (conforming Responses usage).
  An assistant turn (a message with its attached calls, or a call-only group)
  that arrives without one renders exactly as an explicit empty reasoning item
  would on Qwen3.5/3.6/3.8 (the empty think block), Muse (no ATEM `to=self`
  record) and K2 (the explicit empty field its native renderer requires). DS4
  house style is the exception: there a reasoning item's presence is the
  turn's provenance, so a turn without one renders as a chat turn,
  `</think>content`, which is also the release encoder's form for dropped
  reasoning. Strip applies to it as to any other turn. Only the unidentified
  generic Qwen contract keeps history verbatim. Thinking requests that relied
  on this log `serve: history_reasoning_missing=N` before generation (not DS4
  house style, where absence is provenance). This cannot restore reasoning the
  client discarded, so the transcript boundary above is still what keeps such
  loops warm.
- **Principle: serve does not rewrite past turns because of a new request's
  controls (2026-09-25).** The client owns the transcript; thinking mode and
  effort apply to the turn being generated. Where a release template
  re-renders history in the current mode, serve's `house` template style
  deliberately departs from it, and `--template-style upstream` (or
  `x_qwen.template_style: "upstream"`) follows the release rules instead.
  Effort instructions stay where each template puts them (the Qwen3.8 system
  block, DS4 after BOS), so changing effort still changes the prompt head;
  that is a deliberate edit, like editing the system prompt or forking a
  transcript, and serve renders it as sent.
  - `upstream` for Qwen restores each template's history-reasoning default:
    Qwen3.5 and 3.6 drop reasoning before the last user query, Qwen3.8 keeps
    it. Qwen history is otherwise already mode-independent in the releases.
  - `upstream` for DS4 is the release encoder within the supported subset:
    the whole transcript in the current tier; chat drops all past reasoning;
    thinking keeps it only with declared tools or an explicit
    `history_thinking: "preserve"`.
  - `upstream` is refused on the generic Qwen contract, Muse and K2 (at
    startup for the flag, per request for the override).
- **Qwen history renders as generated, independent of the generation mode
  (2026-09-25).** On identified Qwen releases (3.5/3.6/3.8, Flash-Next),
  thinking controls (`x_qwen.no_thinking`, `x_qwen.thinking`,
  `reasoning.effort`) change only the new turn's generation suffix. History
  keeps each turn's supplied reasoning in every mode. A turn generated without
  thinking has no reasoning item and replays as the empty block it consumed,
  byte-identical to the preclosed suffix. A mode switch therefore no longer
  changes earlier turns' bytes.
  - This removes only mode-induced changes. Replay is byte-identical for
    canonically formatted output (as the released templates render it).
    Other output still re-renders canonically: for example, `</think>`
    emitted without its preceding newline, surrounding whitespace, or
    reasoning truncated by the token limit. A completed snapshot hit also
    still needs matching token ids and a retained snapshot.
  - Previously a no-thinking request refused reasoning history
    (`x_qwen.no_thinking`) or re-rendered every prior turn with the preclosed
    block (Qwen3.8 `none`, Qwen3.5 default).
  - Only an explicit `x_qwen.history_thinking: "strip"` removes history
    reasoning, with the released last-query rule. Stripped turns before the
    last user query show no block even if they were generated without
    thinking, as in the released templates.
  - Qwen3.8 `low`/`xhigh` effort instructions lead the system block, so
    changing to or from those tiers still changes the prompt head.
  - The unidentified generic contract has no per-turn provenance. It keeps
    rendering history in the current mode and refuses nonempty reasoning
    history under `x_qwen.no_thinking` rather than drop it.
  - Pinned by the per-template Jinja oracle cases and
    `qwen_history_replays_as_generated_across_mode_switches` (serve
    partition, response items, admission and rendering, for every mode pair
    and for plain, call-only and prose-plus-call turns, with nonempty and
    immediately closed reasoning).
  - Serve replay, Qwen3.8-27B Q4_K_M, efforts medium, none, medium, none, with
    items replayed verbatim; each turn shows prompt tokens / matched tokens:
    before 1865/0, 1925/1860, 1987/1960, 2054/1982 (the turn-1 reasoning was
    dropped, and each switch re-prefilled the prior assistant turn); after
    1865/0, 1977/1944, 2039/2012, 2156/2134 (completed-snapshot hits). No
    no-thinking turn leaked a think tag.
- **DS4 history renders as generated under house style (2026-09-25).** The
  release encoder renders every past assistant transition in the current
  tier. House style renders each past turn from its own items: a reasoning
  item, even empty, means the turn thought (`<think>reasoning</think>`); none
  means it was a chat turn (`</think>`). Only the new turn's transition
  follows the current tier.
  - Serve emits an explicit empty reasoning item when a thinking turn closes
    its block immediately (every family; identified Qwen releases render it
    exactly like a missing item, the generic contract as the `<think></think>`
    it generated), and a DS4 chat generation never opens a reasoning item
    (its prompt already closed the block): any `<think>` it writes is
    content, admitted and replayed verbatim. Qwen binding still refuses
    inline `<think>` in assistant content; DS4 and Muse accept it as literal
    text. Replay is exact for clients that return these items, including
    empty ones.
  - Tier switches between `none` and `low` keep every earlier turn's bytes.
    `high` and `max` insert their effort prompt after BOS, so switching to or
    from them still changes the head.
  - Not guaranteed: legacy or client-omitted reasoning (renders as chat), a
    turn cut off inside its reasoning (replays closed), and a thinking turn
    that ends immediately after the opened `<think>` (no items, so the replay
    has consecutive user turns, which DS4 refuses).
- **A reasoning-only turn replays (Qwen, Flash-Next, DS4, Muse).** A thinking turn cut off
  by the token limit returns only an incomplete reasoning item. Replayed
  before the next user message, it is admitted as an assistant turn with
  empty visible text and its reasoning closed (Qwen
  `<think>\n{reasoning}\n</think>\n\n`, DS4 `<think>{reasoning}</think>`), a
  canonical completion rather than the unclosed bytes. Before 2026-09-26
  admission refused it, so the session could not continue. A trailing
  reasoning item, or one before a `function_call_output`, is still refused.
  K2 has its own parsers and still refuses both incomplete items and
  reasoning before a user message.
  - Pinned by `ds4_history_replays_as_generated_across_tier_switches` (tier
    chains through the partition, response items, admission and renderer)
    and `reasoning_item_presence_is_history_provenance`.
  - Serve replay, DS4 UD-IQ3_XXS, efforts low, none, low, none, items
    replayed verbatim, prompt / matched tokens per turn: before 1863/0,
    1903/0, 1977/1912, 1985/1927 (the switch to chat re-prefilled the whole
    history, 8.0 s at 1.9K tokens); after 1863/0, 1934/1912, 1976/1958,
    2058/2046 (completed-snapshot hits, 0.9-1.4 s prefill). Chat turns that
    followed visible past reasoning stayed chat: no reasoning item, no think
    tag in visible text, and correct answers.

## Cancellation

SIGINT/SIGTERM is checked around expensive startup phases, before admission,
while idle on a 100 ms admission poll, and at generation sink/chunk checkpoints.
The dedicated acceptor uses nonblocking accept with a 50 ms poll and is joined
during unwind, so a signal pending before the accept loop or arriving while idle
does not require a connection to wake the listener. Active-request shutdown is
bounded by the next checkpoint rather than immediate preemption.

For streaming requests, a disconnect is observed on an SSE write or a prefill
chunk heartbeat. Byte-oriented reasoning/tool partitioning can buffer token
boundaries that do not produce a write, so cancellation is write/chunk bounded,
not universally token- or time-bounded. The S1 cell measured 24 ms to the
following admission in its tested mid-decode case, but serve makes no universal
`<250 ms` claim. With V4.1 continuous batching, a request's disconnect is
observed between batched steps and drops only that request; batched steps
see only process shutdown, so an in-flight step is not interrupted by one
client. A non-stream response has no required write before completion;
graceful disconnect detection before that first write is inherently best-effort.

## S1 gate definitions (executed; see gate record)

1. **Thin client:** play.py rewritten against serve (direct HTTP + SSE,
   `x_qwen.seed`) at <150 lines. Artifact-named check: save-file bytes
   byte-identical to the CLI harness on a scripted 5-turn session plus
   one fork-by-truncation, temp 0, same seed; stderr explicitly outside
   the comparison.
2. **TTFT:** warm (resident, RAM-cache) turn-2 TTFT <150 ms at 8k
   context on Qwen3.6-35B-A3B; measured from request byte one to the
   first byte of the first `response.reasoning.delta` or
   `response.output_text.delta` event. Comments and lifecycle events
   excluded (review defect 5: heartbeats are SSE bytes; `response.created`
   fires at admission and measures nothing).
3. **Heartbeat:** first `: ping` within 1 s of request admission on a
   cold-prefill request (the client-timeout defense, gated separately).
4. **Prefix-stability goldens:** render fixtures pass — turn-append
   stability per family with documented divergence points,
   tool-continuation shape (fixture frozen before renderer), and the
   render→items→render replay-fidelity identity.
5. **Conformance:** Open Responses acceptance tests executed; every
   skipped test maps to a documented subset exclusion in this file; any
   failure or unlisted skip fails the gate.
6. **Cancellation:** mid-decode client abort → disconnect detected and
   next request's `response.created` emitted <250 ms after abort.
7. **No regression:** existing CLI surfaces untouched (parser tests,
   fixture tests, and a scripted legacy invocation matrix pass
   unchanged).

## Named risks

- Hand-rolled HTTP: scope strictly to loopback + Content-Length bodies +
  SSE writes; any request outside that shape gets a 4xx and a closed
  connection. If AI SDK fetch behavior (S2) demands more (keep-alive,
  chunked request bodies), prefer a minimal vendored parser over an
  async runtime — decision deferred to evidence.
- Dual-boundary capture doubles per-turn snapshot cost (S0: capture
  8–42 ms each, RAM); budget honestly in the stats line. Durable
  dual-publish doubles blob churn; F6 dedupe work may be pulled earlier
  if eviction pressure shows up in S2 agent loops.
- The serve stats surface is a new pinned contract; version it from day
  one (`serve_stats_v1`).

## Adversarial review record

The 2026-08-18 adversarial review returned REVISE with six
defects — item-list grammar vs turn grammar, `developer` role, unknown-
field policy, `sequence_number`, TTFT gate gameable by heartbeats, and
two interpretation-passable gates — all incorporated above, along with the
replay-fidelity golden, fixture-before-renderer ordering, and `x_qwen.stats`
response echo. Named riskiest assumption: stock-provider reasoning-item
replay fidelity (mitigated by the S1 golden; measured by the S2 gate's
`matched_tokens` definition).
