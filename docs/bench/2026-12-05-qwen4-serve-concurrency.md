# Qwen4 in the serve owner scheduler (M5 Ultra)

UD-Q4_K_XL, `qwen serve --max-context-tokens 16384 --max-tokens 400`, release
build, `QWEN_SERVE_FN_MAX_ACTIVE=4` unless stated. The machine was shared and
loaded: load average 21 to 26 and thermal pressure 0 to 1 throughout (sampled
before and after each arm). Startup logs `native=true`; members interleave with
width up to 4 and `batched_transitions` equal to the stepped transitions.

**Correctness.** Four request shapes (a tool call, two parallel tool calls, a
reasoning answer, a plain message) at temperature 0, served alone and then by
1, 2, 3 and 4 concurrent clients: every response equals its solo output and all
tool calls parse (1, 2, 0, 0 calls). Four identical 269-token requests, 3
repetitions each at 1 to 4 clients: all 12 sets identical to solo. The scripted
multi-turn tool loop (high and off, streaming and not, effort conflicts) passes
under the owner; follow-ups match 245 to 269 of 273 prompt tokens (live-session
and snapshot reuse).

**Aggregate decode throughput**, N identical 269-token requests, 3 repetitions
(spread under 2%):

| clients | single-flight (`MAX_ACTIVE=1`) | owner, native batching | owner, `NATIVE_BATCH=0` |
| ---: | ---: | ---: | ---: |
| 1 | 66.2 tok/s | 64.9 | 64.6 |
| 2 | 66.0 | 68.4 | 54.6 |
| 3 | 66.2 | 72.0 | 54.5 |
| 4 | 66.2 | 74.7 | 55.1 |

Native batching adds 13% aggregate at four clients on this loaded machine; the
owner without it is 17% below single-flight (interleaved member forwards).
Single-flight serializes, so its wall time grows linearly with clients; the
owner's per-client wall is 14.4 s at four clients against 16.3 s.
