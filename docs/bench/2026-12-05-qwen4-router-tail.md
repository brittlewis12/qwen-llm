# Qwen4-35B-A3B M4 Packed Prefill: Router Ragged-M Tail

## Scope and Provenance

- **Device:** Apple M4 Max, 128 GB unified memory, macOS 15, no Metal 4 TensorOps.
- **Artifact:** `Qwen4-35B-A3B` `UD-Q4_K_XL` (both GGUF shards; `qwen4exp`, H=2048, E=256, top-8, F32 `ffn_gate_inp` router).
- **Base:** `bfa8cedd0`. Candidate commit: `fa112d927` (`QWEN_FN_M4_ROUTER_TAIL`, default on; rollback `QWEN_FN_M4_ROUTER_TAIL=0` restores generic `mat_mat_f32` on non-128-aligned widths while keeping M128-aligned `QWEN_FN_M4_ROUTER_MMA` active).
- **Scope:** Extends `small_f32_mma::try_encode` on non-tensor, pre-Apple10 devices to non-128-aligned widths in `512..=2048` for `router_shape_qualified` shapes excluding Flash-Next `(2560, 512)`, routing `m % 32 == 0` to `kernel_qwen4exp_small_f32_mma_k128_s4` and `m % 32 != 0` to `kernel_qwen4exp_small_f32_mma_k128_s4_tail`. Flash-Next `(2560, 512)` and Apple10 devices are unchanged.
- **Discipline:** Separate-process A-B-B-A using `qwen-bench suite -m MODEL --pp ... --runs 1 --seed 1 -o json` under both the machine build lock and Metal lease (`QWEN_METAL_LEASE_WAIT=1`, `MTL_DEBUG_LAYER` unset); AC power, `powermode_ac=2`, no recorded thermal/performance/CPU-power warnings in any JSON power snapshot. Every completed sample is retained below, including the initial load-spiked window.

## Exactness and Quality (`frontier_quality` on v3 and v4)

All teacher-forced next-token target logits (4,308 on `v3`, 3,941 on `v4`, including the 64 trailing causal singleton steps and `v4`'s 1,827-row ragged packed chunk) compared against `without_router_tail`:

| Lever | Corpus | Targets | Bitwise rows | Mean NLL (A → B) | signed dNLL | mean KL | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `router_tail` (`fa112d927`) | `v3` | 4308 | **4308** | 1.8308641566 → 1.8308641566 | **0** | **0** | **bitwise exact** |
| `router_tail` (`fa112d927`) | `v4` | 3941 | **3941** | 4.8595658046 → 4.8595658046 | **0** | **0** | **bitwise exact** |

- **Focused & contract checks (`fa112d927`):** `qwen4exp_prefill_tensor` 11 passed / 0 failed (including `m4_router_mma_matches_f64_with_offset_guards` and `m4_router_tail_mma_matches_f64_with_guards` across `513/544/1021/1827/2045/2047`, offset guards, rollback, and Flash-Next `(2560, 512)` refusal); `qwen4exp_moe` 37 passed / 0 failed / 5 ignored; `comparison_tripwire` 10 passed / 0 failed; `cargo fmt --check` and `git diff --check` clean; `docs/ENV.md` regenerated (`857` knobs, `0` polarity conflicts).

## Every A-B-B-A Timing Sample (tok/s; wall ms in parentheses; `build_identity=match`, `dirty=0`)

| Window | Width | A1 | B1 | B2 | A2 | mean B/A (d ms) | Load 1/5/15 (A1 start → A2 end) |
|---|---:|---:|---:|---:|---:|---:|---|
| `window1` (load spike on B1) | `pp512` | 1236.50 (414.1) | 1188.94 (430.6) | 1132.62 (452.0) | 1167.04 (438.7) | 0.9659x (+14.9) | 3.62/7.46/8.42 → 3.40/7.09/8.26 (B1 end 6.74/7.60/8.41) → 4.19/6.80/8.08 |
| `window1` (load spike on B1) | `pp2048` | 1396.26 (1466.8) | 1272.92 (1608.9) | 1257.20 (1629.0) | 1289.64 (1588.0) | 0.9420x (+91.5) | *(pp512/2048/4096 are aligned, untouched by tail)* |
| `window1` (load spike on B1) | `pp4096` | 1150.20 (3561.1) | 1025.29 (3995.0) | 1051.40 (3895.8) | 1074.29 (3812.7) | 0.9336x (+258.4) | |
| `window1` (load spike on B1) | `pp4095` | 1043.34 (3924.9) | 998.49 (4101.2) | 1027.77 (3984.3) | 1016.39 (4029.0) | 0.9838x (+65.8) | *(2,044-row selected chunk)* |
| `window2` (quiet) | `pp512` | 1236.63 (414.0) | 1236.43 (414.1) | 1236.34 (414.1) | 1237.72 (413.7) | 0.9994x (+0.3) | 2.71/5.80/7.59 → 2.49 → 2.31 → 2.02 → 1.79/4.79/7.05 |
| `window2` (quiet) | `pp2048` | 1396.78 (1466.2) | 1395.32 (1467.8) | 1384.19 (1479.6) | 1379.94 (1484.1) | 1.0010x (-1.5) | |
| `window2` (quiet) | `pp4096` | 1152.18 (3555.0) | 1108.83 (3694.0) | 1098.22 (3729.7) | 1096.17 (3736.6) | 0.9816x (+66.0) | *(linear A1→A2 thermal drift across 4096)* |
| **`window2` (quiet)** | **`pp4095`** | **1057.70 (3871.6)** | **1070.70 (3824.6)** | **1071.66 (3821.2)** | **1036.39 (3951.2)** | **1.0230x (-88.5)** | *(every B beats both A despite A1→A2 drift)* |
| **`pp4095_isolated` (quiet)** | **`pp4095`** | **1056.59 (3875.7)** | **1112.87 (3679.7)** | **1111.44 (3684.4)** | **1043.23 (3925.3)** | **1.0593x (-218.5)** | **1.77/4.64/6.95 → 1.88 → 2.04 → 1.96 → 1.95/4.26/6.68** |

*(Note: Under the production frontier schedule, `pp4096` executes `[0..2048, 2048..4096]` and does not hit a ragged chunk, while `pp4095` executes `[0..2048, 2048..2051, 2051..4095]` with a 2,044-row selected chunk.)*

## Stage Profiles (`QWEN4EXP_PACKED_PREFILL_PROFILE=1`, 2,045-token prompt, GPU ms)

| Arm | First / Warm / Profile GPU (ms) | Observer GPU/wall ratio, accepted? | L5 `post_ple_layer` | L5 `block.moe` | L5 `moe.routing` | L5 `moe.router` | L5 `moe.routed_gate_up` | L5 `moe.routed_down` | L7 `block.moe` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `2045-A` (`QWEN_FN_M4_ROUTER_TAIL=0`) | 1608.80 / 1597.19 / 1598.82 | 1.0010 / 1.0012, **true** | 37.314 | 16.693 | 4.180 | **4.028** | 7.558 | 3.540 | 16.496 |
| `2045-B` (`QWEN_FN_M4_ROUTER_TAIL=1`) | 1463.44 / 1451.90 / 1453.00 | 1.0008 / 1.0010, **true** | **33.720** | **13.065** | **0.522** | **0.369** | 7.587 | 3.541 | **12.874** |

- `L5 moe.router` drops from **4.028 ms → 0.369 ms** (-3.659 ms/layer, ~-146.4 ms across 40 layers), matching the accepted warm GPU total delta (**1597.19 → 1451.90 ms**, **-145.3 ms**) and profile command GPU delta (**1598.82 → 1453.00 ms**, **-145.8 ms**).

## Status

- Part 1 (M4 router ragged-M tail) is qualified, bitwise exact, and committed (`fa112d927`).
- Part 2 (M5 expert tensor tile) was halted before touching M5 because free disk space dropped below the 25 GB threshold on both machines (`21 GiB / 23 GB` on M4, `21 GiB / 23 GB` on M5).
