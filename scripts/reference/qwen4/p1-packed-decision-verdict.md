# P1 packed-prefill decision-injection verdict

**FAIL — keep the released Qwen4 packed dtype refusal.** This is the
first judged corpus under the final amendment in section 4 of
`docs/QWEN4-BRINGUP.md`; the frozen policy is
`p1-packed-decision-bounds.json` (commit `f7a4f01aa`). No limit or
seed was changed after capture.

## Prior-failure diagnosis

Using the original mixed-precision limits, the refreshed natural serial
and packed early-layer streams were bitwise equal to the archived
observations. The target layer-1 membership swaps were:

| Corpus | Position | Serial expert | Packed expert | Reference cutoff margin | HC relative RMS before / one override / limit |
| --- | ---: | ---: | ---: | ---: | --- |
| v2 | 522 | 49 | 32 | 6.65665e-4 | 0.160494688 / 0.000681964 / 0.002076483 |
| v3 | 3727 | 32 | 29 | 6.48499e-5 | 0.081255903 / 0.000755057 / 0.002097132 |

The target-only overrides remove 413/455 and 27/132 original failures.
The layer-ordered membership-only replay (without forcing order-only
differences) removes **all** original failures and leaves no new failures
or unresolved membership swaps. Its forced roots are v2: 2/5/2/1
at MoE layers 0/1/2/3; v3: 6/19/17/10 at those MoE layers and 193 at
QSA layer 3. Every root satisfies the capped local near-tie rule.
The v2 target itself becomes matched after the layer-0 correction.
This passes the diagnosis; it does not qualify the full trajectory.

## Final matched-decision judgment: v2

Released UD-Q4_K_XL, M4 fallback, 920 forced tokens, one packed
command (0..920), 919 teacher-forced transitions. Full native serial
decisions injected at all 40 MoE layers in both trajectories; all QSA
selection is dense here. The stochastic controls use the actual F16
and BF16 staging sites in the manifest. The unperturbed native serial
early HC and NLL are bitwise identical to the archived reference.

| Arm | Mean NLL (nats) |
| --- | ---: |
| Native serial | 5.615143873195223 |
| Injected seed 11 | 5.615599252963825 |
| Injected seed 23 | 5.614658669230034 |
| Injected seed 37 | 5.614662435170136 |
| Injected seed 51 | 5.616061088038252 |
| Injected seed 71 | 5.615693544510446 |
| Injected packed | 5.615448493109605 |

The measured bounds were written before packed capture: NLL limit
0.002751644529089603 (3x the maximum control change), max pointwise
HC limit 0.018291773267206542. NLL change 0.000304619914382798 passes.
All 14,720 early HC stream-points pass; worst error/limit
0.427986669 at layer 0, position 877, stream 2.

**Decision gate fails:** 212 pre-override membership flips, six out of
radius, no incorrect score-ranking rows. An independent read of the
exported scores and IDs reproduced all six, with the reference-RMS
cap active in every case:

| Position | Layer | Reference-only expert | Packed-only expert | Radius | Distance | Ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 671 | 27 | 37 | 210 | 0.021502738 | 0.113282681 | 5.268291 |
| 671 | 28 | 35 | 237 | 0.022481232 | 0.176408052 | 7.846903 |
| 671 | 29 | 1 | 3 | 0.023204745 | 0.057794333 | 2.490626 |
| 671 | 32 | 134 | 75 | 0.021594411 | 0.044553280 | 2.063186 |
| 370 | 33 | 198 | 27 | 0.022498010 | 0.049255371 | 2.189321 |
| 671 | 34 | 201 | 137 | 0.022046896 | 0.157584429 | 7.147692 |

The maximum score relative RMS (reported, not a separate packed
gate) is 0.016445724. At logit sample positions 0, 87, 522, 919,
KL max/mean are 5.86953e-5 / 1.48029e-5, relative RMS max 0.003874319,
top-1 4/4. These continuous/quality passes cannot override the
decision gate.

Dispatch evidence: the packed command used 30
`kernel_gdn_step_decay_packed_nsg4_f32`, 40
`kernel_moe_route_bucket_slots_f32`, 40
`kernel_qwen4exp_diag_force_moe`, grouped Q4_K/Q5_K/Q6_K expert
kernels, and two `kernel_mat_mat_bf16_bfloat_act_f32` PLE projections.
Each observed stochastic scalar command dispatched 330 Q8 projection,
48 Q4_K, 48 Q5_K, 24 Q6_K, 40 shared SwiGLU, ten dense-attention
query and ten probability, and two BF16 operand probes. The
stochastic adjacent-value/unbiased fixture passes.

## Stop

The final rule requires every gate; the out-of-cap decisions are
decisive even though the selected experts used for computation were
matched. The released packed dtype admission remains unchanged.
No natural-mode ensemble, additional v3/v4 qualification, complete
local-swap grid or planted-bug judgment was run after the failure.
TensorOps remains unqualified. No amendment or further packed
qualification is proposed.
