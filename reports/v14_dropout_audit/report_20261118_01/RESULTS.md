# Local diagnosis after the failed guide-dropout advancement test

The completed candidate still fails three primary interval safeguards. This diagnosis does not retest or relax those requirements. It finds matching implemented exposure, heterogeneous patient effects and no restoration of the measured fixed-input label-response strength. Simple guide-state dropout is not established as an editing improvement.

## Evidence and uncertainty

All 93 old/new profiles are retained: 4,185 saved cases and 37,665 named-judge/control grades. The target/null decomposition contains 12,555 case/judge rows. All 69 paired contrasts retain direction, support, warning and replica strata. An independent raw pivot and direct index-resampled calculation reproduce all 360 primary diagnostic intervals. The original ten simultaneous gates remain unchanged and failed.

Added intervals below are **post-hoc descriptive 95% crossed patient/training-seed CIs**; generation seeds are averaged inside each cell. They are not the original simultaneous primary intervals. A separately declared 18-member interaction family is retained in the full CSV. No member of the correct-guide interaction has a strictly positive lower family bound.

## Did the fine model improve, or did the coarse comparison change?

| Named judge | New fine − old fine | New coarse − old coarse | Change in fine − coarse gap |
|---|---|---|---|
| heldout_orientation_robust_seed0 | +0.741 [-5.185, +8.148] | -2.222 [-6.667, +0.000] | +2.963 [-4.444, +11.111] |
| heldout_orientation_robust_seed1 | +0.000 [+0.000, +0.000] | -1.481 [-4.444, +0.000] | +1.481 [+0.000, +4.444] |
| heldout_orientation_robust_seed2 | +2.963 [+0.000, +8.889] | +2.222 [+0.000, +6.667] | +0.741 [-4.444, +6.667] |

Values are percentage-point changes in target-minus-null editing. For robust seed0 and seed1, the apparent narrowing of the fine/coarse gap partly comes from worse coarse-model point estimates. It does not establish that fine-guidance editing improved. Judge seed1 has exactly unchanged observed fine-model editing outcomes.

## Separate target hits from null-label drift

| Named judge | Target-hit change | Null-hit change | Target-minus-null change |
|---|---|---|---|
| heldout_orientation_robust_seed0 | -0.741 [-6.667, +5.926] | -1.481 [-5.926, +0.000] | +0.741 [-5.185, +8.148] |
| heldout_orientation_robust_seed1 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| heldout_orientation_robust_seed2 | +2.963 [+0.000, +8.889] | +0.000 [+0.000, +0.000] | +2.963 [+0.000, +8.889] |

Each row compares new fine with old fine. An improvement from fewer null hits is distinct from more successful target edits. For seed0, the nominal gains on Breast_MRI_261 and Breast_MRI_445 lie outside the target EchoTime range; the latter comes from fewer null hits, without a target-hit gain. Losses remain on Breast_MRI_812 and Breast_MRI_866. All are retained, not selected for advancement.

| Support stratum, new fine − old fine | Robust seed0 | Robust seed1 | Robust seed2 |
|---|---|---|---|
| Interpolation-supported | -4.167 [-12.500, +0.000] | +0.000 [+0.000, +0.000] | +5.556 [+0.000, +15.278] |
| Outside target EchoTime range | +6.349 [+0.000, +19.048] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

These are percentage-point changes with descriptive CIs. EchoTime itself is never edited. Unsupported-request gains do not establish a supported physical scanner effect. The source warnings Breast_MRI_024 and Breast_MRI_255 stay in every analysis.

## Actual training exposure

All 16,680 actual update rows and 532,080 sample exposures are counted. Full-guide exposure is 40.041–40.055% across unique training seeds. Full-guide plus conditional-label exposure is 35.984–36.002%, compared with 90.054–90.061% conditional/full-guide exposure in the old policy.

Actual gate counts match independently audited checkpoints, and paired coarse/fine streams match exactly. Source indices, patients, noise hashes, timesteps and label-drop records also match the historical run. No state-routing or draw-mismatch bug is exposed by this audit. These counts do not measure each state’s causal gradient effect. An absent adapter contributes no adapter gradient; zero input can still train its biases. Matched modes are repeated use of the same gate draws, not independent samples.

## Fixed-input label-response probe

The laptop evaluates 2,160 source/target/null epsilon observations on the same noisy source inputs, both old/new models, all replicas/guide controls and t=100/300. One generation seed is used. Every raw epsilon tensor is saved. Independent float64 Torch calculations reproduce every metric; all 30 initial noise inputs are exactly replayed. All 360 absent-adapter observations match the parent exactly.

| t=300, correct guide comparison | Response/parent-RMS ratio difference | Alignment difference |
|---|---|---|
| new_fine_minus_old_fine | -0.025 [-0.034, -0.015] | -0.001 [-0.006, +0.006] |
| new_coarse_minus_old_coarse | -0.025 [-0.031, -0.020] | -0.019 [-0.024, -0.014] |
| new_fine_minus_new_coarse | -0.075 [-0.094, -0.056] | -0.058 [-0.073, -0.045] |
| guide_effect_interaction | +0.000 [-0.010, +0.013] | +0.018 [+0.010, +0.027] |

Dropout reduces the fixed-input response magnitude in both arms; the fine-minus-coarse magnitude gap remains. Relative alignment changes are also affected by worse coarse-model alignment. These are surrogate signals, not new classifier success rates, actual reverse states or proof of the cause of every failure. The independent check regrades all stored epsilon vectors and inputs; it does not replay every network forward.

## Concrete next local step

A shared-guide-residual epsilon combiner is implemented and algebra-tested against all 2,160 saved observations. It preserves the frozen parent’s source/target conditional difference at a fixed noisy input while adding a common guide residual. Absent-guide and zero-guidance endpoints are checked. It is not yet a full sampler or an efficacy result. The parent’s scanner response can itself be spurious; this construction does not guarantee good reverse trajectories or clinical preservation.

Next implement the distinct sampler, verify its short-trajectory endpoints and unchanged weights/random streams, then benchmark and freeze a bounded laptop pilot before judging editing performance. Existing negative outcomes, all guide controls and independent judges must remain. No paid cloud run, retraining, new test-cohort use, EchoTime edit or default promotion occurred here.

Detailed proposal: `reports/v14_dropout_audit/shared_residual_algebra_20261118_01/NEXT_LOCAL_PROTOTYPE.md`.
Figures: `reports/v14_dropout_audit/visuals_20261118_01`. All full contrast, patient and exposure CSVs remain linked by inputs.json.
