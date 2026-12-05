# Completed replicated source-guide study

The finer guide **did not meet the frozen development advancement rule** against its matched coarse control. This is a reused-development comparison, not a clinical preservation or independent-test result. No editor default is promoted.

All nine adapters completed the same 20-epoch exposure: 2,780 applied updates each (25,020 total). The full 51-profile matrix contains 2,295 source/generation cases and 20,655 named-judge/control grades from 15 fixed validation source slices/patients, three adapter-training seeds and three generation seeds. These repeated cases are not 2,295 independent patients. EchoTime stays at each actual source value.

Independent local regrading checked every saved source/array, image diagnostic, named-judge probability/decision and absent-guide equality; maximum probability error was 1.78813934e-07. The supplementary audit checks all request/grade metadata, guide identities, array target labels and actual-source EchoTime. Full sampling trajectories and raw training noise arrays were not independently regenerated.

## Frozen primary gates

Each interval below uses the predeclared simultaneous family correction. Advancement also requires the predeclared per-training-seed directions and original support/correspondence safeguards. The tolerances are research choices, not clinical safety/equivalence margins.

| Control / metric / named judge | Fine minus coarse [simultaneous interval] | Interval and replica-direction pass |
|---|---:|---|
| target / interior_mad / heldout_orientation_robust_seed0 | -0.010988 [-0.013160, -0.008832] | True |
| target / interior_hf_residual_mad / heldout_orientation_robust_seed0 | -0.005556 [-0.006838, -0.004234] | True |
| null / interior_mad / heldout_orientation_robust_seed0 | -0.010831 [-0.012093, -0.009501] | True |
| target / paired_hit_delta / heldout_orientation_robust_seed0 | -0.066667 [-0.202500, 0.014815] | False |
| target / paired_hit_delta / heldout_orientation_robust_seed1 | -0.029630 [-0.118519, 0.044444] | False |
| target / paired_hit_delta / heldout_orientation_robust_seed2 | 0.022222 [0.000000, 0.088889] | True |

Original safeguards by adapter-training seed:

- 583301: provisional_validation_selection_not_anatomy_approval; selected operating point: {'timestep': 300, 'guidance': 3.0}.
- 583302: provisional_validation_selection_not_anatomy_approval; selected operating point: {'timestep': 300, 'guidance': 3.0}.
- 583303: provisional_validation_selection_not_anatomy_approval; selected operating point: {'timestep': 300, 'guidance': 3.0}.

## Manufacturer (primary)

Raw target-hit and target-minus-null editing are different quantities. These descriptive 95% intervals resample patients and adapter-training seeds independently, averaging the generation seeds within each cell.

| Mode / named judge | Target-hit % [95% CI] | Target-minus-null, percentage points [95% CI] |
|---|---:|---:|
| coarse_control / heldout_orientation_robust_seed0 | 71.1111 [51.0926, 89.6296] | 66.6667 [46.6667, 85.1852] |
| coarse_control / heldout_orientation_robust_seed1 | 71.8519 [50.3704, 91.1111] | 71.8519 [50.3704, 91.1111] |
| coarse_control / heldout_orientation_robust_seed2 | 65.1852 [44.4444, 84.4444] | 65.1852 [44.4444, 84.4444] |
| coarse_fine / heldout_orientation_robust_seed0 | 65.9259 [44.4444, 85.9259] | 60.0000 [37.7778, 81.4815] |
| coarse_fine / heldout_orientation_robust_seed1 | 68.8889 [46.6667, 88.8889] | 68.8889 [46.6667, 88.8889] |
| coarse_fine / heldout_orientation_robust_seed2 | 67.4074 [46.6667, 86.6667] | 67.4074 [46.6667, 86.6667] |
| learned_zero / heldout_orientation_robust_seed0 | 66.6667 [44.4444, 86.6667] | 62.2222 [40.0000, 82.2222] |
| learned_zero / heldout_orientation_robust_seed1 | 73.3333 [51.1111, 93.3333] | 73.3333 [51.1111, 93.3333] |
| learned_zero / heldout_orientation_robust_seed2 | 65.1852 [44.4444, 84.4444] | 65.1852 [44.4444, 84.4444] |

## Field Strength (exploratory)

Raw target-hit and target-minus-null editing are different quantities. These descriptive 95% intervals resample patients and adapter-training seeds independently, averaging the generation seeds within each cell.

| Mode / named judge | Target-hit % [95% CI] | Target-minus-null, percentage points [95% CI] |
|---|---:|---:|
| coarse_control / heldout_orientation_robust_seed0 | 37.7778 [17.7778, 60.0000] | 37.7778 [17.7778, 60.0000] |
| coarse_control / heldout_orientation_robust_seed1 | 51.1111 [31.1111, 73.3333] | 51.1111 [31.1111, 73.3333] |
| coarse_control / heldout_orientation_robust_seed2 | 42.2222 [20.7407, 65.1852] | 42.2222 [20.7407, 65.1852] |
| coarse_fine / heldout_orientation_robust_seed0 | 40.0000 [20.0000, 62.2222] | 40.0000 [20.0000, 62.2222] |
| coarse_fine / heldout_orientation_robust_seed1 | 44.4444 [24.4444, 66.6667] | 44.4444 [24.4444, 66.6667] |
| coarse_fine / heldout_orientation_robust_seed2 | 42.9630 [22.2222, 65.9259] | 42.9630 [22.2222, 65.9259] |
| learned_zero / heldout_orientation_robust_seed0 | 41.4815 [20.7407, 62.2222] | 41.4815 [20.7407, 62.2222] |
| learned_zero / heldout_orientation_robust_seed1 | 48.8889 [26.6667, 71.1111] | 48.8889 [26.6667, 71.1111] |
| learned_zero / heldout_orientation_robust_seed2 | 48.8889 [26.6667, 71.1111] | 48.8889 [26.6667, 71.1111] |

Field-strength support is 1 forward / 7 reverse eligible patients, versus the unchanged minimum of 2 per direction. Its results cannot pass that support requirement. Source-mask warning patients (Breast_MRI_024, Breast_MRI_255) and all unsupported/out-of-range cases remain in the outputs and analysis strata.

## Historical reference (context only)

The historical alpha-.50 editor has one trained adapter held fixed. These matched source/generation comparisons do not constitute matched training-seed replication for that old adapter.

| Named judge | New fine minus historical alpha-.50 target-minus-null, percentage points [95% crossed CI] |
|---|---:|
| heldout_orientation_robust_seed0 | -4.4444 [-14.8148, 4.4444] |
| heldout_orientation_robust_seed1 | -8.8889 [-20.0000, 0.0000] |
| heldout_orientation_robust_seed2 | 0.7407 [-6.6667, 8.8889] |

## Limits and retained controls

The source-mask interior, high-frequency residual and SSIM diagnostics measure correspondence to the source. They do not establish lesion/anatomy preservation or physical scanner realism. The same validation cohort has been used in earlier development; the three training replicas give limited replication, not independent confirmation.

Every correct/zero/absent/wrong/split-guide condition, original-label null, identity, direction, support and mask-warning stratum remains in the analysis tables. For coarse_control, both input channel blocks contain coarse guides: its fine_only condition retains the second coarse block, not fine information. For coarse_fine, fine_only retains the actual finer block. Learned_zero supplies no source guide. No adverse control is discarded.

## Allocation and evidence

The provider reports the app stopped. Worker duration: 21908.64 seconds; conservative app-wall estimate including the frozen rate margin and reserve: US$10.7347 against the separate US$12 allowance. The provider invoice is unknown. Previous allocations stay closed; unused balances do not authorise another paid run.

- [Raw retrieval](D:/mri-one-capstone/capstone/counterfactual-mri-generation/reports/v10_detail/results_20261117_01/README.md)
- [Saved-output verification](D:/mri-one-capstone/capstone/counterfactual-mri-generation/reports/v10_detail/final_20261117_02_verified/README.md)
- [Metadata verification](D:/mri-one-capstone/capstone/counterfactual-mri-generation/reports/v10_detail/metadata_verification_20261117_01/README.md)
- [Actual training-journal verification](D:/mri-one-capstone/capstone/counterfactual-mri-generation/reports/v10_detail/training_verification_20261117_01/README.md)
- [All crossed/per-replica/control tables](D:/mri-one-capstone/capstone/counterfactual-mri-generation/reports/v10_detail/final_20261117_02_analysis/README.md)
- [Frozen postprocessing/contextual reference](D:/mri-one-capstone/capstone/counterfactual-mri-generation/reports/v10_detail/final_20261117_02_report/README.md)
- [All-patient/all-judge figures](D:/mri-one-capstone/capstone/counterfactual-mri-generation/reports/v10_detail/final_visuals_20261117_02/README.md)
- [Budget/app-stop evidence](D:/mri-one-capstone/capstone/counterfactual-mri-generation/reports/v10_detail/budget_20261117_01/README.md)
