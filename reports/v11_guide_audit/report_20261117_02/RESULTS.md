# Generator guide-control diagnosis

**Finding:** the completed data support a guide-dependent source-correspondence/editing trade-off, but do not prove source copying. Finer guidance reduces the target-versus-null image change and weakens/rotates the one-step manufacturer-label response. A guide-state dropout candidate is implemented and has passed capped local integration checks; it has not undergone efficacy training.

The previous advancement failure remains unchanged. This is exploratory analysis after the primary outcome was known, using the same 15 development source patients, three training replicas and three saved generation seeds. All 51 profiles / 2,295 cases / 6,885 case-by-judge observations are retained. No test pixels, new reverse edits, paid cloud app, publication change or default promotion. Clinical anatomy/lesion preservation remains unknown.

## Where the primary editing change comes from

Editing is target hit minus original-label-null hit. These are fine-minus-coarse paired differences with descriptive 95% crossed patient/training-seed intervals; they do not replace the original simultaneous advancement intervals.

| Named robust judge | Target-hit change, pp | Null-hit change, pp | Net editing change, pp |
|---|---:|---:|---:|
| heldout_orientation_robust_seed0 | -5.1852 [-14.0741, 0.0000] | +1.4815 [0.0000, 5.9259] | -6.6667 [-16.2963, 0.0000] |
| heldout_orientation_robust_seed1 | -2.9630 [-8.8889, 2.2222] | +0.0000 [0.0000, 0.0000] | -2.9630 [-8.8889, 2.2222] |
| heldout_orientation_robust_seed2 | +2.2222 [0.0000, 6.6667] | +0.0000 [0.0000, 0.0000] | +2.2222 [0.0000, 6.6667] |

Strict-source-interior target-versus-null absolute image change (fine minus coarse): -0.0066 [-0.0090, -0.0043] normalised intensity units. This is an image-change measure, not a clinical preservation score. The new distance/HF diagnostics were independently recomputed for every saved array using a separate Torch convolution; all primary point estimates reproduce the earlier study.

Losses for judge seed0 are mainly target-hit losses with a smaller contribution from null hits. Seed1 has a different patient/direction pattern; seed2 has gains. patient_contributions.csv contains every patient for all three named judges. Neither warning source (024/255) is removed. Do not replace the full cohort by a favourable subset.

| Named robust judge | Range of leave-one-patient-out net point differences, pp (not a CI) |
|---|---:|
| heldout_orientation_robust_seed0 | [-7.9365, -4.7619] |
| heldout_orientation_robust_seed1 | [-3.9683, -0.7937] |
| heldout_orientation_robust_seed2 | [0.0000, 2.3810] |

The two negative judge point differences remain negative after leaving out any single patient. This sensitivity check does not authorise omission or change the frozen gates.

## What the guide controls can establish

A zero input still activates learned adapter biases. An absent adapter exactly restores the frozen parent. The coarse-control second block contains duplicated coarse information; its fine_only control is not a fine guide. Wrong-patient and split/zero guide states were not trained as such interventions, so degradation can reflect distribution shift. Correct-minus-control differences alone do not prove copying or scanner-invariant anatomy.

All 15 declared editing interactions are shown below. Interaction = (fine minus coarse with correct guide) minus (fine minus coarse with the named control). Intervals use the declared 15-member simultaneous family. The other many diagnostic intervals are descriptive 95% only.

| Control interaction | Named robust judge | Editing interaction, pp [family interval] |
|---|---|---:|
| interaction__correct_minus_zero | heldout_orientation_robust_seed0 | -11.8519 [-43.7037, 13.3333] |
| interaction__correct_minus_zero | heldout_orientation_robust_seed1 | -1.4815 [-31.1111, 28.1481] |
| interaction__correct_minus_zero | heldout_orientation_robust_seed2 | +14.0741 [-8.8889, 37.7778] |
| interaction__correct_minus_absent | heldout_orientation_robust_seed0 | -6.6667 [-22.2222, 2.2222] |
| interaction__correct_minus_absent | heldout_orientation_robust_seed1 | -2.9630 [-13.3333, 4.4444] |
| interaction__correct_minus_absent | heldout_orientation_robust_seed2 | +2.2222 [0.0000, 11.1111] |
| interaction__correct_minus_wrong | heldout_orientation_robust_seed0 | -19.2593 [-40.7407, -0.7407] |
| interaction__correct_minus_wrong | heldout_orientation_robust_seed1 | -9.6296 [-35.8037, 14.0741] |
| interaction__correct_minus_wrong | heldout_orientation_robust_seed2 | -17.7778 [-43.2111, 5.1852] |
| interaction__correct_minus_coarse_only | heldout_orientation_robust_seed0 | -9.6296 [-43.9519, 20.0000] |
| interaction__correct_minus_coarse_only | heldout_orientation_robust_seed1 | +4.4444 [-20.0000, 34.3222] |
| interaction__correct_minus_coarse_only | heldout_orientation_robust_seed2 | +11.1111 [-14.8148, 35.5556] |
| interaction__correct_minus_fine_only | heldout_orientation_robust_seed0 | -5.1852 [-17.7778, 6.6667] |
| interaction__correct_minus_fine_only | heldout_orientation_robust_seed1 | +2.9630 [-4.4444, 12.5926] |
| interaction__correct_minus_fine_only | heldout_orientation_robust_seed2 | +1.4815 [-7.4074, 11.1111] |

The correct-versus-wrong interaction is strongest for robust judge seed0; the pattern is not uniform across judges. Wrong guides also change anatomy-related image content, so higher judge editing under wrong guidance is not a desirable editor. Every direction/support/warning stratum and per-training-seed interval remains in the full analysis tables. Field strength still has insufficient directional support and is exploratory.

## Local one-step label-response probe

The same noisy source is evaluated under source manufacturer, target manufacturer and null condition; field strength and EchoTime stay at the source. No reverse trajectory is sampled. All 15 sources, three training seeds, both guided models and all six controls are included at t=100 and t=300, with one already fixed noise seed. The following are correct-guide fine-minus-coarse differences with descriptive 95% crossed intervals. These are epsilon-vector diagnostics, not classifier hit rates.

| Timestep | Diagnostic | Difference [95% CI] |
|---:|---|---:|
| 100 | label_response_rms | -0.0037 [-0.0059, -0.0017] |
| 100 | response_ratio_to_parent | -0.0495 [-0.0783, -0.0206] |
| 100 | response_cosine_to_parent | -0.1021 [-0.1175, -0.0870] |
| 100 | unconditional_adapter_shift_rms | +0.0526 [0.0481, 0.0572] |
| 300 | label_response_rms | -0.0042 [-0.0056, -0.0029] |
| 300 | response_ratio_to_parent | -0.0757 [-0.0961, -0.0544] |
| 300 | response_cosine_to_parent | -0.0762 [-0.0906, -0.0616] |
| 300 | unconditional_adapter_shift_rms | +0.0237 [0.0211, 0.0265] |

At both inspected timesteps, finer guidance reduces the label-response RMS relative to the parent, reduces alignment with the parent label-response direction, and creates a larger shift in the unconditional CFG arm. This supports investigating conditional-signal competition. It does not establish the cause of every judge loss: only one noise seed was probed, q(source,t) differs from actual later reverse states, and no clinical assessment exists. The 180 absent-parent observations are exactly equal; the parent and all source hashes were checked. Raw epsilon vectors were not saved or independently replayed for every forward.

## Implemented candidate and next decision

The proposed single change is independently sampled guide-state dropout during adapter training. The prototype supports full, coarse-only, second-block-only, zero-input and absent-adapter states; it keeps source labels, the parent, conditioner and loss definition fixed. The 12 disposable actual updates exercise every state and retain matched source/noise/label-drop draws across modes. All six fresh copies update finite adapter weights while parent/conditioner bytes stay unchanged. Seven analysis/prototype tests pass across the two suites.

**These are engineering checks, not a trained improvement.** No efficacy checkpoint is saved. A full versioned trainer/config with strict new-policy resume identity, a frozen execution package and intended-runtime full-batch checks are still required before full training. NEXT_EXPERIMENT.md records the prospective design, resources and limits.

## Evidence

- [Analysis](D:/mri-one-capstone/capstone/counterfactual-mri-generation/reports/v11_guide_audit/paired_diagnosis_20261117_01/README.md)
- [Independent image/statistical checks](D:/mri-one-capstone/capstone/counterfactual-mri-generation/reports/v11_guide_audit/verification_20261117_01/README.md)
- [Local response probe](D:/mri-one-capstone/capstone/counterfactual-mri-generation/reports/v11_guide_audit/forward_probe_20261117_01/README.md)
- [Probe identity audit](D:/mri-one-capstone/capstone/counterfactual-mri-generation/reports/v11_guide_audit/probe_verification_20261117_01/README.md)
- [Gated engineering](D:/mri-one-capstone/capstone/counterfactual-mri-generation/reports/v11_guide_audit/engineering_20261117_01/README.md)
- [All-patient/all-control figures](D:/mri-one-capstone/capstone/counterfactual-mri-generation/reports/v11_guide_audit/visuals_20261117_01/README.md)
