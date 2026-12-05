# Why the shared-residual sampler missed the editing safeguards

All 135 saved pairs and three independent judges were included. The frozen primary estimates and four simultaneous intervals were reproduced. The breakdown below is exploratory.

## Target edits and unchanged-label controls

| Judge | Target hits lost / gained | New / removed null hits | Net editing outcomes |
|---|---:|---:|---:|
| heldout_orientation_robust_seed0 | 10 / 1 | 3 / 0 | -12 |
| heldout_orientation_robust_seed1 | 5 / 3 | 0 / 0 | -2 |
| heldout_orientation_robust_seed2 | 5 / 0 | 0 / 0 | -5 |

A null hit means that the judge predicts the target manufacturer under a request that keeps the original manufacturer. Net editing outcomes are the target-hit change minus the null-hit change.

## Scanner direction and support

| Named judge | Stratum | Patients | Editing difference [descriptive 95% interval] |
|---|---|---:|---:|
| heldout_orientation_robust_seed0 | All patients | 15 | -8.89 [-22.22, +0.00] pp |
| heldout_orientation_robust_seed0 | GE → Siemens | 11 | -5.05 [-12.12, +0.00] pp |
| heldout_orientation_robust_seed0 | Siemens → GE | 4 | -19.44 [-58.33, +0.00] pp |
| heldout_orientation_robust_seed0 | interpolation only | 8 | -9.72 [-37.50, +0.00] pp |
| heldout_orientation_robust_seed0 | outside target echo range | 7 | -7.94 [-19.05, +0.00] pp |
| heldout_orientation_robust_seed0 | No QC warning | 13 | -10.26 [-25.64, +0.00] pp |
| heldout_orientation_robust_seed0 | QC warning | 2 | +0.00 [+0.00, +0.00] pp |
| heldout_orientation_robust_seed1 | All patients | 15 | -1.48 [-11.11, +6.67] pp |
| heldout_orientation_robust_seed1 | GE → Siemens | 11 | -2.02 [-15.15, +9.09] pp |
| heldout_orientation_robust_seed1 | Siemens → GE | 4 | +0.00 [+0.00, +0.00] pp |
| heldout_orientation_robust_seed1 | interpolation only | 8 | -6.94 [-22.22, +0.00] pp |
| heldout_orientation_robust_seed1 | outside target echo range | 7 | +4.76 [+0.00, +14.29] pp |
| heldout_orientation_robust_seed1 | No QC warning | 13 | -1.71 [-12.82, +7.69] pp |
| heldout_orientation_robust_seed1 | QC warning | 2 | +0.00 [+0.00, +0.00] pp |
| heldout_orientation_robust_seed2 | All patients | 15 | -3.70 [-13.33, +0.00] pp |
| heldout_orientation_robust_seed2 | GE → Siemens | 11 | +0.00 [+0.00, +0.00] pp |
| heldout_orientation_robust_seed2 | Siemens → GE | 4 | -13.89 [-41.67, +0.00] pp |
| heldout_orientation_robust_seed2 | interpolation only | 8 | -6.94 [-25.00, +0.00] pp |
| heldout_orientation_robust_seed2 | outside target echo range | 7 | +0.00 [+0.00, +0.00] pp |
| heldout_orientation_robust_seed2 | No QC warning | 13 | -4.27 [-15.38, +0.00] pp |
| heldout_orientation_robust_seed2 | QC warning | 2 | +0.00 [+0.00, +0.00] pp |

## Patient influence

- heldout_orientation_robust_seed0 net loss sources are Breast_MRI_866 (-7), Breast_MRI_445 (-3), Breast_MRI_261 (-2). Leaving out one patient at a time gives point estimates from -9.52 to -3.97 pp.
- heldout_orientation_robust_seed1 net loss sources are Breast_MRI_812 (-5). Leaving out one patient at a time gives point estimates from -3.97 to +2.38 pp.
- heldout_orientation_robust_seed2 net loss sources are Breast_MRI_866 (-5). Leaving out one patient at a time gives point estimates from -3.97 to +0.00 pp.

The candidate still misses the frozen editing safeguards. The patient and support breakdown explains where the loss occurred on this reused development cohort. A score-level mechanism would require paired examination of the sampler along the actual reverse trajectory. Source-image differences alone cannot determine which features changed the judge decisions.
