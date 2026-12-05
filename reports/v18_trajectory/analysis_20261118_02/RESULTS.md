# Where the two sampler trajectories diverge

Reproduced all 48 frozen endpoint judge decisions from the selected remote outputs. The laptop replay uses the original sampler functions with forward hooks. Both arms started at the same noisy state for every matched request.

The plots grade reconstructed clean-image estimates at fixed denoising steps. The judges were evaluated on final images in the original study. Intermediate scores here are diagnostic proxies. The cases were selected after seeing the final outcomes, so this comparison cannot estimate a population effect.

| Source | Role | Selecting judge | Target probability, ordinary → shared | Null probability, ordinary → shared |
|---|---|---|---:|---:|
| Breast_MRI_866 | loss | heldout_orientation_robust_seed0 | 0.748 → 0.398 | 0.000 → 0.000 |
| Breast_MRI_429 | agreement | heldout_orientation_robust_seed0 | 0.999 → 0.998 | 0.015 → 0.016 |
| Breast_MRI_812 | loss | heldout_orientation_robust_seed1 | 0.711 → 0.366 | 0.000 → 0.000 |
| Breast_MRI_539 | agreement | heldout_orientation_robust_seed1 | 0.996 → 0.998 | 0.000 → 0.000 |

See probability_pairs.csv for all named judges and captured steps. The same-state score comparison at the first step and the differences at later, sampler-specific states are both retained. Observing a divergence does not isolate a causal image feature.
