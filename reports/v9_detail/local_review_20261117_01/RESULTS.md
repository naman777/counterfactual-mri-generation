# Local mask, shortcut and integration review

The next local preparation tasks are complete. The mask revision avoids the observed noisy-background full-frame failure, and the probes/controls retain important limits. This does not establish an anatomy-preserving editor.

## Source-mask development

Training-only cutoffs were independently recomputed. Validation uses the exact frozen editor source slices; training uses the historical guide-audit selection. This differs from the validation slices of the prior guide probe. No validation image or generator score was used to tune numerical warning cutoffs. Algorithm development remains informed by the known validation failure, so this is development evidence.

| Mask / validation metric | Estimate [95% patient CI] |
|---|---|
| historical_005 / min_control_iou | 0.6233 [0.5401, 0.7082] |
| historical_005 / near_full_frame | 0.0667 [0.0000, 0.2000] |
| historical_005 / qc_warning | 0.2000 [0.0000, 0.4000] |
| noise_aware_v1 / min_control_iou | 0.8133 [0.7365, 0.8782] |
| noise_aware_v1 / near_full_frame | 0.0000 [0.0000, 0.0000] |
| noise_aware_v1 / qc_warning | 0.1333 [0.0000, 0.3333] |

The revised mask still warns on: Breast_MRI_024, Breast_MRI_255. All cases stay in the report. Coverage reduction alone is not verified tissue correction; low-signal tissue, contaminated corners and clinical boundaries remain unresolved.

## Source appearance remains accessible

Train-only decoders show accessible correlated source appearance. The fine guide can reconstruct the source better than a training-mean template, but the global fine-minus-coarse difference includes zero. The small local-decoder gain does not establish actual copying by a trained adapter.

| Fine-minus-reference MAD | Estimate [95% patient CI] |
|---|---|
| global vs global__coarse_control | -0.0017 [-0.0063, 0.0033] |
| global vs train_patient_mean_template | -0.0201 [-0.0276, -0.0119] |
| global vs global__coarse_fine__wrong_guide | -0.0352 [-0.0507, -0.0212] |
| local vs local__coarse_control | -0.0005 [-0.0006, -0.0004] |
| local vs train_patient_mean_template | 0.0447 [0.0295, 0.0587] |
| local vs local__coarse_fine__wrong_guide | -0.0138 [-0.0157, -0.0120] |

Targets are 64px source averages; no native fine-pathology reconstruction is established. The earlier scanner-label leakage evidence remains in force. No probe result certifies invariance or copy resistance.

## Fine-control blind spots retained

Training-only cutoffs and every stored decision were independently recomputed. Historical screens are unchanged.

| Development control | Fraction flagged [95% patient CI] |
|---|---|
| noise_0005 | 0.0667 [0.0000, 0.2000] |
| boundary_gain_seam | 0.0000 [0.0000, 0.0000] |
| boundary_translate_2px | 1.0000 [1.0000, 1.0000] |
| erase_1px | 0.4000 [0.2667, 0.5111] |
| erase_2px | 0.9556 [0.8889, 1.0000] |
| local_smooth_7px | 0.8000 [0.7111, 0.8889] |

One-pixel erasures are frequently missed; the gain seam is entirely missed in this cohort. For erasures, the headline averages the fraction of tested locations within patient. These are synthetic processed-grid engineering results with validation-informed metric development, not clinical lesion sensitivity or independent confirmation. All false flags and location strata remain. Zero/all observed detection gives a degenerate empirical interval, not population certainty.

## Final-parent integration

6 six-input copies completed 12 bounded local updates total (two per copy, batch two) on the actual epoch-130 additive and scale-shift parents. All data/noise/dropout draws match across copies, and the backbone and conditioner remain frozen. Strict CPU resume/rejection/control tests pass. All correct, zero, absent, wrong, coarse-erased/fine-erased guide routes and unmasked/full/empty/source/translated/wrong/final-compositing mask routes ran through the new evaluator at engineering t=2,w=3 on both axes. Full-mask outputs equal unmasked output exactly; absent guide equals the parent. Three named frozen judges receive source-native arrays with finite probabilities; these short-step checks supply no efficacy hit rates.

Batch-32 forward-only probes: 2 / 2 passed. This is distinct from batch-32 optimisation. Full training-batch backward/optimiser checks on the intended runtime remain unperformed. The saved weights are engineering-only snapshots, and the new trainer/evaluator are deliberately capped; no full efficacy run or cloud-ready package exists.

All source, code, report, checkpoint and prior detail-input hashes pass. The known NumPy/SciPy warning is retained. All three source-only all-patient/summary panels were visually inspected.

## Next concrete work

1. Make the boundary-seam blind spot a separate versioned metric-development task, preserving this failed screen and reporting new false flags; do not retune this report or call the proxy clinically validated.
2. Specify source-mask warning handling prospectively: retain warning cases, no favourable-case exclusion. Keep the mask test separate from the finer-guide comparison; source correspondence and copied background cannot certify internal tissue.
3. Prepare the full-exposure trainer/evaluator, multiple training replicas, fixed quantitative advancement criteria/multiplicity policy, exact package/input hashes and a time/cost cap. Complete full-training-batch backward/optimiser checks on the intended runtime before any efficacy launch. Local capped integration does not confer automatic paid permission.
4. Only after that package is reviewable, request the separate required paid allowance. No old remainder is transferred. Field-strength support still needs a separate data/protocol solution; no support rule, split, EchoTime or publication result was changed.

No mask, guide, model or default is promoted. Clinical anatomy and lesion preservation remain unknown.
