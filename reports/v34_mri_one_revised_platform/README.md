# MRI One revised-paper evidence

The platform uses field-strength results from the supplied revised manuscript, with acquired input vendor and echo time held fixed. The supplied PDF is a source for the displayed results and table selection.

| Platform output | Builder | Source |
| --- | --- | --- |
| `mri-one/web/src/data/field-strength-study.json` | `mri-one/server/scripts/build_showcase.py` | Phase 12 field-strength `field_strength_results.csv` and `field_strength_summary.json`, conventional `baseline_results.csv`, `fid_mmd_results.json`, predictor test metrics, and the preprocessing split sanity report. |
| Cohort confidence interval | Same builder | Patient-cluster percentile bootstrap, 10,000 draws with seed 42 from the archived field-strength CSV. Recompute the slice-weighted hit rate in each resampled cohort using all selected slices from each sampled patient. This interval is calculated for the site. |
| `mri-one/web/src/data/strength-sweep.json` and `mri-one/web/public/sweep/` | Same builder | The seven revised Table 5 rows come from `phase12/ablation/ablation_results.json`. The initial t=100, w=3 image is the archived Phase 12 edit for example_093. Other images are new previews on that source using the local epoch-10 checkpoint and the same seed. |
| `mri-one/web/src/data/showcase-cases.json` and `mri-one/web/public/showcase/` | Same builder | Archived field-strength images, case metrics and source split records. The gallery uses archived original-predictor hits with target gains above 0.5, ranked by SSIM with a per-patient cap and a visually selected featured slice. |
| `mri-one/web/public/landing/` | `build_showcase.py --hero` | Neighbouring acquired slices from the featured case's series, the archived featured edit and epoch-10 previews. |
| Live field-strength picker | Existing live demo bundle and a field-only subset of its original case list | The live demo uses the existing service preset. The saved gallery and paper evidence use the archived study. |

The builder references above point to the asset-generation script as run in MRI One revision `4d4c167`. The frontend uses its generated assets. The landing page describes original-predictor responses within the Duke study. The separate tumour detection workflow keeps the frozen recipe and outcomes from its own study. The operating-point checkpoint identity noted as unverified in the supplied paper remains distinct from the local checkpoint used for new previews.
