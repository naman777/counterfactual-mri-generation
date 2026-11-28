# Claim sources and replay instructions

Paths in the register are relative to `counterfactual-mri-generation/`. The manuscript uses `final-version/` as its editorial checkpoint and uses frozen experiment files as numerical evidence.

## Claim register

| Proof location | Evidence and scope |
| --- | --- |
| Abstract, historical slice-weighted comparison | `reports/v2_quickwins/bootstrap/bootstrap_ci.csv`, the field-strength t100/w5 hit row, and `reports/v2_quickwins/regrade/regrade_summary.csv`, the corresponding robust seed-0 overall hit row. The original CNN and training-cohort robust ResNet-18 are named in the abstract. The intervals resample patients and the point estimates weight slices. |
| Dataset and split table | `reports/v11_submission_20261116_02/dataset_summary.json` gives the historical partitions. `reports/v22_duke_replication/replication_20261118_02/historical/primary.json` supplies the historical edit subset. The locked `inputs.csv`, `protocol.json` and `reports/v21_fresh_duke/acquisition_20261118_02/lock.json` identify the fresh sample and its scanner groups. The axial 2D spin-echo and acquisition-order checks are in `reports/v28_external_acrin/RESULTS.md` and its header and timing tables. |
| Method, algorithm and hyperparameter table | `configs/diffusion.yaml`, the epoch-10 checkpoint's embedded configuration, `src/training/train_diffusion.py`, and `scripts/v4_convergence/core.py` establish the editor. `reports/predictor/ax_t1_128/training_summary.json` records the CNN configuration. `reports/v4_heldout_judge/implementation_20261016_02/training_protocol.json`, `scripts/v4_heldout/train_judge.py` and `reports/v4_heldout_judge/b2_local_20261016_01/training/orientation_robust_seed0/train.json` establish the held-out assessor recipe and selected epoch. Sampler settings and control definitions are in the locked replication protocol. |
| Real accuracy and orientation | `reports/v22_duke_replication/replication_20261118_02/real/accuracy.csv` records native and vertical-flip estimates on the same fresh sources. |
| Same-image field-strength rates and patient intervals | The replication run's `historical/primary.json`, `epoch10_field_strength/primary.json` and `epoch110_field_strength/primary.json`. Direction and source-correct sensitivity come from the epoch-10 report. Agreement across named judges and directions is in `reports/v23_replication_analysis/analysis_20261119_01/paired_summary.csv`. |
| Histogram matching and replay comparisons | `epoch10_field_strength/hits.csv`, `control_differences.csv` and `per_slice.csv` in the locked run. `reports/v29_method_assessor/contrasts.csv` supplies the paired comparison between the two assessor-specific diffusion advantages. |
| Image evidence | `reports/v25_fresh_image_diagnostics/analysis_20261119_01/patient_image_summary.csv` supplies the epoch-10 source SSIM difference. The discordance figure uses saved image chunks with matching source, grade and generation-log hashes. `evidence/figure_selection.json` identifies both selected cases by locked offset and array hash. |
| Manufacturer follow-up | `epoch10_manufacturer/hits.csv` and `control_differences.csv` in the locked run. The verification and failure coverage are summarised in `reports/v22_duke_replication/verification_20261119_02/MANUFACTURER.md` and its JSON receipt. |
| Limitations and omitted claims | The working proof omits EchoTime edits and joint, segmentation, composite-score and feature-distance claims from the checkpoint. Those experiments would distract from the paired question or require a different evidence review. The unverifiable ablation table in the checkpoint was removed. Any future ablation should use the real run records or a newly frozen sweep. No physical acquisition, lesion preservation, or clinical efficacy claim is advanced. |

## Local replay

Run these commands from `counterfactual-mri-generation/` in the workspace. The code uses the locally archived frozen data and CUDA checkpoints. In the commands, add a new suffix every time you replay to protect existing receipts.

```powershell
$review = '../final-version/mentor-feedback-2026-11-27'
$run = 'reports/v22_duke_replication/replication_20261118_02'
python scripts/fresh_duke/method_assessor_contrast.py "$run/epoch10_field_strength" "$review/evidence/histogram_contrasts_coauthor.csv"
python -m scripts.fresh_duke.replication_analysis --output "$review/evidence/paired_coauthor"
python "$review/replay_saved.py" --output "$review/evidence/saved_replay_coauthor.json"
python "$review/replay_generation_smoke.py" --output "$review/evidence/generation_smoke_coauthor.json"
```

The saved-array replay re-creates static controls, checks frozen input and array hashes, independently checks the fresh paired contrast and re-scores stored outputs under both primary judges. The generation smoke re-runs the first original-size batch of each phase and compares its saved pixels and both primary hard decisions. Full inference regeneration and training-from-scratch remain pending.

### Coauthor clean-environment receipt

Record operating system, GPU, Python, Torch, CUDA, package versions, checkpoint and input hashes, date, reviewer, command and result. The protocol checks for Torch `2.11.0+cu128`. The current machine reports a SciPy/NumPy compatibility warning when importing SSIM. The local checks completed. Recheck source correspondence and the illustration under a compatible pinned stack during clean replay and record any drift. A complete generation replay should use a new run path and the original frozen manifest, seed schedule and checkpoints, then score and compare all regenerated arrays and grades. Confirm time and runtime with the team before committing to a full regeneration or retraining run.

## Code availability

The manuscript has a Code Availability section and a source comment at the end of the abstract marking where the release link goes. Publication requires the approved repository URL and immutable tag or commit. The coauthors should check the repository contents, repository licence, upstream attribution and licences, data use terms and any restrictions on public checkpoints and MRI examples. List permitted access routes for data and model weights, including how to obtain or reconstruct the manifest locally. Keep patient identifiers, raw files, credentials and irrelevant project artefacts out of a public release. After approval, check the repository in a clean environment and put the verified permalink in both manuscript locations.

## Numbers added in the final paper (`../final-paper/paper.tex`)

| Claim | Source |
|---|---|
| Fresh epoch-10 agreement counts: 217 original only, 68 both, 14 neither, 1 held-out only | `reports/v22_duke_replication/verification_20261119_01/RESULTS.md`, agreement table |
| Epoch-10 to epoch-110 gap change, 28.3 points [20.7, 36.0] | Same file, text after the agreement table |
| Patient-omission range of the fresh epoch-10 gap, 71.5 to 73.6 | `reports/v23_replication_analysis/analysis_20261119_01/leave_one_out.csv`, rows `cohort=fresh`, `epoch=10`, `judge=heldout_orientation_robust_seed0`, `direction=all` (60 omissions, 0.715 to 0.736) |
| 198 previously used patients excluded from the fresh cohort | `reports/v21_fresh_duke/plan_20261118_02/plan.json`, field `prior_patients` |
| Held-out ResNet-18 trained on 64 Duke patients outside the editor's cohort; flips added because orientation co-varies with manufacturer | `reports/v4_heldout_judge/preflight_20261016_01/` and `orientation_20261016_01/`; `improvements/DECISIONS.md` entries of 2026-10-16 |
| Gaussian noise: the original CNN predicts 3.0 T for all 300 slices | `reports/v22_duke_replication/replication_20261118_02/epoch10_field_strength/per_slice.csv`, rows `judge=original_predictor`, `arm=gaussian_noise` (150 + 150 predictions of label 1) |
