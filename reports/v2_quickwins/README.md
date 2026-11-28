# v2 quick wins (2026-10-16)

New results for `research-paper-v2/paper_v3.tex`. Nothing in `reports/phase12/`, `checkpoints/` or `research-paper/` was changed. Scripts are in `scripts/v2_quickwins/`.

| Folder | What | Script |
|---|---|---|
| `fs_t100_w5/` | Field-strength edits on the same 100 test slices (seed 42, ≤10/patient), t=100, w=5, local RTX 3050 | `scripts/run_phase12_evaluation.py --edit_timestep 100 --guidance_scale 5.0 --no_panels` |
| `bootstrap/` | 95% bootstrap CIs (10,000 resamples), slice-level and patient-clustered, overall and per direction | `bootstrap_ci.py` |
| `robust_judge/` | ResNet-18 judges trained on Modal A10G. `judge_resnet18_seed{0,1,2}.pt` use flip, shift, contrast, gamma and noise σ≤0.05 augmentation ("robust"); `judge_resnet18_plain_seed*.pt` use flips only. The `*_train.json` files hold history and test accuracy | `modal_train_judge.py` (data packed by `pack_splits.py`) |
| `baselines_regen/` | The five Phase-12 baselines regenerated with identical parameters and RNG order (MAD matches saved CSV to 1e-16) | `regen_baselines.py` |
| `regrade/`, `regrade_plain/` | Diffusion counterfactuals and baselines re-graded by the robust and flip-only judges, with CIs | `regrade_with_judge.py [_plain]` |
| `fid_mmd_target/` | FID/MMD against REAL test slices of the TARGET condition, using predictor-backbone and judge features, plus a patient-disjoint val target-vs-source check | `fid_mmd_target.py` |
| `stronger_edits/` | Diagnostic: FS t=200/300/999 and Mfg t=500/999 at w=5 on the first 50 slices (Modal A10G), graded by all judges | `modal_stronger_edits.py`, `grade_stronger_edits.py` |

## Headline numbers

Original predictor (FS hit / Mfg hit): t100 w3 75% · t100 w5 **94%** (patient CI 85–100) · Mfg 64% (41–87).

Robust ResNet-18 judge, seed 0 (3-seed mean): FS w3 4% (7.7%) · FS w5 **7%** (10.7%) · Mfg **6%** (11.0%). Gaussian noise 0%. Histogram matching FS 14% (13.0%).

Flip-only ResNet-18 (3-seed mean): FS w5 27.3% · Mfg 30.3% · histogram matching FS 20.3% · identity FS 7.0%.

Pure generation (t=999): every judge is at chance for field strength (52–56%).

Target-condition FID: no edited set is closer to real target slices than the unedited inputs, in either feature space.
