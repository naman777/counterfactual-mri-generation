# B2 held-out judges, local GPU run (2026-10-16)

This run replaces the queued Modal run `b2_20261016_01`, which was stopped before dispatch at the user's request (receipt in `../b2_20261016_01/queue/`). It runs on the local RTX 3050 with the same frozen protocol, inputs, trainer and evaluation code. The only differences are the hardware (A10G → local GPU) and the absence of the 900 s worker limit. Cloud spend: none.

Everything here is made by `scripts/v4_heldout/local_run.py`, which calls `train_judge.train` and `evaluate_heldout.{test_accuracy, regrade}`:

| File / folder | Content |
|---|---|
| `protocol.json` | Source protocol plus the local execution fields; `b1_remote_root` points to the local fetch mirror of B1/B3 |
| `input_manifest.json` | Hashes of the held-out pack, its receipt, the old counterfactual sets and the original evaluation pack |
| `inputs/` | Copies of `old_sets.json` and `old_counterfactual_sets.npz` from `b2_20261016_01/inputs/` |
| `training/<family>_seed<k>/` | Per judge: checkpoint, `train.json` (history, validation-selected epoch, post-freeze flip/rotation stress), `validation_predictions.npz`, README |
| `timing/` | Wall time per judge |
| `frozen_checkpoints.json` | Hashes of all six checkpoints, written before any original-test access |
| `test_accuracy/` | Accuracy on the 934 original test slices, clean / noise 0.03 / horizontal / vertical / 180°, with slice, patient and Wilson intervals |
| `regrade_old/` | Re-grade of the 13 saved diffusion and baseline sets |
| `regrade_b3/` | Re-grade of the B1/B3 test outputs (made later with `--stage regrade_b3`, after fetching B1) |
| `status_*.json` | Stage summaries |

Families: `orientation_robust` (primary; independent vertical flips added) and `legacy_comparison` (the old horizontal-only recipe), seeds 0–2, 40 epochs each. The log is `../b2_local_20261016_01_train.log`.
