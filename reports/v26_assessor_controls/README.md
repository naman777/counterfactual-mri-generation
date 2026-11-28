# Field-strength control and assessor follow-up

- `cnn_seed0_20261119_01/` contains the training protocol, validation history and selected checkpoint. It was produced by `scripts.fresh_duke.assessor_cnn` using the shared held-out judge trainer.
- `replays_20261119_01/` contains the first replay and real-image reanalysis of the two frozen assessors. It was produced by `scripts.fresh_duke.assessor_controls`.
- `analysis_20261119_01/` adds the retrained CNN to the same analysis and retains its slice-level predictions. It was produced by `scripts.fresh_duke.assessor_controls --cnn-run`.

The final analysis preserves both replay contrasts. The CNN was trained locally with seed 0 and evaluated on the same frozen fresh images.
