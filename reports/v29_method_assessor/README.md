# Assessor choice and diffusion's advantage over histogram matching

This secondary analysis uses the previously graded fresh Duke field-strength edits at epoch 10. For each source and assessor, subtract the target-label hit on the training-reference histogram transform from the hit on the diffusion edit. Then subtract the held-out orientation-robust ResNet-18 seed 0 contrast from the original predictor contrast on that same source.

[contrasts.csv](contrasts.csv) contains the two within-assessor differences and their paired difference, as fractions. The script validates both within-assessor estimates and interval endpoints against the archived control table. It uses the existing equal-patient estimator and 10,000 whole-patient bootstrap draws stratified by manufacturer and source field strength. The interval is conditional on the frozen assessors, editor and cohort design.

The apparent diffusion advantage changed by 60.0 percentage points [95% CI 50.7, 69.3] with assessor choice. This compares one learned editor with a conventional intensity transform on a single-site cohort. Physical fidelity remains unresolved.

Run from the code project with a new output path:

```powershell
python scripts/fresh_duke/method_assessor_contrast.py reports/v22_duke_replication/replication_20261118_02/epoch10_field_strength contrasts_reproduced.csv
```

[Analysis script](../../scripts/fresh_duke/method_assessor_contrast.py) · [Saved input and archived checks](../v22_duke_replication/replication_20261118_02/epoch10_field_strength/)
