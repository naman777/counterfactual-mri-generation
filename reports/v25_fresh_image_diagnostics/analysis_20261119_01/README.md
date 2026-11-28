# Fresh Duke image diagnostics

Run from the project code folder with `python -m scripts.fresh_duke.image_diagnostics --out <new-folder>`. The script creates all five data files listed below from frozen fresh arrays. These diagnostics were added after the judge analysis and are descriptive.

- `slice_image_metrics.csv` records source SSIM and scaled foreground Laplacian energy on each slice and arm. All arms use the same source mask (intensity > .05).
- `patient_image_summary.csv` reports equal-patient averages and scanner-cell-stratified percentile intervals. Energy ratios are computed within a slice before averaging within and across patients.
- `target_distances.csv` reports Fréchet distances to opposite-label fresh native images within each direction. Each direction uses two balanced manufacturer strata on each side and disjoint source and reference patients. The pooled distance is the arithmetic mean of the two directional distances. Bootstraps sample whole patients within scanner cells and reuse cell weights wherever those patients contribute, including across arms and directions. Target-minus-control differences use common reference draws and paired source draws.
- `features.npz` contains saved embeddings in frozen input order and PCA bases from original training features. Distances in 16 dimensions are primary for this diagnostic and 32 dimensions are a sensitivity check. Full-dimensional values are point estimates. Projection reduces covariance dimension. Finite-sample bias and the choice of embedding still limit interpretation.
- `inputs.json` records source receipts, checkpoint hashes, the PCA input array hash and resampling settings.
