# Fresh Duke replication cohort

`plan_20261118_02/` is the active, metadata-only freeze. It supersedes the
first freeze after adding a partial-transfer retry. Both freezes specify the
same exclusion manifest, patient order, sample target and precision.
`replay_20261118_02/` is the final historical preprocessing replay.

Bulk retrieval is pending explicit approval. The active plan estimates 1.192
decimal GB for 60 initial series, or 1.591 GB including all 20 ranked reserves.
The requested 1.8 GB budget includes room for catalogue estimate error. The
runner checks estimates and stored bytes between series. The amount transferred
by the storage client can differ from stored bytes.

## Producers

Run from `counterfactual-mri-generation/`.

- `python -m scripts.fresh_duke.plan --run-id plan_20261118_02` produced the
  patient manifest, exclusion evidence, exact-series inventory, seeded order,
  scanner-cell counts, paired historical slice and patient tables, precision
  grid and two JSON receipts. Use a new ID to reproduce the planning run.
- `python -m scripts.fresh_duke.acquire --dry-run-id replay_20261118_02`
  reproduced 20 historical arrays exactly, five per scanner cell, using only
  original training patients. An additional local transfer fixture exercised
  one same-cell replacement, a partial-transfer retry and hash verification for
  all 20 selected outputs. Both checks ran without a network image download.
- After approval, `scripts.fresh_duke.acquire` takes the frozen plan ID, a new
  acquisition ID and the approved storage budget. It produces a per-attempt
  exclusion and retrieval log, all-instance metadata and hashes, the selected
  slice manifest and arrays, and a lock with counts by stratum and input hashes.

## How to read the plan

The 922-row patient manifest covers the cached IDC Duke collection. It
contains 396 excluded IDs and 526 catalogue-eligible IDs. The latter are
provisional until their DICOM headers and pixels pass QC.

| Manufacturer | Field strength | Catalogue eligible | Initial | Reserves |
|---|---:|---:|---:|---:|
| GE | 1.5 T | 168 | 15 | 5 |
| GE | 3.0 T | 222 | 15 | 5 |
| Siemens | 1.5 T | 110 | 15 | 5 |
| Siemens | 3.0 T | 26 | 15 | 5 |

The exposure exclusion has 198 unique IDs. It takes the union of the original
103 and independent-judge 64, then adds 20 previously downloaded patients
outside those cohorts, one earlier DICOM header sample and ten people audited
individually in the public metadata screen. Breast_MRI_104 is among those ten
and also underwent the later header and pixel/contact-sheet pilot. The other
patient from that pilot, Breast_MRI_563, is already in the original cohort.
The broader exposure rule conservatively excludes prior header and local
download use. The remaining 198 catalogue exclusions reflect series or label
eligibility. The evidence table retains overlapping reasons per patient.

Patient references in local text, figure and evaluator manifests were checked
against the historical cohort IDs and targeted audit outputs. Public catalogue,
annotation index and cohort-wide registry membership alone are not evidence of
project image use. The catalogue was checked for shared study or series UIDs
across patients and against local historical UIDs. Verification also checks
SOP UIDs against the recorded historical instances. Off-workspace or
undocumented manual review cannot be resolved from the local archive.

## Selection and precision

The planning endpoint is the equal-patient difference between the original
predictor and held-out orientation-robust judge seed 0 on the same historical
epoch-10 field-strength edits at t=100 and w=5. The 100 valid pairs from 16
patients give a between-patient SD of 0.199. The five-slice sampling sensitivity
adds the mean finite-population variance of subsampling at most five saved
pairs per patient, increasing the planning SD to 0.210. This approximation
uses random subsampling of historical pairs because the historical pairs
cannot reproduce the new geometry-based slice selection. Stress SD is 0.25.
The half-width grid uses a two-sided 95% t multiplier with n − 4 degrees of
freedom and pooled historical variability. The sparse historical cells limit
what can be inferred about stratum-specific variances.

Keep 60 patients, 15 per scanner cell. The projected five-slice half-width is
5.42 percentage points, within the planning goal of six points. Under the
stress SD it is 6.47 points. The minimum is 44 patients with at least 11 in each
cell, the first balanced size meeting the eight-point stress half-width goal.
Its projected stress half-width is 7.62 points. These are planning estimates.
The final analysis should weight the four cells equally and calculate achieved
precision by resampling patients within cells.

Catalogue screening uses the existing exact `ax t1` MR description and saved
scanner-label mapping. Field strength remains a planning label until verified
against the DICOM header. Select the lowest lexical series UID for each
eligible patient, then rank patients within cells by SHA-256 of
`duke-replication-42:PatientID`. Attempt the first 15 per cell. If an eligible
series cannot be verified, log its reason and take the next same-cell reserve,
up to rank 20. A transport exception or insufficient budget pauses acquisition.

The verifier checks the full series for matching IDs and scanner headers,
readable single-frame pixels, a consistent axial grid with at most 15° tilt,
and unique, regularly spaced positions along the slice normal. After sorting
inferior to superior by physical position, it discards the first and last
slices and takes the midpoint index of up to five equal rank bins of the
interior. Selected slices must pass the original foreground and preprocessing
checks. Their source EchoTime uses the original min-max transform. Failed
series are logged before any replacement, with no change to frozen ranks,
slice positions or scanner labels. Fresh outcomes have not been generated.
