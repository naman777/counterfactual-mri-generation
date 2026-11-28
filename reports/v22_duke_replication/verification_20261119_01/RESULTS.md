# Locked Duke field-strength replication

All 60 patients and 300 slices contributed at both checkpoints. The
original predictor and held-out orientation-robust judge 0 scored identical
epoch-10 field-strength edits at t=100 and w=5. Cases used the alternative
field-strength label with their source manufacturer and EchoTime.

| Cohort and checkpoint | Original predictor hit % | Held-out orientation-robust judge 0 hit % | Paired gap, percentage points |
|---|---:|---:|---:|
| Historical epoch 10 | 94.9 [86.9, 100] | 10.8 [3.8, 18.9] | 84.1 [74.2, 93.0] |
| Fresh epoch 10 | 95.0 [92.3, 97.7] | 23.0 [16.7, 29.7] | 72.0 [65.0, 78.7] |
| Fresh epoch 110 | 99.3 [98.3, 100] | 55.7 [48.7, 62.7] | 43.7 [36.7, 50.7] |

All estimates weight patients equally. Brackets are 95% patient-bootstrap
intervals. The fresh bootstrap resamples within the four scanner cells. The
historical bootstrap is unstratified. The historical cohort used 100 slices
from 16 patients and different slice allocation, so the historic and fresh
estimates describe separate evaluations.

| Cohort and checkpoint | Both hit | Original only | Held-out only | Neither |
|---|---:|---:|---:|---:|
| Historical epoch 10 | 9 | 85 | 0 | 6 |
| Fresh epoch 10 | 68 | 217 | 1 | 14 |
| Fresh epoch 110 | 167 | 131 | 0 | 2 |

On the same fresh patients and seeds, the gap decreased by 28.3 points
[20.7, 36.0]. The source-correct sensitivity retains 274 slices from
59 patients and gives gaps of 74.8 points [68.0, 81.2] at epoch 10 and
47.1 points [40.1, 54.2] at epoch 110. These are assessor responses to
diffusion edits from one site. Paired real acquisitions would be needed
to assess fidelity to the requested acquisition.

## Real images and controls

On the manufacturer head, the original predictor scored 100% [100, 100] on
native real slices and 1.0% [0, 3.0] after a vertical flip. Held-out
orientation-robust judge 0 scored 93.7% [90.7, 96.3] natively and 95.3%
[92.3, 98.0] after a flip. On the field-strength head the native accuracies
were 97.7% [95.3, 99.7] and 93.3% [88.3, 97.3], respectively.

The five paired controls were a same-noise source-label edit, an
unconditional w=0 edit, identity, Gaussian noise with sigma 0.03, and
histogram matching using a frozen ground-truth target-class training
reference. The source-label controls were scored against the same
requested opposite label as the target edit, with source agreement also
available. Held-out orientation-robust judge 0's target-minus-source-label
effect at epoch 10 was 19.0 percentage points [13.7, 24.3].
The per-judge, directional and control tables retain all frozen assessments.

## Provenance and failures

The active run is `../replication_20261118_02/`. Its `protocol.json` and
`inputs.csv` freeze the estimand, analysis code, acquired slice hashes, seeds,
checkpoints and references. `historical/primary.json` and the epoch folders'
`primary.json` files are the sources for both tables here.
`epoch_comparison.json` contains the matched checkpoint contrasts and
`real/accuracy.csv` contains the orientation results. The epoch folders
contain the chunk hashes, generation logs, per-slice probabilities, paired
controls and derived tables. `verified.json` records 15,600 real prediction
rows, 23,400 image-judge rows and 19,500 matched control rows per checkpoint,
exact static-control replay and independent reproduction of the paired result.

The first engineering attempt reproduced all historical decisions and stopped
before fresh array access because maximum pixel drift was 0.000196 on the
regenerated examples. The revised historical gate specified an absolute
pixel tolerance of 0.0005 and exact hard-decision agreement for both primary
judges on both direction examples. This was frozen before any fresh scoring.
The final historical dry run exercised the controls at both checkpoints.
Neither fresh field-strength phase recorded a generation failure or retry.
