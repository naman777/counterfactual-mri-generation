# Native manufacturer follow-up

The frozen follow-up used the epoch-10 checkpoint at t=300 and w=5 on the
same 300 native-frame slices from 60 patients. The target and source-label
arms used the same per-slice noise, with source field strength and EchoTime.
All 13 frozen judges scored both arms. There were no failed arms or retries.

| Judge | Target hit % | Source-label null hit % | Paired target minus null, percentage points |
|---|---:|---:|---:|
| Original predictor | 55.0 [50.7, 59.7] | 0.0 [0.0, 0.0] | 55.0 [50.7, 59.7] |
| Held-out orientation-robust seed 0 | 40.7 [34.7, 47.0] | 10.0 [6.0, 14.3] | 30.7 [25.0, 36.3] |
| Held-out orientation-robust seed 1 | 48.3 [43.3, 53.3] | 6.0 [3.3, 9.0] | 42.3 [37.7, 47.0] |
| Held-out orientation-robust seed 2 | 40.3 [34.0, 47.0] | 8.0 [4.3, 12.0] | 32.3 [26.3, 38.7] |

Estimates weight patients equally. Brackets give percentile 95% intervals
from patient resampling within scanner cells. Both arms are scored against
the opposite manufacturer label. An all-zero estimate has a degenerate
percentile interval in the observed sample.

`../replication_20261118_02/epoch10_manufacturer/` contains the per-slice
predictions, the paired controls, the all-judge interval tables and the
failure ledger. `verified.json` checks 7,800 manufacturer prediction rows
and 3,900 matched control rows, and independently regrades both primary
judges from the saved arrays. It also repeats the verification of real
native and flip predictions and both field-strength phases. The
field-strength results are summarised in `../verification_20261119_01/RESULTS.md`.
