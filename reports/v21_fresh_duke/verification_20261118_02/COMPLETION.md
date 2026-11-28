# Locked Duke replication cohort

The active acquisition is `acquisition_20261118_02/`. It accepted all 60
initially ranked patients, 15 per scanner group. All 3,721 DICOM instances
passed verification. The frozen rule yielded 300 analysis slices, five per
patient and 75 per group. No candidate was excluded at this stage and no
reserve was used. The locked DICOM payload is 1,192,001,936 bytes.

The first transport stalled on individual objects. It was stopped and its
complete files were reused, with missing objects transferred from the same
public IDC S3 archive. The original acquisition folder has an attempt log
only. `acquisition_20261118_02_transport/` records the resumed transfer and
the 1,192,198,544 bytes accounted for against the 1,800,000,000-byte approval.
One initial series completed after a technical retry. The frozen acquisition
code verified both reused and newly downloaded DICOM files.

`acquisition_20261118_02/lock.json` identifies the frozen plan, processing
profile, scanner counts and manifest hashes. The acquisition runner produced
`attempts.jsonl`, `dicom_inventory.csv` and `slice_manifest.csv`. The slice
manifest maps patient, study, series and SOP IDs to physical position, source
EchoTime, source DICOM and processed array with SHA-256 for both files.
`verified.json` comes from the independent verification command in this
folder's README. That command confirmed the frozen rank, rehashed all
3,721 DICOM instances and reproduced all 300 selected arrays exactly.

No fresh model predictions were generated during acquisition or verification.
