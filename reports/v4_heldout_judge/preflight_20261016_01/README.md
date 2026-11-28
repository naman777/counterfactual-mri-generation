# B2 and B5 local preflight: preflight_20261016_01

Created by `python -m scripts.v4_heldout.audit --run-id preflight_20261016_01`. This is a feasibility audit, not a judge-training or clinical-utility result. No DICOM images were downloaded and no cloud job was launched.

## B2 download proposal

The catalogue contains 598 additional exact `ax t1` patients after excluding all 103 original patients. The 20 unused local patients contain no exact `ax t1` slices (`local_unused_patients.csv`), so other sequences are not substituted.

`download_plan.csv` specifies 64 patients, 16 per manufacturer/field-strength cell: 48 train and 16 validation patients. Selection uses SHA-256 rank of `heldout-42:PatientID`; no receptor endpoint, test score or image-quality outcome determines selection. Within each cell the first 12 are training and last 4 validation. One series per patient is chosen by sorted series UID. `download_plan_counts.csv` has counts and size. Planned total: 3981 instances, 1241.038 catalogue MB (1.241 decimal GB), plus working space for preprocessing. The cache is IDC package 23.10.1; availability and headers must be verified at download time. No full catalogue download is needed.

Field strength is a **planning label** from the local clinical spreadsheet: codes 0/1 map to 1.5T and 2/3 to 3T. These codes agree with DICOM-derived labels in 103/103 original patients (`clinical_encoding_check_original.csv`). Verify every new series' DICOM manufacturer, field strength, sequence, patient and series UID before inclusion. On any discrepancy, stop and document it; never silently relabel to force balance.

`excluded_original_patients.csv` freezes exclusion of train, validation AND test patients. `catalog_candidates.csv` preserves eligible and ineligible exact-sequence candidates. `input_manifest.json` records input hashes. `summary.json` is the machine-readable receipt. All files in this folder were produced by `audit.py`.

## Subsequent judge protocol

Reuse the existing preprocessing functions (rescale, per-slice percentile 1–99 clipping, [0,1], area resize 128, foreground threshold 0.01), original label maps, and original echo normalisation if retained. Write to a new run-specific processed folder. Preserve this planned patient split; do not call the default random-split preprocessing CLI. Train robust ResNet-18 with three seeds only on the new training patients and select epochs on new validation patients. Evaluate original 934 test slices only after freezing checkpoints; report both slice and patient-clustered accuracy CIs, class balance and per-direction scores. Regrade frozen old/new counterfactuals with these judges. The existing Modal judge script hardcodes `splits128.npz` and output names, so a versioned copy must accept explicit input/output namespaces before launch. Do not run it as-is. There is one B1 app active and no extra cloud budget is assumed.

## B5 feasibility

`downstream_patient_labels.csv` and `downstream_image_labels.csv` join actual ER, PR, HER2 and molecular-subtype labels to the existing frozen splits. `downstream_label_counts.csv` reports patient counts by split/vendor/class. Every original patient has these labels. Counts are descriptive feasibility data, not classifier performance. Do not treat slices as independent clinical subjects or select endpoints using test performance. Siemens training contains very few negative ER/PR patients, so this cohort is inadequate for a convincing broad clinical-utility claim without a power/sample-size assessment and stronger data. No clinical endpoint has been selected.

`local_volumetric_masks.json` inventories locally available NIfTI/NRRD/MHA files. The existing NIFTI annotation CSV describes bounding boxes, not voxel tissue masks. `catalog_segmentation_inventory.csv` and `segmentation_counts.csv` inventory catalogue DICOM SEG entries and cohort overlap. Descriptions include AI/corrected tumour annotations and generic `Segmentation`; descriptions alone do not establish breast/FGT anatomy, reference sequence or ground-truth quality. Do not substitute tumour boxes/AI pseudo-labels for breast/FGT masks. Inspect SegmentSequence and referenced series, then validate spatial registration before proposing a segmentation experiment. No mask download is authorised here.

Downstream augmentation must use B1's selected final checkpoint and frozen B3 settings, with real-only, ordinary augmentation, and counterfactual augmentation arms on the same patients/seeds. Keep clinical labels fixed, aggregate slice predictions per patient, use patient bootstrap CIs and paired patient comparisons, and report both source-vendor ID and target-vendor OOD results. A label being different from vendor does not prove independence from vendor; assess confounding using training subjects and report limitations. B5 remains pending.
