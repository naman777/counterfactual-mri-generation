# v32 detection demo

Can a scanner-setting mismatch hide a tumour from a detector, and does MRI-one's 1.5 T → 3.0 T edit bring it back?
A tumour detector (slice classifier) is trained on 3.0 T axial T1 slices only. Its threshold is fixed on 3.0 T
validation patients, and then it is scored on held-out 1.5 T slices four ways. It feeds the web page
`/showcase/detection` (built by `mri-one/server/scripts/build_detection_demo.py`).

All scripts are in `scripts/v32_detection_demo/` and are run from `counterfactual-mri-generation/`.

| Output | Made by | What it is |
|---|---|---|
| `labels/slice_labels.csv`, `labels/patient_boxes.csv` | `map_tumour_boxes.py` | Duke radiologist tumour boxes (drawn on the 1st post-contrast series) mapped onto our axial T1 slices by scanner coordinates (ImagePositionPatient/Orientation, PixelSpacing). Slice label: 1 inside the box's depth range, 0 at least 10 mm outside it, -1 in between (left out). A patient counts as `verified` when the box shows contrast enhancement (≥ 1.5× the breast median) and no other slice/axis convention scores clearly higher. |
| (printout only) | `box_convention_check.py` | Checks the box convention: slices are counted in InstanceNumber order and rows/columns are used as given. This agrees with the TCIA collection page (slice numbers follow file order). |
| `detector/detector_seed0.pt`, `.json` | `train_detector.py --seed 0` | ResNet-18 slice classifier trained on 3.0 T train-split slices from verified patients; best epoch by AUC on 3.0 T val; threshold by Youden's J on 3.0 T val. |
| `arms/edits/*.npy` | `run_detection_arms.py` | MRI-one edits (editor `selected_epoch_0110`, preset fs_t100_w5, seed 42 + row of the split CSV): `*_target` = 1.5 T → 3.0 T for val patients; `*_replay` = edit that keeps 1.5 T. Test-split 3.0 T edits are reused from `mri-one/server/showcase_full/edits`. |
| `arms/slice_scores.csv` | `run_detection_arms.py` | Detector probability for every held-out 1.5 T slice (val + test splits) under four arms: original, histogram-matched to 3.0 T, replay, 3.0 T edit; SSIM of each arm to the original. Also the 3.0 T test slices as a reference. |
| `summary/summary.json` | `summarise_detection.py` | Sensitivity, specificity and AUC per arm with 10,000-resample patient-clustered bootstrap 95% CIs, plus counts of changed decisions, for all 1.5 T and for Siemens 1.5 T. |
| `summary/demo_cases.csv` | `summarise_detection.py` | Slices meeting the demo rule, which was fixed before any 1.5 T score was looked at (see the script docstring). |

Sources for the label facts: the TCIA Duke-Breast-Cancer-MRI collection page (https://www.cancerimagingarchive.net/collection/duke-breast-cancer-mri/) describes 922 biopsy-confirmed invasive breast cancer patients and says the boxes were drawn by radiologists on the pre-contrast, first post-contrast and subtraction images.
