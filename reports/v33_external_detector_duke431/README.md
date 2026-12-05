# External detector check on Duke 431

The original Siemens 1.5 T DCE exam produces a maximum score of 0.823 on the native aligned grid and 0.813 after deformable registration. Both peaks are on the same sagittal section, which crosses the lateral range of the Duke radiologist’s tumour box. Section overlap measures localisation along one axis. The released deployment example provides scores and does not give a calibrated decision cutoff for this case.

The capstone ResNet-18 scores the original axial T1 slice at 0.382 and its synthetic 3.0 T edit at 0.997, against a frozen cutoff of 0.857. The models score different inputs. The public CNN requires a full DCE exam and cannot score the synthetic axial slice as a supported input. These results compare one selected patient and do not establish that the external detector benefits from the edit.

## Inference

The local adapter uses the released Hirsch et al. weights and the published model’s preprocessing conventions. DCE uptake and washout use DICOM acquisition times in seconds, with the first post-contrast phase as the spatial reference. We used the release’s default clinical-feature vector. NiftyReg 2.1.1 exited with a Windows fast-fail status on the pre-contrast registration. We therefore used a SimpleITK B-spline registration and also scored the shared native grid as a sensitivity check. The Keras parity check compares the pinned upstream architecture and weights with the local PyTorch implementation on two seeded synthetic inputs. It verifies inference arithmetic independently of DCE preprocessing.

[Published detector](https://pubs.rsna.org/doi/full/10.1148/ryai.240550) · [Code and weights](https://github.com/lkshrsch/BreastCancerDiagnosisMRI/tree/a901461aa937876ecd33678ae25e041bdcaf9751) · [DCE processing reference](https://pmc.ncbi.nlm.nih.gov/articles/PMC12092851/)

| Output | Generator |
| --- | --- |
| `comparison.json` | `scripts/v33_external_detector/check_duke431.py`. Exam and box-range scores, weight checksum, DCE preprocessing and archived MRI One per-slice results. |
| `sagittal_scores.csv` | `scripts/v33_external_detector/check_duke431.py`. All sagittal-section scores and box intersection for each preprocessing path. |
| `parity.json` | `scripts/v33_external_detector/verify_parity.py`. CPU comparison with the published Keras architecture using Keras 3.12.0 with its PyTorch backend. |
