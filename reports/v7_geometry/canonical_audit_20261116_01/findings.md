# Canonical-view representation audit

The same seeded source image per train/validation patient is used in every representation.
Only array transpose/flips are applied. This is not anatomical registration or physical scanner-effect identification.
Native DICOM preprocessing is reproduced on audit samples to check the pixel-map assumption.

| Representation | Axis | Fixed probe balanced accuracy [patient-bootstrap 95% CI] |
| --- | --- | --- |
| native_proxy | manufacturer | 1.000 [1.000, 1.000] |
| native_proxy | field_strength | 0.804 [0.598, 1.000] |
| canonical_proxy | manufacturer | 0.750 [0.500, 1.000] |
| canonical_proxy | field_strength | 0.866 [0.670, 1.000] |
| native_intensity | manufacturer | 1.000 [1.000, 1.000] |
| native_intensity | field_strength | 0.866 [0.670, 1.000] |
| canonical_intensity | manufacturer | 0.580 [0.409, 0.830] |
| canonical_intensity | field_strength | 0.929 [0.786, 1.000] |

A lower probe score shows less information for this particular probe, not proven scanner invariance.
A perfect sample score can produce a degenerate bootstrap CI; small validation classes remain limited.
Protocol/cohort confounding can remain after orientation correction. No efficacy training or winner selection occurs.
