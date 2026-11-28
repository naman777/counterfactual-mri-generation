# ACRIN 6698 feasibility decision

**Stop the ACRIN 6698 branch at the metadata gate. Keep the paper's same-site Duke scope.** The audit verified zero eligible external patients. The public T1/DCE series have a different acquisition from the Duke `ax t1` series used to train the editor. The coded acquisition sites also lack a public institution crosswalk. The scope of the catalogue search and header probes is documented in the [README](README.md).

## Acquisition checks

| Criterion | Duke training reference | ACRIN 6698 evidence |
| --- | --- | --- |
| Orientation | All 72 training series are axial by their DICOM orientation vectors. | All 541 sampled T1/DCE-labelled series are axial using a normal within 15 degrees of the superior-inferior axis. |
| Sequence | All 72 training series are 2D spin echo. TR spans 450–768 ms and TE spans 7.88–12.272 ms. | The trial prescribes bilateral 3D T1-weighted gradient echo for DCE. Of the sampled T1/DCE-labelled series, 404 report 3D/GR, 129 report 3D/RM and eight report GR with dimensionality missing. The 11 ambiguously labelled VISTA series are 3D spin echo with TR 2,000 ms and TE above 300 ms. |
| Contrast timing | Each `ax t1` series starts before the earliest locally available dynamic series on the same day. DICOM bolus start times are absent, and one `ax t1` header contains a contrast-agent name. The start-time comparison substantiates acquisition order. | Thirty probed T1 series explicitly label themselves `PRE` without `POST`. All are 3D gradient echo with explicit suppression evidence. Sampled T1/DCE headers lack a bolus start timestamp. `T0` refers to the baseline visit and gives no contrast-phase information. |
| Fat suppression | The audited public tags and name do not establish the suppression setting for any of the 72 training series. | The trial protocol specifies fat-suppressed DCE. All sampled T1/DCE headers carry an explicit indicator in scan options or the series description. |

The series counts include the recovered post-contrast probe. Header evidence and the local timing check are in [acrin_sampled_headers.csv](acrin_sampled_headers.csv), [recovered_probe.json](recovered_probe.json), [duke_training_headers.csv](duke_training_headers.csv) and [duke_training_timing.csv](duke_training_timing.csv). Trial specifications and release scope are in [ACRIN 6698 protocol, p. 17](https://www.cancerimagingarchive.net/wp-content/uploads/ACRIN-6698_protocol.pdf), [acquisition parameters, Table 4](https://www.cancerimagingarchive.net/wp-content/uploads/ACRIN-6698-MRI-Acquisition-Parameters_20210520.pdf) and [public data description, pp. 3–4 and 8](https://www.cancerimagingarchive.net/wp-content/uploads/ACRIN-6698-ISPY2-DWI-and-DCE-MRI-Data-Descriptions_20210520.pdf).

The IDC index lists 385 patients and 16,534 MR series. The catalogue review found no documented separate axial 2D spin-echo T1 series. Header sampling covered one anchor per baseline patient, T1/DCE descriptions across scanner models and visits, and all ambiguous series. The release description enumerates original scout, T2, DWI and DCE series. These checks establish the sequence mismatch for the released standard T1 acquisition. An unexamined individual series could have a different signature. [Catalogue inventory](catalogue_inventory.csv) · [Public data description, p. 4](https://www.cancerimagingarchive.net/wp-content/uploads/ACRIN-6698-ISPY2-DWI-and-DCE-MRI-Data-Descriptions_20210520.pdf)

## Site and scanner support

Each of the 385 baseline patients has a header-verified site code, manufacturer and field strength. The table is an inventory of those baseline anchors, including fallback non-T1 series where needed. Every site/vendor/strength cell has zero verified eligible patients for the proposed matched-sequence evaluation. [Patient counts by site, vendor and strength](site_vendor_field_counts.csv)

| Scanner vendor | 1.5 T baseline anchors | 3.0 T baseline anchors |
| --- | ---: | ---: |
| GE | 189 | 89 |
| Philips | 30 | 18 |
| Siemens | 37 | 22 |
| **Total** | **256** | **129** |

Neither field strength is exclusive to one site or vendor across baseline anchors. Only one coded site, **AAW**, has both strengths. Its sampled scanners are Siemens, with 15 patients at 1.5 T and 22 at 3.0 T. This count describes the overlap available on paper; the sequence gate still fails. The manufacturer-conditioned editor supports GE and Siemens, so the Philips counts are inventory only. [Patient counts by site, vendor and strength](site_vendor_field_counts.csv)

The ACRIN and Duke index records share zero exact patient, study or series IDs. TCIA documents that ACRIN site IDs are anonymised. The study registry lists seven facilities and omits Duke, while TCIA describes enrolment at ten institutions. These public records do not establish that AAW, or any other particular code, is a non-Duke acquisition site. The MAMA-MIA I-SPY2 subset identifies cases in this DCE source collection and therefore supplies no independent confirmation of sequence compatibility. [Audit record](audit.json) · [ACRIN TCIA collection](https://www.cancerimagingarchive.net/collection/acrin-6698/) · [Trial registry](https://clinicaltrials.gov/study/NCT01564368) · [MAMA-MIA data paper](https://www.nature.com/articles/s41597-025-04707-4)

The comparison never reached cohort freeze, native assessor scoring or counterfactual generation. A future qualifying cohort would use the existing epoch-10 editor and both named assessors, the original native preprocessing and hard decisions, and a frozen analysis before scoring. Native performance would be reported by strength before comparing the assessors on identical edits in both directions, with equal patient weights and patient-level uncertainty. The original predictor and held-out orientation-robust ResNet-18 seed 0 are the primary pair in the [existing Duke protocol](../v22_duke_replication/replication_20261118_02/protocol.json).
