# ACRIN 6698 external-cohort feasibility

Metadata-only review for the epoch-10 field-strength assessor comparison, started 19 November 2026. The decision and interpretation are in [RESULTS.md](RESULTS.md).

| Output | Producer and contents |
| --- | --- |
| [audit.json](audit.json) | `scripts/external_acrin/audit.py`. IDC release and input hashes, document URLs and hashes, exact catalogue overlaps, probe disposition and scanner overlap. |
| [catalogue_inventory.csv](catalogue_inventory.csv) | `scripts/external_acrin/audit.py`. MR series and unique patients by catalogue description and review family. A patient can appear under multiple descriptions. |
| [duke_training_headers.csv](duke_training_headers.csv) | `scripts/external_acrin/audit.py`. One local `ax t1` header per editor training patient. |
| [duke_training_timing.csv](duke_training_timing.csv) | `scripts/external_acrin/duke_timing.py`. Same-study start-time comparison with the earliest locally available dynamic series. |
| [acrin_sampled_headers.csv](acrin_sampled_headers.csv) | `scripts/external_acrin/audit.py`. One DICOM header per sampled series, catalogue identity, object URL and transport disposition. Each baseline patient contributes one anchor. Extra probes cover T1/DCE description, scanner model and visit combinations and every unclassified series. |
| [recovered_probe.json](recovered_probe.json) | One follow-up HTTP range read using `audit.py`'s `TAGS` and `header_fields`. The first probe for this series failed to parse its shorter range. The follow-up used a 32 KiB partial response and verified patient, series and vendor against IDC. |
| [site_vendor_field_counts.csv](site_vendor_field_counts.csv) | `scripts/external_acrin/audit.py`. Unique baseline patients with verified header site, manufacturer and strength, and the count verified eligible for the matched-sequence comparison. |
| [RESULTS.md](RESULTS.md) | Written interpretation of the audit outputs and TCIA documentation. |

From `counterfactual-mri-generation/`, choose a new output directory for a rerun.

```powershell
python scripts/external_acrin/audit.py reports/v28_external_acrin_rerun
python scripts/external_acrin/duke_timing.py reports/v28_external_acrin_rerun/duke_training_timing.csv
```

The audit uses the installed IDC index and requests bounded byte ranges from public IDC objects to parse headers. It stops DICOM parsing before pixel data, stores extracted tags only, and never downloads a full DICOM object. A fixed byte range can extend into the beginning of pixel data. The first object per series is chosen by storage-key order, which need not correspond to the first slice or phase. The audit treats blank timing and suppression fields as unknown.
