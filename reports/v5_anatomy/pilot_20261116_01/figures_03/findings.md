# Exploratory validation findings

This is a development pilot, not independent final testing. All candidates are reported.
Automated foreground geometry is contrast-sensitive. Human anatomy/lesion preservation remains unmeasured.
All intervals below resample patients. Degenerate intervals in this small pilot are not population certainty.

| Axis | Variant | Metric | Held-out seed 0: rate [95% CI] |
| --- | --- | --- | --- |
| field_strength | anchor_0.25 | target_hit | 33.3% [13.3, 60.0] |
| field_strength | anchor_0.25 | proxy_screen_pass | 13.3% [0.0, 33.3] |
| field_strength | anchor_0.25 | target_hit_and_proxy_screen | 6.7% [0.0, 20.0] |
| field_strength | anchor_0.5 | target_hit | 26.7% [6.7, 53.3] |
| field_strength | anchor_0.5 | proxy_screen_pass | 33.3% [13.3, 60.0] |
| field_strength | anchor_0.5 | target_hit_and_proxy_screen | 13.3% [0.0, 33.3] |
| field_strength | identity | target_hit | 0.0% [0.0, 0.0] |
| field_strength | identity | proxy_screen_pass | 100.0% [100.0, 100.0] |
| field_strength | identity | target_hit_and_proxy_screen | 0.0% [0.0, 0.0] |
| field_strength | null | target_hit | 6.7% [0.0, 20.0] |
| field_strength | null | proxy_screen_pass | 0.0% [0.0, 0.0] |
| field_strength | null | target_hit_and_proxy_screen | 0.0% [0.0, 0.0] |
| field_strength | sdedit | target_hit | 40.0% [13.3, 66.7] |
| field_strength | sdedit | proxy_screen_pass | 0.0% [0.0, 0.0] |
| field_strength | sdedit | target_hit_and_proxy_screen | 0.0% [0.0, 0.0] |
| manufacturer | anchor_0.25 | target_hit | 0.0% [0.0, 0.0] |
| manufacturer | anchor_0.25 | proxy_screen_pass | 0.0% [0.0, 0.0] |
| manufacturer | anchor_0.25 | target_hit_and_proxy_screen | 0.0% [0.0, 0.0] |
| manufacturer | anchor_0.5 | target_hit | 0.0% [0.0, 0.0] |
| manufacturer | anchor_0.5 | proxy_screen_pass | 33.3% [13.3, 60.0] |
| manufacturer | anchor_0.5 | target_hit_and_proxy_screen | 0.0% [0.0, 0.0] |
| manufacturer | identity | target_hit | 0.0% [0.0, 0.0] |
| manufacturer | identity | proxy_screen_pass | 100.0% [100.0, 100.0] |
| manufacturer | identity | target_hit_and_proxy_screen | 0.0% [0.0, 0.0] |
| manufacturer | null | target_hit | 0.0% [0.0, 0.0] |
| manufacturer | null | proxy_screen_pass | 0.0% [0.0, 0.0] |
| manufacturer | null | target_hit_and_proxy_screen | 0.0% [0.0, 0.0] |
| manufacturer | sdedit | target_hit | 0.0% [0.0, 0.0] |
| manufacturer | sdedit | proxy_screen_pass | 0.0% [0.0, 0.0] |
| manufacturer | sdedit | target_hit_and_proxy_screen | 0.0% [0.0, 0.0] |

Other judge seeds, original predictor, continuous diagnostics and paired differences are in the CSVs.
A target hit plus proxy-screen pass is not a target hit plus verified preservation.
No algorithm was selected from these outcomes. Read the blinded review instructions before collecting human labels.
