# Lower-noise manufacturer pilot

Ordinary CFG at timesteps 200 and 100 compared with its frozen timestep-300 baseline. One adapter and generation seed were fixed before sampling. All selected development patients and source warnings are included. Baseline outcomes are archival Kaggle images verified by four laptop sentinel replays. Values are changes from baseline with descriptive 95% paired patient intervals.

| Timestep | Outcome | Arm | Change [95% CI] |
|---:|---|---|---:|
| 200 | boundary mad | null | -0.0018 [-0.0026, -0.0011] |
| 200 | boundary mad | target | -0.0032 [-0.0047, -0.0019] |
| 200 | interior mad | null | -0.0098 [-0.0114, -0.0084] |
| 200 | interior mad | target | -0.0149 [-0.0171, -0.0127] |
| 200 | heldout_orientation_robust_seed0 target minus null | target | -20.0000 [-40.0000, +0.0000] pp |
| 200 | heldout_orientation_robust_seed1 target minus null | target | -20.0000 [-40.0000, +0.0000] pp |
| 200 | heldout_orientation_robust_seed2 target minus null | target | -26.6667 [-46.6667, -6.6667] pp |
| 100 | boundary mad | null | -0.0040 [-0.0057, -0.0024] |
| 100 | boundary mad | target | -0.0076 [-0.0104, -0.0051] |
| 100 | interior mad | null | -0.0219 [-0.0249, -0.0192] |
| 100 | interior mad | target | -0.0312 [-0.0344, -0.0279] |
| 100 | heldout_orientation_robust_seed0 target minus null | target | -46.6667 [-73.3333, -20.0000] pp |
| 100 | heldout_orientation_robust_seed1 target minus null | target | -33.3333 [-60.0000, -13.3333] pp |
| 100 | heldout_orientation_robust_seed2 target minus null | target | -46.6667 [-73.3333, -20.0000] pp |

Timestep 200: lower MAD in both regions and arms **True**. Every judge within the descriptive editing point tolerance **False**.
Timestep 100: lower MAD in both regions and arms **True**. Every judge within the descriptive editing point tolerance **False**.

Direction-specific intervals and additional texture proxies are in `paired_intervals.csv`. Regional metrics use source-intensity masks. Clinical anatomy and lesion preservation remain unverified. Training-replica and generation-seed variability require a separate comparison.
