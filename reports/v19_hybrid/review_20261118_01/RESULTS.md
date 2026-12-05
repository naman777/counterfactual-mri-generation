# Early-switch hybrid manufacturer pilot

The hybrid switched to ordinary classifier-free guidance at timestep 225. All 135 target/null pairs were compared with frozen ordinary CFG on the same development cases. All six ordinary replays passed the pixel comparison. Intervals are simultaneous within the four planned requirements.

| Measure | Hybrid minus ordinary [simultaneous CI] | Margin met |
|---|---:|---|
| heldout_orientation_robust_seed0 | -0.7407 [-6.6667, +4.4444] pp | False |
| heldout_orientation_robust_seed1 | +0.7407 [+0.0000, +5.9259] pp | True |
| heldout_orientation_robust_seed2 | -2.9630 [-10.3704, +0.0000] pp | False |
| Target interior mean absolute distance | +0.0001 [-0.0004, +0.0006] | True |

The primary evidence supports a wider evaluation: **False**.
This pilot reuses development patients and provides no independent or clinical preservation outcome.
