# episode_level_and_postprocessing/

Event/episode-level evaluation (not just window-level), and temporal post-processing to
reduce the false-alarm rate.

| File | Purpose |
|---|---|
| `episode_level_eval.py` | Initial episode-level reconstruction/evaluation (global threshold — later found to have a minor leakage issue) |
| `episode_level_eval_v2.py` | Corrected version using per-outer-fold-specific thresholds |
| `event_postprocessing_eval.py` | Hysteresis thresholding, minimum-duration, and refractory-period post-processing, with leakage-safe nested parameter selection — hysteresis was adopted as the real, honest improvement |
