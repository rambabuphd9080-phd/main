# significance_testing/

Statistical rigor: leakage-free thresholding, cross-validation robustness, and significance tests.

| File | Purpose |
|---|---|
| `true_nested_threshold.py` | **The corrected, leakage-free nested threshold-selection procedure** (inner GroupKFold within each outer fold) — fixes a real leakage bug found in the earlier procedure |
| `fair_nested_threshold_all_models.py`, `heldout_threshold.py` | Earlier threshold-selection code, including the one where the leakage bug was identified |
| `heldout_significance.py`, `final_paired_comparison.py`, `stats_tests.py` | DeLong test and other paired/held-out significance comparisons between VKLNet and baselines |
| `loso_vklnet_run.py` | Leave-one-session-out (LOSO, 13-fold) robustness check |
| `final4_item3_seed_stability.py`, `final4_item3_seed2000_only.py` | Multi-seed stability testing |
| `subject_level_bootstrap.py` | Session/subject-level cluster bootstrap significance testing (the more conservative test than window-level DeLong) |
