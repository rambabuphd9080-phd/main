# external_validation/

Real cross-cohort generalization testing on an independent, external dataset.

| File | Purpose |
|---|---|
| `fogstar_eval.py` | Zero-shot evaluation of the gait-only VKLNet variant on the independent FoG-STAR dataset (Borzì et al. 2026, Zenodo) — real finding: AUC 0.598, recall 0 at any reasonable threshold |
| `fogstar_balanced_recal.py` | Follow-up: class-balanced re-evaluation, and a subject-disjoint domain-recalibration attempt (real finding: recalibration did not fix the generalization gap, and made ranking performance worse — AUC 0.398) |

FoG-STAR's raw data is not included in this repository (external dataset, separate license).
