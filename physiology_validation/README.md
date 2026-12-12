# physiology_validation/

Checking whether VKLNet's interpretable outputs (the order parameter R) correspond to any
real, independently measurable physiological signal.

| File | Purpose |
|---|---|
| `final5_item3_order_param_by_class.py` | Real test of whether the learned order parameter R separates Normal vs FOG windows (real finding: yes, p<0.0001 — but this is a property of the learned representation) |
| `final5_item4_physics_onoff_subject_paired.py` | Subject-paired physics on/off comparison |
| `plv_validation.py` | Raw-signal phase-locking value (PLV) computed directly from EEG/gait signals (no trained model) — real finding: **null**, p=0.813, not significant |
| `plv_validation_v2_persession.py` | Per-session breakdown of the PLV null finding, confirming it holds at the session level too |
