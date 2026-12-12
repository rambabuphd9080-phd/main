# ablations/

Controlled ablation experiments isolating what each VKLNet component actually contributes.

| File | Purpose |
|---|---|
| `random_coupling_ablation.py` | Tests whether learned coupling beats random coupling (real finding: statistically indistinguishable on AUC) |
| `modality_and_physics_ablation.py` | Gait-only / EEG-only / attention-only-no-physics variants |
| `final4_item1_imbalance.py` | Class-weighted / focal-loss imbalance-handling variants for multiclass staging |
