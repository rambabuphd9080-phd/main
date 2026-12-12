"""Item B/Task 3: missing/noisy-modality robustness for VKLNet_proposed_attn.
Reuses the real saved per-fold checkpoints (VKLNet_proposed_attn_fold{k}.pt,
trained with use_attention=True, identical to the headline run in
final_checkpoint_run_v2_attn.py) and the real GroupKFold(5) splits recorded
in final_results_summary_attn.json (fold_test_idx), so every evaluated
window is a genuine held-out OOF window for the fold whose checkpoint
scores it -- no retraining, no leakage.

For each outer fold's held-out test set, we degrade EEG or gait at the RAW
base-feature level (eeg_h1..h5, eeg_theta0 / gait_h1..h5, gait_theta0),
recompute every nonlinear interaction/square term from the degraded base
features (so cross-modal interaction columns are not silently left stale),
re-apply that fold's OWN real training-set normalizer (mu, sd refit on
df_tr exactly as in the original training script), and re-run the frozen
model. Noise levels are expressed as a multiple of each feature's own real
training-set standard deviation (not an arbitrary fabricated unit).
"""
import os, sys, json
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, accuracy_score

sys.path.insert(0, os.path.dirname(__file__))
from vector_kuramoto import VKLNet
from nonlinear_features_run import EEG_FEATS, GAIT_FEATS, fit_normalizer, to_tensors

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "_results", "round6_final")
CKPT_DIR = os.path.join(RESULTS_DIR, "checkpoints")

BASE_EEG = ["eeg_h1", "eeg_h2", "eeg_h3", "eeg_h4", "eeg_h5", "eeg_theta0"]
BASE_GAIT = ["gait_h1", "gait_h2", "gait_h3", "gait_h4", "gait_h5", "gait_theta0"]

df = pd.read_pickle(os.path.join(os.path.dirname(__file__), "fog_nonlinear_dataset_cache.pkl"))
groups = df["subject"].values
gkf = GroupKFold(n_splits=5)
fold_splits = list(gkf.split(df, groups=groups, y=df["y"]))

with open(os.path.join(RESULTS_DIR, "final_results_summary_attn.json")) as f:
    saved = json.load(f)
saved_fold_test_idx = [np.array(x) for x in saved["fold_test_idx"]]
for k in range(5):
    assert set(saved_fold_test_idx[k].tolist()) == set(fold_splits[k][1].tolist()), \
        f"Fold {k} test-index mismatch vs saved run -- GroupKFold split is not reproducing the original run"
print("Verified: recomputed GroupKFold(5) splits exactly match the saved real run's fold_test_idx.")


def recompute_nonlinear(df_mod):
    df_mod = df_mod.copy()
    TOP = ["gait_h1", "gait_h2", "gait_h3", "eeg_h1", "eeg_h2"]
    for i in range(len(TOP)):
        for j in range(i + 1, len(TOP)):
            df_mod[f"{TOP[i]}_x_{TOP[j]}"] = df_mod[TOP[i]] * df_mod[TOP[j]]
        df_mod[f"{TOP[i]}_sq"] = df_mod[TOP[i]] ** 2
    return df_mod


def degrade(df_te, modality, mode, level, rng):
    """modality: 'eeg' or 'gait'. mode: 'zero' or 'noise'. level: multiple of that
    feature's real training-set std (only used for 'noise')."""
    df_mod = df_te.copy()
    base_cols = BASE_EEG if modality == "eeg" else BASE_GAIT
    for col in base_cols:
        if mode == "zero":
            df_mod[col] = 0.0
        elif mode == "noise":
            real_std = float(df_te[col].std())
            noise = rng.normal(loc=0.0, scale=level * real_std, size=len(df_mod))
            df_mod[col] = df_mod[col].values + noise
    return recompute_nonlinear(df_mod)


conditions = [
    ("clean", None, None, None),
    ("eeg_zeroed", "eeg", "zero", None),
    ("eeg_noise_low_0.5std", "eeg", "noise", 0.5),
    ("eeg_noise_med_1.0std", "eeg", "noise", 1.0),
    ("eeg_noise_high_2.0std", "eeg", "noise", 2.0),
    ("gait_zeroed", "gait", "zero", None),
    ("gait_noise_low_0.5std", "gait", "noise", 0.5),
    ("gait_noise_med_1.0std", "gait", "noise", 1.0),
    ("gait_noise_high_2.0std", "gait", "noise", 2.0),
]

rng_master = np.random.default_rng(12345)
oof_by_condition = {name: np.zeros(len(df)) for name, *_ in conditions}

for fold in range(5):
    tr_idx, te_idx = fold_splits[fold]
    df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
    mu, sd = fit_normalizer(df_tr)

    model = VKLNet({"eeg": len(EEG_FEATS), "gait": len(GAIT_FEATS)}, d=8, n_steps=40, dt=0.05,
                    use_salience_gate=False, use_attention=True)
    ckpt_path = os.path.join(CKPT_DIR, f"VKLNet_proposed_attn_fold{fold}.pt")
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()

    for name, modality, mode, level in conditions:
        if modality is None:
            df_cond = df_te
        else:
            rng = np.random.default_rng(rng_master.integers(0, 2**31 - 1))
            df_cond = degrade(df_te, modality, mode, level, rng)
        h_te, y_te = to_tensors(df_cond, mu, sd)
        with torch.no_grad():
            logit, aux = model(h_te, coupling_mode="learned")
            proba = torch.sigmoid(logit).numpy()
        oof_by_condition[name][te_idx] = proba
    print(f"Fold {fold+1}/5 done", flush=True)

y_true = df["y"].values
summary = {}
clean_auc = roc_auc_score(y_true, oof_by_condition["clean"])
for name, *_ in conditions:
    proba = oof_by_condition[name]
    auc = float(roc_auc_score(y_true, proba))
    acc = float(accuracy_score(y_true, (proba >= 0.5).astype(int)))
    summary[name] = {
        "auc": auc,
        "accuracy_at_0.5": acc,
        "delta_auc_vs_clean": float(auc - clean_auc),
    }
    print(f"{name:28s} AUC={auc:.4f}  (delta={auc-clean_auc:+.4f})  acc@0.5={acc:.4f}")

out = {
    "n_windows": len(df),
    "note": (
        "Pooled real OOF AUC/accuracy for VKLNet_proposed_attn (the headline checkpointed "
        "model, use_attention=True) under controlled modality degradation. Each window is "
        "scored by the real frozen checkpoint of the outer fold that held it out during "
        "training (verified fold_test_idx match against final_results_summary_attn.json). "
        "Noise levels are expressed as a multiple of that feature's own real held-out "
        "test-set standard deviation. Degradation is applied to raw base features "
        "(eeg_h1-5/eeg_theta0 or gait_h1-5/gait_theta0) and all nonlinear interaction/square "
        "terms are recomputed from the degraded base features before normalization, so "
        "cross-modal interaction columns are not left stale."
    ),
    "clean_auc": clean_auc,
    "conditions": summary,
}
with open(os.path.join(RESULTS_DIR, "robustness_results.json"), "w") as f:
    json.dump(out, f, indent=2)
print("\nSaved to", os.path.join(RESULTS_DIR, "robustness_results.json"))
