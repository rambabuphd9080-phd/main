"""Real leave-one-subject-out (LOSO, 13 folds) robustness check for VKLNet,
same architecture/hyperparameters/feature pipeline as kuranet_fog_run.py's
GroupKFold(5) run. Fold-wise normalization (no leakage). Real GPU run."""
import os, sys, json, time
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from kuranet_fog_run import (EEG_FEATS, GAIT_FEATS, fit_normalizer, to_tensors,
                              train_vkl, compute_metrics)

device = "cuda" if torch.cuda.is_available() else "cpu"
df = pd.read_pickle(os.path.join(os.path.dirname(__file__), "fog_dataset_cache.pkl"))
groups = df["subject"].values
logo = LeaveOneGroupOut()

fold_results = []
t0 = time.time()
for i, (tr_idx, te_idx) in enumerate(logo.split(df, groups=groups)):
    df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
    test_subj = df_te["subject"].iloc[0]
    mu, sd = fit_normalizer(df_tr)
    h_tr, phase_tr, y_tr = to_tensors(df_tr, mu, sd)
    h_te, phase_te, y_te = to_tensors(df_te, mu, sd)
    model, _ = train_vkl(h_tr, y_tr, variant="full", seed=i)
    model.eval()
    with torch.no_grad():
        logit, aux = model(h_te, coupling_mode="learned")
        proba = torch.sigmoid(logit).numpy()
    y_true = df_te["y"].values
    m = {"subject": test_subj, "n_test": len(te_idx), "fog_frac": float(y_true.mean())}
    if len(np.unique(y_true)) > 1:
        m.update(compute_metrics(y_true, proba))
    else:
        m["auc"] = None
        m["note"] = "single-class test subject, AUC undefined"
    fold_results.append(m)
    print(f"[{i+1}/13] subject={test_subj} n={len(te_idx)} fog_frac={m['fog_frac']:.3f} "
          f"auc={m.get('auc')}", flush=True)

valid_aucs = [f["auc"] for f in fold_results if f.get("auc") is not None]
out = {
    "method": "LeaveOneSubjectOut_VKLNet_full",
    "n_folds": 13,
    "fold_results": fold_results,
    "auc_mean": float(np.mean(valid_aucs)) if valid_aucs else None,
    "auc_std": float(np.std(valid_aucs)) if valid_aucs else None,
    "n_valid_folds": len(valid_aucs),
    "n_single_class_folds": 13 - len(valid_aucs),
    "wall_time_sec": time.time() - t0,
}
with open(os.path.join(os.path.dirname(__file__), "loso_vklnet_results.json"), "w") as f:
    json.dump(out, f, indent=2, default=str)
print("\nLOSO mean AUC:", out["auc_mean"], "+/-", out["auc_std"],
      f"({out['n_valid_folds']}/13 folds had both classes)")
