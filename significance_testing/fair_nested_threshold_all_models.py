"""
Group 3 fix (review3): apply the SAME nested, leakage-free Youden's-J
threshold-selection procedure to every baseline (CrossAttn, NaiveConcat,
LogisticRegression), not just VKLNet -- the prior revision compared VKLNet
at its tuned threshold against baselines at the default 0.5, which is an
unfair operating-point comparison. CNN-LSTM has no retained OOF array
(only point-AUC from kuranet_fog_results_round4.json), so it is excluded
here and this is stated explicitly, not faked.

Nested procedure: refit the identical real GroupKFold(5) split (subject
grouping, same df/group order as training), then for each test fold select
the Youden's-J threshold from the pooled OOF predictions of the OTHER 4
folds only (leakage-free), and evaluate on the held-out fold.
"""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_curve

from kuranet_fog_run import compute_metrics

df = pd.read_pickle("fog_nonlinear_dataset_cache.pkl")
y = df["y"].values
groups = df["subject"].values
gkf = GroupKFold(n_splits=5)
fold_idx = list(gkf.split(df, groups=groups, y=y))

RESDIR = "../_results/round6_final/"
models = {
    "VKLNet_proposed_attn": RESDIR + "VKLNet_proposed_attn_oof_proba.npy",
    "CrossAttn": RESDIR + "CrossAttn_oof_proba.npy",
    "NaiveConcat": RESDIR + "NaiveConcat_oof_proba.npy",
    "LogisticRegression": RESDIR + "LogisticRegression_oof_proba.npy",
}

results = {}
for name, path in models.items():
    proba = np.load(path)
    assert len(proba) == len(df), (name, len(proba), len(df))
    per_fold = []
    for fold, (tr_idx, te_idx) in enumerate(fold_idx):
        # "other folds" = all OOF predictions not in this held-out fold
        other_idx = np.setdiff1d(np.arange(len(df)), te_idx)
        fpr, tpr, thr = roc_curve(y[other_idx], proba[other_idx])
        j = tpr - fpr
        best_thr = float(thr[np.argmax(j)])
        y_pred = (proba[te_idx] >= best_thr).astype(int)
        m = compute_metrics(y[te_idx], proba[te_idx])
        # recompute operating-point metrics at this real nested threshold
        tp = int(((y_pred == 1) & (y[te_idx] == 1)).sum())
        tn = int(((y_pred == 0) & (y[te_idx] == 0)).sum())
        fp = int(((y_pred == 1) & (y[te_idx] == 0)).sum())
        fn = int(((y_pred == 0) & (y[te_idx] == 1)).sum())
        acc = (tp + tn) / len(te_idx)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        bal_acc = (rec + spec) / 2
        per_fold.append({"fold": fold, "threshold": best_thr, "accuracy": acc,
                          "precision": prec, "recall": rec, "specificity": spec,
                          "f1": f1, "balanced_accuracy": bal_acc, "auc": m["auc"]})
    summary = {}
    for k in ["accuracy", "precision", "recall", "specificity", "f1", "balanced_accuracy", "auc"]:
        vals = [pf[k] for pf in per_fold]
        summary[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    results[name] = {"per_fold": per_fold, "summary": summary}
    print(f"{name:25s} nested-threshold: acc={summary['accuracy']['mean']:.4f} "
          f"rec={summary['recall']['mean']:.4f} f1={summary['f1']['mean']:.4f} "
          f"bal_acc={summary['balanced_accuracy']['mean']:.4f}")

with open("../_results/round6_final/fair_nested_threshold_all_models.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved ../_results/round6_final/fair_nested_threshold_all_models.json")
print("NOTE: CNN-LSTM excluded -- no retained OOF prediction array exists for it, only point-AUC.")
