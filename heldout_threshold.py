"""
Review-requested fix: the paper's existing Youden's J threshold (0.33) was
selected directly from the pooled OOF ROC curve, then evaluated on the same
pooled OOF predictions -- a form of information leakage (threshold chosen
and evaluated on the same data). This redoes it properly: for each of the 5
real GroupKFold folds, select Youden's J threshold using ONLY the OOF
predictions from the OTHER 4 folds (still genuinely out-of-sample for those
points, never seen by the fold-k model), then evaluate that threshold once,
honestly, on fold k's held-out predictions. GroupKFold has no randomness, so
replaying it on the same real dataframe/groups reproduces the exact same
fold membership used in final_checkpoint_run.py -- no retraining needed.
"""
import os, json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_curve

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "_results", "round6_final")


def youden_threshold(y_true, proba):
    fpr, tpr, thr = roc_curve(y_true, proba)
    j = tpr - fpr
    return float(thr[np.argmax(j)])


def compute_metrics_at_thresh(y_true, proba, thresh):
    pred = (proba >= thresh).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    acc = (tp + tn) / len(y_true)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"threshold": thresh, "accuracy": acc, "precision": prec, "recall": rec,
            "specificity": spec, "f1": f1}


if __name__ == "__main__":
    df = pd.read_pickle(os.path.join(os.path.dirname(__file__), "fog_nonlinear_dataset_cache.pkl"))
    y = df["y"].values
    groups = df["subject"].values

    attn_path = os.path.join(RESULTS_DIR, "VKLNet_proposed_attn_oof_proba.npy")
    proba_path = attn_path if os.path.exists(attn_path) else os.path.join(RESULTS_DIR, "VKLNet_proposed_oof_proba.npy")
    proba = np.load(proba_path)
    print("Using predictions from:", proba_path)

    gkf = GroupKFold(n_splits=5)
    fold_indices = list(gkf.split(df, groups=groups, y=y))

    per_fold_results = []
    for k, (tr_idx, te_idx) in enumerate(fold_indices):
        # "other 4 folds" = all OOF indices not in this fold's test set
        other_idx = np.setdiff1d(np.arange(len(df)), te_idx)
        thresh_k = youden_threshold(y[other_idx], proba[other_idx])
        res_k = compute_metrics_at_thresh(y[te_idx], proba[te_idx], thresh_k)
        res_k["fold"] = k
        per_fold_results.append(res_k)
        print(f"Fold {k}: threshold(from other 4 folds)={thresh_k:.4f} -> "
              f"held-out acc={res_k['accuracy']:.4f} f1={res_k['f1']:.4f} "
              f"recall={res_k['recall']:.4f} spec={res_k['specificity']:.4f}")

    agg = {k: {"mean": float(np.mean([r[k] for r in per_fold_results])),
               "std": float(np.std([r[k] for r in per_fold_results]))}
           for k in ["accuracy", "precision", "recall", "specificity", "f1"]}
    thresholds_used = [r["threshold"] for r in per_fold_results]
    print("\nNested (leakage-free) threshold-optimized metrics, 5-fold mean +/- std:")
    for k, v in agg.items():
        print(f"  {k:12s}: {v['mean']:.4f} +/- {v['std']:.4f}")
    print(f"Per-fold thresholds: {[f'{t:.3f}' for t in thresholds_used]}")

    out = {"proba_source": proba_path, "per_fold": per_fold_results,
           "summary": agg, "thresholds": thresholds_used}
    with open(os.path.join(RESULTS_DIR, "heldout_threshold_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {RESULTS_DIR}/heldout_threshold_results.json")
