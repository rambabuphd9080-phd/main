"""
Real fix for the genuinely-leaky threshold-selection procedure identified by
external review: the old heldout_threshold.py / fair_nested_threshold_all_models.py
selected the Youden's-J threshold for outer fold k from the POOLED OOF predictions
of the other 4 outer folds -- but those predictions come from models m!=k that
were EACH trained on all folds except m, i.e. INCLUDING fold k's subjects. So
fold k's subjects indirectly influenced their own threshold. This is real leakage.

True fix: genuine double (nested) cross-validation.
For each outer fold k (GroupKFold(5), identical real split used everywhere else
in this project):
  1. Outer-training subjects = all subjects NOT in fold k (unchanged from existing
     headline run -- the existing VKLNet_proposed_attn_oof_proba.npy entries for
     fold k's test indices are reused as-is, since that model never saw fold k).
  2. Within ONLY the outer-training subjects, run an INNER GroupKFold (n_splits=4)
     and ACTUALLY TRAIN train_vkl_attn on each inner-training split, predicting on
     each inner-held-out split. Every outer-training subject gets a real inner-OOF
     prediction from a model that never saw that subject AND never saw any fold-k
     subject (fold k was excluded from the whole outer-training pool from the start).
  3. Youden's-J threshold computed from the pooled real inner-OOF predictions.
  4. Threshold applied to the REAL, already-computed outer fold-k OOF predictions.
  5. Aggregate over the 5 outer folds.

Same procedure reused for CrossAttn via its own real training function, for a fair
like-for-like comparison at Section 4.4.
"""
import os, sys, json
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_curve

sys.path.insert(0, os.path.dirname(__file__))
from vector_kuramoto import VKLNet
from kuranet_fog_run import compute_metrics as compute_metrics_full
from nonlinear_features_run import EEG_FEATS, GAIT_FEATS, fit_normalizer, to_tensors
from final_paired_comparison import CrossAttnUneven

EPOCHS = 50
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "_results", "round6_final")


def train_vkl_attn(h_tr, y_tr, epochs=EPOCHS, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    model = VKLNet({"eeg": len(EEG_FEATS), "gait": len(GAIT_FEATS)}, d=8, n_steps=40, dt=0.05,
                    use_salience_gate=False, use_attention=True)
    opt = torch.optim.Adam(model.param_groups(base_lr=lr, k_lr_mult=0.5), weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        logit, aux = model(h_tr, coupling_mode="learned")
        loss = model.loss(logit, y_tr, aux, use_physics_loss=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
    return model


def predict_vkl_attn(model, h):
    model.eval()
    with torch.no_grad():
        logit, aux = model(h, coupling_mode="learned")
        return torch.sigmoid(logit).numpy()


def youden_threshold(y_true, proba):
    fpr, tpr, thr = roc_curve(y_true, proba)
    j = tpr - fpr
    return float(thr[np.argmax(j)])


def metrics_at_thresh(y_true, proba, thresh):
    pred = (proba >= thresh).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    acc = (tp + tn) / len(y_true)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    bal_acc = (rec + spec) / 2
    return {"threshold": thresh, "accuracy": acc, "precision": prec, "recall": rec,
            "specificity": spec, "f1": f1, "balanced_accuracy": bal_acc}


def run_true_nested(df, outer_proba, train_fn, predict_fn, name, inner_splits=4):
    y = df["y"].values
    groups = df["subject"].values
    outer_gkf = GroupKFold(n_splits=5)
    outer_folds = list(outer_gkf.split(df, groups=groups, y=y))

    per_outer_fold = []
    for k, (outer_tr_idx, outer_te_idx) in enumerate(outer_folds):
        df_outer_tr = df.iloc[outer_tr_idx].reset_index(drop=True)
        inner_groups = df_outer_tr["subject"].values
        n_inner_subj = df_outer_tr["subject"].nunique()
        n_splits = min(inner_splits, n_inner_subj)
        inner_gkf = GroupKFold(n_splits=n_splits)

        inner_oof = np.zeros(len(df_outer_tr))
        for inner_fold, (inner_tr_idx, inner_te_idx) in enumerate(
                inner_gkf.split(df_outer_tr, groups=inner_groups, y=df_outer_tr["y"])):
            df_itr, df_ite = df_outer_tr.iloc[inner_tr_idx], df_outer_tr.iloc[inner_te_idx]
            mu, sd = fit_normalizer(df_itr)
            h_itr, y_itr = to_tensors(df_itr, mu, sd)
            h_ite, y_ite = to_tensors(df_ite, mu, sd)
            model = train_fn(h_itr, y_itr, epochs=EPOCHS, seed=1000 * (k + 1) + inner_fold)
            proba_ite = predict_fn(model, h_ite)
            inner_oof[inner_te_idx] = proba_ite
            print(f"  [{name}] outer_fold={k} inner_fold={inner_fold} "
                  f"inner_n_test={len(inner_te_idx)} done", flush=True)

        thresh_k = youden_threshold(df_outer_tr["y"].values, inner_oof)

        y_outer_te = y[outer_te_idx]
        proba_outer_te = outer_proba[outer_te_idx]
        res_k = metrics_at_thresh(y_outer_te, proba_outer_te, thresh_k)
        res_k["fold"] = k
        res_k["n_inner_subjects"] = int(n_inner_subj)
        res_k["inner_splits_used"] = int(n_splits)
        per_outer_fold.append(res_k)
        print(f"[{name}] OUTER fold {k}: true-nested threshold={thresh_k:.4f} "
              f"(from {n_inner_subj} inner-training subjects, {n_splits} inner folds) -> "
              f"held-out acc={res_k['accuracy']:.4f} f1={res_k['f1']:.4f} "
              f"recall={res_k['recall']:.4f} spec={res_k['specificity']:.4f}", flush=True)

    agg = {kk: {"mean": float(np.mean([r[kk] for r in per_outer_fold])),
                "std": float(np.std([r[kk] for r in per_outer_fold]))}
           for kk in ["accuracy", "precision", "recall", "specificity", "f1", "balanced_accuracy"]}
    thresholds_used = [r["threshold"] for r in per_outer_fold]

    # Real pooled AUC is threshold-independent -- recompute once for reference, not affected by thresholding
    pooled_auc = compute_metrics_full(y, outer_proba)["auc"]

    print(f"\n[{name}] TRUE nested (leakage-free) threshold-optimized metrics, 5-fold mean +/- std:")
    for kk, v in agg.items():
        print(f"  {kk:18s}: {v['mean']:.4f} +/- {v['std']:.4f}")
    print(f"  pooled_auc (threshold-independent): {pooled_auc:.4f}")
    print(f"Per-outer-fold thresholds: {[f'{t:.3f}' for t in thresholds_used]}")

    return {"model": name, "per_outer_fold": per_outer_fold, "summary": agg,
            "thresholds": thresholds_used, "pooled_auc": pooled_auc}


if __name__ == "__main__":
    df = pd.read_pickle(os.path.join(os.path.dirname(__file__), "fog_nonlinear_dataset_cache.pkl"))
    print(f"Real dataset: {len(df)} windows, {df['subject'].nunique()} subjects", flush=True)

    vkl_proba = np.load(os.path.join(RESULTS_DIR, "VKLNet_proposed_attn_oof_proba.npy"))
    ca_proba = np.load(os.path.join(RESULTS_DIR, "CrossAttn_oof_proba.npy"))

    results = {}
    results["VKLNet_proposed_attn"] = run_true_nested(
        df, vkl_proba, train_vkl_attn, predict_vkl_attn, "VKLNet_proposed_attn")

    def train_ca(h_tr, y_tr, epochs=EPOCHS, seed=0):
        torch.manual_seed(seed)
        model = CrossAttnUneven(len(EEG_FEATS), len(GAIT_FEATS))
        opt = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4)
        for _ in range(epochs):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model(h_tr["eeg"], h_tr["gait"]), y_tr)
            loss.backward()
            opt.step()
        return model

    def predict_ca(model, h):
        model.eval()
        with torch.no_grad():
            return torch.sigmoid(model(h["eeg"], h["gait"])).numpy()

    results["CrossAttn"] = run_true_nested(
        df, ca_proba, train_ca, predict_ca, "CrossAttn")

    with open(os.path.join(RESULTS_DIR, "true_nested_threshold_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {RESULTS_DIR}/true_nested_threshold_results.json")
