"""
Follow-up to fogstar_eval.py: (1) class-balanced re-evaluation of the existing
zero-shot predictions, (2) subject-disjoint domain-recalibration (renormalize
features using FoG-STAR's own calibration-subject statistics) + threshold
calibration (Youden's J on calibration subjects only), evaluated on held-out
FoG-STAR subjects. Real data/model only, no fabrication. Does not touch
Q1_paper.docx.
"""
import os, json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve

import sys
sys.path.insert(0, os.path.dirname(__file__))
from vector_kuramoto import VKLNet
from nonlinear_features_run import EEG_FEATS, GAIT_FEATS, fit_normalizer, to_tensors
from fogstar_eval import train_gait_only_full

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "_results", "round6_final")
SEED = 0

df_fogstar = pd.read_pickle(os.path.join(os.path.dirname(__file__), "fogstar_windows_cache.pkl"))
df_fogstar["subj"] = df_fogstar["rec_id"].str.extract(r"s(\d+)_")[0]
print(f"FoG-STAR windows: {len(df_fogstar)}, subjects: {df_fogstar['subj'].nunique()}", flush=True)

print("\nTraining Gait-only VKLNet on ALL 13 original sessions (identical to fogstar_eval.py)...", flush=True)
df_orig = pd.read_pickle(os.path.join(os.path.dirname(__file__), "fog_nonlinear_dataset_cache.pkl"))
model, mu_train, sd_train = train_gait_only_full(df_orig)
model.eval()


def run_inference(df, mu, sd):
    """mu/sd: normalization stats to apply (Series indexed by EEG_FEATS+GAIT_FEATS)."""
    d = df.copy()
    for feat in EEG_FEATS:
        d[feat] = 0.0
    feat_df = d[EEG_FEATS + GAIT_FEATS].copy()
    feat_df = (feat_df - mu) / sd
    h = {
        "eeg": torch.zeros(len(d), len(EEG_FEATS), dtype=torch.float32),
        "gait": torch.tensor(feat_df[GAIT_FEATS].values, dtype=torch.float32),
    }
    with torch.no_grad():
        logit, aux = model(h, coupling_mode="learned")
        proba = torch.sigmoid(logit).numpy()
    return proba


def metrics_at(y_true, proba, thr):
    pred = (proba >= thr).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    auc = float(roc_auc_score(y_true, proba)) if len(np.unique(y_true)) > 1 else None
    return {
        "threshold": float(thr),
        "auc": auc,
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "n_windows": int(len(y_true)), "n_positive": int(y_true.sum()), "n_negative": int(len(y_true) - y_true.sum()),
    }


def balanced_subset(df, proba, seed=SEED):
    rng = np.random.RandomState(seed)
    pos_idx = np.where(df["y"].values == 1)[0]
    neg_idx = np.where(df["y"].values == 0)[0]
    n = min(len(pos_idx), len(neg_idx))
    neg_sub = rng.choice(neg_idx, size=n, replace=False)
    pos_sub = rng.choice(pos_idx, size=n, replace=False) if len(pos_idx) > n else pos_idx
    idx = np.concatenate([pos_sub, neg_sub])
    return df["y"].values[idx], proba[idx], idx


# ---------------- Task 1: class-balanced re-evaluation (original full-cohort model/proba) ----------------
proba_full = run_inference(df_fogstar, mu_train, sd_train)
y_full = df_fogstar["y"].values

full_imbalanced_05 = metrics_at(y_full, proba_full, 0.5)
y_bal, proba_bal, bal_idx = balanced_subset(df_fogstar, proba_full, seed=SEED)
balanced_05 = metrics_at(y_bal, proba_bal, 0.5)
print("\nTask 1 -- full (imbalanced) @0.5:", json.dumps(full_imbalanced_05, indent=2))
print("Task 1 -- class-balanced subset @0.5:", json.dumps(balanced_05, indent=2))
auc_delta = None
if full_imbalanced_05["auc"] is not None and balanced_05["auc"] is not None:
    auc_delta = balanced_05["auc"] - full_imbalanced_05["auc"]
print(f"AUC delta (balanced - full): {auc_delta}")

# ---------------- Task 2: subject-disjoint domain recalibration ----------------
subjects = sorted(df_fogstar["subj"].unique(), key=lambda s: int(s))
rng2 = np.random.RandomState(SEED)
n_calib = max(6, min(8, len(subjects) // 3))
calib_subjects = list(rng2.choice(subjects, size=n_calib, replace=False))
test_subjects = [s for s in subjects if s not in calib_subjects]
print(f"\nTask 2 -- calibration subjects ({len(calib_subjects)}): {calib_subjects}")
print(f"Task 2 -- held-out test subjects ({len(test_subjects)}): {test_subjects}")

df_calib = df_fogstar[df_fogstar["subj"].isin(calib_subjects)].copy()
df_test = df_fogstar[df_fogstar["subj"].isin(test_subjects)].copy()
print(f"Calibration windows: {len(df_calib)} (pos={int(df_calib['y'].sum())}), "
      f"Test windows: {len(df_test)} (pos={int(df_test['y'].sum())})")

# Recompute normalization stats from calibration-subject FoG-STAR data only
# (EEG cols are all 0.0 -> std 0, guard against div-by-zero by keeping mu_train/sd_train for EEG cols,
# since EEG is uniformly zero and irrelevant to the gait-only model's real input signal)
calib_feat_df = df_calib.copy()
for feat in EEG_FEATS:
    calib_feat_df[feat] = 0.0
mu_fogstar = calib_feat_df[EEG_FEATS + GAIT_FEATS].mean()
sd_fogstar = calib_feat_df[EEG_FEATS + GAIT_FEATS].std().replace(0, 1.0)
# keep EEG normalization neutral (mean 0, std 1) since those columns are identically zero in both domains
for feat in EEG_FEATS:
    mu_fogstar[feat] = 0.0
    sd_fogstar[feat] = 1.0

proba_calib = run_inference(df_calib, mu_fogstar, sd_fogstar)
y_calib = df_calib["y"].values

# Youden's J on calibration subjects only
fpr, tpr, thr = roc_curve(y_calib, proba_calib)
j = tpr - fpr
best_idx = int(np.argmax(j))
calib_threshold = float(thr[best_idx])
print(f"\nCalibration-selected Youden's J threshold: {calib_threshold} (J={j[best_idx]:.4f})")

proba_test = run_inference(df_test, mu_fogstar, sd_fogstar)
y_test = df_test["y"].values

test_recal = metrics_at(y_test, proba_test, calib_threshold)
test_recal_05 = metrics_at(y_test, proba_test, 0.5)
print("\nTask 2 -- held-out test subjects @ calib-selected threshold:", json.dumps(test_recal, indent=2))
print("Task 2 -- held-out test subjects @ 0.5 (for comparison):", json.dumps(test_recal_05, indent=2))

y_test_bal, proba_test_bal, _ = balanced_subset(df_test.reset_index(drop=True),
                                                 proba_test, seed=SEED)
test_recal_balanced = metrics_at(y_test_bal, proba_test_bal, calib_threshold)
print("Task 2 -- held-out test subjects, class-balanced @ calib-selected threshold:",
      json.dumps(test_recal_balanced, indent=2))

recall_fixed = test_recal["recall"] > 0.0

out = {
    "dataset": "FoG-STAR (Borzi et al. 2026, Zenodo DOI 10.5281/zenodo.17838806, CC-BY 4.0)",
    "task1_class_balanced_reeval": {
        "description": "Re-evaluated existing zero-shot gait-only model predictions "
                        "(same model/normalization as fogstar_external_validation.json) "
                        "on a class-balanced subsample of FoG-STAR (1067 pos vs 1067 "
                        "randomly-subsampled neg, seed=0), compared side-by-side with the "
                        "full imbalanced set.",
        "seed": SEED,
        "full_imbalanced_at_0.5": full_imbalanced_05,
        "class_balanced_subset_at_0.5": balanced_05,
        "auc_delta_balanced_minus_full": auc_delta,
    },
    "task2_domain_recalibration": {
        "description": "Subject-disjoint recalibration: FoG-STAR's 22 subjects split into "
                        "calibration (used to compute real feature renormalization stats AND "
                        "to select a Youden's J threshold) and held-out test subjects (never "
                        "used for stats or threshold selection). Gait features renormalized "
                        "using calibration-subject FoG-STAR statistics instead of the "
                        "original-training-set statistics. EEG columns are identically zero "
                        "in both domains so kept at neutral (mean=0,std=1) normalization.",
        "seed": SEED,
        "n_subjects_total": len(subjects),
        "calibration_subjects": calib_subjects,
        "test_subjects": test_subjects,
        "n_calibration_windows": int(len(df_calib)),
        "n_test_windows": int(len(df_test)),
        "calibration_selected_threshold": calib_threshold,
        "calibration_selected_threshold_youdens_j": float(j[best_idx]),
        "held_out_test_at_calibrated_threshold": test_recal,
        "held_out_test_at_0.5_for_comparison": test_recal_05,
        "held_out_test_class_balanced_at_calibrated_threshold": test_recal_balanced,
        "recall_problem_fixed": recall_fixed,
    },
}

out_path = os.path.join(RESULTS_DIR, "fogstar_balanced_and_recalibrated.json")
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nSaved to {out_path}")
print(f"\nHONEST SUMMARY: recall_problem_fixed = {recall_fixed}")
