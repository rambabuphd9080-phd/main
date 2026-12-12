"""
Review-response bounded improvement attempt: simple 50/50 late-fusion ensemble
of the combined VKLNet (both modalities, use_attention=True, n_steps=40) and
the gait-only VKLNet variant (eeg zeroed), both independently trained per
fold on GroupKFold(5), same protocol/epochs/hyperparameters as every other
reported number. Ensemble weight fixed a priori at 0.5/0.5 (not tuned on
test folds) to avoid any leakage/cherry-picking.
"""
import sys, os, json
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from kuranet_fog_run import compute_metrics
from nonlinear_features_run import EEG_FEATS, GAIT_FEATS, fit_normalizer, to_tensors
from modality_and_physics_ablation import train_variant

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "_results", "round6_final")

df = pd.read_pickle("fog_nonlinear_dataset_cache.pkl")
groups = df["subject"].values
gkf = GroupKFold(n_splits=5)

fold_metrics_combined = []
fold_metrics_gait = []
fold_metrics_ensemble = []

for fold, (tr_idx, te_idx) in enumerate(gkf.split(df, groups=groups, y=df["y"])):
    df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
    mu, sd = fit_normalizer(df_tr)
    h_tr, y_tr = to_tensors(df_tr, mu, sd)
    h_te, y_te = to_tensors(df_te, mu, sd)

    # Combined model (both modalities)
    m_combined = train_variant(h_tr, y_tr, seed=fold, use_attention=True, n_steps=40)
    m_combined.eval()
    with torch.no_grad():
        logit_c, _ = m_combined(h_te, coupling_mode="learned")
        proba_c = torch.sigmoid(logit_c).numpy()

    # Gait-only model (eeg zeroed, independent training)
    h_tr_g = {k: v.clone() for k, v in h_tr.items()}
    h_te_g = {k: v.clone() for k, v in h_te.items()}
    h_tr_g["eeg"][:] = 0.0
    h_te_g["eeg"][:] = 0.0
    m_gait = train_variant(h_tr_g, y_tr, seed=fold, use_attention=True, n_steps=40)
    m_gait.eval()
    with torch.no_grad():
        logit_g, _ = m_gait(h_te_g, coupling_mode="learned")
        proba_g = torch.sigmoid(logit_g).numpy()

    proba_ens = 0.5 * proba_c + 0.5 * proba_g

    y_te_np = df_te["y"].values
    mc = compute_metrics(y_te_np, proba_c)
    mg = compute_metrics(y_te_np, proba_g)
    me = compute_metrics(y_te_np, proba_ens)
    fold_metrics_combined.append(mc)
    fold_metrics_gait.append(mg)
    fold_metrics_ensemble.append(me)
    print(f"fold {fold+1}/5: combined AUC={mc['auc']:.4f}  gait-only AUC={mg['auc']:.4f}  "
          f"ensemble AUC={me['auc']:.4f}", flush=True)

def agg(fm):
    return {k: {"mean": float(np.mean([x[k] for x in fm])), "std": float(np.std([x[k] for x in fm]))}
            for k in fm[0]}

results = {
    "combined_rerun": agg(fold_metrics_combined),
    "gait_only_rerun": agg(fold_metrics_gait),
    "ensemble_50_50": agg(fold_metrics_ensemble),
}
print("\n=== Summary ===")
for name, a in results.items():
    print(f"{name}: AUC = {a['auc']['mean']:.4f} +/- {a['auc']['std']:.4f}")

with open(os.path.join(RESULTS_DIR, "ensemble_improvement_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {RESULTS_DIR}/ensemble_improvement_results.json")
