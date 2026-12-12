"""Item 4: real subject-level paired comparison, physics-enabled (combined,
n_steps=40) vs physics-disabled (attention-only, n_steps=0), both
use_attention=True, same GroupKFold(5)/50-epoch protocol, pooled OOF
predictions, per-subject AUC, real Wilcoxon signed-rank test across the
13 subjects (consistent with the subject-level bootstrap methodology used
elsewhere in the paper)."""
import sys, os, json
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(__file__))
from vector_kuramoto import VKLNet
from nonlinear_features_run import fit_normalizer, to_tensors
from modality_and_physics_ablation import train_variant

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "_results", "round6_final")

df = pd.read_pickle(os.path.join(os.path.dirname(__file__), "fog_nonlinear_dataset_cache.pkl"))
groups = df["subject"].values
gkf = GroupKFold(n_splits=5)

oof = {"combined": np.zeros(len(df)), "attn_only_no_physics": np.zeros(len(df))}
for variant, n_steps in [("combined", 40), ("attn_only_no_physics", 0)]:
    for fold, (tr_idx, te_idx) in enumerate(gkf.split(df, groups=groups, y=df["y"])):
        df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
        mu, sd = fit_normalizer(df_tr)
        h_tr, y_tr = to_tensors(df_tr, mu, sd)
        h_te, y_te = to_tensors(df_te, mu, sd)
        model = train_variant(h_tr, y_tr, epochs=50, seed=fold, use_attention=True, n_steps=n_steps)
        model.eval()
        with torch.no_grad():
            logit, aux = model(h_te, coupling_mode="learned")
            proba = torch.sigmoid(logit).numpy()
        oof[variant][te_idx] = proba
        print(f"[{variant}] fold {fold+1}/5 done", flush=True)

y_true = df["y"].values
subjects = df["subject"].values
subj_auc = {"combined": {}, "attn_only_no_physics": {}}
for variant in oof:
    for s in np.unique(subjects):
        m = subjects == s
        yt = y_true[m]
        if len(np.unique(yt)) < 2:
            continue
        subj_auc[variant][s] = roc_auc_score(yt, oof[variant][m])

common = sorted(set(subj_auc["combined"]) & set(subj_auc["attn_only_no_physics"]))
a = np.array([subj_auc["combined"][s] for s in common])
b = np.array([subj_auc["attn_only_no_physics"][s] for s in common])
diff = a - b
stat, p = wilcoxon(a, b)

pooled_auc_combined = roc_auc_score(y_true, oof["combined"])
pooled_auc_attnonly = roc_auc_score(y_true, oof["attn_only_no_physics"])

out = {
    "note": "Real subject-level paired Wilcoxon signed-rank test, physics-enabled (combined, n_steps=40) vs physics-disabled (attention-only, n_steps=0), same GroupKFold(5)/50-epoch protocol.",
    "n_subjects_compared": len(common),
    "subjects": common,
    "subject_auc_combined": {s: float(subj_auc["combined"][s]) for s in common},
    "subject_auc_attn_only_no_physics": {s: float(subj_auc["attn_only_no_physics"][s]) for s in common},
    "mean_diff_combined_minus_attnonly": float(diff.mean()),
    "median_diff": float(np.median(diff)),
    "wilcoxon_statistic": float(stat),
    "wilcoxon_p_value": float(p),
    "pooled_oof_auc_combined": float(pooled_auc_combined),
    "pooled_oof_auc_attn_only_no_physics": float(pooled_auc_attnonly),
}
with open(os.path.join(RESULTS_DIR, "physics_onoff_subject_paired_results.json"), "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
