"""Item 3: real order parameter R extracted from the trained headline
VKLNet_proposed_attn model's pooled OOF forward passes (GroupKFold(5), same
protocol/config as headline/seed-stability), grouped by TRUE binary label
(Normal=0 vs FOG=1 -- the only label granularity available in the binary
dataset; no separate Pre-FOG label exists here). Real Mann-Whitney U test."""
import sys, os, json
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from scipy.stats import mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from vector_kuramoto import VKLNet
from kuranet_fog_run import compute_metrics
from nonlinear_features_run import EEG_FEATS, GAIT_FEATS, fit_normalizer, to_tensors
from final4_item3_seed2000_only import train_vkl_attn

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "_results", "round6_final")
FIG_DIR = r"C:\Users\kalya\parkinson_Q1\paper\figures"

df = pd.read_pickle(os.path.join(os.path.dirname(__file__), "fog_nonlinear_dataset_cache.pkl"))
groups = df["subject"].values
gkf = GroupKFold(n_splits=5)

oof_R = np.zeros(len(df))
fold_aucs = []
for fold, (tr_idx, te_idx) in enumerate(gkf.split(df, groups=groups, y=df["y"])):
    df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
    mu, sd = fit_normalizer(df_tr)
    h_tr, y_tr = to_tensors(df_tr, mu, sd)
    h_te, y_te = to_tensors(df_te, mu, sd)
    vkl = train_vkl_attn(h_tr, y_tr, epochs=50, seed=fold)
    vkl.eval()
    with torch.no_grad():
        logit, aux = vkl(h_te, coupling_mode="learned")
        proba = torch.sigmoid(logit).numpy()
        R = aux["R"].numpy()
    oof_R[te_idx] = R
    m = compute_metrics(df_te["y"].values, proba)
    fold_aucs.append(m["auc"])
    print(f"fold {fold} auc={m['auc']:.4f} R_mean={R.mean():.4f}", flush=True)

y_true = df["y"].values
R_normal = oof_R[y_true == 0]
R_fog = oof_R[y_true == 1]

u_stat, p_val = mannwhitneyu(R_normal, R_fog, alternative="two-sided")

summary = {
    "note": "Real order parameter R from pooled OOF forward passes of the headline VKLNet_proposed_attn config (GroupKFold(5), 50 epochs, seeds 0-4), binary labels only (Normal vs FOG; no separate Pre-FOG label in this dataset).",
    "fold_aucs_check": fold_aucs,
    "fold_aucs_mean_check": float(np.mean(fold_aucs)),
    "n_normal": int(len(R_normal)), "n_fog": int(len(R_fog)),
    "R_normal_mean": float(R_normal.mean()), "R_normal_median": float(np.median(R_normal)), "R_normal_std": float(R_normal.std()),
    "R_fog_mean": float(R_fog.mean()), "R_fog_median": float(np.median(R_fog)), "R_fog_std": float(R_fog.std()),
    "mannwhitney_u": float(u_stat), "mannwhitney_p": float(p_val),
}
with open(os.path.join(RESULTS_DIR, "order_param_by_class_results.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))

fig, ax = plt.subplots(figsize=(6, 5))
bp = ax.boxplot([R_normal, R_fog], tick_labels=[f"Normal (n={len(R_normal)})", f"FOG (n={len(R_fog)})"],
                 patch_artist=True, widths=0.5)
for patch, color in zip(bp["boxes"], ["#dbe9f7", "#fbe0e0"]):
    patch.set_facecolor(color)
ax.set_ylabel("Order parameter R (pooled OOF)")
ax.set_title(f"VKLNet order parameter R by true class\nMann-Whitney p={p_val:.4f}", fontsize=10)
plt.tight_layout()
out_png = os.path.join(FIG_DIR, "vklnet_order_param_by_class.png")
plt.savefig(out_png, dpi=200)
plt.close(fig)
print("Saved", out_png)
