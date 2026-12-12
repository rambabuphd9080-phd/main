"""Item 2: real calibration curve + Brier score + PR curve for VKLNet_proposed_attn,
using the already-saved real OOF probabilities (no retrain needed)."""
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, precision_recall_curve, average_precision_score

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "_results", "round6_final")
FIG_DIR = r"C:\Users\kalya\parkinson_Q1\paper\figures"

df = pd.read_pickle(os.path.join(os.path.dirname(__file__), "fog_nonlinear_dataset_cache.pkl"))
y_true = df["y"].values
proba = np.load(os.path.join(RESULTS_DIR, "VKLNet_proposed_attn_oof_proba.npy"))

brier = brier_score_loss(y_true, proba)
frac_pos, mean_pred = calibration_curve(y_true, proba, n_bins=10, strategy="quantile")
precision, recall, _ = precision_recall_curve(y_true, proba)
ap = average_precision_score(y_true, proba)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
axes[0].plot(mean_pred, frac_pos, "o-", color="#2E7D32", label=f"VKLNet (Brier={brier:.4f})")
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")
axes[0].set_xlabel("Mean predicted probability"); axes[0].set_ylabel("Observed FOG fraction")
axes[0].set_title("Calibration (reliability) curve, pooled OOF")
axes[0].legend(loc="upper left", fontsize=9)

axes[1].plot(recall, precision, color="#2E7D32", lw=2, label=f"AP={ap:.4f}")
axes[1].axhline(y_true.mean(), color="k", ls="--", alpha=0.5, label=f"Prevalence={y_true.mean():.3f}")
axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
axes[1].set_title("Precision-Recall curve, pooled OOF")
axes[1].legend(loc="lower left", fontsize=9)
plt.tight_layout()
out_png = os.path.join(FIG_DIR, "vklnet_calibration_pr.png")
plt.savefig(out_png, dpi=200)
print("Saved", out_png)

out = {
    "n_windows": len(df), "brier_score": float(brier), "average_precision": float(ap),
    "calibration_mean_pred": mean_pred.tolist(), "calibration_frac_pos": frac_pos.tolist(),
    "note": "Computed from real saved OOF probabilities (VKLNet_proposed_attn_oof_proba.npy), no retraining.",
}
with open(os.path.join(RESULTS_DIR, "vklnet_calibration_pr_results.json"), "w") as f:
    json.dump(out, f, indent=2)
print("Brier score:", brier, "| Average precision:", ap)
