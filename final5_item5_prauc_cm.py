"""Item 5 support: recompute real OOF probabilities for imbalance-fix models
(class_weighted/focal, 3class/5class) to get PR-AUC (average_precision) and
confusion matrices -- reusing exact same training code/seeds as
final4_item1_imbalance.py so results are identical/reproducible."""
import sys, os, json
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from vector_kuramoto import VKLNet
from multiclass_run import SCHEMES, build_dataset, add_nonlinear, fit_normalizer, to_tensors
from final4_item1_imbalance import train_vkl_mc_imbalance

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "_results", "round6_final")
FIG_DIR = r"C:\Users\kalya\parkinson_Q1\paper\figures"


def run_scheme(scheme):
    df = build_dataset(scheme)
    n_classes = len(SCHEMES[scheme]["names"])
    class_names = SCHEMES[scheme]["names"]
    df, eeg_feats, gait_feats = add_nonlinear(df)
    groups = df["subject"].values
    gkf = GroupKFold(n_splits=5)

    out = {}
    for mode in ["class_weighted", "focal"]:
        oof_proba = np.zeros((len(df), n_classes))
        for fold, (tr_idx, te_idx) in enumerate(gkf.split(df, groups=groups, y=df["y"])):
            df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
            mu, sd = fit_normalizer(df_tr, eeg_feats, gait_feats)
            h_tr, y_tr = to_tensors(df_tr, eeg_feats, gait_feats, mu, sd)
            h_te, y_te = to_tensors(df_te, eeg_feats, gait_feats, mu, sd)
            tr_counts = np.bincount(df_tr["y"].values, minlength=n_classes).astype(float)
            tr_counts[tr_counts == 0] = 1.0
            class_weight = torch.tensor(len(df_tr) / (n_classes * tr_counts), dtype=torch.float32)
            model = train_vkl_mc_imbalance(h_tr, y_tr, n_classes, len(eeg_feats), len(gait_feats),
                                            mode, class_weight, seed=fold)
            model.eval()
            with torch.no_grad():
                logit, aux = model(h_te, coupling_mode="learned")
                proba = torch.softmax(logit, dim=-1).numpy()
            oof_proba[te_idx] = proba
            print(f"{scheme} {mode} fold {fold+1}/5 done", flush=True)

        y_true = df["y"].values
        pred = oof_proba.argmax(axis=1)
        pr_auc = {}
        for c in range(n_classes):
            y_bin = (y_true == c).astype(int)
            pr_auc[class_names[c]] = float(average_precision_score(y_bin, oof_proba[:, c])) if y_bin.sum() > 0 else None
        cm = confusion_matrix(y_true, pred, labels=list(range(n_classes)))

        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(n_classes)); ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=9)
        ax.set_yticks(range(n_classes)); ax.set_yticklabels(class_names, fontsize=9)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"VKLNet {scheme} ({mode}) confusion matrix, pooled OOF", fontsize=10)
        for i in range(n_classes):
            for j in range(n_classes):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        out_png = os.path.join(FIG_DIR, f"vklnet_{scheme}_{mode}_cm.png")
        plt.savefig(out_png, dpi=200)
        plt.close(fig)
        print("Saved", out_png)

        out[mode] = {"pr_auc_per_class": pr_auc, "confusion_matrix": cm.tolist(), "class_names": class_names}

    with open(os.path.join(RESULTS_DIR, f"imbalance_fix_{scheme}_prauc_cm.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    for scheme in ["3class", "5class"]:
        run_scheme(scheme)
    print("ALL DONE")
