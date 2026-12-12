"""Item 1: real class-weighted CE and focal-loss reruns of VKLNet_proposed for
3-class and 5-class FOG staging, using cached real datasets, same GroupKFold(5)
protocol as multiclass_run.py. Honest reporting of per-class P/R/F1."""
import sys, os, json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from sklearn.metrics import precision_recall_fscore_support, precision_recall_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from vector_kuramoto import VKLNet
from multiclass_run import (SCHEMES, build_dataset, add_nonlinear, fit_normalizer, to_tensors,
                             compute_mc_metrics)

EPOCHS = 50
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "_results", "round6_final")
FIG_DIR = r"C:\Users\kalya\parkinson_Q1\paper\figures"
GAMMA = 2.0  # standard focal-loss gamma


def focal_loss(logit, y, weight, gamma=GAMMA):
    ce = F.cross_entropy(logit, y, weight=weight, reduction="none")
    pt = torch.exp(-ce)
    return ((1 - pt) ** gamma * ce).mean()


def train_vkl_mc_imbalance(h_tr, y_tr, n_classes, eeg_dim, gait_dim, mode, class_weight, epochs=EPOCHS, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    model = VKLNet({"eeg": eeg_dim, "gait": gait_dim}, d=8, n_steps=40, dt=0.05,
                    use_salience_gate=False, use_attention=False, n_classes=n_classes)
    opt = torch.optim.Adam(model.param_groups(base_lr=lr, k_lr_mult=0.5), weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        logit, aux = model(h_tr, coupling_mode="learned")
        reg = 1e-3 * aux["K"].abs().mean()
        if mode == "class_weighted":
            ce = F.cross_entropy(logit, y_tr, weight=class_weight)
            loss = ce + reg
        elif mode == "focal":
            loss = focal_loss(logit, y_tr, class_weight) + reg
        else:
            raise ValueError(mode)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
    return model


def run_scheme(scheme):
    print(f"\n{'='*70}\nScheme: {scheme}\n{'='*70}")
    df = build_dataset(scheme)
    n_classes = len(SCHEMES[scheme]["names"])
    class_names = SCHEMES[scheme]["names"]
    df, eeg_feats, gait_feats = add_nonlinear(df)
    groups = df["subject"].values
    gkf = GroupKFold(n_splits=5)

    counts = df["y"].value_counts().sort_index()
    print("Real class counts:", counts.to_dict())

    results = {}
    for mode in ["class_weighted", "focal"]:
        oof_proba = np.zeros((len(df), n_classes))
        fold_metrics = []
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
            fold_metrics.append(compute_mc_metrics(df_te["y"].values, proba, n_classes))
            print(f"  [{mode}] fold {fold+1}/5 acc={fold_metrics[-1]['accuracy']:.4f} "
                  f"f1_macro={fold_metrics[-1]['f1_macro']:.4f}", flush=True)

        y_true = df["y"].values
        pred = oof_proba.argmax(axis=1)
        prec, rec, f1, support = precision_recall_fscore_support(
            y_true, pred, labels=list(range(n_classes)), zero_division=0)
        per_class = {class_names[i]: {"precision": float(prec[i]), "recall": float(rec[i]),
                                       "f1": float(f1[i]), "support": int(support[i])}
                     for i in range(n_classes)}
        agg = {k: {"mean": float(np.mean([m[k] for m in fold_metrics])),
                    "std": float(np.std([m[k] for m in fold_metrics]))}
               for k in fold_metrics[0]}
        results[mode] = {"fold_metrics": fold_metrics, "summary": agg, "per_class_oof": per_class}
        print(f"  [{mode}] per-class recall:", {k: v["recall"] for k, v in per_class.items()})
        with open(os.path.join(RESULTS_DIR, f"imbalance_fix_{scheme}_results.json"), "w") as f:
            json.dump({"scheme": scheme, "n_classes": n_classes, "class_names": class_names,
                       "real_class_counts": counts.to_dict(), "results": results}, f, indent=2, default=str)

        # PR curve per class (one-vs-rest), real
        fig, ax = plt.subplots(figsize=(6, 5))
        for c in range(n_classes):
            y_bin = (y_true == c).astype(int)
            if y_bin.sum() == 0:
                continue
            p, r, _ = precision_recall_curve(y_bin, oof_proba[:, c])
            ax.plot(r, p, label=f"{class_names[c]} (n={int(y_bin.sum())})")
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.set_title(f"VKLNet {scheme} ({mode}) -- per-class PR, pooled OOF")
        ax.legend(fontsize=8)
        plt.tight_layout()
        out_png = os.path.join(FIG_DIR, f"vklnet_{scheme}_{mode}_pr.png")
        plt.savefig(out_png, dpi=200)
        plt.close(fig)
        print("  Saved", out_png)

    out = {"scheme": scheme, "n_classes": n_classes, "class_names": class_names,
           "real_class_counts": counts.to_dict(), "results": results}
    with open(os.path.join(RESULTS_DIR, f"imbalance_fix_{scheme}_results.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)
    return out


if __name__ == "__main__":
    for scheme in ["3class", "5class"]:
        run_scheme(scheme)
    print("\nDONE")
