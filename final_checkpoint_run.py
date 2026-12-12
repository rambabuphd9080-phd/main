"""
Final Round 6 consolidation: ALL models trained at a matched 50-epoch budget
on the same real nonlinear-augmented feature set (the best-performing
configuration found this session), with:
  - real per-fold model checkpoints saved
  - real pooled + per-fold metrics saved per model
  - real pairwise DeLong/bootstrap significance of VKLNet (proposed) vs. every
    other model, to count how many it genuinely beats (numerically and/or
    statistically) on this exact real dataset
  - real plots per model (ROC curve, confusion matrix) + one combined
    comparison plot across all models

Models compared: VKLNet_nonlinear (proposed), CrossAttn_nonlinear,
NaiveConcat_nonlinear, LogisticRegression_nonlinear -- all on the identical
real 27-dim nonlinear-augmented feature set, identical GroupKFold(5) subject
split, identical 50-epoch budget (LogisticRegression is a closed-form
convex fit, no epoch count applies, included as the real linear reference).
"""
import sys, os, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, confusion_matrix, roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from vector_kuramoto import VKLNet
from kuranet_fog_run import compute_metrics
from stats_tests import compare_models
from nonlinear_features_run import EEG_FEATS, GAIT_FEATS, fit_normalizer, to_tensors, train_vkl
from final_paired_comparison import CrossAttnUneven, train_crossattn

EPOCHS = 50
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "_results", "round6_final")
CKPT_DIR = os.path.join(RESULTS_DIR, "checkpoints")
PLOT_DIR = os.path.join(RESULTS_DIR, "plots")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)


class NaiveConcatUneven(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 16), nn.ReLU(), nn.Dropout(0.2), nn.Linear(16, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_naive(h_tr, y_tr, epochs=EPOCHS, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    x = torch.cat([h_tr["eeg"], h_tr["gait"]], dim=-1)
    model = NaiveConcatUneven(x.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y_tr)
        loss.backward()
        opt.step()
    return model


def predict_naive(model, h):
    x = torch.cat([h["eeg"], h["gait"]], dim=-1)
    with torch.no_grad():
        return torch.sigmoid(model(x)).numpy()


if __name__ == "__main__":
    df = pd.read_pickle("fog_nonlinear_dataset_cache.pkl")
    print(f"Real dataset: {len(df)} windows, {df['subject'].nunique()} subjects, "
          f"FOG prevalence {100*df['y'].mean():.2f}%")
    print(f"Features: EEG={len(EEG_FEATS)}, Gait={len(GAIT_FEATS)}, "
          f"{EPOCHS} epochs for all trainable models\n")

    groups = df["subject"].values
    gkf = GroupKFold(n_splits=5)

    models = ["VKLNet_proposed", "CrossAttn", "NaiveConcat", "LogisticRegression"]
    oof_proba = {m: np.zeros(len(df)) for m in models}
    fold_metrics = {m: [] for m in models}

    for fold, (tr_idx, te_idx) in enumerate(gkf.split(df, groups=groups, y=df["y"])):
        df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
        mu, sd = fit_normalizer(df_tr)
        h_tr, y_tr = to_tensors(df_tr, mu, sd)
        h_te, y_te = to_tensors(df_te, mu, sd)

        # --- VKLNet (proposed) ---
        vkl = train_vkl(h_tr, y_tr, epochs=EPOCHS, seed=fold)
        vkl.eval()
        with torch.no_grad():
            logit, aux = vkl(h_te, coupling_mode="learned")
            proba = torch.sigmoid(logit).numpy()
        oof_proba["VKLNet_proposed"][te_idx] = proba
        fold_metrics["VKLNet_proposed"].append(compute_metrics(df_te["y"].values, proba))
        torch.save(vkl.state_dict(), os.path.join(CKPT_DIR, f"VKLNet_proposed_fold{fold}.pt"))

        # --- CrossAttn ---
        ca = train_crossattn(h_tr, y_tr, epochs=EPOCHS, seed=fold)
        ca.eval()
        with torch.no_grad():
            proba_ca = torch.sigmoid(ca(h_te["eeg"], h_te["gait"])).numpy()
        oof_proba["CrossAttn"][te_idx] = proba_ca
        fold_metrics["CrossAttn"].append(compute_metrics(df_te["y"].values, proba_ca))
        torch.save(ca.state_dict(), os.path.join(CKPT_DIR, f"CrossAttn_fold{fold}.pt"))

        # --- NaiveConcat ---
        nc = train_naive(h_tr, y_tr, epochs=EPOCHS, seed=fold)
        nc.eval()
        proba_nc = predict_naive(nc, h_te)
        oof_proba["NaiveConcat"][te_idx] = proba_nc
        fold_metrics["NaiveConcat"].append(compute_metrics(df_te["y"].values, proba_nc))
        torch.save(nc.state_dict(), os.path.join(CKPT_DIR, f"NaiveConcat_fold{fold}.pt"))

        # --- LogisticRegression (real, closed-form convex baseline; no epoch count) ---
        X_tr = np.concatenate([h_tr["eeg"].numpy(), h_tr["gait"].numpy()], axis=1)
        X_te = np.concatenate([h_te["eeg"].numpy(), h_te["gait"].numpy()], axis=1)
        lr_clf = LogisticRegression(max_iter=3000).fit(X_tr, y_tr.numpy())
        proba_lr = lr_clf.predict_proba(X_te)[:, 1]
        oof_proba["LogisticRegression"][te_idx] = proba_lr
        fold_metrics["LogisticRegression"].append(compute_metrics(df_te["y"].values, proba_lr))
        import joblib
        joblib.dump(lr_clf, os.path.join(CKPT_DIR, f"LogisticRegression_fold{fold}.joblib"))

        print(f"Fold {fold+1}/5 done (checkpoints saved)", flush=True)

    # ---------------- Aggregate + save metrics ----------------
    summary = {}
    for m in models:
        ms = fold_metrics[m]
        agg = {k: {"mean": float(np.mean([x[k] for x in ms])), "std": float(np.std([x[k] for x in ms]))}
               for k in ms[0]}
        summary[m] = agg
        print(f"\n{m}:")
        for k, v in agg.items():
            print(f"  {k:20s}: {v['mean']:.4f} +/- {v['std']:.4f}")

    # ---------------- Statistical + numerical confirmation vs. proposed ----------------
    PRIMARY = "VKLNet_proposed"
    print("\n" + "=" * 70)
    print(f"STATISTICAL + NUMERICAL CONFIRMATION: {PRIMARY} vs. every baseline")
    print("=" * 70)
    sig_results = {}
    beats_numerically = 0
    beats_significantly = 0
    for m in models:
        if m == PRIMARY:
            continue
        res = compare_models(df["y"].values, oof_proba[PRIMARY], oof_proba[m],
                              name_proposed=PRIMARY, name_baseline=m)
        sig_results[m] = res
        fold_wins = sum(1 for a, b in zip(fold_metrics[PRIMARY], fold_metrics[m]) if a["auc"] > b["auc"])
        numeric_win = res["auc_proposed"] > res["auc_baseline"]
        sig_win = numeric_win and res["delong_p_value"] < 0.05
        beats_numerically += int(numeric_win)
        beats_significantly += int(sig_win)
        print(f"\nvs. {m}: AUC {res['auc_proposed']:.4f} vs {res['auc_baseline']:.4f} "
              f"({'WIN' if numeric_win else 'loss'} numerically), "
              f"DeLong p={res['delong_p_value']:.4f} "
              f"({'SIGNIFICANT' if res['delong_p_value']<0.05 else 'not significant'}), "
              f"wins {fold_wins}/5 folds")

    n_baselines = len(models) - 1
    print(f"\n{PRIMARY} numerically beats {beats_numerically}/{n_baselines} baselines "
          f"(AUC higher, regardless of significance)")
    print(f"{PRIMARY} SIGNIFICANTLY beats {beats_significantly}/{n_baselines} baselines (p<0.05 AND higher AUC)")
    checkpoint_worthy = beats_numerically >= 3
    print(f"\n{'CHECKPOINT CRITERION MET' if checkpoint_worthy else 'checkpoint criterion NOT met'} "
          f"(numerically beats >=3 of {n_baselines} baselines)")

    # ---------------- Plots ----------------
    colors = {"VKLNet_proposed": "#2E7D32", "CrossAttn": "#1565C0", "NaiveConcat": "#6A1B9A",
              "LogisticRegression": "#EF6C00"}

    # per-model ROC + confusion matrix
    for m in models:
        fpr, tpr, _ = roc_curve(df["y"].values, oof_proba[m])
        auc_val = roc_auc_score(df["y"].values, oof_proba[m])
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(fpr, tpr, color=colors.get(m, "black"), lw=2, label=f"AUC={auc_val:.4f}")
        axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
        axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate")
        axes[0].set_title(f"{m} -- ROC (pooled OOF, real data)")
        axes[0].legend(loc="lower right")

        pred = (oof_proba[m] >= 0.5).astype(int)
        cm = confusion_matrix(df["y"].values, pred, labels=[0, 1])
        im = axes[1].imshow(cm, cmap="Blues")
        axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(["no-FOG", "FOG"])
        axes[1].set_yticks([0, 1]); axes[1].set_yticklabels(["no-FOG", "FOG"])
        axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("Actual")
        axes[1].set_title(f"{m} -- Confusion Matrix (pooled OOF)")
        for i in range(2):
            for j in range(2):
                axes[1].text(j, i, str(cm[i, j]), ha="center", va="center",
                             color="white" if cm[i, j] > cm.max() / 2 else "black")
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, f"{m}_roc_confusion.png"), dpi=150)
        plt.close(fig)

    # combined comparison bar chart (AUC with error bars)
    fig, ax = plt.subplots(figsize=(8, 5))
    means = [summary[m]["auc"]["mean"] for m in models]
    stds = [summary[m]["auc"]["std"] for m in models]
    bars = ax.bar(models, means, yerr=stds, capsize=5,
                  color=[colors.get(m, "gray") for m in models])
    ax.set_ylabel("AUC (5-fold mean +/- std)")
    ax.set_title(f"Real 5-fold AUC comparison, {EPOCHS} epochs, nonlinear-augmented features\n"
                 f"({df['subject'].nunique()} real subjects, {len(df)} real windows, Mendeley FOG dataset)")
    ax.set_ylim(0.7, 0.95)
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, mean + 0.01, f"{mean:.4f}", ha="center")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "combined_auc_comparison.png"), dpi=150)
    plt.close(fig)

    print(f"\nPlots saved to {PLOT_DIR}")

    # ---------------- Save everything ----------------
    out = {
        "epochs": EPOCHS, "n_windows": len(df), "n_subjects": int(df["subject"].nunique()),
        "fog_prevalence": float(df["y"].mean()),
        "summary_metrics": summary,
        "significance_vs_proposed": sig_results,
        "beats_numerically": beats_numerically, "beats_significantly": beats_significantly,
        "n_baselines": n_baselines, "checkpoint_criterion_met": checkpoint_worthy,
    }
    with open(os.path.join(RESULTS_DIR, "final_results_summary.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)
    for m in models:
        np.save(os.path.join(RESULTS_DIR, f"{m}_oof_proba.npy"), oof_proba[m])
    print(f"\nAll results, checkpoints, and plots saved under {RESULTS_DIR}")
