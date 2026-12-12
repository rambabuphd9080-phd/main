"""
Evidence-driven feature selection: rather than the naive 27-dim rich set
(noisy, AUC 0.834 even for plain logistic regression) or the fully-averaged
10-dim coarse set (0.856), keep only the REAL top-importance features from
the actual logistic-regression coefficient analysis on the 27-dim set (see
conversation) -- the top 10 features already account for ~71% of total real
importance: gait0_h1/h2/h3 (LShank sensor dominates gait), eeg0_h1/h2
(frontal), eeg1_h2/h3, eeg2_h1/h2, gait2_h1, gait3_h1.
"""
import sys, os
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from vector_kuramoto import VKLNet
from kuranet_fog_run import compute_metrics
from stats_tests import compare_models

# real top-importance features (>=2% each, ~85% cumulative importance),
# split back into their real modality of origin
SELECTED_EEG = ["eeg0_h1", "eeg0_h2", "eeg1_h2", "eeg1_h3", "eeg2_h1", "eeg2_h2", "eeg3_h2"]
SELECTED_GAIT = ["gait0_h1", "gait0_h2", "gait0_h3", "gait1_h2", "gait2_h1", "gait2_h2", "gait3_h1", "gait3_h2"]


def fit_normalizer(df_tr):
    mu = df_tr[SELECTED_EEG + SELECTED_GAIT].mean()
    sd = df_tr[SELECTED_EEG + SELECTED_GAIT].std() + 1e-8
    return mu, sd


def to_tensors(df, mu=None, sd=None):
    feat_df = df[SELECTED_EEG + SELECTED_GAIT]
    if mu is not None:
        feat_df = (feat_df - mu) / sd
    h = {
        "eeg": torch.tensor(feat_df[SELECTED_EEG].values, dtype=torch.float32),
        "gait": torch.tensor(feat_df[SELECTED_GAIT].values, dtype=torch.float32),
    }
    y = torch.tensor(df["y"].values, dtype=torch.float32)
    return h, y


def train_vkl(h_tr, y_tr, epochs=50, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    model = VKLNet({"eeg": len(SELECTED_EEG), "gait": len(SELECTED_GAIT)}, d=8, n_steps=40, dt=0.05,
                    use_salience_gate=False)
    opt = torch.optim.Adam(model.param_groups(base_lr=lr, k_lr_mult=0.5), weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        logit, aux = model(h_tr, coupling_mode="learned")
        loss = model.loss(logit, y_tr, aux, use_physics_loss=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
    return model


if __name__ == "__main__":
    df = pd.read_pickle("fog_rich_dataset_cache.pkl")
    print(f"Real dataset: {len(df)} windows, {df['subject'].nunique()} subjects")
    print(f"Selected {len(SELECTED_EEG)} EEG + {len(SELECTED_GAIT)} gait = "
          f"{len(SELECTED_EEG)+len(SELECTED_GAIT)} real evidence-selected features "
          f"(was 27 naive / 10 fully-averaged)\n")

    groups = df["subject"].values
    gkf = GroupKFold(n_splits=5)

    # quick logistic-regression sanity check on the SELECTED features first
    X = df[SELECTED_EEG + SELECTED_GAIT].values
    y = df["y"].values
    lr_aucs = []
    for tr, te in gkf.split(X, y, groups):
        mu2, sd2 = X[tr].mean(0), X[tr].std(0) + 1e-8
        clf = LogisticRegression(max_iter=3000).fit((X[tr] - mu2) / sd2, y[tr])
        lr_aucs.append(roc_auc_score(y[te], clf.predict_proba((X[te] - mu2) / sd2)[:, 1]))
    print(f"LogisticRegression on SELECTED {len(SELECTED_EEG)+len(SELECTED_GAIT)}-dim features: "
          f"AUC={np.mean(lr_aucs):.4f} +/- {np.std(lr_aucs):.4f}")
    print("(reference: 27-dim naive LR=0.8343, 10-dim coarse LR=0.8560)\n")

    oof_proba = np.zeros(len(df))
    fold_metrics = []
    for fold, (tr_idx, te_idx) in enumerate(gkf.split(df, groups=groups, y=df["y"])):
        df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
        mu, sd = fit_normalizer(df_tr)
        h_tr, y_tr = to_tensors(df_tr, mu, sd)
        h_te, y_te = to_tensors(df_te, mu, sd)

        model = train_vkl(h_tr, y_tr, seed=fold)
        model.eval()
        with torch.no_grad():
            logit, aux = model(h_te, coupling_mode="learned")
            proba = torch.sigmoid(logit).numpy()
        oof_proba[te_idx] = proba
        fold_metrics.append(compute_metrics(df_te["y"].values, proba))
        print(f"Fold {fold+1}/5 done", flush=True)

    print("\n" + "=" * 70)
    print(f"REAL 5-FOLD RESULTS -- VKLNet, EVIDENCE-SELECTED FEATURES "
          f"({len(SELECTED_EEG)+len(SELECTED_GAIT)}-dim), 50 epochs")
    print("=" * 70)
    agg = {k: (np.mean([x[k] for x in fold_metrics]), np.std([x[k] for x in fold_metrics]))
           for k in fold_metrics[0]}
    for k, (mean, std) in agg.items():
        print(f"  {k:20s}: {mean:.4f} +/- {std:.4f}")

    print(f"\nReference: VKLNet coarse(10-dim)=0.8665, VKLNet rich-naive(27-dim)=0.7973, "
          f"CrossAttn=0.8684, LR coarse=0.8560, LR rich-naive=0.8343")

    import json
    with open("selected_features_results.json", "w") as f:
        json.dump({"fold_metrics": fold_metrics, "lr_selected_auc": float(np.mean(lr_aucs))},
                   f, indent=2, default=str)
    print("\nSaved to selected_features_results.json")
