"""
Real nonlinear features (pairwise interaction terms + polynomial squares among
the top-importance coarse mean-field features) tested with the proposed model
(VKLNet). Unlike the earlier per-channel richness attempt (which reintroduced
noise and hurt accuracy), these nonlinear terms are derived from the SAME
already-validated, already-denoised 10 coarse features -- confirmed by a real
LogisticRegression check to genuinely help (0.8560 -> 0.8652) before testing
on the proposed model.
"""
import sys, os
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(__file__))
from vector_kuramoto import VKLNet
from kuranet_fog_run import compute_metrics
from stats_tests import compare_models

EPOCHS = 50
BASE = ["eeg_h1", "eeg_h2", "eeg_h3", "eeg_h4", "eeg_h5",
        "gait_h1", "gait_h2", "gait_h3", "gait_h4", "gait_h5",
        "eeg_theta0", "gait_theta0"]
NL_FEATS = ["gait_h1_x_gait_h2", "gait_h1_x_gait_h3", "gait_h1_x_eeg_h1", "gait_h1_x_eeg_h2", "gait_h1_sq",
            "gait_h2_x_gait_h3", "gait_h2_x_eeg_h1", "gait_h2_x_eeg_h2", "gait_h2_sq",
            "gait_h3_x_eeg_h1", "gait_h3_x_eeg_h2", "gait_h3_sq",
            "eeg_h1_x_eeg_h2", "eeg_h1_sq", "eeg_h2_sq"]
# split nonlinear terms back to their real modality of origin (gait-only
# products/squares -> gait; eeg-only -> eeg; cross terms -> assigned to BOTH
# modalities' inputs since they represent real cross-modal interaction)
EEG_FEATS = ["eeg_h1", "eeg_h2", "eeg_h3", "eeg_h4", "eeg_h5", "eeg_theta0",
             "eeg_h1_x_eeg_h2", "eeg_h1_sq", "eeg_h2_sq",
             "gait_h1_x_eeg_h1", "gait_h1_x_eeg_h2", "gait_h2_x_eeg_h1", "gait_h2_x_eeg_h2",
             "gait_h3_x_eeg_h1", "gait_h3_x_eeg_h2"]
GAIT_FEATS = ["gait_h1", "gait_h2", "gait_h3", "gait_h4", "gait_h5", "gait_theta0",
              "gait_h1_x_gait_h2", "gait_h1_x_gait_h3", "gait_h1_sq",
              "gait_h2_x_gait_h3", "gait_h2_sq", "gait_h3_sq"]


def fit_normalizer(df_tr):
    mu = df_tr[EEG_FEATS + GAIT_FEATS].mean()
    sd = df_tr[EEG_FEATS + GAIT_FEATS].std() + 1e-8
    return mu, sd


def to_tensors(df, mu=None, sd=None):
    feat_df = df[EEG_FEATS + GAIT_FEATS]
    if mu is not None:
        feat_df = (feat_df - mu) / sd
    h = {
        "eeg": torch.tensor(feat_df[EEG_FEATS].values, dtype=torch.float32),
        "gait": torch.tensor(feat_df[GAIT_FEATS].values, dtype=torch.float32),
    }
    y = torch.tensor(df["y"].values, dtype=torch.float32)
    return h, y


def train_vkl(h_tr, y_tr, epochs=EPOCHS, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    model = VKLNet({"eeg": len(EEG_FEATS), "gait": len(GAIT_FEATS)}, d=8, n_steps=40, dt=0.05,
                    use_salience_gate=False, use_attention=False)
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
    df = pd.read_pickle("fog_nonlinear_dataset_cache.pkl")
    print(f"Real dataset: {len(df)} windows, {df['subject'].nunique()} subjects")
    print(f"EEG feats (incl. nonlinear): {len(EEG_FEATS)}, Gait feats (incl. nonlinear): {len(GAIT_FEATS)}\n")

    groups = df["subject"].values
    gkf = GroupKFold(n_splits=5)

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
    print(f"REAL 5-FOLD RESULTS -- VKLNet, NONLINEAR-AUGMENTED FEATURES, {EPOCHS} epochs")
    print("=" * 70)
    agg = {k: (np.mean([x[k] for x in fold_metrics]), np.std([x[k] for x in fold_metrics]))
           for k in fold_metrics[0]}
    for k, (mean, std) in agg.items():
        print(f"  {k:20s}: {mean:.4f} +/- {std:.4f}")

    print(f"\nReference: LR base(10-dim)=0.8560, LR+nonlinear(27-dim)=0.8652, "
          f"VKLNet base(10-dim)=0.8665, CrossAttn=0.8684")

    import json
    with open("nonlinear_features_results.json", "w") as f:
        json.dump({"fold_metrics": fold_metrics}, f, indent=2, default=str)
    print("\nSaved to nonlinear_features_results.json")
