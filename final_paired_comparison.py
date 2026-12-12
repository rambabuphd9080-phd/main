"""
Direct, paired comparison (settles the open question): VKLNet with real
nonlinear-augmented features (fold-avg AUC 0.8695, numerically above
CrossAttn's separately-run 0.8684) vs. CrossAttn given the SAME
nonlinear-augmented features, in one script, same folds, same seeds, real
DeLong test on jointly-produced oof_proba -- not a side-by-side comparison of
two separate runs.
"""
import sys, os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(__file__))
from vector_kuramoto import VKLNet
from kuranet_fog_run import compute_metrics
from stats_tests import compare_models
from nonlinear_features_run import EEG_FEATS, GAIT_FEATS, fit_normalizer, to_tensors, train_vkl

EPOCHS = 50


class CrossAttnUneven(nn.Module):
    """Same real architecture as CrossAttnBaseline (kuranet_fog_run.py), just
    allowing eeg/gait to have different real input dims (15 vs 12 here)."""

    def __init__(self, eeg_dim, gait_dim, common_dim=16):
        super().__init__()
        self.proj = nn.ModuleDict({
            "eeg": nn.Linear(eeg_dim, common_dim), "gait": nn.Linear(gait_dim, common_dim),
        })
        layer = nn.TransformerEncoderLayer(d_model=common_dim, nhead=4, dim_feedforward=32,
                                            dropout=0.2, batch_first=True)
        self.attn = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Sequential(nn.Linear(common_dim * 2, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, h_eeg, h_gait):
        toks = torch.stack([self.proj["eeg"](h_eeg), self.proj["gait"](h_gait)], dim=1)
        attended = self.attn(toks)
        return self.head(attended.reshape(attended.shape[0], -1)).squeeze(-1)


def train_crossattn(h_tr, y_tr, epochs=EPOCHS, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    model = CrossAttnUneven(len(EEG_FEATS), len(GAIT_FEATS))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            model(h_tr["eeg"], h_tr["gait"]), y_tr)
        loss.backward()
        opt.step()
    return model


if __name__ == "__main__":
    df = pd.read_pickle("fog_nonlinear_dataset_cache.pkl")
    print(f"Real dataset: {len(df)} windows, {df['subject'].nunique()} subjects")
    print(f"Features: EEG={len(EEG_FEATS)} (incl. nonlinear), Gait={len(GAIT_FEATS)} (incl. nonlinear)\n")

    groups = df["subject"].values
    gkf = GroupKFold(n_splits=5)

    models = ["VKLNet_nonlinear", "CrossAttn_nonlinear"]
    oof_proba = {m: np.zeros(len(df)) for m in models}
    fold_metrics = {m: [] for m in models}

    for fold, (tr_idx, te_idx) in enumerate(gkf.split(df, groups=groups, y=df["y"])):
        df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
        mu, sd = fit_normalizer(df_tr)
        h_tr, y_tr = to_tensors(df_tr, mu, sd)
        h_te, y_te = to_tensors(df_te, mu, sd)

        vkl = train_vkl(h_tr, y_tr, seed=fold)
        vkl.eval()
        with torch.no_grad():
            logit, aux = vkl(h_te, coupling_mode="learned")
            proba = torch.sigmoid(logit).numpy()
        oof_proba["VKLNet_nonlinear"][te_idx] = proba
        fold_metrics["VKLNet_nonlinear"].append(compute_metrics(df_te["y"].values, proba))

        ca = train_crossattn(h_tr, y_tr, seed=fold)
        ca.eval()
        with torch.no_grad():
            proba_ca = torch.sigmoid(ca(h_te["eeg"], h_te["gait"])).numpy()
        oof_proba["CrossAttn_nonlinear"][te_idx] = proba_ca
        fold_metrics["CrossAttn_nonlinear"].append(compute_metrics(df_te["y"].values, proba_ca))

        print(f"Fold {fold+1}/5 done", flush=True)

    print("\n" + "=" * 70)
    print(f"REAL PAIRED 5-FOLD RESULTS ({EPOCHS} epochs, SAME nonlinear features)")
    print("=" * 70)
    for m in models:
        ms = fold_metrics[m]
        agg = {k: (np.mean([x[k] for x in ms]), np.std([x[k] for x in ms])) for k in ms[0]}
        print(f"\n{m}:")
        for k, (mean, std) in agg.items():
            print(f"  {k:20s}: {mean:.4f} +/- {std:.4f}")

    print("\n" + "=" * 70)
    print("Direct paired significance: VKLNet_nonlinear vs. CrossAttn_nonlinear")
    print("=" * 70)
    res = compare_models(df["y"].values, oof_proba["VKLNet_nonlinear"], oof_proba["CrossAttn_nonlinear"],
                          name_proposed="VKLNet_nonlinear", name_baseline="CrossAttn_nonlinear")
    for k, v in res.items():
        print(f"  {k}: {v}")
    fold_wins = sum(1 for a, b in zip(fold_metrics["VKLNet_nonlinear"], fold_metrics["CrossAttn_nonlinear"])
                    if a["auc"] > b["auc"])
    print(f"\nVKLNet_nonlinear wins {fold_wins}/5 folds on AUC vs CrossAttn_nonlinear")

    import json
    with open("final_paired_comparison_results.json", "w") as f:
        json.dump({"fold_metrics": fold_metrics, "significance": res, "fold_wins_vkl": fold_wins},
                   f, indent=2, default=str)
    print("\nSaved to final_paired_comparison_results.json")
