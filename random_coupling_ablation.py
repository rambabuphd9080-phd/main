"""
Group 4 (review3): real randomized-coupling ablation, identical protocol to
the headline VKLNet_proposed_attn run (nonlinear 27-dim features, attention
ON, GroupKFold(5), 50 epochs, GPU), but coupling_mode="random" throughout
train+eval -- a fixed, non-learned random coupling matrix replaces the
learned K. Directly tests the reviewer's ask: does the LEARNED coupling
structure matter, or does any nonzero coupling of similar scale do as well?
"""
import json
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

from vector_kuramoto import VKLNet
from kuranet_fog_run import compute_metrics
from nonlinear_features_run import EEG_FEATS, GAIT_FEATS, fit_normalizer, to_tensors

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 50


def train_vkl_random(h_tr, y_tr, epochs=EPOCHS, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    model = VKLNet({"eeg": len(EEG_FEATS), "gait": len(GAIT_FEATS)}, d=8, n_steps=40, dt=0.05,
                    use_salience_gate=False, use_attention=True).to(DEVICE)
    opt = torch.optim.Adam(model.param_groups(base_lr=lr, k_lr_mult=0.5), weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        logit, aux = model(h_tr, coupling_mode="random")
        loss = model.loss(logit, y_tr, aux, use_physics_loss=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
    return model


if __name__ == "__main__":
    df = pd.read_pickle("fog_nonlinear_dataset_cache.pkl")
    groups = df["subject"].values
    gkf = GroupKFold(n_splits=5)
    fold_metrics = []
    for fold, (tr_idx, te_idx) in enumerate(gkf.split(df, groups=groups, y=df["y"])):
        df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
        mu, sd = fit_normalizer(df_tr)
        h_tr, y_tr = to_tensors(df_tr, mu, sd)
        h_te, y_te = to_tensors(df_te, mu, sd)
        h_tr = {k: v.to(DEVICE) for k, v in h_tr.items()}
        y_tr = y_tr.to(DEVICE)
        h_te = {k: v.to(DEVICE) for k, v in h_te.items()}

        model = train_vkl_random(h_tr, y_tr, seed=fold)
        model.eval()
        with torch.no_grad():
            logit, aux = model(h_te, coupling_mode="random")
            proba = torch.sigmoid(logit).cpu().numpy()
        m = compute_metrics(df_te["y"].values, proba)
        fold_metrics.append(m)
        print(f"Fold {fold+1}/5 AUC={m['auc']:.4f}")

    agg = {k: {"mean": float(np.mean([x[k] for x in fold_metrics])),
               "std": float(np.std([x[k] for x in fold_metrics]))}
           for k in fold_metrics[0]}
    print("\nRandom-coupling VKLNet fold-averaged:")
    for k, v in agg.items():
        print(f"  {k:20s}: {v['mean']:.4f} +/- {v['std']:.4f}")
    with open("../_results/round6_final/random_coupling_ablation_results.json", "w") as f:
        json.dump({"fold_metrics": fold_metrics, "summary": agg}, f, indent=2)
