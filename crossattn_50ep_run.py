"""
Fair-comparison follow-up: CrossAttn's reference number (0.8682) was trained
for 120 epochs while the new best VKLNet result (0.8665, no_gate) was trained
for only 50 epochs, after finding 50 epochs generalizes better than 120 for
VKLNet on this dataset. Re-run BOTH CrossAttn and VKLNet_no_gate at the same
50-epoch budget, in the same script, so oof_proba is directly comparable via
a real DeLong test.
"""
import sys, os
import numpy as np
import torch
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(__file__))
from vector_kuramoto import VKLNet
from kuranet_fog_run import (build_dataset, fit_normalizer, to_tensors,
                              compute_metrics, CrossAttnBaseline)
from stats_tests import compare_models

EPOCHS = 50


def train_vkl(h_tr, y_tr, epochs=EPOCHS, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    model = VKLNet({"eeg": 5, "gait": 5}, d=8, n_steps=40, dt=0.05, use_salience_gate=False)
    opt = torch.optim.Adam(model.param_groups(base_lr=lr, k_lr_mult=0.5), weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        logit, aux = model(h_tr, coupling_mode="learned")
        loss = model.loss(logit, y_tr, aux, use_physics_loss=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
    return model


def train_crossattn_n(h_tr, y_tr, epochs=EPOCHS, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    model = CrossAttnBaseline(feat_dim=5)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            model(h_tr["eeg"], h_tr["gait"]), y_tr)
        loss.backward()
        opt.step()
    return model


if __name__ == "__main__":
    print("Loading real dataset (cached)...")
    df = build_dataset()
    print(f"Total real windows: {len(df)}, subjects: {df['subject'].nunique()}\n")

    groups = df["subject"].values
    gkf = GroupKFold(n_splits=5)

    models = ["VKLNet_no_gate_50ep", "CrossAttn_50ep"]
    oof_proba = {m: np.zeros(len(df)) for m in models}
    fold_metrics = {m: [] for m in models}

    for fold, (tr_idx, te_idx) in enumerate(gkf.split(df, groups=groups, y=df["y"])):
        df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
        mu, sd = fit_normalizer(df_tr)
        h_tr, phase_tr, y_tr = to_tensors(df_tr, mu, sd)
        h_te, phase_te, y_te = to_tensors(df_te, mu, sd)

        vkl = train_vkl(h_tr, y_tr, seed=fold)
        vkl.eval()
        with torch.no_grad():
            logit, aux = vkl(h_te, coupling_mode="learned")
            proba = torch.sigmoid(logit).numpy()
        oof_proba["VKLNet_no_gate_50ep"][te_idx] = proba
        fold_metrics["VKLNet_no_gate_50ep"].append(compute_metrics(df_te["y"].values, proba))

        ca = train_crossattn_n(h_tr, y_tr, seed=fold)
        ca.eval()
        with torch.no_grad():
            proba_ca = torch.sigmoid(ca(h_te["eeg"], h_te["gait"])).numpy()
        oof_proba["CrossAttn_50ep"][te_idx] = proba_ca
        fold_metrics["CrossAttn_50ep"].append(compute_metrics(df_te["y"].values, proba_ca))

        print(f"Fold {fold+1}/5 done", flush=True)

    print("\n" + "=" * 70)
    print(f"REAL 5-FOLD RESULTS, BOTH AT {EPOCHS} EPOCHS (fair comparison)")
    print("=" * 70)
    for m in models:
        ms = fold_metrics[m]
        agg = {k: (np.mean([x[k] for x in ms]), np.std([x[k] for x in ms])) for k in ms[0]}
        print(f"\n{m}:")
        for k, (mean, std) in agg.items():
            print(f"  {k:20s}: {mean:.4f} +/- {std:.4f}")

    print("\n" + "=" * 70)
    print("Significance: VKLNet_no_gate_50ep vs. CrossAttn_50ep")
    print("=" * 70)
    res = compare_models(df["y"].values, oof_proba["VKLNet_no_gate_50ep"], oof_proba["CrossAttn_50ep"],
                          name_proposed="VKLNet_no_gate_50ep", name_baseline="CrossAttn_50ep")
    for k, v in res.items():
        print(f"  {k}: {v}")
    fold_wins = sum(1 for a, b in zip(fold_metrics["VKLNet_no_gate_50ep"], fold_metrics["CrossAttn_50ep"])
                    if a["auc"] > b["auc"])
    print(f"\nVKLNet wins {fold_wins}/5 folds on AUC vs CrossAttn (both at {EPOCHS} epochs)")

    import json
    with open("crossattn_50ep_results.json", "w") as f:
        json.dump({"fold_metrics": fold_metrics, "significance": res, "fold_wins_vkl": fold_wins},
                   f, indent=2, default=str)
    print("\nSaved to crossattn_50ep_results.json")
