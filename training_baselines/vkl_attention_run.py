"""
User-requested: integrate custom attention into the proposed model (VKLNet)
and test on the same real dataset (coarse 10-dim mean-field features -- the
best-performing feature set found this session, AUC 0.8665 without attention).
"""
import sys, os
import numpy as np
import torch
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(__file__))
from vector_kuramoto import VKLNet
from kuranet_fog_run import build_dataset, fit_normalizer, to_tensors, compute_metrics
from stats_tests import compare_models

EPOCHS = 50


def train_vkl(h_tr, y_tr, use_attention, epochs=EPOCHS, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    model = VKLNet({"eeg": 5, "gait": 5}, d=8, n_steps=40, dt=0.05,
                    use_salience_gate=False, use_attention=use_attention)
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
    print("Loading real dataset (cached)...")
    df = build_dataset()
    print(f"Total real windows: {len(df)}, subjects: {df['subject'].nunique()}\n")

    groups = df["subject"].values
    gkf = GroupKFold(n_splits=5)

    models = ["VKLNet_with_attention", "VKLNet_no_attention_ref"]
    oof_proba = {m: np.zeros(len(df)) for m in models}
    fold_metrics = {m: [] for m in models}

    for fold, (tr_idx, te_idx) in enumerate(gkf.split(df, groups=groups, y=df["y"])):
        df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
        mu, sd = fit_normalizer(df_tr)
        h_tr, phase_tr, y_tr = to_tensors(df_tr, mu, sd)
        h_te, phase_te, y_te = to_tensors(df_te, mu, sd)

        m_attn = train_vkl(h_tr, y_tr, use_attention=True, seed=fold)
        m_attn.eval()
        with torch.no_grad():
            logit, aux = m_attn(h_te, coupling_mode="learned")
            proba = torch.sigmoid(logit).numpy()
        oof_proba["VKLNet_with_attention"][te_idx] = proba
        fold_metrics["VKLNet_with_attention"].append(compute_metrics(df_te["y"].values, proba))

        m_noattn = train_vkl(h_tr, y_tr, use_attention=False, seed=fold)
        m_noattn.eval()
        with torch.no_grad():
            logit2, aux2 = m_noattn(h_te, coupling_mode="learned")
            proba2 = torch.sigmoid(logit2).numpy()
        oof_proba["VKLNet_no_attention_ref"][te_idx] = proba2
        fold_metrics["VKLNet_no_attention_ref"].append(compute_metrics(df_te["y"].values, proba2))

        print(f"Fold {fold+1}/5 done (test subjects: {sorted(df_te['subject'].unique())})", flush=True)

    print("\n" + "=" * 70)
    print(f"REAL 5-FOLD RESULTS ({EPOCHS} epochs) -- VKLNet with vs without custom attention")
    print("=" * 70)
    for m in models:
        ms = fold_metrics[m]
        agg = {k: (np.mean([x[k] for x in ms]), np.std([x[k] for x in ms])) for k in ms[0]}
        print(f"\n{m}:")
        for k, (mean, std) in agg.items():
            print(f"  {k:20s}: {mean:.4f} +/- {std:.4f}")

    print("\n" + "=" * 70)
    print("Significance: VKLNet_with_attention vs. VKLNet_no_attention_ref")
    print("=" * 70)
    res = compare_models(df["y"].values, oof_proba["VKLNet_with_attention"], oof_proba["VKLNet_no_attention_ref"],
                          name_proposed="VKLNet_with_attention", name_baseline="VKLNet_no_attention_ref")
    for k, v in res.items():
        print(f"  {k}: {v}")
    fold_wins = sum(1 for a, b in zip(fold_metrics["VKLNet_with_attention"], fold_metrics["VKLNet_no_attention_ref"])
                    if a["auc"] > b["auc"])
    print(f"\nVKLNet_with_attention wins {fold_wins}/5 folds on AUC")

    print(f"\nReference: CrossAttn(50ep)=0.8684, VKLNet_no_gate(50ep, this session's best)=0.8665, "
          f"LogisticRegression=0.8560")

    import json
    with open("vkl_attention_results.json", "w") as f:
        json.dump({"fold_metrics": fold_metrics, "significance": res, "fold_wins_attn": fold_wins},
                   f, indent=2, default=str)
    print("\nSaved to vkl_attention_results.json")
