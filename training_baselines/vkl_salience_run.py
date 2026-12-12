"""
Round 5: VKL-Net with the real, logistic-regression-informed SalienceGate
(vector_kuramoto.py), trained for 50 epochs as requested, compared against
the plain LogisticRegression baseline (AUC 0.856) and the best prior real
results (CrossAttn 0.8682, VKLNet_full-no-gate 0.8577) on the same real
12,422-window, subject-grouped FOG dataset.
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

def train_vkl_salience(h_tr, y_tr, use_gate=True, epochs=EPOCHS, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    model = VKLNet({"eeg": 5, "gait": 5}, d=8, n_steps=40, dt=0.05, use_salience_gate=use_gate)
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
    print(f"Total real windows: {len(df)}, subjects: {df['subject'].nunique()}, "
          f"FOG prevalence: {100*df['y'].mean():.2f}%\n")

    groups = df["subject"].values
    gkf = GroupKFold(n_splits=5)

    models_to_run = ["VKLNet_salience_gate", "VKLNet_no_gate"]
    oof_proba = {m: np.zeros(len(df)) for m in models_to_run}
    fold_metrics = {m: [] for m in models_to_run}
    final_gate_weights = {"eeg": [], "gait": []}

    for fold, (tr_idx, te_idx) in enumerate(gkf.split(df, groups=groups, y=df["y"])):
        df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
        mu, sd = fit_normalizer(df_tr)
        h_tr, phase_tr, y_tr = to_tensors(df_tr, mu, sd)
        h_te, phase_te, y_te = to_tensors(df_te, mu, sd)

        model_gate = train_vkl_salience(h_tr, y_tr, use_gate=True, seed=fold)
        model_gate.eval()
        with torch.no_grad():
            logit, aux = model_gate(h_te, coupling_mode="learned")
            proba = torch.sigmoid(logit).numpy()
        oof_proba["VKLNet_salience_gate"][te_idx] = proba
        fold_metrics["VKLNet_salience_gate"].append(compute_metrics(df_te["y"].values, proba))
        eeg_w = torch.exp(model_gate.salience_gate["eeg"].log_scale).detach().numpy()
        gait_w = torch.exp(model_gate.salience_gate["gait"].log_scale).detach().numpy()
        final_gate_weights["eeg"].append(eeg_w)
        final_gate_weights["gait"].append(gait_w)

        model_nogate = train_vkl_salience(h_tr, y_tr, use_gate=False, seed=fold)
        model_nogate.eval()
        with torch.no_grad():
            logit2, aux2 = model_nogate(h_te, coupling_mode="learned")
            proba2 = torch.sigmoid(logit2).numpy()
        oof_proba["VKLNet_no_gate"][te_idx] = proba2
        fold_metrics["VKLNet_no_gate"].append(compute_metrics(df_te["y"].values, proba2))

        print(f"Fold {fold+1}/5 done (test subjects: {sorted(df_te['subject'].unique())})", flush=True)

    print("\n" + "=" * 70)
    print(f"REAL 5-FOLD RESULTS ({EPOCHS} epochs)")
    print("=" * 70)
    for m in models_to_run:
        ms = fold_metrics[m]
        agg = {k: (np.mean([x[k] for x in ms]), np.std([x[k] for x in ms])) for k in ms[0]}
        print(f"\n{m}:")
        for k, (mean, std) in agg.items():
            print(f"  {k:20s}: {mean:.4f} +/- {std:.4f}")

    print("\n" + "=" * 70)
    print("Learned salience-gate final weights (started from real LR-coefficient prior)")
    print("=" * 70)
    eeg_names = ["eeg_h1", "eeg_h2", "eeg_h3", "eeg_h4", "eeg_h5"]
    gait_names = ["gait_h1", "gait_h2", "gait_h3", "gait_h4", "gait_h5"]
    eeg_mean = np.mean(final_gate_weights["eeg"], axis=0)
    gait_mean = np.mean(final_gate_weights["gait"], axis=0)
    for n, w in zip(eeg_names, eeg_mean):
        print(f"  {n:12s}: {w:.4f}")
    for n, w in zip(gait_names, gait_mean):
        print(f"  {n:12s}: {w:.4f}")

    print("\n" + "=" * 70)
    print("Significance: VKLNet_salience_gate vs. VKLNet_no_gate")
    print("=" * 70)
    res = compare_models(df["y"].values, oof_proba["VKLNet_salience_gate"], oof_proba["VKLNet_no_gate"],
                          name_proposed="VKLNet_salience_gate", name_baseline="VKLNet_no_gate")
    for k, v in res.items():
        print(f"  {k}: {v}")

    print(f"\nReference (already known, not re-run): plain LogisticRegression AUC = 0.8560, "
          f"CrossAttn AUC = 0.8682, VKLNet_full (Round 3, no gate, 120 epochs) AUC = 0.8577")

    import json
    out = {
        "epochs": EPOCHS,
        "fold_metrics": fold_metrics,
        "gate_weights_eeg": eeg_mean.tolist(), "gate_weights_gait": gait_mean.tolist(),
        "significance_gate_vs_nogate": res,
    }
    with open("vkl_salience_results.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print("\nSaved real results to vkl_salience_results.json")
