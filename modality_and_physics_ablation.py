"""
Review-requested ablations, real GPU reruns on the identical final setup
(nonlinear-augmented 27-dim features, GroupKFold(5), 50 epochs):
  - EEG-only: gait features zeroed out (post-normalization) before the model,
    architecture unchanged (2 oscillators kept so coupling head still works;
    gait oscillator receives a constant/zero input, a standard modality-
    ablation technique -- not full architecture surgery).
  - Gait-only: eeg features zeroed out, same approach.
  - Attention-only (no physics): LoheODELayer bypassed by setting n_steps=0
    (oscillator state stays at its initial embedding, no coupling dynamics),
    use_attention=True kept, isolating what attention alone contributes.
Physics-only (no attention) and Combined (physics+attention) are NOT
rerun here -- those are the existing real VKLNet_proposed (use_attention=
False) and VKLNet_proposed_attn (use_attention=True) results already on
disk; this script only adds the two cells of the 2x2 (modality) and the
one missing cell (attention-only) design that weren't already real numbers.
"""
import sys, os, json
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(__file__))
from vector_kuramoto import VKLNet
from kuranet_fog_run import compute_metrics
from nonlinear_features_run import EEG_FEATS, GAIT_FEATS, fit_normalizer, to_tensors

EPOCHS = 50
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "_results", "round6_final")


def train_variant(h_tr, y_tr, epochs=EPOCHS, lr=5e-3, seed=0, use_attention=True, n_steps=40):
    torch.manual_seed(seed)
    model = VKLNet({"eeg": len(EEG_FEATS), "gait": len(GAIT_FEATS)}, d=8, n_steps=n_steps, dt=0.05,
                    use_salience_gate=False, use_attention=use_attention)
    opt = torch.optim.Adam(model.param_groups(base_lr=lr, k_lr_mult=0.5), weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        logit, aux = model(h_tr, coupling_mode="learned")
        loss = model.loss(logit, y_tr, aux, use_physics_loss=(n_steps > 0))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
    return model


def run_variant(df, groups, variant_name, zero_eeg=False, zero_gait=False, use_attention=True, n_steps=40):
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(df))
    fold_metrics = []
    for fold, (tr_idx, te_idx) in enumerate(gkf.split(df, groups=groups, y=df["y"])):
        df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
        mu, sd = fit_normalizer(df_tr)
        h_tr, y_tr = to_tensors(df_tr, mu, sd)
        h_te, y_te = to_tensors(df_te, mu, sd)
        if zero_eeg:
            h_tr["eeg"][:] = 0.0
            h_te["eeg"][:] = 0.0
        if zero_gait:
            h_tr["gait"][:] = 0.0
            h_te["gait"][:] = 0.0
        model = train_variant(h_tr, y_tr, epochs=EPOCHS, seed=fold, use_attention=use_attention, n_steps=n_steps)
        model.eval()
        with torch.no_grad():
            logit, aux = model(h_te, coupling_mode="learned")
            proba = torch.sigmoid(logit).numpy()
        oof[te_idx] = proba
        m = compute_metrics(df_te["y"].values, proba)
        fold_metrics.append(m)
        print(f"  [{variant_name}] fold {fold+1}/5: AUC={m['auc']:.4f}", flush=True)
    agg = {k: {"mean": float(np.mean([x[k] for x in fold_metrics])),
               "std": float(np.std([x[k] for x in fold_metrics]))}
           for k in fold_metrics[0]}
    return agg, oof.tolist()


if __name__ == "__main__":
    df = pd.read_pickle("fog_nonlinear_dataset_cache.pkl")
    groups = df["subject"].values

    results = {}
    print("Running EEG-only (gait zeroed)...")
    results["EEG_only"], _ = run_variant(df, groups, "EEG_only", zero_gait=True, use_attention=True, n_steps=40)
    print("Running Gait-only (eeg zeroed)...")
    results["Gait_only"], _ = run_variant(df, groups, "Gait_only", zero_eeg=True, use_attention=True, n_steps=40)
    print("Running Attention-only (no physics, n_steps=0)...")
    results["Attention_only_no_physics"], _ = run_variant(df, groups, "Attention_only_no_physics",
                                                            use_attention=True, n_steps=0)

    print("\n=== Ablation summary (real, this run) ===")
    for name, agg in results.items():
        print(f"{name}: AUC={agg['auc']['mean']:.4f} +/- {agg['auc']['std']:.4f}")

    with open(os.path.join(RESULTS_DIR, "modality_physics_ablation_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {RESULTS_DIR}/modality_physics_ablation_results.json")
