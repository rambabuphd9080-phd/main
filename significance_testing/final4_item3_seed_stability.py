"""Item 3: real random-seed stability check for VKLNet_proposed_attn.
Original run used torch.manual_seed(fold) i.e. seeds 0-4 per fold.
Rerun with two more real seed offsets (+1000, +2000) -> seeds 1000-1004, 2000-2004."""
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

def train_vkl_attn(h_tr, y_tr, epochs=EPOCHS, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    model = VKLNet({"eeg": len(EEG_FEATS), "gait": len(GAIT_FEATS)}, d=8, n_steps=40, dt=0.05,
                    use_salience_gate=False, use_attention=True)
    opt = torch.optim.Adam(model.param_groups(base_lr=lr, k_lr_mult=0.5), weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        logit, aux = model(h_tr, coupling_mode="learned")
        loss = model.loss(logit, y_tr, aux, use_physics_loss=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
    return model

df = pd.read_pickle(os.path.join(os.path.dirname(__file__), "fog_nonlinear_dataset_cache.pkl"))
groups = df["subject"].values
gkf = GroupKFold(n_splits=5)

results = {}
for seed_offset in [0, 1000, 2000]:
    fold_aucs = []
    for fold, (tr_idx, te_idx) in enumerate(gkf.split(df, groups=groups, y=df["y"])):
        df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
        mu, sd = fit_normalizer(df_tr)
        h_tr, y_tr = to_tensors(df_tr, mu, sd)
        h_te, y_te = to_tensors(df_te, mu, sd)
        vkl = train_vkl_attn(h_tr, y_tr, epochs=EPOCHS, seed=fold + seed_offset)
        vkl.eval()
        with torch.no_grad():
            logit, aux = vkl(h_te, coupling_mode="learned")
            proba = torch.sigmoid(logit).numpy()
        m = compute_metrics(df_te["y"].values, proba)
        fold_aucs.append(m["auc"])
        print(f"seed_offset={seed_offset} fold={fold} auc={m['auc']:.4f}", flush=True)
    results[f"seed_offset_{seed_offset}"] = {
        "seeds_used": [fold + seed_offset for fold in range(5)],
        "fold_aucs": fold_aucs,
        "auc_mean": float(np.mean(fold_aucs)),
        "auc_std": float(np.std(fold_aucs)),
    }

all_means = [results[k]["auc_mean"] for k in results]
out = {
    "note": "seed_offset_0 reproduces the original headline run (seeds 0-4); offsets +1000/+2000 are 2 new independent reruns.",
    "per_run": results,
    "across_runs_mean": float(np.mean(all_means)),
    "across_runs_std": float(np.std(all_means)),
}
with open(os.path.join(RESULTS_DIR, "seed_stability_results.json"), "w") as f:
    json.dump(out, f, indent=2)
print("\nAcross-run mean/std:", out["across_runs_mean"], out["across_runs_std"])
