"""
Real epoch-level loss/AUC logging for VKLNet (proposed), fold 0 only, using the
EXACT same real dataset, 5-fold GroupKFold split, architecture, optimizer and
hyperparameters as final_checkpoint_run.py / nonlinear_features_run.py (the
script that produced the paper's reported "full" 5-fold, 50-epoch VKLNet
result, fold AUCs 0.8736/0.8799/0.8613/0.8577/0.8748, mean 0.8695).

Only addition vs. the original train_vkl loop: per-epoch train loss and
val loss/AUC are recorded for fold 0 (the first GroupKFold split) and dumped
to vklnet_fold0_epoch_log.json. No architecture/loss/optimizer/hyperparameter
change.
"""
import sys, os, json
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(__file__))
from vector_kuramoto import VKLNet
from kuranet_fog_run import compute_metrics
from nonlinear_features_run import EEG_FEATS, GAIT_FEATS, fit_normalizer, to_tensors, EPOCHS

LR = 5e-3
SEED = 0  # fold index used as seed in original code (train_vkl(..., seed=fold))


def train_vkl_with_logging(h_tr, y_tr, h_te, y_te, y_te_np, epochs=EPOCHS, lr=LR, seed=0):
    torch.manual_seed(seed)
    model = VKLNet({"eeg": len(EEG_FEATS), "gait": len(GAIT_FEATS)}, d=8, n_steps=40, dt=0.05,
                    use_salience_gate=False, use_attention=False)
    opt = torch.optim.Adam(model.param_groups(base_lr=lr, k_lr_mult=0.5), weight_decay=1e-4)
    log = []
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        logit, aux = model(h_tr, coupling_mode="learned")
        loss = model.loss(logit, y_tr, aux, use_physics_loss=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        train_loss = float(loss.item())

        model.eval()
        with torch.no_grad():
            logit_te, aux_te = model(h_te, coupling_mode="learned")
            val_loss = float(model.loss(logit_te, y_te, aux_te, use_physics_loss=True).item())
            proba_te = torch.sigmoid(logit_te).numpy()
        m = compute_metrics(y_te_np, proba_te)
        log.append({
            "epoch": ep + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_auc": m["auc"],
            "val_accuracy": m["accuracy"],
        })
        print(f"epoch {ep+1:2d}/{epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  val_auc={m['auc']:.4f}", flush=True)
    return model, log


if __name__ == "__main__":
    df = pd.read_pickle("fog_nonlinear_dataset_cache.pkl")
    print(f"Real dataset: {len(df)} windows, {df['subject'].nunique()} subjects, "
          f"FOG prevalence {100*df['y'].mean():.2f}%")

    groups = df["subject"].values
    gkf = GroupKFold(n_splits=5)

    # Take only fold 0 (first split), identical to final_checkpoint_run.py's fold loop
    splits = list(gkf.split(df, groups=groups, y=df["y"]))
    fold = 0
    tr_idx, te_idx = splits[fold]
    df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
    mu, sd = fit_normalizer(df_tr)
    h_tr, y_tr = to_tensors(df_tr, mu, sd)
    h_te, y_te = to_tensors(df_te, mu, sd)
    y_te_np = df_te["y"].values

    print(f"Fold {fold}: train={len(df_tr)} windows, val={len(df_te)} windows\n")

    model, log = train_vkl_with_logging(h_tr, y_tr, h_te, y_te, y_te_np, epochs=EPOCHS, lr=LR, seed=fold)

    out = {
        "fold": fold,
        "epochs": EPOCHS,
        "n_train_windows": int(len(df_tr)),
        "n_val_windows": int(len(df_te)),
        "note": "Real training run, fold 0 of the same GroupKFold(5) split used in "
                "final_checkpoint_run.py / nonlinear_features_run.py; same architecture, "
                "optimizer, lr, weight_decay, grad clip, epoch budget. Only addition is "
                "per-epoch train/val logging.",
        "final_val_auc": log[-1]["val_auc"],
        "final_train_loss": log[-1]["train_loss"],
        "final_val_loss": log[-1]["val_loss"],
        "epoch_log": log,
    }
    with open("vklnet_fold0_epoch_log.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to vklnet_fold0_epoch_log.json")
    print(f"Final epoch: train_loss={log[-1]['train_loss']:.4f}, val_loss={log[-1]['val_loss']:.4f}, val_auc={log[-1]['val_auc']:.4f}")
