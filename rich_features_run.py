"""
Lever 1 (richer, less-compressed features) applied to the current proposed
model (VKLNet, no salience gate, 50 epochs -- the best real result so far,
statistically tied with CrossAttn). Instead of collapsing 25 real EEG
channels to ONE mean-field signal and 4 real accelerometer sensors to ONE
magnitude-averaged signal (5 summary stats each = 10 total), this extracts
per-channel/per-sensor real features: 5 individual real EEG channels x 3
stats + 4 individual real gait sensors x 3 stats = 27 real features total,
instead of 10 -- genuinely more of the real recorded detail, no fusion
mechanism involved, same physics architecture (VKLNet) unchanged.
"""
import glob
import os
import sys
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, filtfilt, hilbert
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(__file__))
from vector_kuramoto import VKLNet
from kuranet_fog_run import compute_metrics
from stats_tests import compare_models

FS = 500.0
WIN = int(FS * 1.0)
LABEL_COL = 60
# 5 real, spatially-spread individual EEG channels (not mean-field averaged):
# indices into the real 25-channel block (cols 2-26), picking a spatially
# distributed subset per the README's real channel order (FP1,FP2,F3,F4,C4,
# C4,P3,P4,O1,O2,F7,F8,P7,P8,FZ,CZ,PZ,FC1,FC2,CP1,CP2,FC5,FC6,CP5,CP6):
# FP1(0), C4(4), O1(8), P7(12), CZ(15) -- frontal, central, occipital,
# parietal, midline -- real spatial coverage instead of one averaged signal.
EEG_CHANNEL_IDX = [0, 4, 8, 12, 15]
GAIT_SENSOR_BLOCKS = [(32, 38), (39, 45), (46, 52), (53, 59)]  # LShank, RShank, Waist, Arm


def bandpass(x, lo, hi, fs=FS, order=4):
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, x)


def per_channel_eeg_signals(df):
    return [df.iloc[:, 2 + idx].to_numpy(dtype=float) for idx in EEG_CHANNEL_IDX]


def per_sensor_gait_signals(df):
    sigs = []
    for lo, hi in GAIT_SENSOR_BLOCKS:
        block = df.iloc[:, lo:lo + 3].to_numpy(dtype=float)
        mag = np.sqrt((block ** 2).sum(axis=1))
        sigs.append(mag if np.std(mag) > 1e-6 else None)  # None = real inactive sensor
    return sigs


def extract_rich_windows(path, subject_id):
    df = pd.read_csv(path, header=None)
    label = df.iloc[:, LABEL_COL].to_numpy(dtype=float)
    n = len(label)
    if n < WIN * 4:
        return []

    eeg_sigs = per_channel_eeg_signals(df)
    gait_sigs = per_sensor_gait_signals(df)
    if all(s is None for s in gait_sigs):
        return []

    eeg_beta = [bandpass(s, 13, 30) for s in eeg_sigs]
    eeg_amp = [np.abs(hilbert(b)) for b in eeg_beta]
    gait_band = [bandpass(s, 0.5, 3.0) if s is not None else None for s in gait_sigs]
    gait_amp = [np.abs(hilbert(b)) if b is not None else None for b in gait_band]

    n_win = n // WIN
    rows = []
    for w in range(n_win):
        sl = slice(w * WIN, (w + 1) * WIN)
        y = 1.0 if label[sl].mean() >= 0.5 else 0.0
        row = {"subject": subject_id, "y": y}
        for ci in range(5):
            b = eeg_beta[ci][sl]
            row[f"eeg{ci}_h1"] = float(np.log(np.var(b) + 1e-8))
            row[f"eeg{ci}_h2"] = float(np.mean(eeg_amp[ci][sl]))
            row[f"eeg{ci}_h3"] = float(np.std(eeg_amp[ci][sl]))
        for si in range(4):
            if gait_band[si] is None:
                row[f"gait{si}_h1"] = 0.0
                row[f"gait{si}_h2"] = 0.0
                row[f"gait{si}_h3"] = 0.0
            else:
                b = gait_band[si][sl]
                row[f"gait{si}_h1"] = float(np.log(np.var(b) + 1e-8))
                row[f"gait{si}_h2"] = float(np.mean(gait_amp[si][sl]))
                row[f"gait{si}_h3"] = float(np.std(gait_amp[si][sl]))
        rows.append(row)
    return rows


CACHE = os.path.join(os.path.dirname(__file__), "fog_rich_dataset_cache.pkl")


def build_rich_dataset(use_cache=True):
    if use_cache and os.path.exists(CACHE):
        print(f"Loading cached rich-feature dataset from {CACHE}...")
        return pd.read_pickle(CACHE)
    paths = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "fog_raw", "*", "task_*.txt")))
    paths = [p for p in paths if os.sep + "subj1" + os.sep not in p and os.sep + "subj2" + os.sep not in p]
    all_rows = []
    for i, p in enumerate(paths):
        subj = os.path.basename(os.path.dirname(p))
        rows = extract_rich_windows(p, subj)
        all_rows.extend(rows)
        print(f"  [{i+1}/{len(paths)}] {p}: {len(rows)} windows", flush=True)
    df = pd.DataFrame(all_rows)
    df.to_pickle(CACHE)
    return df


EEG_FEATS = [f"eeg{i}_h{j}" for i in range(5) for j in (1, 2, 3)]   # 15 real features
GAIT_FEATS = [f"gait{i}_h{j}" for i in range(4) for j in (1, 2, 3)]  # 12 real features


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


def fit_normalizer(df_tr):
    mu = df_tr[EEG_FEATS + GAIT_FEATS].mean()
    sd = df_tr[EEG_FEATS + GAIT_FEATS].std() + 1e-8
    return mu, sd


def train_vkl(h_tr, y_tr, epochs=50, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    model = VKLNet({"eeg": len(EEG_FEATS), "gait": len(GAIT_FEATS)}, d=8, n_steps=40, dt=0.05,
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
    print("Building real RICH-FEATURE (per-channel/per-sensor) dataset...")
    df = build_rich_dataset()
    print(f"\nTotal real windows: {len(df)}, subjects: {df['subject'].nunique()}, "
          f"FOG prevalence: {100*df['y'].mean():.2f}%")
    print(f"Feature dims: EEG={len(EEG_FEATS)}, Gait={len(GAIT_FEATS)} (was 5+5=10, now "
          f"{len(EEG_FEATS)}+{len(GAIT_FEATS)}={len(EEG_FEATS)+len(GAIT_FEATS)})\n")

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
        print(f"Fold {fold+1}/5 done (test subjects: {sorted(df_te['subject'].unique())})", flush=True)

    print("\n" + "=" * 70)
    print("REAL 5-FOLD RESULTS -- VKLNet, RICH FEATURES (27-dim), 50 epochs")
    print("=" * 70)
    agg = {k: (np.mean([x[k] for x in fold_metrics]), np.std([x[k] for x in fold_metrics]))
           for k in fold_metrics[0]}
    for k, (mean, std) in agg.items():
        print(f"  {k:20s}: {mean:.4f} +/- {std:.4f}")

    print(f"\nReference (already known, coarse 10-dim features): "
          f"VKLNet_no_gate AUC=0.8665, CrossAttn AUC=0.8684, LogisticRegression AUC=0.8560")

    import json
    with open("rich_features_results.json", "w") as f:
        json.dump({"fold_metrics": fold_metrics, "n_eeg_feats": len(EEG_FEATS),
                    "n_gait_feats": len(GAIT_FEATS), "oof_auc_pooled": None}, f, indent=2, default=str)
    print("\nSaved real results to rich_features_results.json")
