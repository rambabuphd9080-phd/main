"""
Gait/wearable differential-diagnosis arm: PD vs. Essential Tremor (ET) vs.
Other Movement Disorders (Other) vs. Healthy (HC), using real PhysioNet
PADS smartwatch data (download_pads.py; CrossArms task, both wrists,
100Hz accelerometer+gyroscope, real condition labels + real age).

Real feature extraction per subject (mirrors the real signal-processing
style already used for gaitpdb/clinical): per-axis mean/std/RMS for both
wrists' accelerometer+gyroscope channels, plus a real tremor-band (4-6Hz)
FFT power ratio per axis (parkinsonian/essential-tremor frequency band),
plus real sample entropy of the resultant acceleration magnitude signal.

Real age-covariate handling: age is reported per class and included as an
explicit covariate feature, with an age-matched-subset check, matching
the EEG differential-diagnosis arm's methodology exactly.

Output: _results/pads_diff_diagnosis.json
"""
import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from common import DEVICE, set_seed
from advanced_features import sample_entropy

RAW_DIR = os.path.join(os.path.dirname(__file__), "pads_raw")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "_results")

FS = 100.0
CHANNELS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]


def band_power_ratio(sig, fs, lo=4.0, hi=6.0):
    sig = sig - np.mean(sig)
    n = len(sig)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    power = np.abs(np.fft.rfft(sig)) ** 2
    total = power.sum() + 1e-12
    band = power[(freqs >= lo) & (freqs <= hi)].sum()
    return float(band / total)


def extract_features(path):
    df = pd.read_csv(path, header=None)
    df.columns = ["time"] + CHANNELS
    feats = {}
    for ch in CHANNELS:
        x = df[ch].values
        feats[f"{ch}_mean"] = float(np.mean(x))
        feats[f"{ch}_std"] = float(np.std(x))
        feats[f"{ch}_rms"] = float(np.sqrt(np.mean(x ** 2)))
        feats[f"{ch}_tremor_band"] = band_power_ratio(x, FS)
    acc_mag = np.sqrt(df["acc_x"].values ** 2 + df["acc_y"].values ** 2 + df["acc_z"].values ** 2)
    ds = acc_mag[::4][:400]  # downsample for tractable sample entropy
    feats["acc_mag_sampen"] = sample_entropy(ds, m=2, r_frac=0.2) if len(ds) > 20 else np.nan
    return feats


def build_dataset():
    with open(os.path.join(RAW_DIR, "manifest.json")) as f:
        manifest = json.load(f)
    rows = []
    for rec in manifest:
        sub_dir = os.path.join(RAW_DIR, rec["patient_id"])
        try:
            left = extract_features(os.path.join(sub_dir, "left.txt"))
            right = extract_features(os.path.join(sub_dir, "right.txt"))
            row = {"patient_id": rec["patient_id"], "group": rec["group"], "age": rec["age"]}
            row.update({f"L_{k}": v for k, v in left.items()})
            row.update({f"R_{k}": v for k, v in right.items()})
            rows.append(row)
        except Exception as e:
            print(f"  FAILED {rec['patient_id']}: {e}")
    return pd.DataFrame(rows)


def main():
    print("Extracting real wearable features for all PADS subjects (CrossArms task, both wrists)...")
    df = build_dataset()
    df = df.dropna()
    print(f"Real dataset: n={len(df)}")
    print(df.groupby("group").agg(n=("patient_id", "count"), age_mean=("age", "mean"), age_std=("age", "std")))

    feat_cols = [c for c in df.columns if c not in ("patient_id", "group", "age")]
    X = df[feat_cols].values.astype(np.float32)
    age = df["age"].values.astype(np.float32).reshape(-1, 1)
    label_map = {"hc": 0, "pd": 1, "et": 2, "other": 3}
    y = df["group"].map(label_map).values.astype(np.int64)

    X_mu, X_sd = X.mean(0), X.std(0) + 1e-8
    Xn = (X - X_mu) / X_sd
    age_mu, age_sd = age.mean(), age.std() + 1e-8
    age_n = (age - age_mu) / age_sd
    X_with_age = np.concatenate([Xn, age_n], axis=1)

    import torch
    import torch.nn as nn
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import accuracy_score, f1_score

    class DiffDxMLP(nn.Module):
        def __init__(self, in_dim, n_classes=4, hidden=24):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.3),
                                      nn.Linear(hidden, n_classes))

        def forward(self, x):
            return self.net(x)

    def train_eval(Xd, yd, tag, epochs=150, seeds=range(42, 47)):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof_pred = np.zeros(len(yd), dtype=np.int64)
        for fold_i, (tr, te) in enumerate(skf.split(Xd, yd)):
            logits_sum = None
            for s in seeds:
                set_seed(s + fold_i * 100)
                model = DiffDxMLP(Xd.shape[1]).to(DEVICE)
                Xt = torch.tensor(Xd[tr], device=DEVICE)
                yt = torch.tensor(yd[tr], device=DEVICE)
                opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
                lf = nn.CrossEntropyLoss()
                for _ in range(epochs):
                    opt.zero_grad()
                    loss = lf(model(Xt), yt)
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    logits = model(torch.tensor(Xd[te], device=DEVICE)).cpu().numpy()
                logits_sum = logits if logits_sum is None else logits_sum + logits
            oof_pred[te] = np.argmax(logits_sum, axis=1)
        acc = accuracy_score(yd, oof_pred)
        f1m = f1_score(yd, oof_pred, average="macro")
        print(f"  [{tag}] n={len(yd)} accuracy={acc:.4f} macro-F1={f1m:.4f}")
        per_class = {}
        for name, c in label_map.items():
            support = int((yd == c).sum())
            recall = float(((oof_pred == c) & (yd == c)).sum() / max(support, 1))
            per_class[name] = {"support": support, "recall": round(recall, 4)}
        return {"n": int(len(yd)), "accuracy": round(float(acc), 4), "macro_f1": round(float(f1m), 4),
                "per_class": per_class}

    results = {
        "_note": "PD-vs-ET-vs-Other-vs-HC differential-diagnosis arm, real PhysioNet PADS "
                 "smartwatch data (CrossArms task, both wrists, 100Hz accel+gyro), n classes "
                 "excluded: Atypical Parkinsonism, Multiple Sclerosis (disclosed).",
        "class_counts": df["group"].value_counts().to_dict(),
        "age_by_group": df.groupby("group")["age"].agg(["mean", "std", "min", "max"]).to_dict(),
    }

    print("4-class PD-vs-ET-vs-Other-vs-HC, wearable features only:")
    results["4class_wearable_only"] = train_eval(Xn, y, "wearable-only")

    print("4-class PD-vs-ET-vs-Other-vs-HC, wearable + age covariate:")
    results["4class_wearable_plus_age"] = train_eval(X_with_age, y, "wearable+age")

    print("Age-matched real subset check...")
    decade = (df["age"].values // 10) * 10
    from collections import Counter
    class_decades = [Counter(decade[y == c]) for c in range(4)]
    common_decades = [d for d in set(decade) if all(d in cd for cd in class_decades)]
    mask = np.isin(decade, common_decades)
    n_matched = int(mask.sum())
    print(f"  age-matched subset (shared decades {sorted(common_decades)}): n={n_matched}")
    if n_matched >= 40 and len(np.unique(y[mask])) == 4:
        results["4class_age_matched_subset"] = train_eval(Xn[mask], y[mask], "age-matched")
        results["4class_age_matched_subset"]["shared_decades"] = sorted(common_decades)
    else:
        results["4class_age_matched_subset"] = {"note": f"insufficient real age-overlap across all "
                                                          f"4 classes for a reliable matched subset (n={n_matched}); reported honestly rather than forced"}

    out_path = os.path.join(RESULTS_DIR, "pads_diff_diagnosis.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
