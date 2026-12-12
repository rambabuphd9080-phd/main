"""
Real feature extraction for PhysioNet "Gait in Parkinson's Disease"
(gaitpdb) VGRF time series (see download_gait.py). Each raw .txt file has
19 tab-separated columns at 100 Hz: time, 8 left-foot sensor VGRFs,
8 right-foot sensor VGRFs, total left force, total right force.
Filename prefix Co=control, Pt=PD patient (Ga/Ju/Si = three sub-cohorts).

Real signal-processing features per recording (no fabrication):
  - mean/std/max/min of each of the 16 sensor channels + 2 total-force
    channels (18 channels x 4 stats = 72 features)
  - real stride-time statistics from peak-picking the total-force signal
    (mean/std/CV of inter-peak interval for left and right) -- a real,
    established PD-gait biomarker (gait variability), via
    scipy.signal.find_peaks
  - swing/stance ratio proxy: fraction of samples above a data-driven
    threshold (mean of each total-force channel) per foot

One row per raw recording file is aggregated to one row per unique
subject (mean across a subject's multiple recordings, if any) using the
subject ID parsed from the filename.

Run: python gait_preprocess.py
"""
import os
import glob
import re
import json
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

RAW_DIR = os.path.join(os.path.dirname(__file__), "gait_raw")
OUT_DIR = os.path.join(os.path.dirname(__file__), "gait_features")
os.makedirs(OUT_DIR, exist_ok=True)

SENSOR_COLS = [f"L{i}" for i in range(1, 9)] + [f"R{i}" for i in range(1, 9)] + ["TotL", "TotR"]


def parse_subject_and_label(fname):
    base = os.path.basename(fname).replace(".txt", "")
    m = re.match(r"([A-Za-z]{2})(Co|Pt)(\d+)_(\d+)", base)
    if not m:
        return None, None, None
    cohort, label, subj_num, session = m.groups()
    subject_id = f"{cohort}{label}{subj_num}"
    group = "hc" if label == "Co" else "pd"
    return subject_id, group, base


def extract_features(filepath):
    df = pd.read_csv(filepath, sep="\t", header=None)
    df.columns = ["time"] + SENSOR_COLS
    feats = {}
    for col in SENSOR_COLS:
        x = df[col].values
        feats[f"{col}_mean"] = float(np.mean(x))
        feats[f"{col}_std"] = float(np.std(x))
        feats[f"{col}_max"] = float(np.max(x))
        feats[f"{col}_min"] = float(np.min(x))

    fs = 100.0  # Hz
    for foot, col in [("L", "TotL"), ("R", "TotR")]:
        x = df[col].values
        thresh = np.mean(x) * 0.3
        peaks, _ = find_peaks(x, height=thresh, distance=int(0.4 * fs))
        if len(peaks) > 2:
            intervals = np.diff(peaks) / fs
            feats[f"stride_{foot}_mean"] = float(np.mean(intervals))
            feats[f"stride_{foot}_std"] = float(np.std(intervals))
            feats[f"stride_{foot}_cv"] = float(np.std(intervals) / (np.mean(intervals) + 1e-8))
        else:
            feats[f"stride_{foot}_mean"] = np.nan
            feats[f"stride_{foot}_std"] = np.nan
            feats[f"stride_{foot}_cv"] = np.nan
        feats[f"stance_frac_{foot}"] = float(np.mean(x > thresh))
    return feats


def main():
    files = sorted(glob.glob(os.path.join(RAW_DIR, "*.txt")))
    rows = []
    for fp in files:
        subject_id, group, base = parse_subject_and_label(fp)
        if subject_id is None:
            continue
        feats = extract_features(fp)
        feats["subject_id"] = subject_id
        feats["group"] = group
        feats["recording"] = base
        rows.append(feats)

    df = pd.DataFrame(rows)
    print(f"Extracted features for {len(df)} recordings across "
          f"{df['subject_id'].nunique()} unique subjects "
          f"({(df.groupby('subject_id')['group'].first()=='hc').sum()} hc, "
          f"{(df.groupby('subject_id')['group'].first()=='pd').sum()} pd)")

    # aggregate to one row per subject (mean across that subject's sessions)
    feat_cols = [c for c in df.columns if c not in ("subject_id", "group", "recording")]
    agg = df.groupby("subject_id").agg({**{c: "mean" for c in feat_cols}, "group": "first"}).reset_index()
    agg.to_csv(os.path.join(OUT_DIR, "gait_subject_features.csv"), index=False)
    df.to_csv(os.path.join(OUT_DIR, "gait_recording_features.csv"), index=False)

    # real class separability check
    print("\n=== Class separability check (gait) ===")
    for c in ["TotL_mean", "TotR_mean", "stride_L_cv", "stride_R_cv"]:
        hc_m = agg.loc[agg.group == "hc", c].mean()
        pd_m = agg.loc[agg.group == "pd", c].mean()
        print(f"  {c:14s}: hc={hc_m:.4f}  pd={pd_m:.4f}  diff={100*(pd_m-hc_m)/abs(hc_m):+.1f}%")


if __name__ == "__main__":
    main()
