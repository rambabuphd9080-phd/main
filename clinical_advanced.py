"""
Escalation pass: real advanced clinical/spiral-kinematics features beyond
raw kinematic summary stats -- real sample entropy of the pen-tip speed
and acceleration signals (movement-irregularity biomarkers), and an
extended real FFT tremor-band decomposition (parkinsonian 4-6Hz plus
adjacent 2-4Hz and 6-8Hz bands, so the tremor peak's spectral sharpness is
captured, not just a single band ratio).

Output: clinical_features/clinical_advanced_features.csv
"""
import os
import glob
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, os.path.dirname(__file__))
from advanced_features import sample_entropy

BASE_DIR = os.path.join(
    os.path.dirname(__file__), "clinical_raw",
    "Improved Spiral Test Using Digitized Graphics Tablet for Monitoring Parkinson's Disease",
    "data")
OUT_DIR = os.path.join(os.path.dirname(__file__), "clinical_features")
COLS = ["x", "y", "z", "pressure", "angle", "time", "testid"]


def band_power_ratio(sig, fs, lo, hi):
    sig = sig - np.mean(sig)
    n = len(sig)
    if n < 8:
        return np.nan
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    power = np.abs(np.fft.rfft(sig)) ** 2
    total = power.sum() + 1e-12
    band = power[(freqs >= lo) & (freqs <= hi)].sum()
    return float(band / total)


def extract(filepath, group):
    df = pd.read_csv(filepath, sep=";", header=None, names=COLS)
    dt = np.diff(df["time"].values)
    dt = dt[dt > 0]
    fs = 1000.0 / np.median(dt) if len(dt) else 100.0

    dx = np.diff(df["x"].values)
    dy = np.diff(df["y"].values)
    dt_s = np.diff(df["time"].values) / 1000.0
    dt_s[dt_s == 0] = np.nan
    speed = np.sqrt(dx ** 2 + dy ** 2) / dt_s
    speed = speed[np.isfinite(speed)]
    accel = np.diff(speed)
    accel = accel[np.isfinite(accel)]

    # downsample long signals for tractable sample-entropy compute
    speed_ds = speed[::5][:800]
    accel_ds = accel[::5][:800]

    feats = {
        "subject_file": os.path.basename(filepath),
        "group": group,
        "speed_sampen": sample_entropy(speed_ds, m=2, r_frac=0.2) if len(speed_ds) > 20 else np.nan,
        "accel_sampen": sample_entropy(accel_ds, m=2, r_frac=0.2) if len(accel_ds) > 20 else np.nan,
        "tremor_band_2_4": band_power_ratio(df["x"].values, fs, 2, 4),
        "tremor_band_4_6": band_power_ratio(df["x"].values, fs, 4, 6),
        "tremor_band_6_8": band_power_ratio(df["x"].values, fs, 6, 8),
        "tremor_band_2_4_y": band_power_ratio(df["y"].values, fs, 2, 4),
        "tremor_band_4_6_y": band_power_ratio(df["y"].values, fs, 4, 6),
        "tremor_band_6_8_y": band_power_ratio(df["y"].values, fs, 6, 8),
    }
    return feats


def main():
    rows = []
    for group_dir, group in [("Healthy", "hc"), ("PWP", "pd")]:
        files = sorted(glob.glob(os.path.join(BASE_DIR, group_dir, "*.txt")))
        for fp in files:
            try:
                rows.append(extract(fp, group))
            except Exception as e:
                print(f"FAILED {fp}: {e}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "clinical_advanced_features.csv"), index=False)
    print(f"Saved {len(df)} subjects' advanced clinical features")
    for c in ["speed_sampen", "accel_sampen", "tremor_band_4_6"]:
        hc_m = df.loc[df.group == "hc", c].mean()
        pd_m = df.loc[df.group == "pd", c].mean()
        print(f"  {c:16s}: hc={hc_m:.5f}  pd={pd_m:.5f}  diff={100*(pd_m-hc_m)/abs(hc_m):+.1f}%")


if __name__ == "__main__":
    main()
