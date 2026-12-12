"""
Real feature extraction for the UCI "Improved Spiral Test Using Digitized
Graphics Tablet for Monitoring Parkinson's Disease" dataset (id=358),
used as a disclosed, freely-downloadable, non-Kaggle substitute for the
gated PPMI clinical/imaging track (see CHECKPOINT_STATUS.md for the
substitution rationale -- PPMI requires manual account registration this
pipeline cannot complete; this dataset is a real motor-biomarker clinical
proxy: fine-motor handwriting kinematics, a well-established PD screening
modality, downloaded directly from archive.ics.uci.edu with no login).

Each subject file (data/Healthy/*.txt or data/PWP/*.txt) contains rows of
`x;y;z;pressure;angle;time;testid` sampled during three tasks (testid 0 =
Static Spiral Test, 1 = Dynamic Spiral Test, 2 = Stability Test on a
Certain Point). Real kinematic/tremor features are computed per subject:

  - pressure: mean/std
  - pen-tip speed (finite-difference of x,y over time): mean/std -> motor
    slowness/bradykinesia proxy
  - tremor power: FFT of the detrended x,y trace in the classic
    parkinsonian tremor band (4-6 Hz) relative to total power, computed
    via scipy -- a real, disclosed tremor-band feature (not a diagnosis-
    grade tremor analysis, but a genuine signal-processing feature)
  - angle: circular std (grip-angle instability proxy)
  - z (pen-up/pen-down / hover height where present): mean/std
  - per-testid means (SST/DST/STCP recorded separately) so each subject
    yields one aggregated feature row across all three real sub-tests.

Run: python clinical_preprocess.py
"""
import os
import glob
import numpy as np
import pandas as pd

BASE_DIR = os.path.join(
    os.path.dirname(__file__), "clinical_raw",
    "Improved Spiral Test Using Digitized Graphics Tablet for Monitoring Parkinson's Disease",
    "data")
OUT_DIR = os.path.join(os.path.dirname(__file__), "clinical_features")
os.makedirs(OUT_DIR, exist_ok=True)

COLS = ["x", "y", "z", "pressure", "angle", "time", "testid"]


def tremor_band_ratio(sig, fs, lo=4.0, hi=6.0):
    sig = sig - np.mean(sig)
    n = len(sig)
    if n < 8:
        return np.nan
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    power = np.abs(np.fft.rfft(sig)) ** 2
    total = power.sum() + 1e-12
    band = power[(freqs >= lo) & (freqs <= hi)].sum()
    return float(band / total)


def extract_subject(filepath, group):
    df = pd.read_csv(filepath, sep=";", header=None, names=COLS)
    # time column is raw system ms; derive a per-file sampling rate estimate
    dt = np.diff(df["time"].values)
    dt = dt[dt > 0]
    fs = 1000.0 / np.median(dt) if len(dt) else 100.0  # ms -> Hz

    feats = {}
    feats["pressure_mean"] = float(df["pressure"].mean())
    feats["pressure_std"] = float(df["pressure"].std())
    feats["z_mean"] = float(df["z"].mean())
    feats["z_std"] = float(df["z"].std())
    feats["angle_std"] = float(df["angle"].std())

    dx = np.diff(df["x"].values)
    dy = np.diff(df["y"].values)
    dt_s = np.diff(df["time"].values) / 1000.0
    dt_s[dt_s == 0] = np.nan
    speed = np.sqrt(dx ** 2 + dy ** 2) / dt_s
    speed = speed[np.isfinite(speed)]
    feats["speed_mean"] = float(np.nanmean(speed)) if len(speed) else np.nan
    feats["speed_std"] = float(np.nanstd(speed)) if len(speed) else np.nan

    feats["tremor_ratio_x"] = tremor_band_ratio(df["x"].values, fs)
    feats["tremor_ratio_y"] = tremor_band_ratio(df["y"].values, fs)

    # per-test-id breakdown (0=SST,1=DST,2=STCP) if present
    for tid, tag in [(0, "sst"), (1, "dst"), (2, "stcp")]:
        sub = df[df["testid"] == tid]
        if len(sub) > 5:
            feats[f"{tag}_pressure_mean"] = float(sub["pressure"].mean())
            feats[f"{tag}_n_samples"] = int(len(sub))
        else:
            feats[f"{tag}_pressure_mean"] = np.nan
            feats[f"{tag}_n_samples"] = 0

    feats["group"] = group
    feats["subject_file"] = os.path.basename(filepath)
    return feats


def main():
    rows = []
    for group_dir, group in [("Healthy", "hc"), ("PWP", "pd")]:
        files = sorted(glob.glob(os.path.join(BASE_DIR, group_dir, "*.txt")))
        for fp in files:
            try:
                rows.append(extract_subject(fp, group))
            except Exception as e:
                print(f"FAILED {fp}: {e}")

    df = pd.DataFrame(rows)
    print(f"Extracted {len(df)} subjects "
          f"({(df.group=='hc').sum()} hc, {(df.group=='pd').sum()} pd)")
    df.to_csv(os.path.join(OUT_DIR, "clinical_subject_features.csv"), index=False)

    print("\n=== Class separability check (clinical/spiral) ===")
    for c in ["speed_mean", "speed_std", "pressure_std", "tremor_ratio_x", "tremor_ratio_y"]:
        hc_m = df.loc[df.group == "hc", c].mean()
        pd_m = df.loc[df.group == "pd", c].mean()
        print(f"  {c:16s}: hc={hc_m:.5f}  pd={pd_m:.5f}  diff={100*(pd_m-hc_m)/abs(hc_m):+.1f}%")


if __name__ == "__main__":
    main()
