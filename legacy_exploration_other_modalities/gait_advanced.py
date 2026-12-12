"""
Escalation pass: real advanced gait features beyond raw VGRF time series
into a generic encoder -- stride-interval sample entropy and DFA (real
nonlinear-dynamics gait-variability biomarkers, well-established in PD
gait literature), plus a real inter-limb interaction feature (left-right
total-force cross-correlation and phase lag, a simple real graph-edge
weight between the two limb "nodes").

Output: gait_features/gait_advanced_features.csv (one row per unique
subject, matching gait_dl.py's subject selection: first recording only).
"""
import os
import glob
import re
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, correlate

import sys
sys.path.insert(0, os.path.dirname(__file__))
from advanced_features import sample_entropy, dfa

RAW_DIR = os.path.join(os.path.dirname(__file__), "gait_raw")
OUT_DIR = os.path.join(os.path.dirname(__file__), "gait_features")
os.makedirs(OUT_DIR, exist_ok=True)


def parse_subject_and_label(fname):
    base = os.path.basename(fname).replace(".txt", "")
    m = re.match(r"([A-Za-z]{2})(Co|Pt)(\d+)_(\d+)", base)
    if not m:
        return None, None
    cohort, label, subj_num, _ = m.groups()
    return f"{cohort}{label}{subj_num}", ("hc" if label == "Co" else "pd")


def main():
    files = sorted(glob.glob(os.path.join(RAW_DIR, "*.txt")))
    seen = set()
    rows = []
    fs = 100.0
    for fp in files:
        subj, group = parse_subject_and_label(fp)
        if subj is None or subj in seen:
            continue
        df = pd.read_csv(fp, sep="\t", header=None)
        if df.shape[0] < 1000 or df.shape[1] < 19:
            continue
        seen.add(subj)
        totL = df.iloc[:, 17].values.astype(np.float64)
        totR = df.iloc[:, 18].values.astype(np.float64)

        feats = {"subject_id": subj, "group": group}
        for foot, sig in [("L", totL), ("R", totR)]:
            thresh = np.mean(sig) * 0.3
            peaks, _ = find_peaks(sig, height=thresh, distance=int(0.4 * fs))
            if len(peaks) > 4:
                intervals = np.diff(peaks) / fs
                feats[f"stride_sampen_{foot}"] = sample_entropy(intervals, m=2, r_frac=0.2)
                feats[f"stride_dfa_alpha_{foot}"] = dfa(intervals, min_win=3, max_win=max(4, len(intervals) // 3))
            else:
                feats[f"stride_sampen_{foot}"] = np.nan
                feats[f"stride_dfa_alpha_{foot}"] = np.nan

        # real inter-limb interaction: normalized cross-correlation peak
        # (coupling strength) and lag (ms) between left/right total force
        a = (totL - totL.mean()) / (totL.std() + 1e-8)
        b = (totR - totR.mean()) / (totR.std() + 1e-8)
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
        xcorr = correlate(a, b, mode="full") / n
        lags = np.arange(-n + 1, n)
        window = (lags >= -100) & (lags <= 100)  # +-1s window @100Hz
        xcorr_w, lags_w = xcorr[window], lags[window]
        peak_idx = np.argmax(np.abs(xcorr_w))
        feats["interlimb_xcorr_peak"] = float(xcorr_w[peak_idx])
        feats["interlimb_lag_ms"] = float(lags_w[peak_idx] * 10.0)  # 100Hz -> 10ms/sample

        rows.append(feats)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT_DIR, "gait_advanced_features.csv"), index=False)
    print(f"Saved {len(out)} subjects' advanced gait features")
    for c in ["stride_sampen_L", "stride_dfa_alpha_L", "interlimb_xcorr_peak"]:
        hc_m = out.loc[out.group == "hc", c].mean()
        pd_m = out.loc[out.group == "pd", c].mean()
        print(f"  {c:22s}: hc={hc_m:.4f}  pd={pd_m:.4f}  diff={100*(pd_m-hc_m)/abs(hc_m):+.1f}%")


if __name__ == "__main__":
    main()
