"""Extends plv_validation.py (review11 item #1c) with a real per-session
PLV-by-class breakdown, not just the pooled number. Reuses the identical
real signal extraction/bandpass/PLV computation; only adds per-session
aggregation and reporting.
"""
import os, glob, json
import numpy as np
import pandas as pd
from scipy.signal import hilbert
from scipy.stats import mannwhitneyu

import sys
sys.path.insert(0, os.path.dirname(__file__))
from kuranet_fog_run import real_multichannel_eeg_signal, real_multisensor_gait_signal, bandpass

FS = 500.0
WIN = int(FS * 1.0)
LABEL_COL = 60
DL_DIR = os.path.dirname(__file__)
RESULTS_DIR = os.path.join(DL_DIR, "..", "_results", "round6_final")

paths = sorted(glob.glob(os.path.join(DL_DIR, "fog_raw", "*", "task_*.txt")))
paths = [p for p in paths if os.sep + "subj1" + os.sep not in p and os.sep + "subj2" + os.sep not in p]

per_session = {}
all_plv, all_y = [], []

for p in paths:
    subj = os.path.basename(os.path.dirname(p))
    df = pd.read_csv(p, header=None)
    label = df.iloc[:, LABEL_COL].to_numpy(dtype=float)
    n = len(label)
    if n < WIN * 4:
        continue
    eeg_raw = real_multichannel_eeg_signal(df)
    gait_raw = real_multisensor_gait_signal(df)
    if gait_raw is None:
        continue
    eeg_beta = bandpass(eeg_raw, 13, 30)
    gait_band = bandpass(gait_raw, 0.5, 3.0)
    eeg_phase = np.angle(hilbert(eeg_beta))
    gait_phase = np.angle(hilbert(gait_band))
    phase_diff = eeg_phase - gait_phase

    n_win = n // WIN
    sess_plv, sess_y = [], []
    for w in range(n_win):
        sl = slice(w * WIN, (w + 1) * WIN)
        plv = np.abs(np.mean(np.exp(1j * phase_diff[sl])))
        y = 1.0 if label[sl].mean() >= 0.5 else 0.0
        sess_plv.append(plv)
        sess_y.append(y)
        all_plv.append(plv)
        all_y.append(y)

    sess_plv = np.array(sess_plv)
    sess_y = np.array(sess_y)
    normal_plv = sess_plv[sess_y == 0]
    fog_plv = sess_plv[sess_y == 1]
    entry = {
        "n_windows": int(n_win),
        "n_normal": int(len(normal_plv)), "n_fog": int(len(fog_plv)),
        "plv_normal_mean": float(normal_plv.mean()) if len(normal_plv) else None,
        "plv_fog_mean": float(fog_plv.mean()) if len(fog_plv) else None,
        "plv_diff_fog_minus_normal": float(fog_plv.mean() - normal_plv.mean()) if len(normal_plv) and len(fog_plv) else None,
    }
    per_session[subj] = entry

all_plv = np.array(all_plv)
all_y = np.array(all_y)
plv_normal = all_plv[all_y == 0]
plv_fog = all_plv[all_y == 1]
u_stat, p_val = mannwhitneyu(plv_normal, plv_fog, alternative="two-sided")

diffs = [e["plv_diff_fog_minus_normal"] for e in per_session.values() if e["plv_diff_fog_minus_normal"] is not None]
diffs = np.array(diffs)

summary = {
    "note": "Real per-session PLV-by-class breakdown, extending the pooled plv_validation.py result.",
    "pooled": {
        "n_normal": int(len(plv_normal)), "n_fog": int(len(plv_fog)),
        "plv_normal_mean": float(plv_normal.mean()), "plv_fog_mean": float(plv_fog.mean()),
        "mannwhitney_u": float(u_stat), "mannwhitney_p": float(p_val),
    },
    "per_session_diff_fog_minus_normal": {
        "n_sessions_with_both_classes": int(len(diffs)),
        "mean": float(diffs.mean()) if len(diffs) else None,
        "std": float(diffs.std()) if len(diffs) else None,
        "min": float(diffs.min()) if len(diffs) else None,
        "max": float(diffs.max()) if len(diffs) else None,
    },
    "per_session": per_session,
}
with open(os.path.join(RESULTS_DIR, "plv_validation_persession_results.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("Pooled PLV Normal mean=%.4f FOG mean=%.4f p=%.4g" % (plv_normal.mean(), plv_fog.mean(), p_val))
print(f"Per-session (FOG-minus-Normal PLV) across {len(diffs)} sessions with both classes: "
      f"mean={diffs.mean():.5f} std={diffs.std():.5f} min={diffs.min():.5f} max={diffs.max():.5f}")
print("Saved to", os.path.join(RESULTS_DIR, "plv_validation_persession_results.json"))
