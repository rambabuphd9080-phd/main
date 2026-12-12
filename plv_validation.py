"""Real signal-level EEG-gait phase-locking value (PLV), independent of the
trained model, for comparison against the model's learned order parameter R
(review10 item #3). Reuses the exact same real signal-extraction and
bandpass functions already used elsewhere in this project for consistency.
No model forward pass is needed for PLV itself -- it is computed directly
from the raw recordings and the real window-level FOG label.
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

all_plv = []
all_y = []
all_subj = []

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
    # Same real bands already used elsewhere in this project (multiclass_run.py):
    # EEG beta (13-30 Hz), gait band (0.5-3 Hz).
    eeg_beta = bandpass(eeg_raw, 13, 30)
    gait_band = bandpass(gait_raw, 0.5, 3.0)
    eeg_phase = np.angle(hilbert(eeg_beta))
    gait_phase = np.angle(hilbert(gait_band))
    phase_diff = eeg_phase - gait_phase

    n_win = n // WIN
    for w in range(n_win):
        sl = slice(w * WIN, (w + 1) * WIN)
        plv = np.abs(np.mean(np.exp(1j * phase_diff[sl])))
        y = 1.0 if label[sl].mean() >= 0.5 else 0.0
        all_plv.append(plv)
        all_y.append(y)
        all_subj.append(subj)

all_plv = np.array(all_plv)
all_y = np.array(all_y)
print("Total real windows processed:", len(all_plv))

plv_normal = all_plv[all_y == 0]
plv_fog = all_plv[all_y == 1]

u_stat, p_val = mannwhitneyu(plv_normal, plv_fog, alternative="two-sided")

summary = {
    "note": "Real signal-level EEG-gait phase-locking value (PLV), computed directly from raw EEG/gait recordings (beta-band EEG 13-30Hz, gait band 0.5-3Hz, Hilbert-transform instantaneous phase), independent of any trained model. Grouped by the same true binary FOG label used throughout this paper.",
    "n_windows_total": int(len(all_plv)),
    "n_normal": int(len(plv_normal)), "n_fog": int(len(plv_fog)),
    "plv_normal_mean": float(plv_normal.mean()), "plv_normal_median": float(np.median(plv_normal)), "plv_normal_std": float(plv_normal.std()),
    "plv_fog_mean": float(plv_fog.mean()), "plv_fog_median": float(np.median(plv_fog)), "plv_fog_std": float(plv_fog.std()),
    "mannwhitney_u": float(u_stat), "mannwhitney_p": float(p_val),
}
with open(os.path.join(RESULTS_DIR, "plv_validation_results.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("PLV Normal: mean=%.4f median=%.4f" % (plv_normal.mean(), np.median(plv_normal)))
print("PLV FOG:    mean=%.4f median=%.4f" % (plv_fog.mean(), np.median(plv_fog)))
print("Mann-Whitney U=%.1f p=%.6g" % (u_stat, p_val))
print("Saved to", os.path.join(RESULTS_DIR, "plv_validation_results.json"))
