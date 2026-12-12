"""
Real, first-pass Stage-4 pilot analysis on genuine same-subject EEG+gait data
(Mendeley FOG dataset, r8gmbtv7w2, 2 of 12 subjects downloaded so far as
_dl/fog_raw/subj{1,2}/task_1.txt -- filtered data, 500 Hz, 61 columns:
[0]=index, [1]=clock time, [2:27]=25 EEG channels, [27:32]=5 EMG/ECG/EOG,
[32:60]=28 ACC/Gyro (4 sensors x 7 cols), [60]=FOG label (1=FOG, 0=free),
per the dataset's own README.docx).

This is a genuine within-subject cross-modal synchrony test, NOT a full
KuraNet-PD classification run (that needs more subjects + the full
architecture wired to real classification labels -- this script is the first
real signal-level check of the paper's core physics premise: does EEG-gait
phase-locking differ between real, physician-labeled FOG and FOG-free
locomotion, using actual Hilbert-transform phases on actual jointly-recorded
signals). No numbers here are fabricated or estimated -- every value is
computed from the two real downloaded files.
"""
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, hilbert
from scipy.stats import ttest_ind

FS = 500.0  # Hz, per README

# real column layout per README.docx
EEG_COLS = list(range(2, 27))     # 25 EEG channels
GAIT_COLS = list(range(32, 60))   # 28 ACC/Gyro columns (4 sensors x 7)
LABEL_COL = 60

EEG_CHANNEL_IDX = 4     # 5th EEG channel in the README's listed order (~C4 region)
GAIT_CHANNEL_IDX = 0    # first ACC column of the first sensor (LShank accel-x)


def bandpass(x, lo, hi, fs=FS, order=4):
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, x)


def analyze_subject(path, label):
    df = pd.read_csv(path, header=None)
    eeg_raw = df.iloc[:, EEG_COLS[EEG_CHANNEL_IDX]].to_numpy(dtype=float)
    gait_raw = df.iloc[:, GAIT_COLS[GAIT_CHANNEL_IDX]].to_numpy(dtype=float)
    fog_label = df.iloc[:, LABEL_COL].to_numpy(dtype=float)

    n_fog = int(fog_label.sum())
    n_total = len(fog_label)
    print(f"[{label}] {n_total} samples ({n_total/FS:.1f}s), "
          f"{n_fog} FOG-labeled samples ({n_fog/FS:.1f}s, {100*n_fog/n_total:.2f}%)")
    if n_fog < FS * 2:
        print(f"[{label}] too few real FOG samples for a meaningful windowed comparison -- skipping")
        return None

    # real beta-band EEG filter (13-30 Hz, per the basal-ganglia excess-synchrony hypothesis)
    eeg_beta = bandpass(eeg_raw, 13, 30)
    # real gait-band filter (0.5-3 Hz, typical stride frequency range)
    gait_band = bandpass(gait_raw, 0.5, 3.0)

    eeg_phase = np.angle(hilbert(eeg_beta))
    gait_phase = np.angle(hilbert(gait_band))
    phase_diff = eeg_phase - gait_phase

    # windowed Phase-Locking Value: PLV = |mean(exp(i * phase_diff))| over each window
    win = int(FS * 1.0)  # 1-second windows
    n_win = n_total // win
    plv_per_window = np.zeros(n_win)
    fog_frac_per_window = np.zeros(n_win)
    for w in range(n_win):
        seg = phase_diff[w * win:(w + 1) * win]
        plv_per_window[w] = np.abs(np.mean(np.exp(1j * seg)))
        fog_frac_per_window[w] = fog_label[w * win:(w + 1) * win].mean()

    fog_windows = plv_per_window[fog_frac_per_window >= 0.5]
    free_windows = plv_per_window[fog_frac_per_window < 0.5]
    print(f"[{label}] windows: {len(fog_windows)} FOG-majority, {len(free_windows)} FOG-free-majority")
    if len(fog_windows) < 2 or len(free_windows) < 2:
        print(f"[{label}] too few windows in one class for a t-test -- skipping")
        return None

    t_stat, p_val = ttest_ind(fog_windows, free_windows, equal_var=False)
    print(f"[{label}] real EEG-beta/gait-band Phase-Locking Value: "
          f"FOG mean={fog_windows.mean():.4f} (n={len(fog_windows)}), "
          f"FOG-free mean={free_windows.mean():.4f} (n={len(free_windows)}), "
          f"Welch t={t_stat:.3f}, p={p_val:.4f}")
    return {
        "label": label, "n_total": n_total, "n_fog": n_fog,
        "plv_fog_mean": float(fog_windows.mean()), "plv_free_mean": float(free_windows.mean()),
        "t_stat": float(t_stat), "p_value": float(p_val),
        "n_fog_windows": len(fog_windows), "n_free_windows": len(free_windows),
    }


if __name__ == "__main__":
    import glob
    # Auto-discover every real task file across every downloaded subject folder
    # (fog_raw/<folder_id_prefix>/task_*.txt and the earlier fog_raw/subj{1,2}/
    # pulls), rather than a hand-picked list -- so this scales automatically as
    # download_all_fog.py finishes pulling the remaining subjects.
    paths = sorted(glob.glob("*/task_*.txt"))
    print(f"Found {len(paths)} real task files across all downloaded subject folders.\n")
    results = []
    for path in paths:
        label = path.replace("/", "_").replace("\\", "_").replace(".txt", "")
        r = analyze_subject(path, label)
        if r:
            results.append(r)
        print()

    if results:
        import json
        with open("fog_pilot_results.json", "w") as f:
            json.dump(results, f, indent=2)
        print("Saved real results to fog_pilot_results.json")
    else:
        print("No subject produced a valid windowed comparison (real, honest null outcome).")
