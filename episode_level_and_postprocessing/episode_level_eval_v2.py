"""Corrected episode-level FOG detection evaluation (review11 item #3): fixes
the leakage identified by external review in episode_level_eval.py, which
applied a single threshold averaged across all 5 outer folds to every
session. That average mixes information from folds whose training data
included the very session being evaluated. This version instead applies,
to each session, ONLY that session's own outer fold's real true-nested
threshold (from true_nested_threshold_results.json), derived entirely from
data that never saw that session. Reuses the identical real per-timestep
label reconstruction and event-detection logic from episode_level_eval.py
for a fair comparison; only the threshold-assignment step changes.
"""
import os, glob, json
import numpy as np
import pandas as pd

FS = 500.0
WIN = int(FS * 1.0)
LABEL_COL = 60
DL_DIR = os.path.dirname(__file__)
RESULTS_DIR = os.path.join(DL_DIR, "..", "_results", "round6_final")

# Real per-outer-fold true-nested thresholds (true_nested_threshold_results.json,
# VKLNet_proposed_attn, per_outer_fold[k]["threshold"], fold index k=0..4).
FOLD_THRESHOLDS = {
    0: 0.3297814428806305,
    1: 0.3116082549095154,
    2: 0.4021196663379669,
    3: 0.2665279805660248,
    4: 0.4594896137714386,
}
# Real session-to-outer-fold membership, exactly as reported in Table 8 /
# Section 4.9 of the paper (Fold 1..5 in the paper correspond to fold index 0..4 here).
SESSION_TO_FOLD = {
    "62f675ea": 0, "76aa9ec5": 0,
    "88b11fc8": 1, "dbd3b055": 1,
    "7eec735d": 2, "e52e83cd": 2, "f5efaabd": 2,
    "16b4d544": 3, "9eff1ca4": 3, "dca7446d": 3,
    "40c510ef": 4, "a93bf780": 4, "c8d8a762": 4,
}
OLD_MEAN_THRESHOLD = float(np.mean(list(FOLD_THRESHOLDS.values())))
print("Old (leaky) mean threshold:", OLD_MEAN_THRESHOLD)
print("Real per-fold thresholds:", FOLD_THRESHOLDS)

df = pd.read_pickle(os.path.join(DL_DIR, "fog_nonlinear_dataset_cache.pkl"))
proba = np.load(os.path.join(RESULTS_DIR, "VKLNet_proposed_attn_oof_proba.npy"))
assert len(proba) == len(df), (len(proba), len(df))

paths = sorted(glob.glob(os.path.join(DL_DIR, "fog_raw", "*", "task_*.txt")))
paths = [p for p in paths if os.sep + "subj1" + os.sep not in p and os.sep + "subj2" + os.sep not in p]

session_order = []
session_timestep_labels = {}
for p in paths:
    subj = os.path.basename(os.path.dirname(p))
    raw = pd.read_csv(p, header=None)
    label = raw.iloc[:, LABEL_COL].to_numpy(dtype=float)
    n = len(label)
    if n < WIN * 4:
        continue
    n_win = n // WIN
    label = label[:n_win * WIN]
    if subj not in session_timestep_labels:
        session_timestep_labels[subj] = []
        session_order.append(subj)
    session_timestep_labels[subj].append(label)

for s in session_timestep_labels:
    session_timestep_labels[s] = np.concatenate(session_timestep_labels[s])

row_idx = 0
subj_ranges = {}
for s in df["subject"].drop_duplicates().tolist():
    n_rows = int((df["subject"] == s).sum())
    subj_ranges[s] = (row_idx, row_idx + n_rows)
    row_idx += n_rows
assert row_idx == len(df)

missing_fold = [s for s in session_order if s in subj_ranges and s not in SESSION_TO_FOLD]
if missing_fold:
    raise RuntimeError(f"Sessions with no known fold membership: {missing_fold}")


def run_eval(threshold_fn):
    """threshold_fn(session_id) -> float threshold for that session's predictions."""
    results_per_session = {}
    total_recording_seconds = 0.0
    total_true_episodes = 0
    total_detected_episodes = 0
    total_false_alarms = 0
    all_delays = []

    for s in session_order:
        if s not in subj_ranges:
            continue
        r0, r1 = subj_ranges[s]
        sess_proba = proba[r0:r1]
        thresh_s = threshold_fn(s)
        sess_pred = (sess_proba >= thresh_s).astype(int)
        n_win = r1 - r0
        labels = session_timestep_labels[s][:n_win * WIN]
        total_recording_seconds += len(labels) / FS

        diffs = np.diff(labels.astype(int))
        onsets = np.where(diffs == 1)[0] + 1
        offsets = np.where(diffs == -1)[0] + 1
        if labels[0] == 1:
            onsets = np.concatenate([[0], onsets])
        if labels[-1] == 1:
            offsets = np.concatenate([offsets, [len(labels)]])
        episodes = list(zip(onsets.tolist(), offsets.tolist()))

        win_starts = np.arange(n_win) * WIN
        win_ends = win_starts + WIN

        detected_flags = []
        delays = []
        for (on, off) in episodes:
            overlap = (win_starts < off) & (win_ends > on) & (sess_pred == 1)
            detected = bool(overlap.any())
            detected_flags.append(detected)
            if detected:
                first_overlap_win = np.where(overlap)[0][0]
                delay_s = (win_starts[first_overlap_win] - on) / FS
                delays.append(delay_s)
        n_true = len(episodes)
        n_detected = sum(detected_flags)

        in_any_episode = np.zeros(n_win, dtype=bool)
        for (on, off) in episodes:
            ov = (win_starts < off) & (win_ends > on)
            in_any_episode |= ov
        fa_windows = (sess_pred == 1) & (~in_any_episode)
        fa_diff = np.diff(fa_windows.astype(int))
        fa_run_starts = np.where(fa_diff == 1)[0] + 1
        n_fa_runs = len(fa_run_starts) + (1 if fa_windows[0] else 0)

        results_per_session[s] = {
            "threshold_used": float(thresh_s),
            "n_true_episodes": n_true, "n_detected_episodes": n_detected,
            "n_false_alarm_events": int(n_fa_runs),
            "recording_seconds": float(len(labels) / FS),
            "mean_delay_s": float(np.mean(delays)) if delays else None,
        }
        total_true_episodes += n_true
        total_detected_episodes += n_detected
        total_false_alarms += n_fa_runs
        all_delays.extend(delays)

    episode_sensitivity = total_detected_episodes / total_true_episodes if total_true_episodes else None
    false_alarms_per_hour = total_false_alarms / (total_recording_seconds / 3600.0)
    mean_delay = float(np.mean(all_delays)) if all_delays else None
    median_delay = float(np.median(all_delays)) if all_delays else None
    return {
        "total_true_episodes": total_true_episodes,
        "total_detected_episodes": total_detected_episodes,
        "episode_sensitivity": episode_sensitivity,
        "total_false_alarm_events": total_false_alarms,
        "total_recording_hours": total_recording_seconds / 3600.0,
        "false_alarms_per_hour": false_alarms_per_hour,
        "mean_detection_delay_s": mean_delay,
        "median_detection_delay_s": median_delay,
        "n_delays": len(all_delays),
        "per_session": results_per_session,
    }


# Corrected, leakage-free: each session thresholded by its OWN outer fold's threshold.
corrected = run_eval(lambda s: FOLD_THRESHOLDS[SESSION_TO_FOLD[s]])
# Old, leaky: every session thresholded by the mean of all 5 folds' thresholds.
old_leaky = run_eval(lambda s: OLD_MEAN_THRESHOLD)

summary = {
    "criteria": {
        "detected": "an episode is counted as detected if at least one predicted-positive window overlaps the true episode interval",
        "false_alarm": "a contiguous run of predicted-positive windows that does not overlap any true episode, counted once per contiguous run",
        "delay": "time from true episode onset to the start of the first predicted-positive window overlapping that episode, in seconds",
    },
    "corrected_per_fold_threshold": corrected,
    "old_leaky_averaged_threshold": old_leaky,
    "fold_thresholds": FOLD_THRESHOLDS,
    "session_to_fold": SESSION_TO_FOLD,
    "old_mean_threshold": OLD_MEAN_THRESHOLD,
}
with open(os.path.join(RESULTS_DIR, "episode_level_results_v2_corrected.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("\n=== CORRECTED (per-session own-fold threshold) ===")
print("Episode sensitivity:", corrected["episode_sensitivity"],
      f"({corrected['total_detected_episodes']}/{corrected['total_true_episodes']})")
print("False alarms/hour:", corrected["false_alarms_per_hour"])
print("Mean delay (s):", corrected["mean_detection_delay_s"])
print("\n=== OLD LEAKY (averaged threshold) for comparison ===")
print("Episode sensitivity:", old_leaky["episode_sensitivity"],
      f"({old_leaky['total_detected_episodes']}/{old_leaky['total_true_episodes']})")
print("False alarms/hour:", old_leaky["false_alarms_per_hour"])
print("Mean delay (s):", old_leaky["mean_detection_delay_s"])
print("\nSaved to", os.path.join(RESULTS_DIR, "episode_level_results_v2_corrected.json"))
