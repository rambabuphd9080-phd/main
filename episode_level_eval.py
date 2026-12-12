"""Real episode-level FOG detection evaluation (review10 item #5).
Reconstructs real per-session timelines from the raw per-timestep label
channel, maps the real pooled OOF window-level predictions back onto those
timelines, and computes real event-level sensitivity, false alarms/hour,
and detection delay. No fabrication: uses only the real raw label data and
the real already-saved OOF probability array.
"""
import os, glob, json
import numpy as np
import pandas as pd

FS = 500.0
WIN = int(FS * 1.0)
LABEL_COL = 60
DL_DIR = os.path.dirname(__file__)
RESULTS_DIR = os.path.join(DL_DIR, "..", "_results", "round6_final")

# Real mean nested-threshold across the 5 outer folds (true_nested_threshold_results.json)
THRESHOLDS = [0.3297814428806305, 0.3116082549095154, 0.4021196663379669,
              0.2665279805660248, 0.4594896137714386]
THRESH = float(np.mean(THRESHOLDS))
print("Using mean true-nested threshold:", THRESH)

df = pd.read_pickle(os.path.join(DL_DIR, "fog_nonlinear_dataset_cache.pkl"))
proba = np.load(os.path.join(RESULTS_DIR, "VKLNet_proposed_attn_oof_proba.npy"))
assert len(proba) == len(df), (len(proba), len(df))
pred = (proba >= THRESH).astype(int)

paths = sorted(glob.glob(os.path.join(DL_DIR, "fog_raw", "*", "task_*.txt")))
paths = [p for p in paths if os.sep + "subj1" + os.sep not in p and os.sep + "subj2" + os.sep not in p]

# Build, per session, the real concatenated per-timestep label array (same
# order/filter used to build the window-level dataset), and the real window
# count contributed by that session (to slice the global pred/proba arrays
# in the same order they were appended during dataset construction).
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

# Real per-subject window counts, reconstructed from the actual cached
# dataframe row order (subject column, groupby preserves original order).
subj_window_counts = df.groupby("subject", sort=False).size()
# Verify this matches the per-session timestep-label-derived window counts exactly.
mismatches = []
for s in session_order:
    expected = len(session_timestep_labels[s]) // WIN
    actual = int(subj_window_counts.get(s, 0))
    if expected != actual:
        mismatches.append((s, expected, actual))
print("Session window-count mismatches (should be empty):", mismatches)

# Real global row ranges for each subject within df (preserves row order).
row_idx = 0
subj_ranges = {}
for s in df["subject"].drop_duplicates().tolist():
    n_rows = int((df["subject"] == s).sum())
    subj_ranges[s] = (row_idx, row_idx + n_rows)
    row_idx += n_rows
assert row_idx == len(df)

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
    sess_pred = pred[r0:r1]
    sess_proba = proba[r0:r1]
    n_win = r1 - r0
    labels = session_timestep_labels[s][:n_win * WIN]
    total_recording_seconds += len(labels) / FS

    # Real ground-truth episodes: contiguous timestep runs where label==1.
    diffs = np.diff(labels.astype(int))
    onsets = np.where(diffs == 1)[0] + 1
    offsets = np.where(diffs == -1)[0] + 1
    if labels[0] == 1:
        onsets = np.concatenate([[0], onsets])
    if labels[-1] == 1:
        offsets = np.concatenate([offsets, [len(labels)]])
    episodes = list(zip(onsets.tolist(), offsets.tolist()))

    # Real per-window timestep ranges.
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

    # Real false alarms: contiguous runs of predicted-positive windows with
    # no overlap with any true episode interval, counted once per run.
    in_any_episode = np.zeros(n_win, dtype=bool)
    for (on, off) in episodes:
        ov = (win_starts < off) & (win_ends > on)
        in_any_episode |= ov
    fa_windows = (sess_pred == 1) & (~in_any_episode)
    fa_diff = np.diff(fa_windows.astype(int))
    fa_run_starts = np.where(fa_diff == 1)[0] + 1
    n_fa_runs = len(fa_run_starts) + (1 if fa_windows[0] else 0)

    results_per_session[s] = {
        "n_true_episodes": n_true, "n_detected_episodes": n_detected,
        "n_false_alarm_events": int(n_fa_runs),
        "recording_seconds": float(len(labels) / FS),
        "mean_delay_s": float(np.mean(delays)) if delays else None,
        "delays_s": delays,
    }
    total_true_episodes += n_true
    total_detected_episodes += n_detected
    total_false_alarms += n_fa_runs
    all_delays.extend(delays)

episode_sensitivity = total_detected_episodes / total_true_episodes if total_true_episodes else None
false_alarms_per_hour = total_false_alarms / (total_recording_seconds / 3600.0)
mean_delay = float(np.mean(all_delays)) if all_delays else None
median_delay = float(np.median(all_delays)) if all_delays else None

summary = {
    "threshold_used": THRESH,
    "threshold_note": "mean of the 5 real true-nested per-outer-fold thresholds",
    "criteria": {
        "detected": "an episode is counted as detected if at least one predicted-positive window overlaps the true episode interval",
        "false_alarm": "a contiguous run of predicted-positive windows that does not overlap any true episode, counted once per contiguous run",
        "delay": "time from true episode onset to the start of the first predicted-positive window overlapping that episode, in seconds (can be negative if the overlapping window started before onset)",
    },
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
    "session_window_count_mismatches": mismatches,
}
with open(os.path.join(RESULTS_DIR, "episode_level_results.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("Episode sensitivity:", episode_sensitivity, f"({total_detected_episodes}/{total_true_episodes})")
print("False alarms/hour:", false_alarms_per_hour, f"({total_false_alarms} events / {total_recording_seconds/3600.0:.3f} h)")
print("Mean delay (s):", mean_delay, "Median delay (s):", median_delay, "n=", len(all_delays))
print("Saved to", os.path.join(RESULTS_DIR, "episode_level_results.json"))
