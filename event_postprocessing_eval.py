"""Item B/Task 1: event-level temporal post-processing to reduce the real
199.4 false-alarms/hour rate reported in episode_level_results_v2_corrected.json
(VKLNet_proposed_attn, per-outer-fold true-nested thresholds).

Reuses the identical real per-timestep label reconstruction, real per-fold
thresholds (true_nested_threshold_results.json / FOLD_THRESHOLDS below, taken
directly from episode_level_eval_v2.py), and real session-to-fold membership
from episode_level_eval_v2.py -- only the post-processing step (applied to the
already-thresholded binary window predictions, per session) is new.

Leakage-safe parameter selection: for each of the 5 outer folds, the
post-processing hyperparameter (min-duration windows / hysteresis exit
threshold / refractory windows) is chosen by grid search using ONLY the
sessions belonging to the OTHER 4 folds (i.e. picking the parameter value
that gives the best mean per-session F1 across those other-fold sessions),
then that single selected value is applied, frozen, to the held-out fold's
own sessions. No parameter is ever chosen by looking at the held-out fold's
own labels.
"""
import os, glob, json
import numpy as np
import pandas as pd

FS = 500.0
WIN = int(FS * 1.0)
LABEL_COL = 60
DL_DIR = os.path.dirname(__file__)
RESULTS_DIR = os.path.join(DL_DIR, "..", "_results", "round6_final")

FOLD_THRESHOLDS = {
    0: 0.3297814428806305, 1: 0.3116082549095154, 2: 0.4021196663379669,
    3: 0.2665279805660248, 4: 0.4594896137714386,
}
SESSION_TO_FOLD = {
    "62f675ea": 0, "76aa9ec5": 0,
    "88b11fc8": 1, "dbd3b055": 1,
    "7eec735d": 2, "e52e83cd": 2, "f5efaabd": 2,
    "16b4d544": 3, "9eff1ca4": 3, "dca7446d": 3,
    "40c510ef": 4, "a93bf780": 4, "c8d8a762": 4,
}

df = pd.read_pickle(os.path.join(DL_DIR, "fog_nonlinear_dataset_cache.pkl"))
proba = np.load(os.path.join(RESULTS_DIR, "VKLNet_proposed_attn_oof_proba.npy"))
assert len(proba) == len(df)

paths = sorted(glob.glob(os.path.join(DL_DIR, "fog_raw", "*", "task_*.txt")))
paths = [p for p in paths if os.sep + "subj1" + os.sep not in p and os.sep + "subj2" + os.sep not in p]

session_order, session_timestep_labels = [], {}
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


def session_pred(s, extra=None):
    """Raw per-window binary predictions for session s, before post-processing."""
    r0, r1 = subj_ranges[s]
    sess_proba = proba[r0:r1]
    thresh = FOLD_THRESHOLDS[SESSION_TO_FOLD[s]]
    return (sess_proba >= thresh).astype(int), sess_proba, thresh


def episodes_for(s):
    r0, r1 = subj_ranges[s]
    n_win = r1 - r0
    labels = session_timestep_labels[s][:n_win * WIN]
    diffs = np.diff(labels.astype(int))
    onsets = np.where(diffs == 1)[0] + 1
    offsets = np.where(diffs == -1)[0] + 1
    if labels[0] == 1:
        onsets = np.concatenate([[0], onsets])
    if labels[-1] == 1:
        offsets = np.concatenate([offsets, [len(labels)]])
    return list(zip(onsets.tolist(), offsets.tolist())), labels


# --- post-processing operators (applied to a per-window binary sequence) ---

def apply_min_duration(pred, min_run):
    if min_run <= 1:
        return pred.copy()
    out = pred.copy()
    diffs = np.diff(np.concatenate([[0], pred, [0]]))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    for st, en in zip(starts, ends):
        if en - st < min_run:
            out[st:en] = 0
    return out


def apply_hysteresis(sess_proba, enter_thresh, exit_thresh):
    out = np.zeros(len(sess_proba), dtype=int)
    state = 0
    for i, p in enumerate(sess_proba):
        if state == 0 and p >= enter_thresh:
            state = 1
        elif state == 1 and p < exit_thresh:
            state = 0
        out[i] = state
    return out


def apply_refractory(pred, refractory_windows):
    if refractory_windows <= 0:
        return pred.copy()
    out = pred.copy()
    diffs = np.diff(np.concatenate([[0], pred, [0]]))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    last_alarm_end = -10**9
    for st, en in zip(starts, ends):
        if st - last_alarm_end < refractory_windows:
            out[st:en] = 0
        else:
            last_alarm_end = en
    return out


def session_metrics(s, pred):
    """Episode-level metrics for one session given its post-processed binary pred."""
    episodes, labels = episodes_for(s)
    r0, r1 = subj_ranges[s]
    n_win = r1 - r0
    win_starts = np.arange(n_win) * WIN
    win_ends = win_starts + WIN
    detected, delays = 0, []
    for (on, off) in episodes:
        overlap = (win_starts < off) & (win_ends > on) & (pred == 1)
        if overlap.any():
            detected += 1
            fi = np.where(overlap)[0][0]
            delays.append((win_starts[fi] - on) / FS)
    in_any = np.zeros(n_win, dtype=bool)
    for (on, off) in episodes:
        in_any |= (win_starts < off) & (win_ends > on)
    fa_windows = (pred == 1) & (~in_any)
    fa_diff = np.diff(fa_windows.astype(int))
    n_fa_runs = len(np.where(fa_diff == 1)[0]) + (1 if fa_windows[0] else 0)
    n_true = len(episodes)
    precision_proxy = detected / max(detected + n_fa_runs, 1)
    recall = detected / n_true if n_true else None
    f1 = (2 * precision_proxy * recall / (precision_proxy + recall)
          if (recall is not None and (precision_proxy + recall) > 0) else 0.0)
    return {
        "n_true": n_true, "detected": detected, "n_fa_runs": int(n_fa_runs),
        "recording_hours": len(labels) / FS / 3600.0, "delays": delays, "f1_proxy": f1,
    }


def aggregate(sessions, pred_fn):
    tot_true = tot_det = tot_fa = 0
    tot_hours = 0.0
    all_delays = []
    for s in sessions:
        pred, sess_proba, thresh = pred_fn(s)
        m = session_metrics(s, pred)
        tot_true += m["n_true"]; tot_det += m["detected"]; tot_fa += m["n_fa_runs"]
        tot_hours += m["recording_hours"]; all_delays.extend(m["delays"])
    sens = tot_det / tot_true if tot_true else None
    fa_per_hr = tot_fa / tot_hours if tot_hours else None
    return {
        "episode_sensitivity": sens, "total_detected": tot_det, "total_true": tot_true,
        "false_alarms_per_hour": fa_per_hr, "mean_delay_s": float(np.mean(all_delays)) if all_delays else None,
        "n_fa": tot_fa, "hours": tot_hours,
    }


def mean_f1_over_sessions(sessions, pred_fn):
    f1s = [session_metrics(s, pred_fn(s)[0])["f1_proxy"] for s in sessions]
    return float(np.mean(f1s))


all_sessions = session_order
fold_of = SESSION_TO_FOLD

results = {}

# Baseline (no post-processing), for reference -- should match episode_level_results_v2_corrected.json
baseline = aggregate(all_sessions, lambda s: session_pred(s))
results["baseline_no_postprocessing"] = baseline
print("Baseline (no post-processing):", baseline["episode_sensitivity"], baseline["false_alarms_per_hour"], baseline["mean_delay_s"])


def nested_select_and_apply(param_grid, pred_fn_factory):
    """For each outer fold, select best param on the OTHER folds' sessions
    (by mean per-session F1 proxy), then apply that frozen param to this
    fold's own held-out sessions. Returns per-fold chosen params + pooled
    aggregate metrics across all sessions (each scored under its own
    fold-selected param)."""
    chosen = {}
    per_session_pred = {}
    for fold in range(5):
        other_sessions = [s for s in all_sessions if fold_of[s] != fold]
        held_sessions = [s for s in all_sessions if fold_of[s] == fold]
        best_param, best_f1 = None, -1
        for param in param_grid:
            pred_fn = pred_fn_factory(param)
            f1 = mean_f1_over_sessions(other_sessions, pred_fn)
            if f1 > best_f1:
                best_f1, best_param = f1, param
        chosen[fold] = {"param": best_param, "selection_f1_other_folds": best_f1}
        pred_fn = pred_fn_factory(best_param)
        for s in held_sessions:
            per_session_pred[s] = pred_fn(s)[0]
    agg = aggregate(all_sessions, lambda s: (per_session_pred[s], None, None))
    return chosen, agg


# --- Task A: minimum positive-duration requirement ---
min_dur_grid = [1, 2, 3, 4, 5, 7, 10]
def min_dur_factory(min_run):
    def pred_fn(s):
        raw_pred, sess_proba, thresh = session_pred(s)
        return apply_min_duration(raw_pred, min_run), sess_proba, thresh
    return pred_fn
chosen_min_dur, agg_min_dur = nested_select_and_apply(min_dur_grid, min_dur_factory)
results["min_duration"] = {"chosen_per_fold": chosen_min_dur, "pooled": agg_min_dur, "grid": min_dur_grid}
print("Min-duration pooled:", agg_min_dur["episode_sensitivity"], agg_min_dur["false_alarms_per_hour"], agg_min_dur["mean_delay_s"], "chosen:", {k: v["param"] for k, v in chosen_min_dur.items()})

# --- Task B: hysteresis thresholding (exit_thresh = enter_thresh * factor, factor<1 -> easier to stay in) ---
hyst_grid = [1.0, 0.95, 0.90, 0.85, 0.80, 0.70]
def hyst_factory(factor):
    def pred_fn(s):
        raw_pred, sess_proba, enter_t = session_pred(s)
        exit_t = enter_t * factor
        return apply_hysteresis(sess_proba, enter_t, exit_t), sess_proba, enter_t
    return pred_fn
chosen_hyst, agg_hyst = nested_select_and_apply(hyst_grid, hyst_factory)
results["hysteresis"] = {"chosen_per_fold": chosen_hyst, "pooled": agg_hyst, "grid": hyst_grid}
print("Hysteresis pooled:", agg_hyst["episode_sensitivity"], agg_hyst["false_alarms_per_hour"], agg_hyst["mean_delay_s"], "chosen:", {k: v["param"] for k, v in chosen_hyst.items()})

# --- Task C: refractory period between alarms (windows, 1 window = 1.0s) ---
refr_grid = [0, 1, 2, 3, 5, 8, 12]
def refr_factory(refr_win):
    def pred_fn(s):
        raw_pred, sess_proba, thresh = session_pred(s)
        return apply_refractory(raw_pred, refr_win), sess_proba, thresh
    return pred_fn
chosen_refr, agg_refr = nested_select_and_apply(refr_grid, refr_factory)
results["refractory"] = {"chosen_per_fold": chosen_refr, "pooled": agg_refr, "grid": refr_grid}
print("Refractory pooled:", agg_refr["episode_sensitivity"], agg_refr["false_alarms_per_hour"], agg_refr["mean_delay_s"], "chosen:", {k: v["param"] for k, v in chosen_refr.items()})

# --- Combined: min-duration + refractory (both nested-selected jointly via grid) ---
combo_grid = [(m, r) for m in [1, 2, 3, 5] for r in [0, 2, 5, 8]]
def combo_factory(params):
    min_run, refr_win = params
    def pred_fn(s):
        raw_pred, sess_proba, thresh = session_pred(s)
        p1 = apply_min_duration(raw_pred, min_run)
        p2 = apply_refractory(p1, refr_win)
        return p2, sess_proba, thresh
    return pred_fn
chosen_combo, agg_combo = nested_select_and_apply(combo_grid, combo_factory)
results["combined_mindur_refractory"] = {"chosen_per_fold": {k: {"param": list(v["param"]), "selection_f1_other_folds": v["selection_f1_other_folds"]} for k, v in chosen_combo.items()}, "pooled": agg_combo, "grid": [list(g) for g in combo_grid]}
print("Combined pooled:", agg_combo["episode_sensitivity"], agg_combo["false_alarms_per_hour"], agg_combo["mean_delay_s"], "chosen:", {k: v["param"] for k, v in chosen_combo.items()})

results["methodology_note"] = (
    "Leakage-safe nested selection: for each of the 5 outer folds, each post-processing "
    "hyperparameter was chosen by grid search maximizing mean per-session episode-level F1 "
    "proxy computed ONLY on the other 4 folds' sessions, then applied frozen to that fold's "
    "own held-out sessions. No parameter was chosen using the held-out fold's own labels. "
    "Baseline reuses the identical real per-fold true-nested thresholds and session-to-fold "
    "membership as episode_level_results_v2_corrected.json."
)
with open(os.path.join(RESULTS_DIR, "event_postprocessing_results.json"), "w") as f:
    json.dump(results, f, indent=2, default=str)
print("\nSaved to", os.path.join(RESULTS_DIR, "event_postprocessing_results.json"))
