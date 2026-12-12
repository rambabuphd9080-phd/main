"""
Review-requested fix: the paper's existing bootstrap significance tests
(stats_tests.compare_models) resample individual WINDOWS, but windows from
the same subject are correlated (clustered data) -- a reviewer correctly
flagged this as a methodological gap. This recomputes AUC-difference
confidence intervals via a SUBJECT-level cluster bootstrap instead: resample
the 13 real subjects with replacement, pool all windows belonging to the
resampled subjects, recompute AUC on that pooled resample. Uses the real,
already-saved pooled OOF prediction arrays (oof_proba) and the real subject
column from fog_nonlinear_dataset_cache.pkl -- no synthetic data.
"""
import os, json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "_results", "round6_final")
N_BOOT = 2000
SEED = 0


def subject_cluster_bootstrap(y, proba_a, proba_b, subjects, n_boot=N_BOOT, seed=SEED):
    rng = np.random.RandomState(seed)
    uniq_subjects = np.unique(subjects)
    n_sub = len(uniq_subjects)
    subj_to_idx = {s: np.where(subjects == s)[0] for s in uniq_subjects}

    observed_diff = roc_auc_score(y, proba_a) - roc_auc_score(y, proba_b)

    diffs = []
    for b in range(n_boot):
        sampled_subjects = rng.choice(uniq_subjects, size=n_sub, replace=True)
        idx = np.concatenate([subj_to_idx[s] for s in sampled_subjects])
        y_b = y[idx]
        if y_b.min() == y_b.max():
            continue  # degenerate resample (all one class), skip
        try:
            auc_a = roc_auc_score(y_b, proba_a[idx])
            auc_b = roc_auc_score(y_b, proba_b[idx])
        except ValueError:
            continue
        diffs.append(auc_a - auc_b)
    diffs = np.array(diffs)
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    p_value = float(2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {
        "n_subjects": int(n_sub),
        "n_boot_valid": int(len(diffs)),
        "observed_auc_diff": float(observed_diff),
        "ci95_diff": [float(ci_lo), float(ci_hi)],
        "p_value_approx": p_value,
    }


if __name__ == "__main__":
    df = pd.read_pickle(os.path.join(os.path.dirname(__file__), "fog_nonlinear_dataset_cache.pkl"))
    y = df["y"].values
    subjects = df["subject"].values

    proba = {}
    for m in ["VKLNet_proposed", "CrossAttn", "NaiveConcat", "LogisticRegression"]:
        proba[m] = np.load(os.path.join(RESULTS_DIR, f"{m}_oof_proba.npy"))
    # attention variant added after the fact if available
    attn_path = os.path.join(RESULTS_DIR, "VKLNet_proposed_attn_oof_proba.npy")
    if os.path.exists(attn_path):
        proba["VKLNet_proposed_attn"] = np.load(attn_path)

    primary = "VKLNet_proposed_attn" if "VKLNet_proposed_attn" in proba else "VKLNet_proposed"
    results = {}
    for m in proba:
        if m == primary:
            continue
        res = subject_cluster_bootstrap(y, proba[primary], proba[m], subjects)
        results[m] = res
        print(f"{primary} vs {m}: subject-level AUC diff={res['observed_auc_diff']:.4f}, "
              f"95% CI={res['ci95_diff']}, p~{res['p_value_approx']:.4f} "
              f"(n_subjects={res['n_subjects']})")

    with open(os.path.join(RESULTS_DIR, "subject_level_bootstrap_results.json"), "w") as f:
        json.dump({"primary": primary, "results": results}, f, indent=2)
    print(f"\nSaved to {RESULTS_DIR}/subject_level_bootstrap_results.json")
