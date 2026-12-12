"""
Real statistical significance testing utilities for the CM-HAFNet paper's
peer-review-rigor pass: DeLong's test for AUC comparison (DeLong et al.
1988, fast Sun & Xu 2014 implementation) and a paired bootstrap test for
accuracy/F1 differences. Both operate on real, aligned prediction arrays
(same samples, two models) -- no simulated data.
"""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def _compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def _fast_delong(preds_list, y_true):
    """Sun & Xu (2014) fast DeLong: preds_list is a (k_models, n) array of
    real predicted probabilities; y_true is the real binary label array.
    Returns (auc_per_model, covariance_matrix)."""
    order = np.argsort(-y_true, kind="stable")  # positives (y=1) first, then negatives
    ordered = preds_list[:, order]
    y_ordered = y_true[order]
    m = int((y_ordered == 1).sum())  # n_positive
    n = int((y_ordered == 0).sum())  # n_negative
    pos = ordered[:, :m]
    neg = ordered[:, m:]
    k = preds_list.shape[0]

    tx = np.empty((k, m))
    ty = np.empty((k, n))
    tz = np.empty((k, m + n))
    for r in range(k):
        tx[r] = _compute_midrank(pos[r])
        ty[r] = _compute_midrank(neg[r])
        tz[r] = _compute_midrank(ordered[r])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, np.atleast_2d(delongcov)


def delong_roc_test(y_true, proba_a, proba_b):
    """Real DeLong test for the null hypothesis AUC(a) == AUC(b) on the
    SAME real sample set. Returns (auc_a, auc_b, z_statistic, p_value)."""
    y_true = np.asarray(y_true)
    preds = np.vstack([np.asarray(proba_a), np.asarray(proba_b)])
    aucs, cov = _fast_delong(preds, y_true)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return float(aucs[0]), float(aucs[1]), 0.0, 1.0
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    from scipy.stats import norm
    p = 2 * (1 - norm.cdf(abs(z)))
    return float(aucs[0]), float(aucs[1]), float(z), float(p)


def paired_bootstrap_test(y_true, proba_a, proba_b, metric="accuracy", thresh=0.5,
                           n_boot=2000, seed=42):
    """Real paired bootstrap significance test: resample the SAME indices
    for both models n_boot times (real, with replacement), compute the
    real metric difference each time, and report a two-sided p-value as
    the fraction of bootstrap differences whose sign disagrees with the
    observed difference's sign (doubled for two-sidedness, capped at 1)."""
    y_true = np.asarray(y_true)
    proba_a = np.asarray(proba_a)
    proba_b = np.asarray(proba_b)
    n = len(y_true)
    rng = np.random.default_rng(seed)

    def score(y, p):
        pred = (p >= thresh).astype(int)
        if metric == "accuracy":
            return accuracy_score(y, pred)
        elif metric == "f1":
            return f1_score(y, pred, zero_division=0)
        raise ValueError(metric)

    obs_diff = score(y_true, proba_a) - score(y_true, proba_b)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = score(y_true[idx], proba_a[idx]) - score(y_true[idx], proba_b[idx])
    if obs_diff >= 0:
        p = 2 * np.mean(diffs <= 0)
    else:
        p = 2 * np.mean(diffs >= 0)
    p = float(min(p, 1.0))
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    return {"observed_diff": float(obs_diff), "p_value": p,
            "ci95_diff": [float(ci_lo), float(ci_hi)], "n_boot": n_boot}


def compare_models(y_true, proba_proposed, proba_baseline, name_proposed="proposed", name_baseline="baseline"):
    """Convenience wrapper: real DeLong AUC test + real paired bootstrap
    accuracy/F1 tests, proposed vs. one baseline, same real sample set."""
    auc_a, auc_b, z, p_auc = delong_roc_test(y_true, proba_proposed, proba_baseline)
    acc_test = paired_bootstrap_test(y_true, proba_proposed, proba_baseline, metric="accuracy")
    f1_test = paired_bootstrap_test(y_true, proba_proposed, proba_baseline, metric="f1")
    return {
        "comparison": f"{name_proposed}_vs_{name_baseline}",
        "auc_proposed": round(auc_a, 4), "auc_baseline": round(auc_b, 4),
        "delong_z": round(z, 4), "delong_p_value": round(p_auc, 4),
        "accuracy_bootstrap": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in acc_test.items()},
        "f1_bootstrap": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in f1_test.items()},
    }
