"""
stats.py. Statistics for model evaluation.

Reusable helpers so the evaluation notebooks (08, 09, and the downstream analyses) share
one tested implementation:
  * roc_auc_delong        -- AUC with a DeLong variance / CI
  * delong_test           -- paired DeLong test for the difference between two AUCs on the
                             same patients (the 12-lead vs Lead I comparison)
  * bootstrap_ci          -- stratified bootstrap CI for any metric
  * paired_bootstrap_diff -- paired bootstrap CI + p for a difference between two models
  * operating_point       -- Youden threshold and the sens/spec/PPV/NPV it implies
  * ppv_npv_at_prevalence -- PPV/NPV, work-ups per true case (1/PPV) and number needed to
                             screen (1/(prevalence x sensitivity)) at an arbitrary prevalence

The DeLong code is the fast algorithm of Sun & Xu (2014). Its point estimate is checked
against sklearn in notebook/unit tests.
"""
from __future__ import annotations
import numpy as np


# ----------------------------------------------------------------------------- DeLong
def _midrank(x):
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


def _fast_delong(preds_sorted_T, m):
    """preds_sorted_T: (k, n) scores with the m positives first. Returns (aucs, cov)."""
    n_total = preds_sorted_T.shape[1]
    n = n_total - m
    pos = preds_sorted_T[:, :m]
    neg = preds_sorted_T[:, m:]
    k = preds_sorted_T.shape[0]
    tx = np.empty([k, m]); ty = np.empty([k, n]); tz = np.empty([k, n_total])
    for r in range(k):
        tx[r, :] = _midrank(pos[r, :])
        ty[r, :] = _midrank(neg[r, :])
        tz[r, :] = _midrank(preds_sorted_T[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / m + sy / n
    return aucs, np.atleast_2d(cov)


def _prep(y_true, *scores):
    y = np.asarray(y_true).astype(int)
    order = np.argsort(-y)              # positives (1) first
    m = int(y.sum())
    preds = np.vstack([np.asarray(s, dtype=float)[order] for s in scores])
    return preds, m


def roc_auc_delong(y_true, y_score, alpha=0.95):
    """Return (auc, (lo, hi)) with a DeLong 95% CI."""
    from scipy import stats
    preds, m = _prep(y_true, y_score)
    aucs, cov = _fast_delong(preds, m)
    auc = float(aucs[0]); var = float(cov[0, 0])
    se = np.sqrt(var)
    z = stats.norm.ppf(1 - (1 - alpha) / 2)
    lo, hi = auc - z * se, auc + z * se
    return auc, (max(0.0, lo), min(1.0, hi))


def delong_test(y_true, score_1, score_2):
    """Paired DeLong test comparing two AUCs on the same patients.

    Returns dict(auc1, auc2, diff, z, p) where diff = auc1 - auc2 and p is two-sided.
    """
    from scipy import stats
    preds, m = _prep(y_true, score_1, score_2)
    aucs, cov = _fast_delong(preds, m)
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    if var <= 0:
        z = 0.0 if diff == 0 else np.inf * np.sign(diff)
        p = 1.0 if diff == 0 else 0.0
    else:
        z = diff / np.sqrt(var)
        p = 2 * stats.norm.sf(abs(z))
    se = float(np.sqrt(var)) if var > 0 else 0.0
    zc = stats.norm.ppf(0.975)
    return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "diff": diff, "se": se,
            "diff_lo": diff - zc * se, "diff_hi": diff + zc * se, "z": float(z), "p": float(p)}


# ------------------------------------------------------------------------- bootstrap
def bootstrap_ci(y_true, y_score, metric_fn, n_boot=2000, seed=0, alpha=0.95):
    """Stratified bootstrap CI for metric_fn(y, p). Returns (point, lo, hi)."""
    y = np.asarray(y_true).astype(int); p = np.asarray(y_score, dtype=float)
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    point = metric_fn(y, p)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos), replace=True),
                              rng.choice(neg, len(neg), replace=True)])
        vals[b] = metric_fn(y[idx], p[idx])
    lo, hi = np.percentile(vals, [100 * (1 - alpha) / 2, 100 * (1 + alpha) / 2])
    return float(point), float(lo), float(hi)


def paired_bootstrap_diff(y_true, score_1, score_2, metric_fn, n_boot=2000, seed=0, alpha=0.95):
    """Paired stratified bootstrap for metric_fn(.,score_1) - metric_fn(.,score_2).

    Resamples patients (same resample for both models). Returns dict(diff, lo, hi, p).
    """
    y = np.asarray(y_true).astype(int)
    p1 = np.asarray(score_1, dtype=float); p2 = np.asarray(score_2, dtype=float)
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    point = metric_fn(y, p1) - metric_fn(y, p2)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos), replace=True),
                              rng.choice(neg, len(neg), replace=True)])
        diffs[b] = metric_fn(y[idx], p1[idx]) - metric_fn(y[idx], p2[idx])
    lo, hi = np.percentile(diffs, [100 * (1 - alpha) / 2, 100 * (1 + alpha) / 2])
    # add-one smoothing so a strong effect reports p < 1/n_boot rather than exactly 0
    p_two = 2 * min(((diffs <= 0).sum() + 1) / (n_boot + 1),
                    ((diffs >= 0).sum() + 1) / (n_boot + 1))
    return {"diff": float(point), "lo": float(lo), "hi": float(hi), "p": float(min(1.0, p_two))}


# ----------------------------------------------------------------- operating points
def operating_point(y_true, y_score, threshold=None):
    """Confusion-derived metrics at a threshold. If threshold is None, use Youden's J."""
    y = np.asarray(y_true).astype(int); p = np.asarray(y_score, dtype=float)
    if threshold is None:
        from sklearn.metrics import roc_curve
        fpr, tpr, thr = roc_curve(y, p)
        threshold = float(thr[np.argmax(tpr - fpr)])
    pred = (p >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) else float("nan")
    npv = tn / (tn + fn) if (tn + fn) else float("nan")
    return {"threshold": float(threshold), "sensitivity": sens, "specificity": spec,
            "ppv": ppv, "npv": npv, "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def ppv_npv_at_prevalence(sensitivity, specificity, prevalence):
    """Re-base PPV/NPV (and number-needed-to-screen) to a target prevalence via Bayes."""
    se, sp, pi = sensitivity, specificity, prevalence
    ppv = se * pi / (se * pi + (1 - sp) * (1 - pi)) if (se * pi + (1 - sp) * (1 - pi)) else float("nan")
    npv = sp * (1 - pi) / (sp * (1 - pi) + (1 - se) * pi) if (sp * (1 - pi) + (1 - se) * pi) else float("nan")
    workups = 1.0 / ppv if ppv and ppv > 0 else float("nan")       # test-positives worked up per true case found
    nns = 1.0 / (pi * se) if pi * se > 0 else float("nan")         # people screened per true case detected
    return {"prevalence": pi, "ppv": ppv, "npv": npv,
            "workups_per_true_case": workups, "number_needed_to_screen": nns}
