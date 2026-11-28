"""
arch_compare.py. Helpers for the post hoc architecture-robustness comparison (compare_cnn.py).

Pure numpy, pandas and sklearn. No TensorFlow.
"""
from __future__ import annotations
import json, re
from pathlib import Path
import numpy as np
import pandas as pd

DID_N_BOOT = 2000
DID_SEED = 20261123
SIMILAR_MARGIN = 0.015        # "similar to the ResNet" if the whole DiD 95% CI lies within +/- this


def did_bootstrap(y, a12, a1, b12, b1, n_boot=DID_N_BOOT, seed=DID_SEED, alpha=0.95):
    """Difference-in-differences of AUC gaps, [AUC(a12) - AUC(a1)] - [AUC(b12) - AUC(b1)], on the same patients,
    with a percentile CI from a patient-level paired bootstrap stratified by outcome (cases and controls resampled
    separately, one resample shared by all four scores and the models fixed, i.e. predictions are not refitted).
    Same resampling scheme as stats.paired_bootstrap_diff. Returns dict(did, lo, hi, n_boot, seed). No p-value."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y).astype(int)
    S = [np.asarray(s, dtype=float) for s in (a12, a1, b12, b1)]
    if not all(len(s) == len(y) for s in S):
        raise ValueError("score and label lengths differ")

    def did(idx):
        yy = y[idx]
        a = [roc_auc_score(yy, s[idx]) for s in S]
        return (a[0] - a[1]) - (a[2] - a[3])

    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    point = did(np.arange(len(y)))
    reps = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        reps[b] = did(idx)
    lo, hi = np.percentile(reps, [100 * (1 - alpha) / 2, 100 * (1 + alpha) / 2])
    return {"did": float(point), "lo": float(lo), "hi": float(hi), "n_boot": int(n_boot), "seed": int(seed),
            "method": "patient-level paired bootstrap stratified by outcome, percentile CI, models fixed"}


def relative_loss(auc12, auc1):
    """Relative loss of Lead I: (AUC12 - AUCI) / (AUC12 - 0.5)."""
    if auc12 <= 0.5:
        return None
    return float((auc12 - auc1) / (auc12 - 0.5))


def primary_flags(lo, hi):
    """'persists' if the lower 95% bound > 0, 'reversed' if the upper bound < 0, otherwise 'inconclusive'.
    Rule fixed before the analysis was run. Three separate fields (exactly one is True) plus the label."""
    persists, reversed_ = bool(lo > 0), bool(hi < 0)
    return {"persists_lower_bound_gt_0": persists, "reversed_upper_bound_lt_0": reversed_,
            "inconclusive": not (persists or reversed_),
            "result": "persists" if persists else ("reversed" if reversed_ else "inconclusive")}


def training_adequacy(model_dir, n_folds=5):
    """Per fold: epochs run and best epoch (fold{f}_complete.json), train and validation AUC at the best epoch
    (fold{f}_history.csv). Training AUC is Keras' running mean over the epoch, with dropout active."""
    d = Path(model_dir)
    rows = []
    for f in range(n_folds):
        mk = json.loads((d / f"fold{f}_complete.json").read_text())
        h = pd.read_csv(d / f"fold{f}_history.csv")
        be = mk["best_epoch"]
        r = h[h.epoch == be - 1]                      # CSVLogger epochs are 0-based, best_epoch is 1-based
        if len(r) != 1:
            raise ValueError(f"{d}: fold {f} best epoch {be} not found once in history")
        r = r.iloc[0]
        if not np.isclose(r.val_auc, mk["best_val_auc"], atol=1e-6):
            raise ValueError(f"{d}: fold {f} history val_auc at best epoch != marker best_val_auc")
        rows.append({"fold": f, "epochs_run": int(mk["epochs_run"]), "best_epoch": int(be),
                     "train_auc_at_best": float(r.auc), "val_auc_at_best": float(r.val_auc),
                     "train_minus_val_auc": float(r.auc - r.val_auc)})
    return rows


def params_from_log(train_log):
    """The 'model params: N' value logged by train.py (every start logs it and all must agree). None if absent."""
    vals = {int(m) for m in re.findall(r"model params: (\d+)", Path(train_log).read_text())} \
        if Path(train_log).exists() else set()
    if len(vals) > 1:
        raise ValueError(f"{train_log}: inconsistent parameter counts {sorted(vals)}")
    return vals.pop() if vals else None


def strip_pvalues(d):
    """Copy of a dict without p-values or z statistics (keys 'p' and 'z'), recursively."""
    if isinstance(d, dict):
        return {k: strip_pvalues(v) for k, v in d.items() if k not in ("p", "z")}
    if isinstance(d, list):
        return [strip_pvalues(v) for v in d]
    return d


def has_pvalues(d):
    if isinstance(d, dict):
        return any(k in ("p", "z") or has_pvalues(v) for k, v in d.items())
    if isinstance(d, list):
        return any(has_pvalues(v) for v in d)
    return False
