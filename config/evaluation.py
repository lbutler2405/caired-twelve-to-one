"""
evaluation.py. Holdout evaluation. Written and checked (statistics, design and leakage)
before any holdout result was looked at. Runner: evaluate_holdout.py.

Ground rules.
  * Everything chosen (recalibration maps, thresholds, baseline regressions) is fitted on
    development data only. The holdout is used only to measure.
  * Both models are evaluated on the same holdout patients and index ECGs, with paired tests.
  * Score scale. Each fold model f gets Platt and isotonic maps fitted on its own OOF predictions.
    The 5-model ensemble mean is a sharper predictor than any single model and has no development
    analogue, so maps and thresholds fitted on single-model OOF do not transfer to it exactly
    (shown on a synthetic run before unblinding). Hence discrimination (AUC, the primary
    comparison) uses the ensemble. Operating points, calibration and decision curves are
    evaluated per fold model (each with its own maps/thresholds, mean and range over 5) as the
    primary analysis, with ensemble versions as secondary results carrying this caveat.
  * Multiplicity: one primary inferential test - the paired DeLong test of delta-AUC (C). Every
    other p-value is descriptive. Bootstrap is used for confidence intervals, not p-values.
  * Disclosed limitation: early stopping, checkpointing and the LR schedule monitored the same CV
    fold whose predictions form the OOF set, so OOF-based quantities are mildly optimistic. None
    of this touches the holdout.

Analyses.
  A. Training checks: exact per-fold OOF AUC, pooled OOF AUC, per-fold-model and ensemble holdout AUC.
  B. Discrimination: AUC (DeLong 95% CI) and AP (stratified bootstrap 95% CI, 2,000).
  C. Primary comparison 12-lead vs Lead I: paired DeLong delta-AUC with 95% CI and p, and
     paired bootstrap CIs for delta-AUC and delta-AP (CIs only).
  D. Operating points per fold model on its Platt-recalibrated scale, thresholds chosen on its
     own OOF fold: Youden; 90% and 95% sensitivity (mean and range over the 5 models). Sensitivity/specificity/PPV/NPV with Wilson CIs, exact
     McNemar (per fold-model pair, descriptive) for sensitivity (cases) and specificity (controls),
     and binary agreement. Secondary: ensemble at the pooled-OOF Youden threshold (scale caveat).
  E. PPV, NPV, work-ups per true case (1/PPV) and number needed to screen (1/(prev x sens)) at
     prevalences 1, 2, 5, 10% and the cohort's, at the Youden point, from the mean per-fold-
     model results: PPV/NPV/NNS computed for each fold model, reported as mean and range across
     the 5 models (a range across models, not a confidence interval). Assumes sensitivity/specificity
     transport to a screening population (stated).
  F. Calibration per fold model (primary, ensemble secondary), uncalibrated vs Platt vs isotonic: Brier,
     scaled Brier, calibration-in-the-large intercept, calibration slope, reliability bins
     (10 quantile bins, merged where tied) with Wilson CIs.
  G. Age: (i) age+sex logistic model (age as restricted cubic spline, 4 knots = 3 df);
     (ii) age+sex+logit(recalibrated score) vs age+sex, both fitted on development patients,
     holdout delta-AUC by paired DeLong with paired bootstrap CI cross-check; (iii) AUC within
     age strata; (iv) exact 1:1 age (year)- and sex-matched holdout sample.
  H. Admission subgroups: H1 (primary) index ECG recorded during an admission-linked
     encounter (care setting inpatient - which includes observation admissions - / ED stay that led
     to an admission / within 24 h before an admission, with settings from hosp admissions); H2 >= 1 non-observation hospital admission at any
     time in MIMIC-IV (admission_type without 'OBSERVATION', including surgical same-day admissions).
     Comorbidity prevalence in controls overall vs within H1/H2 (descriptive).
  I. Specificity for ischaemic disease: I1 AUC for HFrEF (codes 428.2x/I50.2x) in all and in
     non-CAD patients; I1b HFrEF including combined systolic-diastolic HF (428.4x/I50.4x);
     I2 CAD vs non-CAD within heart-failure patients and within cardiomyopathy patients.
  J. Sensitivity analyses: J1 exclude controls with non-coronary atherosclerosis codes; J2 exclude
     cases with any acute MI code (410/I21/I22); J2b exclude cases with any acute coronary
     syndrome code (410, 411, I20.0, I21-I24 - by prefix, so it also contains post-MI/Dressler
     syndrome 411.0/I24.1 and type 2 MI I21.A1; stated in Methods); J3 exclude patients whose index ECG was recorded
     during an acute-MI admission; J4 exclude cases not yet coded at the index ECG - i.e. none of
     their coronary-coded encounters is the index ECG's encounter or started (min of ED
     registration and admission time) at or before the index ECG.
  K. Subgroups (descriptive): sex, race/ethnicity, ECG care setting.
  L. Decision-curve net benefit: mean over fold models of each model's Platt-recalibrated
     probabilities, the age+sex model and treat-all.
  M. Uncertainty for the per-fold-model means (D Youden sensitivity/specificity, F Platt Brier and
     slope, L net benefit at 0.1/0.2/0.3): stratified bootstrap of holdout patients (1,000), maps
     and thresholds fixed, per model and paired 12-lead minus Lead I.
  Operating points come from single fold models, which discriminate less well than the
     ensemble. Per-model holdout AUCs (A) are reported alongside D.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

import stats as st

SEED = 20261118
PREVALENCES = (0.01, 0.02, 0.05, 0.10)
AGE_STRATA = [(18, 50), (50, 65), (65, 75), (75, 200)]
SENS_TARGETS = (0.90, 0.95)
ACS9, ACS10 = ("410", "411"), ("I200", "I21", "I22", "I23", "I24")
HF_COMBINED9, HF_COMBINED10 = ("4284",), ("I504",)


# ------------------------------------------------------------------ exact logistic regression
def _loglik(X, y, off, beta):
    eta = X @ beta + off
    return float(np.sum(y * eta - np.logaddexp(0, eta)))


def fit_logistic(X, y, offset=None, max_iter=200, tol=1e-9, max_abs_beta=30.0):
    """Unpenalised logistic regression with intercept by damped Newton-Raphson (step-halving, so
    the log-likelihood never decreases). Returns beta (beta[0] = intercept).
    Converged only when the Newton step itself is below tol. Raises - never returns silently -
    on a rank-deficient design, (quasi-)separation (non-convergence, or |beta| above max_abs_beta
    on the logit scale), or no ascent step."""
    X = np.column_stack([np.ones(len(y)), np.asarray(X, float).reshape(len(y), -1)])
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError("logistic regression: rank-deficient design (e.g. a constant score)")
    y = np.asarray(y, float); off = np.zeros(len(y)) if offset is None else np.asarray(offset, float)
    beta = np.zeros(X.shape[1]); ll = _loglik(X, y, off, beta)
    for _ in range(max_iter):
        mu = 1 / (1 + np.exp(-(X @ beta + off))); w = np.maximum(mu * (1 - mu), 1e-12)
        step = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (y - mu))
        if np.max(np.abs(step)) < tol:
            break
        t = 1.0
        while t >= 1e-10:
            new = beta + t * step; ll_new = _loglik(X, y, off, new)
            if ll_new >= ll - 1e-12:
                break
            t /= 2
        else:
            raise RuntimeError("logistic regression: no ascent step found")
        beta, ll = new, ll_new
    else:
        raise RuntimeError("logistic regression did not converge")
    # Divergence under (quasi-)separation shows up as non-convergence above. A converged fit with an
    # implausibly large coefficient is refused as well. Extreme fitted probabilities alone are not
    # refused: they arise legitimately from clipped isotonic outputs (logit +/-16).
    if np.max(np.abs(beta)) > max_abs_beta:
        raise RuntimeError(f"logistic regression: (quasi-)separation suspected (max|beta| {np.max(np.abs(beta)):.1f})")
    return beta


def lp_logistic(beta, X):
    return beta[0] + np.asarray(X, float).reshape(len(X), -1) @ beta[1:]


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, float)))


# ------------------------------------------------------------------ loading
def load_fold_predictions(run_dir, which, n_folds=5):
    """Return (oof, hold): OOF rows with a 'fold' column, holdout wide frame p0..p4 + p_ens."""
    from pathlib import Path
    d = Path(run_dir) / which
    oof, hold = [], None
    for f in range(n_folds):
        if not (d / f"fold{f}_complete.json").exists():
            raise FileNotFoundError(f"{which} fold {f} not complete")
        v = pd.read_csv(d / f"fold{f}_val_predictions.csv"); v["fold"] = f; oof.append(v)
        h = pd.read_csv(d / f"fold{f}_holdout_predictions.csv")[["subject_id", "study_id", "y_true", "y_prob"]]
        h = h.rename(columns={"y_prob": f"p{f}"})
        hold = h if hold is None else hold.merge(h, on=["subject_id", "study_id", "y_true"], how="inner", validate="1:1")
    oof = pd.concat(oof, ignore_index=True)
    assert oof.subject_id.is_unique, "a patient appears in two OOF folds"
    assert len(hold) == len(pd.read_csv(d / "fold0_holdout_predictions.csv")), "holdout rows lost in merge"
    assert not set(oof.subject_id) & set(hold.subject_id), "OOF and holdout overlap"
    hold["p_ens"] = hold[[f"p{f}" for f in range(n_folds)]].mean(axis=1)
    return oof, hold


# ------------------------------------------------------------------ recalibration
def fit_platt_maps(oof, n_folds=5):
    return {f: fit_logistic(_logit(oof.loc[oof.fold == f, "y_prob"]), oof.loc[oof.fold == f, "y_true"]) for f in range(n_folds)}


def platt_oof(oof, maps):
    """Each OOF prediction mapped by its own fold's Platt map (pooled development score)."""
    out = np.empty(len(oof))
    for f, b in maps.items():
        m = (oof.fold == f).to_numpy(); out[m] = _sigmoid(lp_logistic(b, _logit(oof.y_prob[m])))
    return out


def platt_holdout_per_fold(hold, maps):
    """Array (n_folds, n): map_f(p_f) for each fold model."""
    return np.stack([_sigmoid(lp_logistic(maps[f], _logit(hold[f"p{f}"]))) for f in sorted(maps)])


def isotonic_holdout_per_fold(oof, hold, n_folds=5):
    """Array (n_folds, n): each fold model's holdout predictions mapped by its own isotonic map."""
    from sklearn.isotonic import IsotonicRegression
    out = []
    for f in range(n_folds):
        o = oof[oof.fold == f]
        out.append(IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(o.y_prob, o.y_true).predict(hold[f"p{f}"]))
    return np.stack(out)


def isotonic_holdout(oof, hold, n_folds=5):
    from sklearn.isotonic import IsotonicRegression
    cal = []
    for f in range(n_folds):
        o = oof[oof.fold == f]
        m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(o.y_prob, o.y_true)
        cal.append(m.predict(hold[f"p{f}"]))
    return np.mean(cal, axis=0)


# ------------------------------------------------------------------ metrics
def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (p, max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(a_pos, b_pos):
    from scipy.stats import binomtest
    a_pos = np.asarray(a_pos, bool); b_pos = np.asarray(b_pos, bool)
    n01 = int((a_pos & ~b_pos).sum()); n10 = int((~a_pos & b_pos).sum())
    p = 1.0 if n01 + n10 == 0 else binomtest(n01, n01 + n10, 0.5).pvalue
    return {"a_only": n01, "b_only": n10, "p": float(p)}


def auc_block(y, p, with_ap=True):
    from sklearn.metrics import average_precision_score
    y = np.asarray(y).astype(int); p = np.asarray(p, float)
    auc, (lo, hi) = st.roc_auc_delong(y, p)
    out = {"n": int(len(y)), "cases": int(y.sum()), "auc": auc, "auc_lo": lo, "auc_hi": hi}
    if with_ap:
        ap, aplo, aphi = st.bootstrap_ci(y, p, average_precision_score, n_boot=2000, seed=SEED)
        out.update(ap=ap, ap_lo=aplo, ap_hi=aphi)
    return out


def youden_threshold(y, p):
    return st.operating_point(y, p)["threshold"]


def threshold_for_sensitivity(y, p, target):
    """Largest threshold t with sensitivity (p >= t among positives) >= target."""
    pos = np.sort(np.asarray(p, float)[np.asarray(y) == 1])[::-1]
    k = int(np.ceil(target * len(pos)))
    return float(pos[k - 1])


def operating_block(y, p, thr):
    y = np.asarray(y).astype(int); pred = np.asarray(p) >= thr
    tp = int((pred & (y == 1)).sum()); fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum()); fp = int((pred & (y == 0)).sum())
    out = {"threshold": float(thr), "tp": tp, "fp": fp, "tn": tn, "fn": fn}
    for name, k, n in (("sensitivity", tp, tp + fn), ("specificity", tn, tn + fp),
                       ("ppv", tp, tp + fp), ("npv", tn, tn + fn)):
        v, lo, hi = wilson(k, n); out[name] = v; out[name + "_lo"] = lo; out[name + "_hi"] = hi
    return out


def prevalence_table(op, prevalences):
    rows = []
    for pi in prevalences:
        r = st.ppv_npv_at_prevalence(op["sensitivity"], op["specificity"], pi)
        lo = st.ppv_npv_at_prevalence(op["sensitivity_lo"], op["specificity_lo"], pi)
        hi = st.ppv_npv_at_prevalence(op["sensitivity_hi"], op["specificity_hi"], pi)
        r.update(ppv_lo=lo["ppv"], ppv_hi=hi["ppv"], npv_lo=lo["npv"], npv_hi=hi["npv"],
                 nns_lo=hi["number_needed_to_screen"], nns_hi=lo["number_needed_to_screen"])
        rows.append(r)
    return rows


def calibration_intercept_slope(y, p):
    """Slope: logistic of y on logit(p). Intercept: calibration-in-the-large (logit(p) as offset)."""
    lp = _logit(p)
    slope = float(fit_logistic(lp, y)[1])
    a = float(fit_logistic(np.zeros((len(lp), 0)), y, offset=lp)[0])
    return a, slope


def calibration_block(y, p):
    from sklearn.metrics import brier_score_loss
    y = np.asarray(y, int); p = np.asarray(p, float)
    b = brier_score_loss(y, p); b0 = brier_score_loss(y, np.full_like(p, y.mean()))
    a, s = calibration_intercept_slope(y, p)
    return {"brier": float(b), "brier_scaled": float(1 - b / b0), "cal_intercept": a, "cal_slope": s,
            "mean_pred": float(p.mean()), "observed": float(y.mean())}


def reliability_bins(y, p, n_bins=10):
    """Quantile bins. Duplicate edges (ties, e.g. isotonic output) are merged."""
    y = np.asarray(y); p = np.asarray(p, float)
    q = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.searchsorted(q, p, side="right") - 1, 0, max(len(q) - 2, 0))
    rows = []
    for i in np.unique(b):
        m = b == i; k = int(y[m].sum()); n = int(m.sum()); obs, lo, hi = wilson(k, n)
        rows.append({"bin": int(i), "n": n, "mean_pred": float(p[m].mean()), "observed": obs, "obs_lo": lo, "obs_hi": hi})
    return pd.DataFrame(rows)


def decision_curve(y, prob, thresholds):
    y = np.asarray(y).astype(int); prob = np.asarray(prob, float); n = len(y)
    out = []
    for t in thresholds:
        pos = prob >= t; tp = (pos & (y == 1)).sum(); fp = (pos & (y == 0)).sum()
        out.append(float(tp / n - fp / n * t / (1 - t)))
    return np.array(out)


def perfold_bootstrap(y, scores, thresholds, nb_points=(0.1, 0.2, 0.3), n_boot=1000, seed=SEED):
    """Stratified bootstrap of holdout patients for the mean over fold models of: sensitivity and
    specificity at each model's own (fixed) threshold, Brier score, calibration slope, and net
    benefit at nb_points - per model type and as the paired difference (first minus second).
    scores: {model: array (n_folds, n) of recalibrated probabilities}; thresholds: {model: list}.
    Maps and thresholds are held fixed (development-derived). Only patients are resampled."""
    from sklearn.metrics import brier_score_loss
    y = np.asarray(y).astype(int); rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]; models = list(scores)

    def stats_for(idx):
        yy = y[idx]; out = {}
        for w in models:
            S = scores[w][:, idx]; T = np.asarray(thresholds[w])[:, None]; pr = S >= T
            m = {"sensitivity": np.mean(pr[:, yy == 1].mean(1)), "specificity": np.mean((~pr[:, yy == 0]).mean(1)),
                 "brier": np.mean([brier_score_loss(yy, s) for s in S]),
                 "cal_slope": np.mean([fit_logistic(_logit(s), yy)[1] for s in S])}
            for t in nb_points:
                m[f"net_benefit_{t}"] = np.mean([decision_curve(yy, s, [t])[0] for s in S])
            out[w] = m
        return out

    point = stats_for(np.arange(len(y)))
    boots, failed = [], 0
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        try:
            boots.append(stats_for(idx))
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            failed += 1                       # counted and reported, never silently dropped
    if failed > 0.01 * n_boot:
        raise RuntimeError(f"perfold_bootstrap: {failed}/{n_boot} replicates failed - investigate before reporting")
    res = {}
    keys = list(point[models[0]])
    for w in models:
        res[w] = {k: {"mean": float(point[w][k]), "lo": float(np.percentile([b[w][k] for b in boots], 2.5)),
                      "hi": float(np.percentile([b[w][k] for b in boots], 97.5))} for k in keys}
    if len(models) == 2:
        a_, b_ = models
        res[f"{a_}_minus_{b_}"] = {k: {"diff": float(point[a_][k] - point[b_][k]),
                                       "lo": float(np.percentile([b[a_][k] - b[b_][k] for b in boots], 2.5)),
                                       "hi": float(np.percentile([b[a_][k] - b[b_][k] for b in boots], 97.5))} for k in keys}
    res["n_boot"] = n_boot; res["n_boot_failed"] = failed
    return res


# ------------------------------------------------------------------ age models
def _spline_design(age, knots):
    """Restricted cubic spline (Harrell): linear term + (K-2) non-linear terms; 4 knots = 3 df."""
    x = np.asarray(age, float); k = np.asarray(knots, float); K = len(k)
    cols = [x]; norm = (k[-1] - k[0]) ** 2
    for j in range(K - 2):
        t = (np.maximum(x - k[j], 0) ** 3
             - np.maximum(x - k[K - 2], 0) ** 3 * (k[K - 1] - k[j]) / (k[K - 1] - k[K - 2])
             + np.maximum(x - k[K - 1], 0) ** 3 * (k[K - 2] - k[j]) / (k[K - 1] - k[K - 2]))
        cols.append(t / norm)
    return np.column_stack(cols)


def age_sex_design(df, knots, score=None):
    cols = [_spline_design(df.age_at_ecg, knots), (df.gender == "M").to_numpy(float)[:, None]]
    if score is not None:
        cols.append(_logit(score)[:, None])
    return np.column_stack(cols)


def baseline_models(dev, dev_score, hold, hold_scores_per_fold):
    """Fit age+sex and age+sex+logit(score) on development patients (dev_score = recalibrated
    OOF). Holdout: the second model is applied to each fold model's recalibrated score and the
    linear predictors are averaged (same score scale as in fitting). Returns holdout linear
    predictors, the fitted coefficients and knots."""
    knots = np.quantile(dev.age_at_ecg, [0.05, 0.35, 0.65, 0.95])
    b0 = fit_logistic(age_sex_design(dev, knots), dev.cad_chd)
    b1 = fit_logistic(age_sex_design(dev, knots, dev_score), dev.cad_chd)
    lp0 = lp_logistic(b0, age_sex_design(hold, knots))
    lp1 = np.mean([lp_logistic(b1, age_sex_design(hold, knots, s)) for s in hold_scores_per_fold], axis=0)
    return lp0, lp1, b0, b1, knots


def age_sex_matched_sample(hold, seed=SEED):
    rng = np.random.default_rng(seed)
    h = hold.assign(age_y=np.floor(hold.age_at_ecg).astype(int))
    keep, unmatched = [], 0
    for _, g in h.groupby(["gender", "age_y"], sort=True):
        cases = g[g.cad_chd == 1]; ctrl = g[g.cad_chd == 0]
        k = min(len(cases), len(ctrl)); unmatched += len(cases) - k
        if k:
            keep.append(cases.sample(k, random_state=int(rng.integers(1 << 31))))
            keep.append(ctrl.sample(k, random_state=int(rng.integers(1 << 31))))
    return pd.concat(keep), unmatched


# ------------------------------------------------------------------ diagnosis-based flags
def diagnosis_flags(raw_hosp_dir, subject_ids):
    """Per-subject flags from raw diagnoses: any ACS code, any combined systolic-diastolic HF code,
    and the list of coronary-coded (410-414 / I20-I25) encounters with their start time
    (min of ED registration and admission time)."""
    import phenotypes as ph
    dx = pd.read_csv(f"{raw_hosp_dir}/diagnoses_icd.csv.gz", dtype={"icd_code": str},
                     usecols=["subject_id", "hadm_id", "icd_code", "icd_version"])
    dx = dx[dx.subject_id.isin(set(subject_ids))].copy()
    code = dx.icd_code.str.strip().str.upper().str.replace(".", "", regex=False); v = dx.icd_version.astype(int)
    dx["acs"] = ((v == 9) & code.str.startswith(ACS9)) | ((v == 10) & code.str.startswith(ACS10))
    dx["hf_comb"] = ((v == 9) & code.str.startswith(HF_COMBINED9)) | ((v == 10) & code.str.startswith(HF_COMBINED10))
    dx = ph.classify_codes(dx)
    flags = dx.groupby("subject_id")[["acs", "hf_comb"]].max()
    adm = pd.read_csv(f"{raw_hosp_dir}/admissions.csv.gz", usecols=["hadm_id", "admittime", "edregtime"],
                      parse_dates=["admittime", "edregtime"])
    adm["start"] = adm[["admittime", "edregtime"]].min(axis=1)
    cor = dx[dx.cad_chd == 1][["subject_id", "hadm_id"]].drop_duplicates().merge(adm[["hadm_id", "start"]], on="hadm_id", how="left")
    if cor.start.isna().any():
        raise ValueError(f"{int(cor.start.isna().sum())} coronary-coded encounters have no start time")
    return flags, cor


def not_yet_coded_at_ecg(cases, cor):
    """cases: frame with subject_id, ecg_time, hadm_id (index ECG's encounter, may be NaN).
    True where no coronary-coded encounter is the index encounter or started at/before the ECG."""
    c = cor.merge(cases[["subject_id", "ecg_time", "hadm_id"]].rename(columns={"hadm_id": "index_hadm"}), on="subject_id")
    c["early"] = (c.start <= pd.to_datetime(c.ecg_time)) | (c.hadm_id == c.index_hadm)
    early = c.groupby("subject_id").early.any()
    missing = set(cases.subject_id) - set(early.index)
    if missing:
        raise ValueError(f"{len(missing)} cases have no coronary-coded encounter")
    return ~cases.subject_id.map(early).astype(bool)


def nonobservation_admitted(raw_hosp_dir):
    a = pd.read_csv(f"{raw_hosp_dir}/admissions.csv.gz", usecols=["subject_id", "admission_type"])
    return set(a.loc[~a.admission_type.str.contains("OBSERVATION", na=False), "subject_id"])
