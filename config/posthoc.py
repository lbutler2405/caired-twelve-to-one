"""
posthoc.py. Post hoc analyses added during the revision. Rules fixed before
computation. Runner: analyse_posthoc.py.

All of these are post hoc, use the frozen rebuild1 predictions and the frozen development-fitted
models and maps of the primary evaluation (config/evaluation.py, evaluate_holdout.py), and fit
nothing on the holdout. No p-values are reported, only confidence intervals.

  (a) Decision curve of age + sex + logit(ECG) (section G model, per fold model, linear predictors
      averaged over the five folds) versus age + sex, thresholds 0.05-0.60. Paired bootstrap CIs
      (2,000, seed 20261121, models fixed) for the net-benefit difference at 0.10/0.20/0.30, also
      as net additional true positives per 100 patients. Calibration slope and calibration-in-the-
      large of each combined model.
  (c) Exclude cases with any myocardial infarction, acute or old: ICD-9 410.x/412, ICD-10 I21.x,
      I22.x, I25.2 in any encounter (the acute-MI list of phenotypes.MYOCARDIAL_INFARCTION plus old
      MI). Controls unchanged.
  (b) HFrEF and heart failure as outcomes within the H2 group (>= 1 non-observation admission),
      in all admitted patients and in admitted patients without CAD/CHD.
  (g) The J4 not-yet-coded cases versus all holdout controls: AUC of each ECG model and of the
      age + sex model.

Only small helpers live here. The models, maps, groups and code lists are those of the frozen
evaluation and are imported from config/evaluation.py and config/phenotypes.py.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

import evaluation as ev
import phenotypes as ph
import stats as st

SEED = 20261121
N_BOOT = 2000
DCA_THRESHOLDS = np.round(np.arange(0.05, 0.61, 0.01), 2)      # identical grid to frozen section L
NB_CONTRAST_THRESHOLDS = (0.10, 0.20, 0.30)

# Old myocardial infarction. Acute MI is taken unchanged from phenotypes.MYOCARDIAL_INFARCTION
# (410 / I21, I22), i.e. the list behind the frozen J2 exclusion. Matching is by prefix on de-dotted codes.
OLD_MI = {9: ("412",), 10: ("I252",)}
ANY_MI = {v: tuple(ph.MYOCARDIAL_INFARCTION[v]) + OLD_MI[v] for v in (9, 10)}
TYPE2_MI_ICD10 = "I21A1"


def code_matches(spec, version, code):
    """True if a (de-dotted or dotted) code of the given ICD version matches a prefix spec."""
    return ph._norm(code).startswith(spec.get(int(version), ()))


def mi_flags(raw_hosp_dir, subject_ids):
    """Per-subject flags from raw diagnoses (any encounter): acute MI (phenotypes list), old MI,
    any MI (acute or old), and any type 2 MI code (I21.A1). Subjects without diagnoses get 0."""
    dx = pd.read_csv(f"{raw_hosp_dir}/diagnoses_icd.csv.gz", dtype={"icd_code": str},
                     usecols=["subject_id", "icd_code", "icd_version"])
    dx = dx[dx.subject_id.isin(set(subject_ids))].copy()
    code = dx.icd_code.map(ph._norm); v = dx.icd_version.astype(int)

    def hit(spec):
        return ((v == 9) & code.str.startswith(spec[9])) | ((v == 10) & code.str.startswith(spec[10]))
    dx["acute_mi"] = hit(ph.MYOCARDIAL_INFARCTION)
    dx["old_mi"] = hit(OLD_MI)
    dx["any_mi"] = hit(ANY_MI)
    dx["type2_mi"] = (v == 10) & code.str.startswith(TYPE2_MI_ICD10)
    f = dx.groupby("subject_id")[["acute_mi", "old_mi", "any_mi", "type2_mi"]].max()
    f = f.reindex(pd.Index(subject_ids, name="subject_id"))
    return f.astype("boolean").fillna(False).astype(bool)


def subset_block(H, y, mask, yy=None, cols=(("12lead", "p12"), ("lead1", "p1"))):
    """Same computation as the subset helper inside evaluate_holdout.py (frozen): ensemble AUC with
    DeLong CI for each model in the subset, and the paired DeLong 12-lead minus Lead I difference
    with its CI. The DeLong z and p are not returned (CIs only)."""
    yy = y if yy is None else np.asarray(yy).astype(int)
    mask = np.asarray(mask, bool)
    nc = int(yy[mask].sum())
    if nc < 2 or mask.sum() - nc < 2:
        return {"n": int(mask.sum()), "cases": nc, "note": "fewer than 2 cases or controls - AUC not estimated"}
    d = st.delong_test(yy[mask], H.loc[mask, cols[0][1]], H.loc[mask, cols[1][1]])
    return {"n": int(mask.sum()), "cases": nc,
            **{w: ev.auc_block(yy[mask], H.loc[mask, c], with_ap=False) for w, c in cols},
            "difference_12lead_minus_lead1": {k: d[k] for k in ("diff", "se", "diff_lo", "diff_hi")}}


def net_benefit_at(t):
    """metric_fn(y, linear predictor) -> net benefit at threshold t of sigmoid(linear predictor)."""
    return lambda yy, lp: float(ev.decision_curve(yy, ev._sigmoid(lp), [t])[0])


def nb_contrast(y, lp_combined, lp_base, t, n_boot=N_BOOT, seed=SEED):
    """Net-benefit difference (combined minus age+sex) at threshold t with a paired stratified
    bootstrap 95% CI over holdout patients (models fixed, only patients resampled). Also expressed
    as net additional true positives per 100 patients (100 x the net-benefit difference)."""
    r = st.paired_bootstrap_diff(y, lp_combined, lp_base, net_benefit_at(t), n_boot=n_boot, seed=seed)
    return {"threshold": float(t),
            "nb_combined": net_benefit_at(t)(y, lp_combined), "nb_age_sex": net_benefit_at(t)(y, lp_base),
            "nb_diff": r["diff"], "nb_diff_lo": r["lo"], "nb_diff_hi": r["hi"],
            "net_additional_tp_per_100": 100 * r["diff"], "net_additional_tp_per_100_lo": 100 * r["lo"],
            "net_additional_tp_per_100_hi": 100 * r["hi"]}
