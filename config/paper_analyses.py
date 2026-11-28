"""
paper_analyses.py. The remaining descriptive analyses of the original manuscript,
re-run on the rebuilt models (written before unblinding). Runner: run_paper_analyses.py.
Nothing here chooses anything that feeds back into the models or the primary evaluation, and every
p-value is descriptive. Same leakage rules as config/evaluation.py: anything fitted (recalibration
maps, LightGBM models) uses development data only. The holdout is only measured.

  P1 Prediction agreement (manuscript 3.3): continuous agreement of the two models' holdout
     ensemble probabilities - Pearson, Spearman, R^2, Lin's CCC, mean/SD of paired difference,
     MAE, RMSE, absolute difference by predicted-risk decile, and binary agreement per fold-model pair
     at each model's own development Youden threshold (Platt scale) - observed agreement, Cohen's
     kappa, positive and negative agreement, discordant counts (cases/controls), McNemar.
  P2 Subgroups (manuscript 3.5): AUC (DeLong CI) of each model within sex, age group (18-29, 30-39,
     40-49, 50-59, 60-69, >=70), race/ethnicity and the presence/absence of diabetes, hypertension,
     heart failure, atrial fibrillation, myocardial infarction, cardiac arrest, cardiomegaly, HFrEF,
     HFpEF, paired DeLong delta-AUC (12-lead minus Lead I) within each subgroup and, within each
     model, the difference between the two levels of a binary characteristic (independent DeLong z).
  P3 Cross-phenotype (manuscript 3.6): AUC and AP of each CAD/CHD score for diabetes, hypertension,
     atrial fibrillation, cardiac arrest, heart failure, HFrEF, HFpEF, cardiomegaly and myocardial
     infarction, in all holdout patients and after excluding CAD/CHD patients, and paired DeLong
     delta-AUC with CI.
  P4 Incremental value with LightGBM (manuscript 3.7): demographic model (age, sex, race/ethnicity
     one-hot) vs demographic + logit(ECG score), for each model. Development: trained on CV folds
     0-3 with fold 4 for early stopping. ECG score = Platt-recalibrated OOF score (own fold map).
     Holdout: the augmented model is applied to each fold model's recalibrated holdout score and the
     predicted probabilities are averaged. AUC/AP with CIs, paired DeLong delta-AUC and paired bootstrap
     CI for delta-AP. SHAP (TreeExplainer) on the holdout using the mean recalibrated score.
     P4b: the same restricted to patients with >= 1 MIMIC-IV hospital admission (development and
     holdout). Reason, found before unblinding: race comes from hospital admissions,
     so every never-admitted patient (19.1% of the cohort) has race 'Unspecified' and - having no
     diagnosis codes - is a control. 'Unspecified' race therefore proxies "never admitted", not
     ethnicity. P4 is reported for parity with the original paper with this caveat. P4b removes the
     artefact. A race-by-admission breakdown is reported.
  Notes. In P3 the 'all' scope is confounded by CAD itself (e.g. MI is a subset of CAD), so the
     'excluding_cad' scope is the informative one. P2 'race=Unspecified' carries the P4 caveat.
  P5 Table 1: characteristics of the QC-passing cohort by split and outcome (no model outputs).
"""
from __future__ import annotations
import numpy as np
import pandas as pd

import stats as st
import evaluation as ev

AGE_GROUPS = [(18, 30), (30, 40), (40, 50), (50, 60), (60, 70), (70, 200)]
COMORBID = ["diabetes", "hypertension", "heart_failure", "atrial_fibrillation", "myocardial_infarction",
            "cardiac_arrest", "cardiomegaly", "hfref", "hfpef"]
CROSS = ["diabetes", "hypertension", "atrial_fibrillation", "cardiac_arrest", "heart_failure",
         "hfref", "hfpef", "cardiomegaly", "myocardial_infarction"]


# ------------------------------------------------------------------ P1 agreement
def lin_ccc(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    sxy = np.cov(x, y, bias=True)[0, 1]
    return float(2 * sxy / (x.var() + y.var() + (x.mean() - y.mean()) ** 2))


def continuous_agreement(p12, p1):
    from scipy.stats import pearsonr, spearmanr
    d = np.asarray(p1) - np.asarray(p12)
    r = pearsonr(p12, p1)[0]
    out = {"pearson_r": float(r), "spearman_rho": float(spearmanr(p12, p1)[0]), "r2": float(r ** 2),
           "lin_ccc": lin_ccc(p12, p1), "mean_12lead": float(np.mean(p12)), "mean_lead1": float(np.mean(p1)),
           "mean_diff_lead1_minus_12lead": float(d.mean()), "sd_diff": float(d.std(ddof=1)),
           "mae": float(np.abs(d).mean()), "rmse": float(np.sqrt((d ** 2).mean()))}
    m = (np.asarray(p12) + np.asarray(p1)) / 2
    q = np.quantile(m, np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(q, m, side="right") - 1, 0, 9)
    out["abs_diff_by_mean_risk_decile"] = [{"decile": int(i), "mean_risk": float(m[b == i].mean()),
                                            "mean_abs_diff": float(np.abs(d[b == i]).mean())} for i in range(10) if (b == i).any()]
    return out


def binary_agreement(a, b, y):
    a = np.asarray(a, bool); b = np.asarray(b, bool); y = np.asarray(y).astype(int)
    n = len(a); both = int((a & b).sum()); neither = int((~a & ~b).sum())
    a_only = int((a & ~b).sum()); b_only = int((~a & b).sum())
    po = (both + neither) / n
    pe = (a.mean() * b.mean()) + ((1 - a.mean()) * (1 - b.mean()))
    return {"observed_agreement": float(po), "cohens_kappa": float((po - pe) / (1 - pe)) if pe < 1 else float("nan"),
            "positive_agreement": float(2 * both / (2 * both + a_only + b_only)) if (both + a_only + b_only) else float("nan"),
            "negative_agreement": float(2 * neither / (2 * neither + a_only + b_only)) if (neither + a_only + b_only) else float("nan"),
            "positive_12lead_only": a_only, "positive_lead1_only": b_only,
            "discordant_cases": {"12lead_only": int((a & ~b & (y == 1)).sum()), "lead1_only": int((~a & b & (y == 1)).sum())},
            "discordant_controls": {"12lead_only": int((a & ~b & (y == 0)).sum()), "lead1_only": int((~a & b & (y == 0)).sum())},
            "mcnemar": ev.mcnemar_exact(a, b)}


# ------------------------------------------------------------------ P2/P3 subgroup helpers
def auc_or_none(y, p, with_ap=False):
    y = np.asarray(y).astype(int)
    if y.sum() < 2 or (1 - y).sum() < 2:
        return {"n": int(len(y)), "cases": int(y.sum()), "note": "fewer than 2 cases or controls"}
    return ev.auc_block(y, p, with_ap=with_ap)


def auc_se(y, p):
    """DeLong standard error of a single AUC (not derived from the clipped CI)."""
    preds, m = st._prep(y, p)
    _, cov = st._fast_delong(preds, m)
    return float(np.sqrt(cov[0, 0]))


def independent_auc_diff(b1, b2):
    """Two-sided z-test for AUCs from two independent groups using exact DeLong standard errors
    (b1/b2 must carry 'se', added by the runner)."""
    from scipy.stats import norm
    if "auc" not in b1 or "auc" not in b2:
        return None
    z = (b1["auc"] - b2["auc"]) / np.sqrt(b1["se"] ** 2 + b2["se"] ** 2)
    return {"diff": float(b1["auc"] - b2["auc"]), "z": float(z), "p_descriptive": float(2 * norm.sf(abs(z)))}


# ------------------------------------------------------------------ P4 LightGBM
def demographic_matrix(df, race_levels):
    X = pd.DataFrame({"age": df.age_at_ecg.to_numpy(float), "male": (df.gender == "M").to_numpy(float)})
    for r in race_levels:
        X[f"race_{r}"] = (df.race6 == r).to_numpy(float)
    return X


def fit_lgbm(Xtr, ytr, Xes, yes, seed):
    import lightgbm as lgb
    m = lgb.LGBMClassifier(n_estimators=5000, learning_rate=0.02, num_leaves=15, min_child_samples=100,
                           subsample=0.8, subsample_freq=1, colsample_bytree=1.0, random_state=seed, verbose=-1)
    m.fit(Xtr, ytr, eval_set=[(Xes, yes)], eval_metric="auc",
          callbacks=[lgb.early_stopping(200, verbose=False)])
    return m


# ------------------------------------------------------------------ P5 Table 1
def table1(df):
    """df needs an 'admitted' boolean column (>= 1 MIMIC-IV hospital admission)."""
    rows = {}
    parts = [(("all", None), df)] + list(df.groupby(["split", "cad_chd"]))
    for (split, y), g in parts:
        key = "all" if split == "all" else f"{'development' if split == 'trainval' else 'holdout'}_{'case' if y else 'control'}"
        r = {"n": int(len(g)), "age_mean": float(g.age_at_ecg.mean()), "age_sd": float(g.age_at_ecg.std()),
             "male_pct": float(100 * (g.gender == "M").mean()), "never_admitted_pct": float(100 * (~g.admitted).mean())}
        for v in sorted(df.race6.unique()):
            r[f"race_{v}_pct"] = float(100 * (g.race6 == v).mean())
        for c in COMORBID + ["cardiomyopathy", "noncoronary_atherosclerosis"]:
            r[f"{c}_pct"] = float(100 * g[c].mean())
        for v in sorted(df.setting.dropna().unique()):
            r[f"setting_{v}_pct"] = float(100 * (g.setting == v).mean())
        rows[key] = r
    return pd.DataFrame(rows)


def admitted_subjects(raw_hosp_dir):
    """Subjects with >= 1 MIMIC-IV hospital admission (any admission type)."""
    return set(pd.read_csv(f"{raw_hosp_dir}/admissions.csv.gz", usecols=["subject_id"]).subject_id)
