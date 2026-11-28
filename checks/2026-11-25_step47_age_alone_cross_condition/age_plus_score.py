#!/usr/bin/env python3
"""
Companion to age_alone_auc.py (exploratory, descriptive). For each cross-condition outcome, in the same
holdout populations, fits an in-sample logistic regression (project fit_logistic) of the condition on age (linear) and on age plus the logit of the
ensemble CAD/CHD prediction. Reports the AUC of each model and the likelihood-ratio chi-square for adding the score.
Two or three parameters on >= 24,870 patients, so in-sample optimism is negligible. Aggregates only.
"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats as sps
from sklearn.metrics import roc_auc_score

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "config"))
import evaluation as ev  # noqa: E402
OUT = Path(__file__).resolve().parent
OTHERS = ["hfref", "heart_failure", "atrial_fibrillation", "hfpef", "hypertension", "cardiac_arrest", "cardiomegaly", "diabetes"]
P = {w: ev.load_fold_predictions(ROOT / "runs/rebuild1", w)[1] for w in ("12lead", "lead1")}
H = P["12lead"][["subject_id", "p_ens"]].rename(columns={"p_ens": "p12"}).merge(
    P["lead1"][["subject_id", "p_ens"]].rename(columns={"p_ens": "p1"}), on="subject_id", validate="1:1")
H = H.merge(pd.read_csv(ROOT / "data/metadata/cohort_rebuilt_labels.csv"), on="subject_id", validate="1:1")
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
R = {}
jobs = [("all", "cad_chd", H), ("all", "myocardial_infarction", H)] + [("excluding_cad", c, H[H.cad_chd == 0]) for c in OTHERS]
for scope, c, d in jobs:
    y = d[c].fillna(0).astype(int).to_numpy(); age = d.age_at_ecg.to_numpy()
    a_ = (age - age.mean()) / age.std(); z = np.zeros(len(y))
    b0 = ev.fit_logistic(a_, y); ll0 = ev._loglik(np.column_stack([np.ones(len(y)), a_]), y, z, b0)
    row = {"n": int(len(d)), "cases": int(y.sum()), "auc_age_model": float(roc_auc_score(y, ev.lp_logistic(b0, a_)))}
    for w, col in (("12lead", "p12"), ("lead1", "p1")):
        s_ = lg(d[col].to_numpy()); s_ = (s_ - s_.mean()) / s_.std(); X = np.column_stack([a_, s_])
        b1 = ev.fit_logistic(X, y); lr = 2 * (ev._loglik(np.column_stack([np.ones(len(y)), X]), y, z, b1) - ll0)
        row[w] = {"auc_age_plus_score": float(roc_auc_score(y, ev.lp_logistic(b1, X))), "lr_chi2": float(lr), "p": float(sps.chi2.sf(lr, 1)),
                  "or_per_sd_logit": float(np.exp(b1[2]))}
    R[f"{scope}:{c}"] = row
    print(f"{scope:14s} {c:22s} age {row['auc_age_model']:.3f}  +12-lead {row['12lead']['auc_age_plus_score']:.3f} (LR {row['12lead']['lr_chi2']:.0f})"
          f"  +Lead I {row['lead1']['auc_age_plus_score']:.3f} (LR {row['lead1']['lr_chi2']:.0f})")
(OUT / "results_age_plus_score.json").write_text(json.dumps(R, indent=2))
