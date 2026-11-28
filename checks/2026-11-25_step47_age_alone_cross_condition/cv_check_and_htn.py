#!/usr/bin/env python3
"""
Statistical checks of the supplementary table (descriptive).
(1) Optimism of the in-sample age + prediction model: 10-fold stratified cross-validated AUC within each holdout
    population (seed 20261116), compared with the apparent AUC.
(2) Paired DeLong difference between age alone and each prediction alone, for every condition (hypertension of interest).
Aggregates only. Writes results_cv_check.json.
"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "config"))
import evaluation as ev  # noqa: E402
import stats as st  # noqa: E402
OUT = Path(__file__).resolve().parent
S = json.loads((OUT / "results_supp_table.json").read_text())
OTHERS = ["hfref", "heart_failure", "atrial_fibrillation", "hfpef", "hypertension", "cardiac_arrest", "cardiomegaly", "diabetes"]
P = {w: ev.load_fold_predictions(ROOT / "runs/rebuild1", w)[1] for w in ("12lead", "lead1")}
H = P["12lead"][["subject_id", "p_ens"]].rename(columns={"p_ens": "p12"}).merge(
    P["lead1"][["subject_id", "p_ens"]].rename(columns={"p_ens": "p1"}), on="subject_id", validate="1:1")
H = H.merge(pd.read_csv(ROOT / "data/metadata/cohort_rebuilt_labels.csv"), on="subject_id", validate="1:1")
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
R = {}; mx = 0
jobs = [("all", "cad_chd", H), ("all", "myocardial_infarction", H)] + [("excluding_cad", c, H[H.cad_chd == 0]) for c in OTHERS]
for scope, c, d in jobs:
    k = f"{scope}:{c}"; y = d[c].fillna(0).astype(int).to_numpy(); age = d.age_at_ecg.to_numpy(); R[k] = {}
    for w, col in (("12lead", "p12"), ("lead1", "p1")):
        X = np.column_stack([age, lg(d[col].to_numpy())]); lp = np.zeros(len(y))
        for tr, te in StratifiedKFold(10, shuffle=True, random_state=20261116).split(X, y):
            mu, sd = X[tr].mean(0), X[tr].std(0)
            b = ev.fit_logistic((X[tr] - mu) / sd, y[tr]); lp[te] = ev.lp_logistic(b, (X[te] - mu) / sd)
        cv = roc_auc_score(y, lp); app = S[k][w]["age_plus_score"][0]; mx = max(mx, app - cv)
        dt = st.delong_test(y, age, d[col].to_numpy())
        R[k][w] = {"apparent": app, "cv10": cv, "optimism": app - cv, "age_minus_pred": [dt["diff"], dt["diff_lo"], dt["diff_hi"]]}
        print(f"{k:36s} {w:7s} apparent {app:.4f} cv {cv:.4f} diff {app-cv:+.4f} | age-pred {dt['diff']:+.3f} ({dt['diff_lo']:+.3f} to {dt['diff_hi']:+.3f})")
print("max optimism", round(mx, 4))
(OUT / "results_cv_check.json").write_text(json.dumps(R, indent=2))
