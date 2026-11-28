#!/usr/bin/env python3
"""
Supplementary table (exploratory, descriptive). For each cross-condition outcome, in the
same holdout populations as P3 (CAD/CHD and acute MI in all holdout patients, other conditions in patients without
CAD/CHD), the DeLong AUC with 95% CI of (1) age alone, (2) each ensemble score alone, (3) the in-sample logistic model of age
plus the logit score (project fit_logistic, as age_plus_score.py), and (4) the gain of (3) over age alone with the
paired DeLong 95% CI. Reproduces results.json and results_age_plus_score.json (asserted). Aggregates only.
"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "config"))
import evaluation as ev  # noqa: E402
import stats as st  # noqa: E402
OUT = Path(__file__).resolve().parent
OTHERS = ["hfref", "heart_failure", "atrial_fibrillation", "hfpef", "hypertension", "cardiac_arrest", "cardiomegaly", "diabetes"]
A = json.loads((OUT / "results.json").read_text()); AP = json.loads((OUT / "results_age_plus_score.json").read_text())
P = {w: ev.load_fold_predictions(ROOT / "runs/rebuild1", w)[1] for w in ("12lead", "lead1")}
H = P["12lead"][["subject_id", "p_ens"]].rename(columns={"p_ens": "p12"}).merge(
    P["lead1"][["subject_id", "p_ens"]].rename(columns={"p_ens": "p1"}), on="subject_id", validate="1:1")
H = H.merge(pd.read_csv(ROOT / "data/metadata/cohort_rebuilt_labels.csv"), on="subject_id", validate="1:1")
assert len(H) == 31777
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
R = {}
jobs = [("all", "cad_chd", H), ("all", "myocardial_infarction", H)] + [("excluding_cad", c, H[H.cad_chd == 0]) for c in OTHERS]
for scope, c, d in jobs:
    k = f"{scope}:{c}"
    y = d[c].fillna(0).astype(int).to_numpy(); age = d.age_at_ecg.to_numpy(); a_ = (age - age.mean()) / age.std()
    aa, ca = st.roc_auc_delong(y, age)
    assert abs(aa - A[k]["auc_age"]) < 1e-9 and abs(aa - AP[k]["auc_age_model"]) < 1e-9
    row = {"n": int(len(d)), "cases": int(y.sum()), "age": [aa, *ca]}
    for w, col in (("12lead", "p12"), ("lead1", "p1")):
        s, cs = st.roc_auc_delong(y, d[col].to_numpy())
        s_ = lg(d[col].to_numpy()); s_ = (s_ - s_.mean()) / s_.std(); X = np.column_stack([a_, s_])
        lp = ev.lp_logistic(ev.fit_logistic(X, y), X)
        m, cm = st.roc_auc_delong(y, lp)
        assert abs(m - AP[k][w]["auc_age_plus_score"]) < 1e-9
        g = st.delong_test(y, lp, age)
        row[w] = {"score": [s, *cs], "age_plus_score": [m, *cm], "gain_over_age": [g["diff"], g["diff_lo"], g["diff_hi"]]}
    R[k] = row
    f = lambda v: f"{v[0]:.3f} ({v[1]:.3f}-{v[2]:.3f})"
    print(f"{k:36s} {row['n']:6d} {row['cases']:5d} age {f(row['age'])} | 12 {f(row['12lead']['score'])} +age {f(row['12lead']['age_plus_score'])} gain {f(row['12lead']['gain_over_age'])}"
          f" | L1 {f(row['lead1']['score'])} +age {f(row['lead1']['age_plus_score'])} gain {f(row['lead1']['gain_over_age'])}")
(OUT / "results_supp_table.json").write_text(json.dumps(R, indent=2))
