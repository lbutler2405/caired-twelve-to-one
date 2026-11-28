#!/usr/bin/env python3
"""
Exploratory reference for the cross-condition evaluation. Descriptive only.
AUC of age at the ECG alone (as the score, DeLong 95% CI) for each condition, in the same holdout populations as
paper_parity P3_cross_phenotype. CAD/CHD and acute MI in all holdout patients, every other condition in holdout patients
without CAD/CHD. Also checks that the ensemble AUCs reproduce P3. Writes results.json with aggregates only.
"""
import json, os, sys
from pathlib import Path
import pandas as pd

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "config"))
import evaluation as ev  # noqa: E402
import stats as st  # noqa: E402

OUT = Path(__file__).resolve().parent
RUN = ROOT / "runs/rebuild1"
OTHERS = ["hfref", "heart_failure", "atrial_fibrillation", "hfpef", "hypertension", "cardiac_arrest", "cardiomegaly", "diabetes"]

P = {w: ev.load_fold_predictions(RUN, w)[1] for w in ("12lead", "lead1")}
H = P["12lead"][["subject_id", "y_true", "p_ens"]].rename(columns={"p_ens": "p12"})
H = H.merge(P["lead1"][["subject_id", "p_ens"]].rename(columns={"p_ens": "p1"}), on="subject_id", validate="1:1")
H = H.merge(pd.read_csv(ROOT / "data/metadata/cohort_rebuilt_labels.csv"), on="subject_id", validate="1:1")
assert len(H) == 31777 and (H.y_true == H.cad_chd).all()
P3 = {(r["scope"], r["phenotype"]): r for r in json.loads((RUN / "analyses/paper_parity/results.json").read_text())["P3_cross_phenotype"]}

R = {}
jobs = [("all", "cad_chd", H), ("all", "myocardial_infarction", H)] + [("excluding_cad", c, H[H.cad_chd == 0]) for c in OTHERS]
for scope, c, d in jobs:
    y = d[c].fillna(0).astype(int).to_numpy()
    a, ci = st.roc_auc_delong(y, d.age_at_ecg.to_numpy())
    a12 = st.roc_auc_delong(y, d.p12.to_numpy())[0]; a1 = st.roc_auc_delong(y, d.p1.to_numpy())[0]
    if c != "cad_chd":
        ref = P3[(scope, c)]
        assert abs(a12 - ref["12lead_auc"]) < 6e-4 and abs(a1 - ref["lead1_auc"]) < 6e-4 and int(y.sum()) == ref["positives"]
    R[f"{scope}:{c}"] = {"n": int(len(d)), "cases": int(y.sum()), "auc_age": a, "ci_age": list(ci), "auc_12lead": a12,
                         "auc_lead1": a1, "age_cases_mean": float(d.age_at_ecg[y == 1].mean()),
                         "age_controls_mean": float(d.age_at_ecg[y == 0].mean())}
    print(f"{scope:14s} {c:22s} {len(d):6d} {y.sum():6d}  age {a:.3f} ({ci[0]:.3f}-{ci[1]:.3f})  12-lead {a12:.3f}  Lead I {a1:.3f}")
(OUT / "results.json").write_text(json.dumps(R, indent=2))
