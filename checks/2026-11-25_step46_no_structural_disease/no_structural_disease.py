#!/usr/bin/env python3
"""
Exploratory analysis. Discrimination of CAD/CHD after removing every holdout patient (case or control) with coded
structural heart disease. Not pre-specified and descriptive only.

Structural heart disease (coded anywhere in the record, same phenotype flags as the rest of the paper,
config/phenotypes.py): heart failure (any, which contains HFrEF and HFpEF), HFrEF, HFpEF, cardiomyopathy, cardiomegaly.
Scenarios (holdout cohort, five-fold-model ensemble predictions, DeLong AUC and paired DeLong difference):
  S0 primary (reference)
  S1 without structural heart disease
  S2 S1 and without atrial fibrillation
  S3 S1 and without any coded myocardial infarction (cases are CAD/CHD without infarction or structural disease)
  S4-S6 = S1-S3 restricted to patients with >= 1 non-observation admission (H2), where controls also have codes
Also: AUC of age alone, CAD/CHD prevalence and age of cases and controls in each group (aggregates only).
Reads frozen predictions and labels and writes results.json and a printed table. No patient-level output.
"""
import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "config"))
import evaluation as ev  # noqa: E402
import stats as st  # noqa: E402

OUT = Path(__file__).resolve().parent
RUN = ROOT / "runs/rebuild1"
STRUCT = ["heart_failure", "hfref", "hfpef", "cardiomyopathy", "cardiomegaly"]


def main():
    P = {w: ev.load_fold_predictions(RUN, w)[1] for w in ("12lead", "lead1")}
    H = P["12lead"][["subject_id", "y_true", "p_ens"]].rename(columns={"p_ens": "p12"})
    H = H.merge(P["lead1"][["subject_id", "p_ens"]].rename(columns={"p_ens": "p1"}), on="subject_id", validate="1:1")
    lab = pd.read_csv(ROOT / "data/metadata/cohort_rebuilt_labels.csv")
    H = H.merge(lab[["subject_id", "cad_chd", "age_at_ecg", "atrial_fibrillation", "myocardial_infarction"] + STRUCT],
                on="subject_id", validate="1:1")
    assert (H.y_true == H.cad_chd).all() and len(H) == 31777
    h2 = H.subject_id.isin(ev.nonobservation_admitted(ROOT / "data/raw/mimic-iv-3.1/hosp")).to_numpy()
    struct = H[STRUCT].fillna(0).astype(bool).any(axis=1).to_numpy()
    af = H.atrial_fibrillation.fillna(0).astype(bool).to_numpy()
    mi = H.myocardial_infarction.fillna(0).astype(bool).to_numpy()
    allp = np.ones(len(H), bool)
    S = {"S0_primary": allp, "S1_no_structural": ~struct, "S2_no_structural_no_af": ~struct & ~af,
         "S3_no_structural_no_mi": ~struct & ~mi, "S4_admitted_no_structural": h2 & ~struct,
         "S5_admitted_no_structural_no_af": h2 & ~struct & ~af, "S6_admitted_no_structural_no_mi": h2 & ~struct & ~mi,
         "ref_admitted_all": h2}
    R = {"structural_definition": STRUCT, "n_holdout": int(len(H)),
         "structural_any": {"patients": int(struct.sum()), "cases": int((struct & (H.y_true == 1)).sum()),
                            "pct_of_cases": float(100 * (struct & (H.y_true == 1)).sum() / H.y_true.sum()),
                            "pct_of_controls": float(100 * (struct & (H.y_true == 0)).sum() / (H.y_true == 0).sum())},
         "scenarios": {}}
    for k, m in S.items():
        d = H[m]; y = d.y_true.to_numpy().astype(int)
        a12, c12 = st.roc_auc_delong(y, d.p12.to_numpy()); a1, c1 = st.roc_auc_delong(y, d.p1.to_numpy())
        dl = st.delong_test(y, d.p12.to_numpy(), d.p1.to_numpy())
        aage, cage = st.roc_auc_delong(y, d.age_at_ecg.to_numpy())   # age alone as the score (reference for confounding)
        R["scenarios"][k] = {"n": int(len(d)), "cases": int(y.sum()), "prevalence_pct": float(100 * y.mean()),
                             "age_cases_mean": float(d.age_at_ecg[y == 1].mean()), "age_controls_mean": float(d.age_at_ecg[y == 0].mean()),
                             "auc_12lead": a12, "ci_12lead": list(c12), "auc_lead1": a1, "ci_lead1": list(c1),
                             "auc_age_alone": aage, "ci_age_alone": list(cage), "diff": dl["diff"], "diff_lo": dl["diff_lo"], "diff_hi": dl["diff_hi"]}
    (OUT / "results.json").write_text(json.dumps(R, indent=2))
    print("structural disease:", R["structural_any"])
    print(f"{'scenario':34s} {'n':>6s} {'cases':>6s} {'prev%':>6s} {'age ca/co':>11s}  {'12-lead AUC':>21s}  {'Lead I AUC':>21s}  {'diff':>22s}")
    for k, r in R["scenarios"].items():
        print(f"{k:34s} {r['n']:6d} {r['cases']:6d} {r['prevalence_pct']:6.1f} {r['age_cases_mean']:5.1f}/{r['age_controls_mean']:5.1f}  "
              f"{r['auc_12lead']:.3f} ({r['ci_12lead'][0]:.3f}-{r['ci_12lead'][1]:.3f})  "
              f"{r['auc_lead1']:.3f} ({r['ci_lead1'][0]:.3f}-{r['ci_lead1'][1]:.3f})  "
              f"{r['diff']:.3f} ({r['diff_lo']:.3f} to {r['diff_hi']:.3f})  age {r['auc_age_alone']:.3f}")


if __name__ == "__main__":
    main()
