"""Export the aggregate parameters the dashboard needs, and nothing patient-level.

Reproduces, with the same functions as evaluate_holdout.py, the per-fold Platt maps, the
development (own-fold OOF) Youden thresholds and the age and sex models (with and without the
recalibrated ECG score), checks them against the frozen evaluation results, and writes
coefficients only to params/caired_params.json.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "config"))
import evaluation as ev

RUN = ROOT / "runs/rebuild1"
R = json.loads((RUN / "evaluation/results.json").read_text())
lab = pd.read_csv(ROOT / "data/metadata/cohort_rebuilt_labels.csv")
out = {"source": "runs/rebuild1 (frozen evaluation)", "models": {}}

for w in ("12lead", "lead1"):
    o, h = ev.load_fold_predictions(RUN, w)
    maps = ev.fit_platt_maps(o)
    for f in range(5):
        assert np.allclose(maps[f], R["platt_maps"][w][str(f)], atol=1e-9), "Platt maps differ"
    rec = ev.platt_oof(o, maps)
    thr = [float(ev.youden_threshold(o.y_true[o.fold == f].to_numpy(), rec[(o.fold == f).to_numpy()])) for f in range(5)]
    ref = [d["threshold"] for d in R["D_operating"][w]["youden"]["holdout_per_fold"]]
    assert np.allclose(thr, ref, atol=1e-9), (thr, ref)
    D = lab[lab.subject_id.isin(o.subject_id)].merge(o.assign(rec=rec)[["subject_id", "rec"]], on="subject_id", validate="1:1")
    H = h.merge(lab.drop(columns=["study_id", "cad_chd"]), on="subject_id", validate="1:1")
    hold_folds = ev.platt_holdout_per_fold(H, maps)
    l0, l1, b0, b1, knots = ev.baseline_models(D, D.rec.to_numpy(), H, list(hold_folds))
    a0, a1 = roc_auc_score(H.y_true, l0), roc_auc_score(H.y_true, l1)
    assert abs(a0 - R["G_age"]["age_sex_model"]["auc"]) < 1e-9 and abs(a1 - R["G_age"][w]["age_sex_plus_ecg"]["auc"]) < 1e-9, (a0, a1)
    out["age_knots"] = [float(k) for k in knots]
    out["age_sex_beta"] = [float(b) for b in b0]
    out["dev_age_range"] = [float(D.age_at_ecg.min()), float(D.age_at_ecg.max())]
    # Operating characteristics of the rule the dashboard uses: ensemble of recalibrated fold
    # probabilities against the mean of the five development thresholds (holdout, aggregate only).
    ens = hold_folds.mean(axis=0); yh = H.y_true.to_numpy().astype(int); pos = ens >= np.mean(thr)
    sens = float((pos & (yh == 1)).sum() / (yh == 1).sum()); spec = float((~pos & (yh == 0)).sum() / (yh == 0).sum())
    ppv = lambda pr: sens * pr / (sens * pr + (1 - spec) * (1 - pr))
    npv = lambda pr: spec * (1 - pr) / (spec * (1 - pr) + (1 - sens) * pr)
    ens_op = {"sensitivity": sens, "specificity": spec, "ppv_5pct": ppv(0.05), "npv_5pct": npv(0.05)}
    out["models"][w] = {"platt": [[float(x) for x in maps[f]] for f in range(5)], "youden": thr,
                        "age_sex_ecg_beta": [float(b) for b in b1], "ensemble_rule": ens_op,
                        "check_auc": {"holdout_ensemble": R["B_discrimination"][w]["auc"], "age_sex": a0, "age_sex_ecg": a1}}

for w in ("12lead", "lead1"):
    hs = R["D_operating"][w]["youden"]["holdout_summary"]
    out["models"][w]["reported"] = {
        "auc": R["B_discrimination"][w]["auc"], "auc_lo": R["B_discrimination"][w]["auc_lo"], "auc_hi": R["B_discrimination"][w]["auc_hi"],
        "sensitivity": hs["sensitivity"]["mean"], "specificity": hs["specificity"]["mean"],
        "ppv_by_prevalence": {f'{e["prevalence"]:.4f}': e["ppv"]["mean"] for e in R["E_prevalence"][w]},
        "npv_by_prevalence": {f'{e["prevalence"]:.4f}': e["npv"]["mean"] for e in R["E_prevalence"][w]}}
out["reported"] = {"n_dev": R["n_dev"], "dev_prevalence": R["dev_cases"] / R["n_dev"], "age_sex_auc": R["G_age"]["age_sex_model"]["auc"], "n_patients": 161306, "prevalence": 0.218,
                   "n_holdout": R["n_holdout"], "holdout_cases": R["holdout_cases"]}

dest = Path(__file__).resolve().parent / "params/caired_params.json"
dest.write_text(json.dumps(out, indent=2))
print("written", dest)
print(json.dumps({w: out["models"][w]["check_auc"] for w in out["models"]}, indent=1))
