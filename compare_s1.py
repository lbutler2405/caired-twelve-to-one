#!/usr/bin/env python3
"""
compare_s1.py. Secondary analysis S1 (training on all time-consistent ECGs, run allecg1).

The comparison with rebuild1 on the holdout (paired DeLong, descriptive) was fixed before the analysis was run.

Reads the frozen ensemble holdout predictions of both runs (written by evaluate_holdout.py, run once per run).
  runs/rebuild1/evaluation/holdout_predictions_ensemble.csv
  runs/allecg1/evaluation/holdout_predictions_ensemble.csv
For each model (12-lead p12, Lead I p1) it compares S1 with the primary model on the same holdout ECGs, giving the
AUC with DeLong 95% CI for each and the paired DeLong difference (S1 minus primary) with its 95% CI.
Descriptive only. No p-value is reported or used for a decision. Also reports the S1 12-lead minus Lead I gap next
to the primary gap. Writes runs/allecg1/analyses/compare_rebuild1/results.json (+ provenance) and refuses to overwrite.
"""
import hashlib, json, os, sys, time
from pathlib import Path
import pandas as pd

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parent)).resolve()
sys.path.insert(0, str(ROOT / "config"))
import stats as st

PRIMARY, S1 = "rebuild1", "allecg1"
MODELS = {"12lead": "p12", "lead1": "p1"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    f_p = ROOT / "runs" / PRIMARY / "evaluation/holdout_predictions_ensemble.csv"
    f_s = ROOT / "runs" / S1 / "evaluation/holdout_predictions_ensemble.csv"
    out = ROOT / "runs" / S1 / "analyses/compare_rebuild1"
    if out.exists():
        sys.exit(f"{out} exists - this comparison is run once; move it aside deliberately to re-run.")
    for f in (f_p, f_s):
        if not f.exists():
            sys.exit(f"missing {f}: run evaluate_holdout.py for that run first")
    P, S = pd.read_csv(f_p), pd.read_csv(f_s)
    for name, d in (("primary", P), ("S1", S)):
        assert d.study_id.is_unique and d.subject_id.is_unique, f"{name}: duplicate ECG or patient rows"
    assert set(P.study_id) == set(S.study_id), "the two runs were not evaluated on the same holdout ECGs"
    M = P.merge(S, on="study_id", suffixes=("_p", "_s"), validate="one_to_one")
    assert (M.subject_id_p == M.subject_id_s).all(), "study_id maps to different patients"
    assert (M.y_true_p == M.y_true_s).all(), "labels differ between runs"
    y = M.y_true_p.to_numpy()

    R = {"n_ecgs": int(len(M)), "n_cases": int(y.sum()), "models": {}, "note": "descriptive; no p-values used"}
    for w, col in MODELS.items():
        sp, ss = M[f"{col}_p"].to_numpy(), M[f"{col}_s"].to_numpy()
        a_p, ci_p = st.roc_auc_delong(y, sp)
        a_s, ci_s = st.roc_auc_delong(y, ss)
        d = st.delong_test(y, ss, sp)              # S1 minus primary
        R["models"][w] = {"auc_primary": a_p, "auc_primary_ci": list(ci_p), "auc_s1": a_s, "auc_s1_ci": list(ci_s),
                          "diff_s1_minus_primary": d["diff"], "diff_ci": [d["diff_lo"], d["diff_hi"]]}
    for tag, sfx in (("primary", "_p"), ("s1", "_s")):
        g = st.delong_test(y, M[f"p12{sfx}"].to_numpy(), M[f"p1{sfx}"].to_numpy())
        R[f"gap_12lead_minus_lead1_{tag}"] = {"diff": g["diff"], "ci": [g["diff_lo"], g["diff_hi"]]}

    B = json.loads((ROOT / "runs" / PRIMARY / "evaluation/results.json").read_text())["B_discrimination"]
    R["primary_B_section_for_crosscheck"] = B
    tmp = out.with_name(out.name + ".partial")
    if tmp.exists():
        tmp.rename(out.with_name(out.name + f".crashed_{time.strftime('%Y%m%d-%H%M%S')}"))
    tmp.mkdir(parents=True)
    (tmp / "results.json").write_text(json.dumps(R, indent=2))
    prov = {"run_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "sha256": {str(p.relative_to(ROOT)): sha(p) for p in (f_p, f_s, Path(__file__).resolve(), ROOT / "config/stats.py")}}
    prov["fingerprints"] = {r: {w: json.loads((ROOT / "runs" / r / w / "run_config.json").read_text())["fingerprint"]
                                for w in MODELS} for r in (PRIMARY, S1)}
    prov["evaluation_provenance_sha256"] = {r: sha(ROOT / "runs" / r / "evaluation/provenance.json") for r in (PRIMARY, S1)}
    (tmp / "provenance.json").write_text(json.dumps(prov, indent=2))
    tmp.rename(out)
    print(json.dumps(R, indent=2))


if __name__ == "__main__":
    main()
