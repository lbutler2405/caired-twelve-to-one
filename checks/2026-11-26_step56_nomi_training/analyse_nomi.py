"""Analysis of the MI-free training runs (nomi1, sizectl1), written before any of their results were seen.
Paired DeLong on the identical MI-free holdout (expected 28,457 / 3,587). Secondary analysis on holdout MI cases vs
controls. Aggregates to results.json in this folder. Reads frozen holdout predictions only and fits nothing."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "config"))
import evaluation as ev, stats as st, posthoc as phc
RUNS = ("rebuild1", "nomi1", "sizectl1"); WH = ("12lead", "lead1")
H = {}
for r in RUNS:
    for w in WH:
        oof, h = ev.load_fold_predictions(ROOT / "runs" / r, w)
        H[(r, w)] = (oof, h)
ref = H[("rebuild1", "12lead")][1][["subject_id", "study_id", "y_true"]].sort_values(["subject_id", "study_id"]).reset_index(drop=True)
assert (len(ref), int(ref.y_true.sum())) == (31777, 6907), (len(ref), int(ref.y_true.sum()))
for k, (_, h) in H.items():
    hh = h[["subject_id", "study_id", "y_true"]].sort_values(["subject_id", "study_id"]).reset_index(drop=True)
    assert hh.equals(ref), f"holdout IDs or labels differ for {k}"
f = phc.mi_flags(ROOT / "data/raw/mimic-iv-3.1/hosp", ref.subject_id.tolist())
mi = ref.subject_id.map(f.any_mi).astype(bool).to_numpy()
assert not (mi & (ref.y_true.to_numpy() == 0)).any()
P = {k: h.set_index(["subject_id", "study_id"]).loc[pd.MultiIndex.from_frame(ref[["subject_id", "study_id"]]), "p_ens"].to_numpy()
     for k, (_, h) in H.items()}
y = ref.y_true.to_numpy()
keep = ~mi; yk = y[keep]
R = {"plan": str(Path(__file__).parent.name), "n_mifree": int(keep.sum()), "cases_mifree": int(yk.sum()),
     "n_mi_cases": int(mi.sum())}
assert (R["n_mifree"], R["cases_mifree"]) == (28457, 3587), R


def auc(p, yy): a, (lo, hi) = st.roc_auc_delong(yy, p); return {"auc": a, "lo": lo, "hi": hi}


def band(d):
    lo, hi = d["diff_lo"], d["diff_hi"]
    if lo >= -0.010 and hi <= 0.010: return "little difference"
    if lo > 0.010: return "higher"
    if hi < -0.010: return "lower"
    return "inconclusive"


R["auc_mifree"] = {f"{r}_{w}": auc(P[(r, w)][keep], yk) for r in RUNS for w in WH}
R["check_rebuild1_reproduces_posthoc_c"] = {w: round(R["auc_mifree"][f"rebuild1_{w}"]["auc"], 3) for w in WH}
assert R["check_rebuild1_reproduces_posthoc_c"] == {"12lead": 0.836, "lead1": 0.809}, R["check_rebuild1_reproduces_posthoc_c"]
R["contrasts"] = {}
for w in WH:
    for a_, b_ in (("nomi1", "sizectl1"), ("nomi1", "rebuild1"), ("sizectl1", "rebuild1")):
        d = st.delong_test(yk, P[(a_, w)][keep], P[(b_, w)][keep]); d["reading"] = band(d)
        R["contrasts"][f"{a_}_minus_{b_}_{w}"] = d
R["gap_12lead_minus_lead1"] = {r: st.delong_test(yk, P[(r, "12lead")][keep], P[(r, "lead1")][keep]) for r in RUNS}
ctrl = y == 0; sel = mi | ctrl
R["secondary_mi_cases_vs_controls"] = {f"{r}_{w}": auc(P[(r, w)][sel], y[sel]) for r in RUNS for w in WH}
R["fold_auc_mifree"] = {f"{r}_{w}": [float(st.roc_auc_delong(yk, H[(r, w)][1].set_index(["subject_id", "study_id"]).loc[
    pd.MultiIndex.from_frame(ref[["subject_id", "study_id"]]), f"p{i}"].to_numpy()[keep])[0]) for i in range(5)]
    for r in RUNS for w in WH}
R["mean_pred_mifree"] = {f"{r}_{w}": float(P[(r, w)][keep].mean()) for r in RUNS for w in WH}
(Path(__file__).parent / "results.json").write_text(json.dumps(R, indent=1))
print(json.dumps({k: R[k] for k in ("n_mifree", "cases_mifree", "auc_mifree", "contrasts")}, indent=1, default=float)[:4000])
