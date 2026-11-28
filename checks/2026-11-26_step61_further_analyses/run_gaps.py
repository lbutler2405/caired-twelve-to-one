#!/usr/bin/env python3
"""
run_gaps.py. Post hoc analyses G2-G12 added during the revision.
The analysis rules were fixed before any full run.

  python checks/2026-11-26_step61_further_analyses/run_gaps.py                       # the real run (once)
  python checks/2026-11-26_step61_further_analyses/run_gaps.py --only G2,G3
  python checks/2026-11-26_step61_further_analyses/run_gaps.py --limit 3000 --out <scratch dir>   # smoke test

CPU only, from saved predictions. Reuses the frozen helpers of config/evaluation.py, config/stats.py and
config/posthoc.py. Before anything new it reproduces published numbers on the full holdout and stops on any mismatch
(also in smoke mode). Then (smoke mode) a seeded random subset of --limit holdout patients is analysed with reduced
replicates. Output: results.json (aggregates only) + provenance.json, via a .partial folder. Refuses to overwrite.
Terminal output: PASS lines with the reproduced published values only. No other metric is printed.
"""
from __future__ import annotations
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # CPU only
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("CAIRED_ROOT", HERE.parents[1])).resolve()
sys.path.insert(0, str(ROOT / "config"))
import evaluation as ev        # noqa: E402
import phenotypes as ph        # noqa: E402
import posthoc as phc          # noqa: E402
import stats as st             # noqa: E402

MODELS = ("12lead", "lead1")
COL = {"12lead": "p12", "lead1": "p1"}
ALL_GAPS = tuple(f"G{i}" for i in range(2, 13))
SEED = 20261126
N_BOOT = 2000
N_MATCH = 200
CART_MIN = 200
TOL = 1e-6
PLAN = HERE / "PLAN.md"
RUN = ROOT / "runs/rebuild1"
DATA = ROOT / "data"
HOSP = DATA / "raw/mimic-iv-3.1/hosp"
MM = DATA / "raw/mimic-iv-ecg-diagnostic-electrocardiogram/machine_measurements.csv"
STRESS_A1 = RUN / "analyses/stress_test"
STRESS_A2 = RUN / "analyses/stress_device"
STEP46 = ROOT / "checks/2026-11-25_step46_no_structural_disease/results.json"
FROZEN_CODE = ("config/evaluation.py", "config/stats.py", "evaluate_holdout.py", "config/phenotypes.py")
FROZEN_INPUTS = ("metadata/cohort_rebuilt_labels.csv", "metadata/ecg_care_setting_rebuilt.csv")
IMPORTED = ("config/evaluation.py", "config/stats.py", "config/posthoc.py", "config/phenotypes.py")

# ---- code lists, prefix match on de-dotted, upper-cased codes
STRUCT_FLAGS = ["heart_failure", "hfref", "hfpef", "cardiomyopathy", "cardiomegaly"]       # as in checks/2026-11-25_step46_no_structural_disease
STRUCT_EXTRA = {     # includes 398/I09, prosthetic-valve status, 404/I13; 424 restricted; congenital 7470-7474
    "valvular": {9: ("394", "395", "396", "397", "398", "4240", "4241", "4242", "4243", "V422", "V433"),
                 10: ("I05", "I06", "I07", "I08", "I09", "I34", "I35", "I36", "I37", "Z952", "Z953", "Z954")},
    "hypertensive_heart": {9: ("402", "404"), 10: ("I11", "I13")},
    "pulmonary_hypertension": {9: ("416",), 10: ("I27",)},
    "congenital": {9: ("745", "746", "7470", "7471", "7472", "7473", "7474"), 10: ("Q20", "Q21", "Q22", "Q23", "Q24", "Q25", "Q26")}}
STRUCT_EXCLUDE = {"congenital": {9: ("7455",), 10: ("Q211",)}}      # patent foramen ovale / secundum ASD: not counted
PFO = {9: ("7455",), 10: ("Q211",)}
ANGIO = {9: ("8855", "8856", "8857", "3722", "3723"),             # ICD-10-PCS codes mirror the ICD-9 list
         10: ("B210", "B211", "B212", "B213", "B200", "B201", "B202", "B203", "4A023N7", "4A023N8")}
T2MI_DEMAND = {9: ("41189",), 10: ("I21A1", "I21A9", "I248")}
NOISE_A1 = ("bw_6dB", "em_6dB", "ma_6dB", "bw_0dB", "em_0dB", "ma_0dB", "combined_wearable")
PROFILES = ("prof_handheld_causal_cal", "prof_handheld_zerophase_cal", "prof_watch_causal_cal", "prof_watch_zerophase_cal")
BRIDGE_SETS = ("clean", "combined_wearable", *PROFILES, "em_fixed12dB")
BRIDGE_TOL = 0.005
DEVICE_MAP_CONDITION = "prof_handheld_causal_cal"
YEAR_GROUPS = ("2008 - 2010", "2011 - 2013", "2014 - 2016", "2017 - 2019", "2020 - 2022")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def norm(s):
    return s.astype(str).str.strip().str.upper().str.replace(".", "", regex=False)


def hit(code, ver, spec):
    return ((ver == 9) & code.str.startswith(spec[9])) | ((ver == 10) & code.str.startswith(spec[10]))


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


class Checks:
    """Self-check. Prints the name, PASS and (for published anchors only) the published 3-dp value."""
    def __init__(self):
        self.passed = []

    def close(self, name, got, want, tol=TOL):
        if not (np.isfinite(got) and abs(float(got) - float(want)) <= tol):
            sys.exit(f"SELF-CHECK FAILED: {name} - stopping")
        self._ok(name)

    def dp3(self, name, got, published):
        if round(float(got), 3) != published:
            sys.exit(f"SELF-CHECK FAILED: {name} does not round to the published {published} - stopping")
        self._ok(f"{name} = {published:.3f} (published)")

    def equal(self, name, got, want):
        if got != want:
            sys.exit(f"SELF-CHECK FAILED: {name} - stopping")
        self._ok(name)

    def true(self, name, cond):
        if not cond:
            sys.exit(f"SELF-CHECK FAILED: {name} - stopping")
        self._ok(name)

    def _ok(self, name):
        self.passed.append(name); print(f"  PASS  {name}", flush=True)


# ====================================================================== shared blocks
def std_block(H, y, mask, yy=None, extra_scores=()):
    """Frozen subset block (posthoc.subset_block: DeLong AUCs + paired 12-lead minus Lead I) plus age+sex lp0 and
    any extra (name, column) score."""
    yy_ = y if yy is None else np.asarray(yy).astype(int)
    b = phc.subset_block(H, y, mask, yy=yy)
    if "note" in b:
        return b
    m = np.asarray(mask, bool)
    for name, c in (("age_sex", "lp0"), *extra_scores):
        b[name] = ev.auc_block(yy_[m], H.loc[m, c], with_ap=False)
    return b


def gain_block(y, s_new, s_base, n_boot, seed=SEED):
    """AUC gain s_new over s_base: point, paired stratified bootstrap percentile CI, paired DeLong for reference."""
    from sklearn.metrics import roc_auc_score
    b = st.paired_bootstrap_diff(y, s_new, s_base, roc_auc_score, n_boot=n_boot, seed=seed)
    d = st.delong_test(y, s_new, s_base)
    return {"gain": b["diff"], "boot_lo": b["lo"], "boot_hi": b["hi"], "n_boot": n_boot,
            "delong_diff_lo": d["diff_lo"], "delong_diff_hi": d["diff_hi"]}


def safe(fn, *a, **k):
    try:
        return fn(*a, **k)
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as e:
        return {"note": f"not estimated: {type(e).__name__}: {e}"}


# ====================================================================== analyses
def g2(C):
    H, y = C["H"], C["y"]; late, ctrl, h2 = C["late"], C["ctrl"], C["h2"]
    R = {"n_not_yet_coded": int(late.sum()), "n_not_yet_coded_in_H2": int((late & h2).sum())}
    for tag, m in (("vs_all_controls", late | ctrl), ("vs_admitted_H2_controls", late | (ctrl & h2))):
        yy = y[m]; d = H[m]
        blk = {"n": int(m.sum()), "cases": int(yy.sum()), "controls": int((1 - yy).sum())}
        if yy.sum() < 2 or (1 - yy).sum() < 2:
            R[tag] = {**blk, "note": "fewer than 2 cases or controls"}; continue
        for name, c in (("age_sex", "lp0"), ("age_sex_12lead", "lp1_12lead"), ("age_sex_lead1", "lp1_lead1"),
                        ("ecg_12lead", "p12"), ("ecg_lead1", "p1")):
            blk[name] = ev.auc_block(yy, d[c], with_ap=False)
        for w in MODELS:
            blk[f"gain_age_sex_{w}_over_age_sex"] = gain_block(yy, d[f"lp1_{w}"], d.lp0, C["n_boot"])
        dl = st.delong_test(yy, d.lp1_12lead, d.lp1_lead1)
        blk["combined_12lead_minus_combined_lead1"] = {k: dl[k] for k in ("diff", "diff_lo", "diff_hi")}
        R[tag] = blk
    return R


def g3(C):
    H, y, h2, ctrl = C["H"], C["y"], C["h2"], C["ctrl"]
    A = H[h2].copy()
    rows, first = [], None
    for i in range(C["n_match"]):
        ms, unmatched = ev.age_sex_matched_sample(A, seed=SEED + i)
        ym = ms.cad_chd.to_numpy().astype(int)
        if ym.sum() < 2 or (1 - ym).sum() < 2:
            continue
        r = {"n": len(ms), "unmatched_cases": unmatched, "a12": auc(ym, ms.p12), "a1": auc(ym, ms.p1), "aas": auc(ym, ms.lp0)}
        r["delta"] = r["a12"] - r["a1"]; rows.append(r)
        if i == 0:
            first = {"n": int(len(ms)), "cases": int(ym.sum()),
                     **{w: ev.auc_block(ym, ms[COL[w]], with_ap=False) for w in MODELS},
                     "age_sex": ev.auc_block(ym, ms.lp0, with_ap=False),
                     "delong_12lead_minus_lead1": {k: v for k, v in st.delong_test(ym, ms.p12, ms.p1).items()
                                                   if k in ("diff", "diff_lo", "diff_hi")}}
    df = pd.DataFrame(rows)

    def summ(c):
        return {"mean": float(df[c].mean()), "p2_5": float(np.percentile(df[c], 2.5)), "p97_5": float(np.percentile(df[c], 97.5))}
    a = {"population": "H2 (>= 1 non-observation admission); exact 1:1 sex and year-of-age matching without replacement",
         "n_matchings": int(len(df)), "n_matchings_requested": C["n_match"], "seeds": f"{SEED} + i",
         "matched_n_mean": float(df.n.mean()), "unmatched_cases_mean": float(df.unmatched_cases.mean()),
         "auc_12lead": summ("a12"), "auc_lead1": summ("a1"), "delta_12lead_minus_lead1": summ("delta"),
         "auc_age_sex_balance_check": summ("aas"),
         "note": "percentiles reflect matching variability only; matching 0 carries the DeLong (sampling) CI",
         "matching_0": first} if len(df) else {"note": "no estimable matching"}
    anyadm = H.subject_id.isin(C["any_admission"]).to_numpy()
    b = {}
    for tag, m, lab in (("primary_H2_vs_not_H2", ctrl, h2), ("secondary_H2_vs_no_admission_of_any_type", ctrl & (h2 | ~anyadm), h2)):
        yy = lab[m].astype(int); d = H[m]
        if yy.sum() < 2 or (1 - yy).sum() < 2:
            b[tag] = {"note": "fewer than 2 per group"}; continue
        b[tag] = {"n_controls": int(m.sum()), "admitted": int(yy.sum()),
                  **{w: ev.auc_block(yy, d[COL[w]], with_ap=False) for w in MODELS},
                  "age_sex": ev.auc_block(yy, d.lp0, with_ap=False)}
    # admitted vs not within exact sex/year-of-age matched controls (label = H2), one matching, seed SEED
    Ct = H[ctrl].assign(cad_chd=h2[ctrl].astype(int))
    ms, unm = ev.age_sex_matched_sample(Ct, seed=SEED)
    ym = ms.cad_chd.to_numpy().astype(int)
    b["matched_controls_H2_vs_not_H2"] = ({"note": "fewer than 2 per group"} if ym.sum() < 2 or (1 - ym).sum() < 2 else
        {"n": int(len(ms)), "admitted": int(ym.sum()), "admitted_unmatched": int(unm), "seed": SEED,
         **{w: ev.auc_block(ym, ms[COL[w]], with_ap=False) for w in MODELS},
         "age_sex_balance_check": ev.auc_block(ym, ms.lp0, with_ap=False)})
    return {"a_matched_within_ever_admitted": a, "b_score_vs_admission_in_controls": b}


def subgroup_masks(H, h2):
    G = {}
    for v in ("F", "M"):
        G[f"sex={v}"] = (H.gender == v).to_numpy()
    for lo, hi in ev.AGE_STRATA:
        lab = f"{lo}-{hi - 1}" if hi < 200 else f"{lo}+"
        G[f"age={lab}"] = ((H.age_at_ecg >= lo) & (H.age_at_ecg < hi)).to_numpy()
    for v in sorted(H.race6.dropna().unique()):
        G[f"race6={v}"] = (H.race6 == v).to_numpy()
    if H.race6.isna().any():
        G["race6=<missing>"] = H.race6.isna().to_numpy()
    G["admitted_H2=yes"] = h2; G["admitted_H2=no"] = ~h2
    return G


def g4(C):
    H, y = C["H"], C["y"]; rng = np.random.default_rng(SEED)
    R = {}
    for g, m in subgroup_masks(H, C["h2"]).items():
        yy = y[m]; row = {"n": int(m.sum()), "cases": int(yy.sum())}
        if yy.sum() < 2 or (1 - yy).sum() < 2:
            R[g] = {**row, "note": "fewer than 2 cases or controls"}; continue
        pos = np.flatnonzero(yy == 1); neg = np.flatnonzero(yy == 0)
        boot = [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(C["n_boot"])]
        for w in MODELS:
            S = C["rec"][w][:, m]; T = np.asarray(C["thr"][w])[:, None]; pr = S >= T
            per = []
            for f in range(5):
                cb = safe(ev.calibration_block, yy, S[f])
                per.append({"cal_intercept": cb.get("cal_intercept", np.nan), "cal_slope": cb.get("cal_slope", np.nan),
                            "mean_pred": float(S[f].mean()), "sensitivity": float(pr[f, yy == 1].mean()),
                            "specificity": float(1 - pr[f, yy == 0].mean())})
            out = {}
            for k in per[0]:
                v = np.array([p[k] for p in per], float)
                out[k] = {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)),
                          "n_folds_estimated": int(np.isfinite(v).sum())} if np.isfinite(v).all() else \
                         {"note": f"estimated in {int(np.isfinite(v).sum())}/5 folds",
                          "mean_of_estimated": float(np.nanmean(v)) if np.isfinite(v).any() else None}
            out["fpr"] = {"mean": 1 - out["specificity"]["mean"]}; out["fnr"] = {"mean": 1 - out["sensitivity"]["mean"]}
            bs = np.array([[pr[:, ix][:, yy[ix] == 1].mean(1).mean(), (~pr[:, ix][:, yy[ix] == 0]).mean(1).mean()] for ix in boot])
            for j, k in enumerate(("sensitivity", "specificity")):
                lo, hi = np.percentile(bs[:, j], [2.5, 97.5]); out[k]["boot_lo"] = float(lo); out[k]["boot_hi"] = float(hi)
            out["fpr"].update(boot_lo=1 - out["specificity"]["boot_hi"], boot_hi=1 - out["specificity"]["boot_lo"])
            out["fnr"].update(boot_lo=1 - out["sensitivity"]["boot_hi"], boot_hi=1 - out["sensitivity"]["boot_lo"])
            out["observed_prevalence"] = float(yy.mean())
            row[w] = out
        R[g] = row
    return {"subgroups": R, "n_boot": C["n_boot"],
            "note": "per fold model: own Platt map, own frozen development Youden threshold; mean/range over 5 folds; "
                    "bootstrap CI for fold-mean sensitivity/specificity (FPR/FNR = complements); calibration: range only"}


def combined_lp(C, P_folds=None, ens=None):
    """Frozen age+sex+Lead I model on degraded Lead I predictions. P_folds (5, n): exact per-fold application.
    ens (n,): ensemble approximation (each fold's Platt map applied to the ensemble score)."""
    H, b1, knots, maps = C["H"], C["b1"]["lead1"], C["knots"], C["maps"]["lead1"]
    lps = []
    for f in range(5):
        p = P_folds[f] if P_folds is not None else ens
        s = ev._sigmoid(ev.lp_logistic(maps[f], ev._logit(p)))
        lps.append(ev.lp_logistic(b1, ev.age_sex_design(H, knots, s)))
    return np.mean(lps, axis=0)


def g5(C, Ck):
    H, y, nb = C["H"], C["y"], C["n_boot"]
    A1 = pd.read_csv(STRESS_A1 / "predictions.csv").set_index("subject_id").loc[H.subject_id]
    z = np.load(STRESS_A2 / "predictions_holdout.npz")
    ids2 = pd.read_csv(STRESS_A2 / "ids.csv")
    pos2 = pd.Series(np.arange(len(ids2)), index=ids2.subject_id).loc[H.subject_id].to_numpy()
    ref = {"age_sex": ev.auc_block(y, H.lp0, with_ap=False)}
    out = {"reference": ref, "conditions": {}}

    def one(lp, ecg_alone, lp_clean_same):
        b = ev.auc_block(y, lp, with_ap=False)
        g = gain_block(y, lp, H.lp0.to_numpy(), nb)
        g_clean = auc(y, lp_clean_same) - auc(y, H.lp0)
        dl = st.delong_test(y, lp, lp_clean_same)
        return {"age_sex_plus_degraded_lead1": b, "gain_over_age_sex": g,
                "share_of_clean_gain_retained": float(g["gain"] / g_clean) if g_clean != 0 else None,
                "vs_clean_same_method": {k: dl[k] for k in ("diff", "diff_lo", "diff_hi")},
                "degraded_lead1_alone_auc": ev.auc_block(y, ecg_alone, with_ap=False)}

    # exact per-fold method (stress_device)
    clean2 = combined_lp(C, P_folds=z["clean"][:, pos2])      # reproduction on the full holdout is a self-check in main()
    out["reference"]["clean_per_fold_method"] = ev.auc_block(y, clean2, with_ap=False)
    out["reference"]["clean_frozen_lp1_lead1"] = ev.auc_block(y, H.lp1_lead1, with_ap=False)
    for n in ("combined_wearable", *PROFILES, "em_fixed12dB"):
        P = z[n][:, pos2]
        out["conditions"][f"{n}__per_fold"] = {"source": "stress_device (per-fold)", "method": "exact per-fold",
                                               **one(combined_lp(C, P_folds=P), P.mean(0), clean2)}
    # bridge: ensemble approximation on P.mean(0) of every per-fold set vs the exact method
    bridge = {}
    for n in BRIDGE_SETS:
        P = z[n][:, pos2]
        ex = auc(y, combined_lp(C, P_folds=P)); ap_ = auc(y, combined_lp(C, ens=P.mean(0)))
        bridge[n] = {"auc_exact": ex, "auc_ensemble_approx": ap_, "exact_minus_approx": ex - ap_}
    worst = max(abs(v["exact_minus_approx"]) for v in bridge.values())
    indicative = bool(worst > BRIDGE_TOL)
    out["bridge_exact_vs_ensemble_approx"] = {"sets": bridge, "max_abs_exact_minus_approx": worst, "tolerance": BRIDGE_TOL,
                                              "stress_test_only_conditions_indicative_only": indicative}
    # ensemble approximation (stress_test, ensemble only)
    clean1 = combined_lp(C, ens=A1["p_clean"].to_numpy())
    out["reference"]["clean_ensemble_approximation"] = ev.auc_block(y, clean1, with_ap=False)
    for n in NOISE_A1:
        e = A1[f"p_{n}"].to_numpy()
        out["conditions"][f"{n}__ensemble_approx"] = {"source": "stress_test (ensemble only)", "method": "ensemble approximation",
                                                      "indicative_only": indicative,
                                                      **one(combined_lp(C, ens=e), e, clean1)}
    out["note"] = ("12-lead not degraded. Per-fold method = paper's application; ensemble approximation applies each "
                   "fold's Platt map to the degraded ensemble score (per-fold predictions not saved for amendment 1). "
                   "share_of_clean_gain_retained is a point estimate only")
    return out


def g6(C):
    H, y, h2 = C["H"], C["y"], C["h2"]
    old = H[STRUCT_FLAGS].fillna(0).astype(bool).any(axis=1).to_numpy()
    ext = old | C["struct_extra_any"]
    R = {"definition": {"step46_flags": STRUCT_FLAGS, "added_codes": {k: {str(v): list(c) for v, c in s.items()} for k, s in STRUCT_EXTRA.items()},
                        "excluded_codes": {k: {str(v): list(c) for v, c in s.items()} for k, s in STRUCT_EXCLUDE.items()}},
         "counts": {"step46_any": int(old.sum()), "extended_any": int(ext.sum()),
                    "extended_cases": int((ext & C["case"]).sum()), "extended_controls": int((ext & C["ctrl"]).sum()),
                    "added_only_by_extension": int((ext & ~old).sum()),
                    "pfo_patients_not_counted": int(C["pfo"].sum()),
                    "pfo_patients_without_other_structural": int((C["pfo"] & ~ext).sum()),
                    **{f"added_{k}": int(C["struct_extra"][k].sum()) for k in STRUCT_EXTRA}}}
    allp = np.ones(len(H), bool)
    for tag, m in (("all_without_extended_structural", allp & ~ext), ("admitted_H2_without_extended_structural", h2 & ~ext)):
        R[tag] = std_block(H, y, m, extra_scores=(("age_alone", "age_at_ecg"),))
    if STEP46.exists():
        S = json.loads(STEP46.read_text())["scenarios"]
        R["step46_reference"] = {k: {"auc_12lead": S[k]["auc_12lead"], "auc_lead1": S[k]["auc_lead1"]}
                                 for k in ("S1_no_structural", "S4_admitted_no_structural")}
    return R


def g7(C):
    H, y = C["H"], C["y"]; ang = C["angio"]
    return {"group": "coronary angiography or left-heart catheterisation (procedures_icd, inpatient encounters only)",
            "codes": {str(k): list(v) for k, v in ANGIO.items()},
            "n_procedure": int(ang.sum()), "n_procedure_cases": int((ang & C["case"]).sum()),
            "n_procedure_controls": int((ang & C["ctrl"]).sum()),
            "b_within_procedure_patients_MAIN": std_block(H, y, ang),
            "a_all_cases_vs_procedure_controls": std_block(H, y, C["case"] | (C["ctrl"] & ang)),
            "note": "verification bias: referral for the procedure may itself be ECG-driven; procedures_icd covers hospital admissions only"}


def ci_flag(blk, head):
    """True if each model's DeLong CI in the block includes the headline AUC of the same patients."""
    if "note" in blk:
        return None
    return {w: bool(blk[w]["auc_lo"] <= head[w] <= blk[w]["auc_hi"]) for w in MODELS}


def g8(C):
    H, y = C["H"], C["y"]; ctrl = C["ctrl"]
    head = {w: auc(y, H[COL[w]]) for w in MODELS}
    R = {"headline_auc_analysed_patients": head, "anchor_year_group": {}, "estimated_ecg_period_secondary": {},
         "coding_era_cases_vs_all_controls": {}}
    for key, col in (("anchor_year_group", "anchor_year_group"), ("estimated_ecg_period_secondary", "est_period")):
        for g in sorted(H[col].dropna().unique()):
            blk = std_block(H, y, (H[col] == g).to_numpy())
            R[key][g] = {**blk, "ci_includes_headline": ci_flag(blk, head)}
    R["anchor_year_group_missing"] = int(H.anchor_year_group.isna().sum())
    for era in ("icd9_only", "icd10_only", "mixed"):
        blk = std_block(H, y, (C["case"] & (H.coding_era == era).to_numpy()) | ctrl)
        R["coding_era_cases_vs_all_controls"][era] = {**blk, "ci_includes_headline": ci_flag(blk, head)}
    R["note"] = ("anchor_year_group is the patient's anchor period, not the ECG date; estimated period error +/- 1 year; "
                 "headline = AUC over all analysed holdout patients")
    return R


def g9(C):
    H, y, nb = C["H"], C["y"], C["n_boot"]; cmin = CART_MIN
    cart = H.cart_id
    dtab = C["dev_cart_counts"]                       # development index ECGs: carts selected on these counts only
    q = dtab[(dtab["cases"] >= cmin) & (dtab["controls"] >= cmin)].sort_values("n", ascending=False)
    groups, est = {}, []
    for rank, c in enumerate(q.index, 1):
        m = (cart == c).to_numpy()
        b = std_block(H, y, m); groups[f"cart_rank_{rank}"] = {"dev_n": int(q.loc[c, "n"]), **b}
        if "note" not in b:
            est.append(m)
    rng_ = {}
    if est:
        a = np.array([[groups[k]["12lead"]["auc"], groups[k]["lead1"]["auc"], groups[k]["difference_12lead_minus_lead1"]["diff"],
                       groups[k]["age_sex"]["auc"]] for k in groups if "note" not in groups[k]])
        for j, k in enumerate(("12lead", "lead1", "difference_12lead_minus_lead1", "age_sex")):
            rng_[k] = {"min": float(a[:, j].min()), "max": float(a[:, j].max())}
    # shortcut test: size-weighted mean within-cart AUC vs pooled AUC of the same patients, bootstrap within cart x outcome
    shortcut = None
    if est:
        pooled_m = np.any(np.stack(est), axis=0); wts = np.array([m.sum() for m in est], float)
        strata = [(np.flatnonzero(m & (y == 1)), np.flatnonzero(m & (y == 0))) for m in est]
        sc = {w: H[COL[w]].to_numpy() for w in MODELS}; sc["age_sex"] = H.lp0.to_numpy()

        def stat(ixs):
            res = {}
            for w, sv in sc.items():
                within = np.array([auc(y[ix], sv[ix]) for ix in ixs])
                allix = np.concatenate(ixs)
                res[w] = (float(np.sum(wts * within) / wts.sum()), auc(y[allix], sv[allix]))
            return res
        pt = stat([np.concatenate(s_) for s_ in strata])
        rng = np.random.default_rng(SEED); bs = []
        for _ in range(nb):
            bs.append(stat([np.concatenate([rng.choice(p_, len(p_)), rng.choice(n_, len(n_))]) for p_, n_ in strata]))
        shortcut = {"n_patients": int(pooled_m.sum()), "n_carts": len(est), "n_boot": nb}
        for w in sc:
            d = np.array([r[w][1] - r[w][0] for r in bs]); lo, hi = np.percentile(d, [2.5, 97.5])
            shortcut[w] = {"weighted_within_cart_auc": pt[w][0], "pooled_auc_same_patients": pt[w][1],
                           "pooled_minus_within": pt[w][1] - pt[w][0], "boot_lo": float(lo), "boot_hi": float(hi)}
    largest = q.index[0] if len(q) else (dtab.sort_values("n", ascending=False).index[0] if len(dtab) else None)
    return {"selection": f"carts with >= {cmin} cases and >= {cmin} controls among DEVELOPMENT index ECGs; largest = most development ECGs",
            "n_carts_dev": int(len(dtab)), "n_missing_cart_holdout": int(cart.isna().sum()),
            "n_qualifying_carts": int(len(q)), "n_qualifying_estimable_in_holdout": len(est),
            "holdout_patients_in_qualifying_carts": int(cart.isin(q.index).sum()),
            "within_cart": groups, "range_over_qualifying_carts": rng_, "shortcut_test": shortcut,
            "largest_cart_holdout_n": int((cart == largest).sum()) if largest is not None else None,
            "excluding_largest_cart": std_block(H, y, (cart != largest).to_numpy()) if largest is not None else None,
            "note": "carts identified by size rank only"}


def g10(C):
    H, y = C["H"], C["y"]; case = C["case"]; ctrl = C["ctrl"]
    a = case & C["index_only"]; b = case & C["t2_only"]
    return {"a_cases_coded_only_on_index_encounter": {"n_cases_removed": int(a.sum()), "result": std_block(H, y, ~a),
                                                      "removed_cases_vs_all_controls": std_block(H, y, a | ctrl)},
            "b_cases_only_type2_mi_or_demand_ischaemia": {"codes": {str(k): list(v) for k, v in T2MI_DEMAND.items()},
                                                          "n_cases_removed": int(b.sum()), "result": std_block(H, y, ~b),
                                                          "removed_cases_vs_all_controls": std_block(H, y, b | ctrl),
                                                          "note": "type 2 MI codes (I21.A1/I21.A9) exist only in the ICD-10 era"}}


def g11(C):
    cm = pd.read_csv(STRESS_A2 / "cinc_ids.csv"); pc = np.load(STRESS_A2 / "predictions_cinc.npy")
    if C["limit"]:
        cm = cm.head(C["limit"]); pc = pc[:, :len(cm)]
    maps, thr = C["maps"]["lead1"], C["thr"]["lead1"]
    y, S = C["y"], C["rec"]["lead1"]
    R = {"n": {lab: int((cm.label == lab).sum()) for lab in ("N", "A")}}

    def pct(bb, tt):
        res = {}
        for lab, name in (("N", "normal_rhythm"), ("A", "atrial_fibrillation")):
            m = (cm.label == lab).to_numpy()
            v = [float(100 * (ev._sigmoid(ev.lp_logistic(bb[f], ev._logit(pc[f, m]))) >= tt[f]).mean()) if m.any() else np.nan
                 for f in range(5)]
            res[f"pct_{name}_above_threshold"] = {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}
        return res
    R["primary_frozen_maps_and_thresholds"] = pct(maps, thr)
    T = np.asarray(thr)[:, None]
    R["reference_mimic_holdout_clean"] = {"pct_controls_above_threshold_fold_mean": float(100 * (S[:, y == 0] >= T[:, :]).mean(1).mean()),
                                          "pct_cases_above_threshold_fold_mean": float(100 * (S[:, y == 1] >= T).mean(1).mean())}
    # secondary: device-specific map + threshold fitted on development OOF under the handheld calibrated profile
    zd = np.load(STRESS_A2 / "predictions_dev.npz"); D = pd.read_csv(STRESS_A2 / "dev_ids.csv")
    po = zd[DEVICE_MAP_CONDITION]; yd = D.y_true.to_numpy().astype(int)
    bdev, tdev = {}, []
    for f in range(5):
        m = D.fold.to_numpy() == f
        bdev[f] = ev.fit_logistic(ev._logit(po[m]), yd[m])
        tdev.append(ev.youden_threshold(yd[m], ev._sigmoid(ev.lp_logistic(bdev[f], ev._logit(po[m])))))
    R["secondary_device_map_" + DEVICE_MAP_CONDITION] = pct(bdev, tdev)
    R["note"] = "no CAD labels for CinC; per fold model, mean/range over 5 folds"
    return R


def g12(C):
    H, y, nb = C["H"], C["y"], C["n_boot"]
    G = subgroup_masks(H, C["h2"])
    p12, p1 = H.p12.to_numpy(), H.p1.to_numpy()
    rng = np.random.default_rng(SEED)
    contrasts = [("women_minus_men", "sex=F", "sex=M")] + \
                [(f"age_{a}_minus_18-49", f"age={a}", "age=18-49") for a in ("50-64", "65-74", "75+")]
    need = sorted({g for _, a, b in contrasts for g in (a, b)})
    idx = {g: (np.flatnonzero(G[g] & (y == 1)), np.flatnonzero(G[g] & (y == 0))) for g in need}
    point, deltas = {}, {}
    for g in need:
        m = G[g]
        if y[m].sum() < 2 or (1 - y[m]).sum() < 2:
            deltas[g] = {"note": "fewer than 2 cases or controls"}; continue
        d = st.delong_test(y[m], p12[m], p1[m]); point[g] = d["diff"]
        deltas[g] = {"n": int(m.sum()), "cases": int(y[m].sum()), **{k: d[k] for k in ("diff", "diff_lo", "diff_hi")}}
    ok = [g for g in need if g in point]
    boots = {g: np.empty(nb) for g in ok}
    for b in range(nb):
        for g in ok:
            pos, neg = idx[g]; ix = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
            boots[g][b] = auc(y[ix], p12[ix]) - auc(y[ix], p1[ix])
    out = {}
    for name, a, b in contrasts:
        if a in point and b in point:
            dd = boots[a] - boots[b]; lo, hi = np.percentile(dd, [2.5, 97.5])
            out[name] = {"dod": point[a] - point[b], "boot_lo": float(lo), "boot_hi": float(hi)}
        else:
            out[name] = {"note": "not estimable"}
    return {"delta_per_subgroup": deltas, "difference_of_differences": out, "n_boot": nb,
            "note": "bootstrap resamples patients within each subgroup x outcome stratum; both models on the same resample"}


GAPS = {"G2": g2, "G3": g3, "G4": g4, "G5": g5, "G6": g6, "G7": g7, "G8": g8, "G9": g9, "G10": g10, "G11": g11, "G12": g12}


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma-separated subset of G2..G12")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: seeded random subset of N holdout patients")
    ap.add_argument("--out", default=None, help="output folder (required with --limit, must be outside runs/)")
    ap.add_argument("--n-boot", type=int, default=None, help="smoke test only: bootstrap replicates (default 50)")
    ap.add_argument("--n-match", type=int, default=None, help="smoke test only: G3 matchings (default 5)")
    a = ap.parse_args()
    only = ALL_GAPS if a.only is None else tuple(g.strip().upper() for g in a.only.split(","))
    bad = set(only) - set(ALL_GAPS)
    if bad:
        sys.exit(f"unknown analyses: {sorted(bad)}")
    smoke = a.limit is not None
    if (a.n_boot or a.n_match) and not smoke:
        sys.exit("--n-boot / --n-match are for smoke tests only; the real run uses the planned 2,000 / 200")
    final = Path(a.out).resolve() if a.out else RUN / "analyses" / "further_analyses"
    if smoke and (a.out is None or (ROOT / "runs") in final.parents or final == ROOT / "runs"):
        sys.exit("--limit requires --out outside runs/")
    if final.exists():
        sys.exit(f"{final} exists - refusing to overwrite; move it aside deliberately to re-run.")
    part = final.with_name(final.name + ".partial")
    if part.exists():
        part.rename(final.with_name(f"{final.name}.crashed_{time.strftime('%Y%m%d-%H%M%S')}"))
    t0 = time.time()
    F = json.loads((RUN / "evaluation/results.json").read_text())
    Fprov = json.loads((RUN / "evaluation/provenance.json").read_text())
    PH = json.loads((RUN / "analyses/posthoc_review/results.json").read_text())
    Ck = Checks()
    print(f"mode: {'SMOKE (no metric values printed beyond published anchors)' if smoke else 'FULL'}; analyses {','.join(only)}", flush=True)
    print("self-check on the full holdout:", flush=True)
    for f in FROZEN_CODE:
        Ck.equal(f"sha256 {f} == frozen provenance", sha(ROOT / f), Fprov["code"][f])
    for f in FROZEN_INPUTS:
        Ck.equal(f"sha256 {f} == frozen provenance", sha(DATA / f), Fprov["inputs"][f])
    for w in MODELS:
        Ck.equal(f"run fingerprint {w} == frozen provenance",
                 json.loads((RUN / w / "run_config.json").read_text())["fingerprint"], Fprov["run_fingerprints"][w])

    # ---------------- load and align exactly as evaluate_holdout.py
    P = {w: ev.load_fold_predictions(RUN, w) for w in MODELS}
    lab = pd.read_csv(DATA / "metadata/cohort_rebuilt_labels.csv")
    cs = pd.read_csv(DATA / "metadata/ecg_care_setting_rebuilt.csv")
    for k in (0, 1):
        A_, B_ = P["12lead"][k], P["lead1"][k]
        assert set(zip(A_.subject_id, A_.study_id)) == set(zip(B_.subject_id, B_.study_id)), "models on different patients/ECGs"
    H = P["12lead"][1][["subject_id", "study_id", "y_true"]].copy()
    for w in MODELS:
        H = H.merge(P[w][1][["subject_id", "p_ens"]].rename(columns={"p_ens": COL[w]}), on="subject_id", validate="1:1")
    H = H.merge(lab.drop(columns=["study_id"]), on="subject_id", validate="1:1").merge(cs, on="subject_id", how="left", validate="1:1")
    assert H.setting.notna().all() and (H.y_true == H.cad_chd).all()
    H = H.sort_values("subject_id").reset_index(drop=True)
    y = H.y_true.to_numpy().astype(int)
    Ck.equal("n_holdout / cases == frozen", (len(H), int(y.sum())), (F["n_holdout"], F["holdout_cases"]))

    maps, rec, dev, thr = {}, {}, {}, {}
    for w in MODELS:
        o, h = P[w]
        hh = h.set_index("subject_id").loc[H.subject_id].reset_index()
        maps[w] = ev.fit_platt_maps(o)
        for f in range(5):
            for i, b in enumerate(maps[w][f]):
                Ck.close(f"Platt map {w} fold {f} beta{i}", float(b), F["platt_maps"][w][str(f)][i])
        rec[w] = ev.platt_holdout_per_fold(hh, maps[w])
        ro = ev.platt_oof(o, maps[w]); dev[w] = o.assign(rec=ro)
        thr[w] = []
        for f in range(5):
            m = (o.fold == f).to_numpy()
            thr[w].append(ev.youden_threshold(o.y_true.to_numpy()[m], ro[m]))
            Ck.close(f"Youden threshold {w} fold {f} == frozen", thr[w][f], F["D_operating"][w]["youden"]["holdout_per_fold"][f]["threshold"], tol=1e-12)
    D = lab[lab.subject_id.isin(P["12lead"][0].subject_id)].reset_index(drop=True)
    b1, knots = {}, None
    for w in MODELS:
        Dw = D.merge(dev[w][["subject_id", "rec"]], on="subject_id", validate="1:1")
        l0, l1, _, b1[w], knots = ev.baseline_models(Dw, Dw.rec.to_numpy(), H, list(rec[w]))
        H["lp0"] = l0; H[f"lp1_{w}"] = l1
        Ck.close(f"age+sex+{w} AUC == frozen", auc(y, l1), F["G_age"][w]["age_sex_plus_ecg"]["auc"])
    Ck.dp3("age+sex+12-lead AUC", auc(y, H.lp1_12lead), 0.865)
    Ck.dp3("age+sex+Lead I AUC", auc(y, H.lp1_lead1), 0.848)
    Ck.close("age+sex AUC == frozen", auc(y, H.lp0), F["G_age"]["age_sex_model"]["auc"])
    Ck.dp3("age+sex AUC", auc(y, H.lp0), 0.792)
    for w, pub in (("12lead", 0.856), ("lead1", 0.823)):          # headline AUCs as published
        Ck.close(f"headline ensemble AUC {w} == frozen", auc(y, H[COL[w]]), F["B_discrimination"][w]["auc"])
        Ck.dp3(f"headline ensemble AUC {w}", auc(y, H[COL[w]]), pub)
    for w, pub in (("12lead", 0.073), ("lead1", 0.056)):
        Ck.dp3(f"whole-holdout gain of {w} over age+sex (from unrounded AUCs)", auc(y, H[f"lp1_{w}"]) - auc(y, H.lp0), pub)
    h2 = H.subject_id.isin(ev.nonobservation_admitted(HOSP)).to_numpy()
    Ck.equal("H2 n / cases == 19,763 / 5,977", (int(h2.sum()), int(y[h2].sum())), (19763, 5977))
    for w, pub in (("12lead", 0.830), ("lead1", 0.792)):
        Ck.close(f"H2 AUC {w} == frozen", auc(y[h2], H.loc[h2, COL[w]]), F["H_admission"]["H2_any_nonobservation_admission"][w]["auc"])
        Ck.dp3(f"H2 AUC {w}", auc(y[h2], H.loc[h2, COL[w]]), pub)
    case = (H.cad_chd == 1).to_numpy(); ctrl = ~case
    _, cor = ev.diagnosis_flags(HOSP, H.subject_id)
    late = np.zeros(len(H), bool)
    late[case] = ev.not_yet_coded_at_ecg(H.loc[case, ["subject_id", "ecg_time", "hadm_id"]], cor).to_numpy()
    Ck.equal("not-yet-coded cases == 747", int(late.sum()), 747)
    m = late | ctrl; g = PH["g_not_yet_coded_vs_controls"]
    for name, c, pub in (("12lead", "p12", 0.756), ("lead1", "p1", 0.723), ("age_sex", "lp0", 0.745)):
        Ck.close(f"not-yet-coded vs controls AUC {name} == frozen post hoc", auc(y[m], H.loc[m, c]), g[name]["auc"])
        Ck.dp3(f"not-yet-coded vs controls AUC {name}", auc(y[m], H.loc[m, c]), pub)
    if STEP46.exists():
        S46 = json.loads(STEP46.read_text())["scenarios"]
        old = H[STRUCT_FLAGS].fillna(0).astype(bool).any(axis=1).to_numpy()
        for tag, mm in (("S1_no_structural", ~old), ("S4_admitted_no_structural", h2 & ~old)):
            for w, k in (("12lead", "auc_12lead"), ("lead1", "auc_lead1")):
                Ck.close(f"step46 {tag} {w} AUC reproduced", auc(y[mm], H.loc[mm, COL[w]]), S46[tag][k])
            Ck.dp3(f"step46 {tag} 12lead AUC", auc(y[mm], H.loc[mm, "p12"]), {"S1_no_structural": 0.838, "S4_admitted_no_structural": 0.814}[tag])

    # ---------------- saved degraded-prediction files align with the holdout and reproduce the clean model (G5, G11)
    ids1 = pd.read_csv(STRESS_A1 / "ids.csv"); ids2 = pd.read_csv(STRESS_A2 / "ids.csv")
    Ck.true("stress_test / stress_device ids == holdout patients and index ECGs",
            set(zip(ids1.subject_id, ids1.study_id)) == set(zip(H.subject_id, H.study_id)) ==
            set(zip(ids2.subject_id, ids2.study_id)))
    A1c = pd.read_csv(STRESS_A1 / "predictions.csv", usecols=["subject_id", "p_clean"]).set_index("subject_id").p_clean.loc[H.subject_id]
    Ck.true("stress_test clean ensemble == saved Lead I ensemble (max |diff| <= 5e-3)",
            float(np.abs(A1c.to_numpy() - H.p1.to_numpy()).max()) <= 5e-3)
    z0 = np.load(STRESS_A2 / "predictions_holdout.npz")["clean"]
    pos0 = pd.Series(np.arange(len(ids2)), index=ids2.subject_id).loc[H.subject_id].to_numpy()
    tmpC = {"H": H, "b1": b1, "knots": knots, "maps": maps}
    Ck.close("stress_device clean per-fold age+sex+Lead I AUC == frozen (tol 1e-3, float32 re-inference)",
             auc(y, combined_lp(tmpC, P_folds=z0[:, pos0])), F["G_age"]["lead1"]["age_sex_plus_ecg"]["auc"], tol=1e-3)
    zd = np.load(STRESS_A2 / "predictions_dev.npz"); Dd = pd.read_csv(STRESS_A2 / "dev_ids.csv")
    o1 = P["lead1"][0].set_index("subject_id")
    Ck.true("stress_device dev ids: OOF patients with the same fold",
            len(Dd) == len(o1) and (o1.loc[Dd.subject_id, "fold"].to_numpy() == Dd.fold.to_numpy()).all()
            and (o1.loc[Dd.subject_id, "y_true"].to_numpy() == Dd.y_true.to_numpy()).all())
    Ck.true("stress_device dev clean == saved OOF Lead I (max |diff| <= 5e-3)",
            float(np.abs(zd["clean"] - o1.loc[Dd.subject_id, "y_prob"].to_numpy()).max()) <= 5e-3)
    del z0, zd

    # ---------------- raw-table derived per-patient fields (full holdout)
    sids = set(H.subject_id)
    dx = pd.read_csv(HOSP / "diagnoses_icd.csv.gz", dtype={"icd_code": str}, usecols=["subject_id", "hadm_id", "icd_code", "icd_version"])
    dx = dx[dx.subject_id.isin(sids)].copy(); dx["code"] = norm(dx.icd_code); v = dx.icd_version.astype(int)
    dx["cor"] = hit(dx.code, v, ph.CAD_CHD)
    corx = dx[dx.cor]
    Ck.true("coronary-coded patients == holdout cases", set(corx.subject_id) == set(H.subject_id[case]))
    Ck.true("coronary encounters == evaluation.diagnosis_flags encounters",
            set(zip(corx.subject_id, corx.hadm_id)) == set(zip(cor.subject_id, cor.hadm_id)))
    struct_extra = {}
    for k, spec in STRUCT_EXTRA.items():
        hk = hit(dx.code, v, spec)
        if k in STRUCT_EXCLUDE:
            hk &= ~hit(dx.code, v, STRUCT_EXCLUDE[k])
        s_ = set(dx.subject_id[hk]); struct_extra[k] = H.subject_id.isin(s_).to_numpy()
    pfo = H.subject_id.isin(set(dx.subject_id[hit(dx.code, v, PFO)])).to_numpy()
    struct_extra_any = np.any(np.stack(list(struct_extra.values())), axis=0)
    # index-encounter-only cases (G10a)
    enc = corx.groupby("subject_id").hadm_id.apply(lambda s: frozenset(s.astype("int64")))
    idx_h = H.set_index("subject_id").hadm_id
    index_only = H.subject_id.map(lambda s: s in enc.index and pd.notna(idx_h[s]) and enc[s] == frozenset([int(idx_h[s])])).to_numpy()
    # only type 2 MI / demand ischaemia (G10b)
    corx = corx.assign(t2=hit(corx.code, corx.icd_version.astype(int), T2MI_DEMAND))
    t2s = corx.groupby("subject_id").t2.all()
    t2_only = H.subject_id.map(t2s).astype("boolean").fillna(False).astype(bool).to_numpy()
    # coding era of cases (G8)
    vers = corx.groupby("subject_id").icd_version.agg(lambda s: frozenset(s.astype(int)))
    H["coding_era"] = H.subject_id.map(lambda s: None if s not in vers.index else
                                       ("icd9_only" if vers[s] == {9} else "icd10_only" if vers[s] == {10} else "mixed"))
    del dx
    # angiography (G7)
    pr = pd.read_csv(HOSP / "procedures_icd.csv.gz", dtype={"icd_code": str}, usecols=["subject_id", "icd_code", "icd_version"])
    pr = pr[pr.subject_id.isin(sids)]
    angio = H.subject_id.isin(set(pr.subject_id[hit(norm(pr.icd_code), pr.icd_version.astype(int), ANGIO)])).to_numpy()
    del pr
    # anchor_year_group and estimated ECG period (G8)
    pt = pd.read_csv(HOSP / "patients.csv.gz", usecols=["subject_id", "anchor_year", "anchor_year_group"])
    H = H.merge(pt[["subject_id", "anchor_year_group"]], on="subject_id", how="left", validate="1:1")
    est = H.anchor_year_group.str[:4].astype(float) + 1 + (pd.to_datetime(H.ecg_time).dt.year - H.anchor_year)

    def period(x):
        if pd.isna(x):
            return None
        for gname in YEAR_GROUPS:
            if int(gname[:4]) <= x <= int(gname[-4:]):
                return gname
        return "<2008" if x < 2008 else ">2022"
    H["est_period"] = est.map(period)
    # any admission of any type (G3b secondary)
    adm = pd.read_csv(HOSP / "admissions.csv.gz", usecols=["subject_id"])
    any_admission = set(adm.subject_id) & sids
    # index-ECG cart (G9): only the index study's row of machine_measurements
    # development index ECGs too (carts are selected on development counts)
    keys = set(zip(H.subject_id, H.study_id)) | set(zip(D.subject_id, D.study_id)); studies = {k[1] for k in keys}; carts = []
    for ch in pd.read_csv(MM, usecols=["subject_id", "study_id", "cart_id"], chunksize=500_000):
        ch = ch[ch.study_id.isin(studies)]
        ch = ch[[k in keys for k in zip(ch.subject_id, ch.study_id)]]
        carts.append(ch)
    carts = pd.concat(carts)
    assert carts.study_id.is_unique, "more than one machine_measurements row per index study"
    H = H.merge(carts[["study_id", "cart_id"]], on="study_id", how="left", validate="1:1")
    Dc = D[["study_id", "cad_chd"]].merge(carts[["study_id", "cart_id"]], on="study_id", how="left", validate="1:1").dropna(subset=["cart_id"])
    dev_cart_counts = Dc.groupby("cart_id").cad_chd.agg(n="size", cases="sum")
    dev_cart_counts["controls"] = dev_cart_counts["n"] - dev_cart_counts["cases"]
    del Dc
    assert (H.subject_id.diff().dropna() > 0).all(), "row order changed"
    print(f"all {len(Ck.passed)} self-checks passed ({time.time() - t0:.0f} s); computing", flush=True)

    # ---------------- context (optionally a seeded random subset for smoke tests)
    fields = {"late": late, "h2": h2, "case": case, "ctrl": ctrl, "angio": angio, "index_only": index_only,
              "t2_only": t2_only, "struct_extra_any": struct_extra_any, "pfo": pfo}
    keep = np.ones(len(H), bool)
    if smoke:
        keep = np.zeros(len(H), bool)
        keep[np.random.default_rng(SEED).choice(len(H), min(a.limit, len(H)), replace=False)] = True
    C = {"H": H[keep].reset_index(drop=True), "y": y[keep], **{k: v[keep] for k, v in fields.items()},
         "struct_extra": {k: v[keep] for k, v in struct_extra.items()},
         "rec": {w: rec[w][:, keep] for w in MODELS}, "thr": thr, "maps": maps, "b1": b1, "knots": knots,
         "any_admission": any_admission, "dev_cart_counts": dev_cart_counts, "full": not smoke, "limit": a.limit,
         "frozen_G_lead1": F["G_age"]["lead1"]["age_sex_plus_ecg"]["auc"],
         "n_boot": (a.n_boot or 50) if smoke else N_BOOT, "n_match": (a.n_match or 5) if smoke else N_MATCH,
         }
    part.mkdir(parents=True)
    R = {"post_hoc": True, "descriptive": True, "ci": "95%, unadjusted for multiplicity; no p-values",
         "plan": str(PLAN.relative_to(ROOT)), "mode": "smoke" if smoke else "full", "limit": a.limit,
         "n_holdout_analysed": int(keep.sum()), "cases_analysed": int(y[keep].sum()),
         "seed": SEED, "n_boot": C["n_boot"], "n_match": C["n_match"], "self_checks_passed": Ck.passed, "results": {}}
    for gname in only:
        t = time.time()
        R["results"][gname] = GAPS[gname](C, Ck) if gname == "G5" else GAPS[gname](C)
        print(f"  {gname} done ({time.time() - t:.0f} s)", flush=True)
    (part / "results.json").write_text(json.dumps(R, indent=2, default=float))

    inputs = [RUN / w / f"fold{f}_{k}_predictions.csv" for w in MODELS for f in range(5) for k in ("val", "holdout")] + \
             [RUN / w / "run_config.json" for w in MODELS] + \
             [RUN / "evaluation/results.json", RUN / "evaluation/provenance.json", RUN / "analyses/posthoc_review/results.json",
              DATA / "metadata/cohort_rebuilt_labels.csv", DATA / "metadata/ecg_care_setting_rebuilt.csv",
              HOSP / "diagnoses_icd.csv.gz", HOSP / "admissions.csv.gz", HOSP / "procedures_icd.csv.gz", HOSP / "patients.csv.gz", MM,
              STRESS_A1 / "predictions.csv", STRESS_A1 / "ids.csv", STRESS_A2 / "predictions_holdout.npz", STRESS_A2 / "ids.csv",
              STRESS_A2 / "predictions_cinc.npy", STRESS_A2 / "cinc_ids.csv", STRESS_A2 / "predictions_dev.npz",
              STRESS_A2 / "dev_ids.csv"] + ([STEP46] if STEP46.exists() else [])
    import scipy, sklearn
    prov = {"mode": R["mode"], "args": vars(a), "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "script": {str(Path(__file__).resolve().relative_to(ROOT)): sha(Path(__file__).resolve())},
            "plan": {str(PLAN.relative_to(ROOT)): sha(PLAN)} if PLAN.exists() else {},
            "imported_code": {f: sha(ROOT / f) for f in IMPORTED},
            "config_posthoc_py_sha256": sha(ROOT / "config/posthoc.py"),
            "rules": "fixed before any full run",
            "frozen_code_checked": {f: sha(ROOT / f) for f in FROZEN_CODE},
            "inputs": {str(p.relative_to(ROOT)): sha(p) for p in inputs},
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                         "scipy": scipy.__version__, "sklearn": sklearn.__version__}}
    (part / "provenance.json").write_text(json.dumps(prov, indent=2))
    part.rename(final)
    print(f"written: {final} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
