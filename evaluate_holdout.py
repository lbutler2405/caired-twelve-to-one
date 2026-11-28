#!/usr/bin/env python3
"""
evaluate_holdout.py. Runs the pre-specified evaluation (logic in config/evaluation.py)
once both models have finished all five folds.

  python evaluate_holdout.py --run-id rebuild1

Writes runs/<run-id>/evaluation/ with results.json (everything), tables (*.csv), figures (*.png) and
provenance.json (sha256 of the analysis code, model/training code, input metadata and each run's
fingerprint). Refuses to run unless all 10 folds are complete, and refuses to overwrite an
existing evaluation folder (the evaluation is run once).
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parent)).resolve()
sys.path.insert(0, str(ROOT / "config"))
import evaluation as ev
import stats as st

MODELS = ("12lead", "lead1")
NAME = {"12lead": "12-lead", "lead1": "Lead I"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap_ = argparse.ArgumentParser(); ap_.add_argument("--run-id", default="rebuild1")
    a = ap_.parse_args()
    run = ROOT / "runs" / a.run_id; final = run / "evaluation"; out = run / "evaluation.partial"
    if final.exists():
        sys.exit(f"{final} exists - the evaluation is run once; move it aside deliberately to re-run.")
    if out.exists():                               # a crashed attempt is archived, never silently deleted
        out.rename(run / f"evaluation.crashed_{time.strftime('%Y%m%d-%H%M%S')}")
    data = ROOT / "data"; hosp = data / "raw/mimic-iv-3.1/hosp"
    from sklearn.metrics import roc_auc_score, average_precision_score

    # ---------------- load, align, sanity
    P = {w: ev.load_fold_predictions(run, w) for w in MODELS}
    lab = pd.read_csv(data / "metadata/cohort_rebuilt_labels.csv")
    cs = pd.read_csv(data / "metadata/ecg_care_setting_rebuilt.csv")
    for w in MODELS:
        o, h = P[w]
        for frame, split in ((o, "trainval"), (h, "test")):
            chk = frame.merge(lab[["subject_id", "study_id", "cad_chd", "split", "cv_fold"]], on="subject_id",
                              suffixes=("", "_lab"), validate="1:1")
            assert len(chk) == len(frame) and (chk.study_id == chk.study_id_lab).all() and (chk.y_true == chk.cad_chd).all()
            assert (chk.split == split).all()
        assert (o.merge(lab[["subject_id", "cv_fold"]], on="subject_id").eval("fold == cv_fold")).all()
    for k in (0, 1):
        A, B = P["12lead"][k], P["lead1"][k]
        assert set(zip(A.subject_id, A.study_id)) == set(zip(B.subject_id, B.study_id)), "models on different patients/ECGs"
    out.mkdir(parents=True)
    prov = {"run": a.run_id, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "code": {f: sha(ROOT / f) for f in ("config/evaluation.py", "config/stats.py", "evaluate_holdout.py",
                                                "config/phenotypes.py", "config/ecg_dataset.py", "config/ecg_preprocess.py",
                                                "config/resnet1d.py", "config/cohort.py", "train.py")},
            "inputs": {f: sha(data / f) for f in ("metadata/cohort_rebuilt_labels.csv", "metadata/ecg_care_setting_rebuilt.csv",
                                                  "metadata/ecg_qc_manifest_rebuilt.csv",
                                                  "splits/cad_chd_rebuilt/subject_split_assignments_cad_chd_rebuilt.csv")},
            "run_fingerprints": {w: json.loads((run / w / "run_config.json").read_text())["fingerprint"] for w in MODELS}}
    (out / "provenance.json").write_text(json.dumps(prov, indent=2))

    # holdout frame H (one row per holdout patient), development frame D
    H = P["12lead"][1][["subject_id", "study_id", "y_true"]].copy()
    for w, c in (("12lead", "p12"), ("lead1", "p1")):
        H = H.merge(P[w][1][["subject_id", "p_ens"]].rename(columns={"p_ens": c}), on="subject_id", validate="1:1")
    H = H.merge(lab.drop(columns=["study_id"]), on="subject_id", validate="1:1").merge(cs, on="subject_id", how="left", validate="1:1")
    assert H.setting.notna().all()
    H = H.sort_values("subject_id").reset_index(drop=True)   # order-invariant results (bootstrap, matching)
    y = H.y_true.to_numpy().astype(int)
    col = {"12lead": "p12", "lead1": "p1"}
    R = {"n_holdout": int(len(H)), "holdout_cases": int(y.sum()),
         "inference_note": "Only C_primary_comparison.delong.p is inferential; every other p-value is descriptive."}

    # recalibrated scores (per-fold Platt), aligned to H
    maps, rec_oof, rec_hold_folds, rec_hold, dev = {}, {}, {}, {}, {}
    for w in MODELS:
        o, h = P[w]
        hh = h.set_index("subject_id").loc[H.subject_id].reset_index()
        maps[w] = ev.fit_platt_maps(o)
        rec_oof[w] = ev.platt_oof(o, maps[w])
        rec_hold_folds[w] = ev.platt_holdout_per_fold(hh, maps[w])
        rec_hold[w] = rec_hold_folds[w].mean(axis=0)
        dev[w] = o.assign(rec=rec_oof[w])
    R["platt_maps"] = {w: {str(f): [float(b) for b in maps[w][f]] for f in maps[w]} for w in MODELS}
    D = lab[lab.subject_id.isin(P["12lead"][0].subject_id)].reset_index(drop=True)
    R["n_dev"] = int(len(D)); R["dev_cases"] = int(D.cad_chd.sum())

    # ---------------- A
    R["A_training"] = {w: {"oof_auc_per_fold": [float(roc_auc_score(g.y_true, g.y_prob)) for _, g in P[w][0].groupby("fold")],
                           "oof_auc_pooled": float(roc_auc_score(P[w][0].y_true, P[w][0].y_prob)),
                           "holdout_auc_per_fold_model": [float(roc_auc_score(P[w][1].y_true, P[w][1][f"p{f}"])) for f in range(5)],
                           "holdout_auc_ensemble": float(roc_auc_score(P[w][1].y_true, P[w][1].p_ens))} for w in MODELS}

    # ---------------- B, C
    R["B_discrimination"] = {w: ev.auc_block(y, H[col[w]]) for w in MODELS}
    R["C_primary_comparison"] = {
        "test": "paired DeLong, 12-lead minus Lead I (the ONE primary inferential test)",
        "delong": st.delong_test(y, H.p12, H.p1),
        "bootstrap_ci_delta_auc": {k: v for k, v in st.paired_bootstrap_diff(y, H.p12, H.p1, roc_auc_score, n_boot=2000, seed=ev.SEED).items() if k != "p"},
        "bootstrap_ci_delta_ap": {k: v for k, v in st.paired_bootstrap_diff(y, H.p12, H.p1, average_precision_score, n_boot=2000, seed=ev.SEED).items() if k != "p"}}

    # ---------------- D/E/F: primary per fold model. Each fold model f is a complete development
    # product: its Platt/isotonic maps and thresholds come from its own OOF fold, so they are on its
    # own score scale. The 5-model ensemble is a sharper predictor with no development analogue, so
    # ensemble calibration/thresholds are reported only as secondary (scale caveat).
    def summ(blocks, keys):
        return {k: {"mean": float(np.mean([b[k] for b in blocks])), "min": float(min(b[k] for b in blocks)),
                    "max": float(max(b[k] for b in blocks))} for k in keys}
    OPK = ("sensitivity", "specificity", "ppv", "npv", "threshold")
    hold_al = {w: P[w][1].set_index("subject_id").loc[H.subject_id].reset_index() for w in MODELS}
    Dop = {"primary": "per fold model, own-fold OOF threshold on its Platt-recalibrated scale; mean and range over 5 models"}
    pos = {w: {} for w in MODELS}
    for w in MODELS:
        o = P[w][0]; Dop[w] = {}
        for name in ("youden", *[f"sens{int(100 * t)}" for t in ev.SENS_TARGETS]):
            blocks_h, blocks_o, pf = [], [], []
            for f in range(5):
                m = (o.fold == f).to_numpy(); yo = o.y_true.to_numpy()[m]; so = rec_oof[w][m]
                t = ev.youden_threshold(yo, so) if name == "youden" else ev.threshold_for_sensitivity(yo, so, int(name[4:]) / 100)
                blocks_o.append(ev.operating_block(yo, so, t)); blocks_h.append(ev.operating_block(y, rec_hold_folds[w][f], t))
                pf.append(rec_hold_folds[w][f] >= t)
            pos[w][name] = pf
            Dop[w][name] = {"holdout_per_fold": blocks_h, "holdout_summary": summ(blocks_h, OPK), "oof_summary": summ(blocks_o, OPK)}
        # secondary: ensemble of recalibrated scores at the pooled-recalibrated-OOF Youden threshold
        t_ens = ev.youden_threshold(o.y_true, rec_oof[w])
        Dop[w]["secondary_ensemble_youden"] = {"caveat": "threshold from single-model OOF applied to the ensemble mean",
                                               "holdout": ev.operating_block(y, rec_hold[w], t_ens)}
    for name in pos["12lead"]:
        Dop[f"paired_{name}_per_fold_descriptive"] = [
            {"fold": f, "mcnemar_sensitivity_cases": ev.mcnemar_exact(pos["12lead"][name][f][y == 1], pos["lead1"][name][f][y == 1]),
             "mcnemar_specificity_controls": ev.mcnemar_exact(~pos["12lead"][name][f][y == 0], ~pos["lead1"][name][f][y == 0]),
             "binary_agreement": float((pos["12lead"][name][f] == pos["lead1"][name][f]).mean())} for f in range(5)]
    R["D_operating"] = Dop

    # E: prevalence re-basing at the Youden point, per fold model (own sensitivity/specificity),
    # summarised as mean and range across the 5 models (a range across models, not a CI).
    R["E_prevalence"] = {"assumption": "sensitivity and specificity transport unchanged to the target population",
                         "summary": "mean and range across the 5 fold models (not a confidence interval)"}
    for w in MODELS:
        rows = []
        for pi in (*ev.PREVALENCES, float(y.mean())):
            per = [st.ppv_npv_at_prevalence(b["sensitivity"], b["specificity"], pi) for b in Dop[w]["youden"]["holdout_per_fold"]]
            rows.append({"prevalence": pi, **{k: {"mean": float(np.mean([r[k] for r in per])), "min": float(min(r[k] for r in per)),
                                                  "max": float(max(r[k] for r in per))}
                                              for k in ("ppv", "npv", "workups_per_true_case", "number_needed_to_screen")}})
        R["E_prevalence"][w] = rows
    for w in MODELS:
        Dop[w]["holdout_auc_per_fold_model"] = R["A_training"][w]["holdout_auc_per_fold_model"]

    # F: calibration per fold model (primary) and of the ensemble (secondary)
    CK = ("brier", "brier_scaled", "cal_intercept", "cal_slope", "mean_pred")
    calp = {}
    R["F_calibration"] = {}
    for w in MODELS:
        iso_f = ev.isotonic_holdout_per_fold(P[w][0], hold_al[w])
        per = {"uncalibrated": [hold_al[w][f"p{f}"].to_numpy() for f in range(5)],
               "platt": list(rec_hold_folds[w]), "isotonic": list(iso_f)}
        R["F_calibration"][w] = {"primary_per_fold_model": {k: {"per_fold": [ev.calibration_block(y, v) for v in vs],
                                                                "summary": summ([ev.calibration_block(y, v) for v in vs], CK)}
                                                            for k, vs in per.items()},
                                 "secondary_ensemble": {k: ev.calibration_block(y, v) for k, v in
                                                        (("uncalibrated", H[col[w]].to_numpy()), ("platt", rec_hold[w]), ("isotonic", iso_f.mean(0)))},
                                 "observed_prevalence": float(y.mean())}
        calp[w] = per
        for k, vs in per.items():
            pd.concat([ev.reliability_bins(y, v).assign(fold=f) for f, v in enumerate(vs)]).to_csv(out / f"reliability_{w}_{k}_per_fold.csv", index=False)

    # ---------------- G age
    G = {}
    lp0 = None
    for w in MODELS:
        Dw = D.merge(dev[w][["subject_id", "rec"]], on="subject_id", validate="1:1")
        l0, l1, b0, b1, knots = ev.baseline_models(Dw, Dw.rec.to_numpy(), H, list(rec_hold_folds[w]))
        lp0 = l0
        per_fold_lp = [ev.lp_logistic(b1, ev.age_sex_design(H, knots, s)) for s in rec_hold_folds[w]]
        G[w] = {"note": "fitted on single-model recalibrated OOF scores; holdout = mean of per-fold linear predictors (conservative for the ECG weight)",
                "age_sex_plus_ecg_per_fold_auc": [float(roc_auc_score(y, l)) for l in per_fold_lp],
                "age_sex_plus_ecg": ev.auc_block(y, l1, with_ap=False),
                "delong_plus_ecg_vs_age_sex": st.delong_test(y, l1, l0),
                "bootstrap_ci_delta": {k: v for k, v in st.paired_bootstrap_diff(y, l1, l0, roc_auc_score, n_boot=2000, seed=ev.SEED).items() if k != "p"},
                "coef_logit_score": float(b1[-1])}
    G["age_sex_model"] = ev.auc_block(y, lp0, with_ap=False)
    G["age_knots"] = [float(k) for k in knots]
    strata = []
    for lo, hi in ev.AGE_STRATA:
        m = ((H.age_at_ecg >= lo) & (H.age_at_ecg < hi)).to_numpy()
        row = {"age": f"{lo}-{hi - 1}" if hi < 200 else f"{lo}+", "n": int(m.sum()), "cases": int(y[m].sum())}
        if y[m].sum() < 2 or (~y[m].astype(bool)).sum() < 2:
            strata.append(row); continue
        for w in MODELS:
            b = ev.auc_block(y[m], H.loc[m, col[w]], with_ap=False); row.update({f"{w}_auc": b["auc"], f"{w}_lo": b["auc_lo"], f"{w}_hi": b["auc_hi"]})
        row["delong_p_descriptive"] = st.delong_test(y[m], H.loc[m, "p12"], H.loc[m, "p1"])["p"]
        strata.append(row)
    pd.DataFrame(strata).to_csv(out / "age_strata.csv", index=False); G["strata"] = strata
    ms, unmatched = ev.age_sex_matched_sample(H)
    G["matched"] = {"n": int(len(ms)), "cases": int(ms.cad_chd.sum()), "cases_unmatched": int(unmatched),
                    **{w: ev.auc_block(ms.y_true.to_numpy(), ms[col[w]], with_ap=False) for w in MODELS},
                    "delong": st.delong_test(ms.y_true, ms.p12, ms.p1)}
    R["G_age"] = G

    # ---------------- subset helper
    def subset_block(mask, yy=None):
        yy = y if yy is None else np.asarray(yy).astype(int)
        mask = np.asarray(mask, bool)
        nc = int(yy[mask].sum())
        if nc < 2 or mask.sum() - nc < 2:
            return {"n": int(mask.sum()), "cases": nc, "note": "fewer than 2 cases or controls - AUC not estimated"}
        return {"n": int(mask.sum()), "cases": int(yy[mask].sum()),
                **{w: ev.auc_block(yy[mask], H.loc[mask, col[w]], with_ap=False) for w in MODELS},
                "delong_descriptive": st.delong_test(yy[mask], H.loc[mask, "p12"], H.loc[mask, "p1"])}

    # ---------------- H admission subgroups
    h1 = H.setting.isin(["inpatient", "ed", "pre_admission"]).to_numpy()
    h2 = H.subject_id.isin(ev.nonobservation_admitted(hosp)).to_numpy()
    como = ["hypertension", "diabetes", "heart_failure", "atrial_fibrillation"]
    ctrl = (H.cad_chd == 0).to_numpy()
    R["H_admission"] = {"H1_index_ECG_during_hospital_encounter": subset_block(h1),
                        "H2_any_nonobservation_admission": subset_block(h2),
                        "comorbidity_pct_in_controls": {g: {c: float(100 * H.loc[ctrl & m, c].mean()) for c in como}
                                                        for g, m in (("all", np.ones(len(H), bool)), ("H1", h1), ("H2", h2))}}

    # ---------------- I specificity for ischaemic disease
    flags, cor = ev.diagnosis_flags(hosp, H.subject_id)
    H = H.merge(flags, left_on="subject_id", right_index=True, how="left")
    for c_ in ("acs", "hf_comb"):
        H[c_] = H[c_].astype("boolean").fillna(False).astype(bool)
    hfref_comb = (H.hfref == 1).to_numpy() | H.hf_comb.to_numpy()
    R["I_ischaemic_specificity"] = {
        "I1_hfref_all": subset_block(np.ones(len(H), bool), H.hfref),
        "I1_hfref_noncad": subset_block(ctrl, H.hfref),
        "I1b_hfref_incl_combined_all": subset_block(np.ones(len(H), bool), hfref_comb),
        "I1b_hfref_incl_combined_noncad": subset_block(ctrl, hfref_comb),
        "I2_cad_within_heart_failure": subset_block((H.heart_failure == 1).to_numpy()),
        "I2_cad_within_cardiomyopathy": subset_block((H.cardiomyopathy == 1).to_numpy())}

    # ---------------- J sensitivity analyses
    case = (H.cad_chd == 1).to_numpy()
    late = np.zeros(len(H), bool)
    late[case] = ev.not_yet_coded_at_ecg(H.loc[case, ["subject_id", "ecg_time", "hadm_id"]], cor).to_numpy()
    R["J_sensitivity"] = {
        "J1_exclude_controls_with_noncoronary_atherosclerosis": subset_block(~(ctrl & (H.noncoronary_atherosclerosis == 1).to_numpy())),
        "J2_exclude_cases_with_acute_MI": subset_block(~(case & (H.myocardial_infarction == 1).to_numpy())),
        "J2b_exclude_cases_with_any_ACS": subset_block(~(case & H.acs.to_numpy())),
        "J3_exclude_index_ECG_during_acute_MI_admission": subset_block((H.acute_mi_at_ecg == 0).to_numpy()),
        "J4_exclude_cases_not_yet_coded_at_index_ECG": subset_block(~late),
        "J4_n_cases_not_yet_coded": int(late.sum()), "J4_pct_of_cases": float(100 * late.sum() / case.sum())}

    # ---------------- K subgroups (descriptive)
    K = {}
    for var in ("gender", "race6", "setting"):
        K[var] = {str(v): subset_block((H[var] == v).to_numpy()) for v in sorted(H[var].dropna().unique())}
    R["K_subgroups"] = K

    # ---------------- L decision curve
    ts = np.round(np.arange(0.05, 0.61, 0.01), 2)
    L = {"thresholds": ts.tolist(), "treat_all": [float(y.mean() - (1 - y.mean()) * t / (1 - t)) for t in ts],
         "age_sex": ev.decision_curve(y, ev._sigmoid(lp0), ts).tolist()}
    for w in MODELS:   # mean net benefit over the five fold models, each with its own Platt map
        L[w] = np.mean([ev.decision_curve(y, rec_hold_folds[w][f], ts) for f in range(5)], axis=0).tolist()
    L["note"] = "models: mean over 5 fold models of net benefit using each model's own Platt-recalibrated probabilities"
    R["L_decision_curve"] = L

    H[["subject_id", "study_id", "y_true", "p12", "p1"]].assign(p12_platt=rec_hold["12lead"], p1_platt=rec_hold["lead1"]) \
        .to_csv(out / "holdout_predictions_ensemble.csv", index=False)
    figures(out, H, y, calp, R)
    # M: bootstrap CIs for the per-fold-model means and their paired difference
    yth = {w: [Dop[w]["youden"]["holdout_per_fold"][f]["threshold"] for f in range(5)] for w in MODELS}
    R["M_perfold_bootstrap"] = ev.perfold_bootstrap(y, {w: rec_hold_folds[w] for w in MODELS}, yth)
    (out / "results.json").write_text(json.dumps(R, indent=2, default=float))   # written last
    print(json.dumps({k: R[k] for k in ("n_holdout", "holdout_cases", "B_discrimination", "C_primary_comparison")}, indent=1, default=float))
    out.rename(final)
    print("written:", final)


def figures(out, H, y, calp, R):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, precision_recall_curve
    col = {"12lead": "p12", "lead1": "p1"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    for w in MODELS:
        b = R["B_discrimination"][w]
        fpr, tpr, _ = roc_curve(y, H[col[w]]); ax[0].plot(fpr, tpr, label=f"{NAME[w]}: AUC {b['auc']:.3f} ({b['auc_lo']:.3f}-{b['auc_hi']:.3f})")
        pr, rc, _ = precision_recall_curve(y, H[col[w]]); ax[1].plot(rc, pr, label=f"{NAME[w]}: AP {b['ap']:.3f} ({b['ap_lo']:.3f}-{b['ap_hi']:.3f})")
    d = R["C_primary_comparison"]["delong"]
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.7); ax[0].set_xlabel("1 - specificity"); ax[0].set_ylabel("sensitivity")
    ax[0].set_title(f"ROC, holdout (n={len(y):,}); dAUC {d['diff']:.3f} ({d['diff_lo']:.3f}-{d['diff_hi']:.3f}), DeLong p={d['p']:.2g}", fontsize=9)
    ax[1].axhline(y.mean(), color="k", ls="--", lw=0.7, label=f"prevalence {y.mean():.3f}"); ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision")
    ax[1].set_title("Precision-recall, holdout", fontsize=9)
    for x in ax: x.legend(fontsize=8)
    fig.savefig(out / "roc_pr.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    for i, w in enumerate(MODELS):
        for c_, k in enumerate(("uncalibrated", "platt", "isotonic")):
            sm = R["F_calibration"][w]["primary_per_fold_model"][k]["summary"]
            for f, v in enumerate(calp[w][k]):
                rb = ev.reliability_bins(y, v)
                ax[i].plot(rb.mean_pred, rb.observed, marker="o", ms=2, lw=0.8, color=f"C{c_}", alpha=0.6,
                           label=(f"{k}: Brier {sm['brier']['mean']:.3f}, slope {sm['cal_slope']['mean']:.2f} "
                                  f"({sm['cal_slope']['min']:.2f}-{sm['cal_slope']['max']:.2f})") if f == 0 else None)
        ax[i].plot([0, 1], [0, 1], "k--", lw=0.7); ax[i].set_xlim(0, 1); ax[i].set_ylim(0, 1)
        ax[i].set_title(f"Reliability, {NAME[w]}: 5 fold models (holdout)", fontsize=9); ax[i].set_xlabel("predicted"); ax[i].set_ylabel("observed")
        ax[i].legend(fontsize=7)
    fig.savefig(out / "calibration.png", dpi=120); plt.close(fig)

    s = pd.DataFrame(R["G_age"]["strata"])
    fig, ax = plt.subplots(figsize=(7, 3.6), constrained_layout=True)
    for j, w in enumerate(MODELS):
        xs = np.arange(len(s)) + (j - 0.5) * 0.2
        ax.errorbar(xs, s[f"{w}_auc"], yerr=[s[f"{w}_auc"] - s[f"{w}_lo"], s[f"{w}_hi"] - s[f"{w}_auc"]], fmt="o", label=NAME[w])
    ax.axhline(R["G_age"]["age_sex_model"]["auc"], color="0.5", ls=":", lw=1, label="age+sex model (all ages)")
    ax.set_xticks(range(len(s))); ax.set_xticklabels([f"{a}\n(n={n:,}, {c:,} cases)" for a, n, c in zip(s.age, s.n, s.cases)], fontsize=7)
    ax.set_ylabel("AUC (95% CI)"); ax.set_title("Discrimination within age strata (holdout)", fontsize=9); ax.legend(fontsize=8)
    fig.savefig(out / "age_strata.png", dpi=120); plt.close(fig)

    L = R["L_decision_curve"]
    fig, ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)
    ax.plot(L["thresholds"], L["treat_all"], "k:", label="treat all"); ax.axhline(0, color="k", lw=0.6, label="treat none")
    ax.plot(L["thresholds"], L["age_sex"], color="0.5", label="age + sex")
    for w in MODELS:
        ax.plot(L["thresholds"], L[w], label=NAME[w])
    ax.set_ylim(-0.02, max(L["treat_all"][0], max(L["12lead"])) * 1.15); ax.set_xlabel("threshold probability"); ax.set_ylabel("net benefit")
    ax.set_title("Decision curve (holdout; recalibrated probabilities)", fontsize=9); ax.legend(fontsize=8)
    fig.savefig(out / "decision_curve.png", dpi=120); plt.close(fig)

    rows = []
    for g, d in [("all", {"n": R["n_holdout"], "cases": R["holdout_cases"], **R["B_discrimination"]})] + \
            [(f"{var}={v}", b) for var, dd in R["K_subgroups"].items() for v, b in dd.items()] + \
            [(k, b) for k, b in R["J_sensitivity"].items() if isinstance(b, dict)] + \
            [(k, b) for k, b in R["H_admission"].items() if k.startswith("H")]:
        rows.append((g, d))
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(rows) + 1), constrained_layout=True)
    rows = [(g, d) for g, d in rows if "12lead" in d]
    for i, (g, d) in enumerate(rows[::-1]):
        for j, w in enumerate(MODELS):
            b = d[w]; ax.errorbar(b["auc"], i + (j - 0.5) * 0.25, xerr=[[b["auc"] - b["auc_lo"]], [b["auc_hi"] - b["auc"]]],
                                  fmt="o", ms=3, color=f"C{j}", label=NAME[w] if i == 0 else None)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{g} (n={d['n']:,}, {d['cases']:,})" for g, d in rows[::-1]], fontsize=7)
    ax.set_xlabel("AUC (DeLong 95% CI)"); ax.set_title("Subgroups and sensitivity analyses (holdout; descriptive)", fontsize=9); ax.legend(fontsize=8)
    fig.savefig(out / "subgroups_forest.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
