#!/usr/bin/env python3
"""
analyse_posthoc.py. Post hoc analyses added during the revision.
Logic and code lists are in config/posthoc.py.

  python analyse_posthoc.py --run-id rebuild1                    # the real run (once)
  python analyse_posthoc.py --test-out <scratch dir> [--n-boot 50] # end-to-end test, prints no metrics

CPU only. Reads the frozen fold predictions, the frozen evaluation outputs, data/metadata and the raw
MIMIC-IV hosp tables (read-only). Before computing anything new it reproduces, and asserts, the
frozen section G incremental AUCs, the H2 group and its AUCs, the J2 acute-MI-excluded AUCs and the
J4 not-yet-coded count, and stops if any of these differ. Writes runs/<run>/analyses/posthoc_review/
(or the test folder) via a .partial folder that is renamed at the end, and refuses to overwrite. Outputs hold
aggregates only (results.json, provenance.json, one figure).
"""
from __future__ import annotations
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # CPU only: GPU jobs are running on this machine
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parent)).resolve()
sys.path.insert(0, str(ROOT / "config"))
import evaluation as ev
import phenotypes as ph
import posthoc as phc
import stats as st

MODELS = ("12lead", "lead1")
NAME = {"12lead": "12-lead", "lead1": "Lead I"}
PLAN = ROOT / "checks/2026-11-21_step27_posthoc/PLAN.md"
TOL = 1e-6
# frozen files that must be byte-identical to those recorded in the frozen evaluation's provenance
FROZEN_CODE = ("config/evaluation.py", "config/stats.py", "evaluate_holdout.py", "config/phenotypes.py")
FROZEN_INPUTS = ("metadata/cohort_rebuilt_labels.csv", "metadata/ecg_care_setting_rebuilt.csv")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Checks:
    """Reproduction checks against the frozen evaluation. Prints the name and PASS only (no values)."""
    def __init__(self):
        self.passed = []

    def close(self, name, got, want, tol=TOL):
        if not (np.isfinite(got) and abs(float(got) - float(want)) <= tol):
            sys.exit(f"REPRODUCTION FAILED: {name} (reproduced {got!r}, frozen {want!r}, tol {tol}) - stopping")
        self._ok(name)

    def equal(self, name, got, want):
        if got != want:
            sys.exit(f"REPRODUCTION FAILED: {name} (reproduced {got!r}, expected {want!r}) - stopping")
        self._ok(name)

    def true(self, name, cond):
        if not cond:
            sys.exit(f"CHECK FAILED: {name} - stopping")
        self._ok(name)

    def block(self, name, got, frozen):
        """Compare a subset block (n, cases, each model's AUC and DeLong CI, paired difference)."""
        self.equal(f"{name}: n", got["n"], frozen["n"]); self.equal(f"{name}: cases", got["cases"], frozen["cases"])
        for w in MODELS:
            for k in ("auc", "auc_lo", "auc_hi"):
                self.close(f"{name}: {w} {k}", got[w][k], frozen[w][k])
        for k in ("diff", "diff_lo", "diff_hi"):
            self.close(f"{name}: delta {k}", got["difference_12lead_minus_lead1"][k], frozen["delong_descriptive"][k])

    def _ok(self, name):
        self.passed.append(name); print(f"  PASS  {name}", flush=True)


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--run-id", default="rebuild1")
    ap_.add_argument("--test-out", default=None, help="test mode: write here instead of runs/; print no metric values")
    ap_.add_argument("--n-boot", type=int, default=None, help="test mode only: reduced bootstrap replicates")
    a = ap_.parse_args()
    test = a.test_out is not None
    if a.n_boot is not None and not test:
        sys.exit("--n-boot is allowed in test mode only; the real run uses the planned 2,000 replicates")
    n_boot = (a.n_boot or 50) if test else phc.N_BOOT
    run = ROOT / "runs" / a.run_id; frozen_dir = run / "evaluation"
    if test:
        final = Path(a.test_out).resolve()
        if ROOT / "runs" in final.parents:
            sys.exit("--test-out must not be inside runs/")
    else:
        final = run / "analyses" / "posthoc_review"
    out = final.with_name(final.name + ".partial")
    if final.exists():
        sys.exit(f"{final} exists - refusing to overwrite; move it aside deliberately to re-run.")
    if out.exists():                               # a crashed attempt is archived, never silently deleted
        out.rename(final.with_name(f"{final.name}.crashed_{time.strftime('%Y%m%d-%H%M%S')}"))
    if not (frozen_dir / "results.json").exists():
        sys.exit("the frozen holdout evaluation must exist (evaluate_holdout.py)")
    F = json.loads((frozen_dir / "results.json").read_text())
    Fprov = json.loads((frozen_dir / "provenance.json").read_text())
    data = ROOT / "data"; hosp = data / "raw/mimic-iv-3.1/hosp"
    from sklearn.metrics import roc_auc_score
    C = Checks()
    print(f"mode: {'TEST (no metric values printed)' if test else 'FULL'}; reproduction checks:", flush=True)

    # ---------------- frozen code and inputs unchanged since the frozen evaluation
    for f in FROZEN_CODE:
        C.equal(f"sha256 {f} == frozen provenance", sha(ROOT / f), Fprov["code"][f])
    for f in FROZEN_INPUTS:
        C.equal(f"sha256 {f} == frozen provenance", sha(data / f), Fprov["inputs"][f])
    for w in MODELS:
        C.equal(f"run fingerprint {w} == frozen provenance",
                json.loads((run / w / "run_config.json").read_text())["fingerprint"], Fprov["run_fingerprints"][w])

    # ---------------- load and align exactly as evaluate_holdout.py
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
    H = P["12lead"][1][["subject_id", "study_id", "y_true"]].copy()
    for w, c in (("12lead", "p12"), ("lead1", "p1")):
        H = H.merge(P[w][1][["subject_id", "p_ens"]].rename(columns={"p_ens": c}), on="subject_id", validate="1:1")
    H = H.merge(lab.drop(columns=["study_id"]), on="subject_id", validate="1:1").merge(cs, on="subject_id", how="left", validate="1:1")
    assert H.setting.notna().all()
    H = H.sort_values("subject_id").reset_index(drop=True)
    y = H.y_true.to_numpy().astype(int)
    case = (H.cad_chd == 1).to_numpy(); ctrl = ~case
    C.equal("n_holdout", int(len(H)), F["n_holdout"]); C.equal("holdout_cases", int(y.sum()), F["holdout_cases"])
    for w, c in (("12lead", "p12"), ("lead1", "p1")):
        C.close(f"B ensemble AUC {w}", float(roc_auc_score(y, H[c])), F["B_discrimination"][w]["auc"])

    # ---------------- section G models (development-fitted, nothing fitted on the holdout)
    maps, rec_hold_folds, dev = {}, {}, {}
    for w in MODELS:
        o, h = P[w]
        hh = h.set_index("subject_id").loc[H.subject_id].reset_index()
        maps[w] = ev.fit_platt_maps(o)
        for f in range(5):
            for i, b in enumerate(maps[w][f]):
                C.close(f"Platt map {w} fold {f} beta{i}", float(b), F["platt_maps"][w][str(f)][i])
        rec_hold_folds[w] = ev.platt_holdout_per_fold(hh, maps[w])
        dev[w] = o.assign(rec=ev.platt_oof(o, maps[w]))
    D = lab[lab.subject_id.isin(P["12lead"][0].subject_id)].reset_index(drop=True)
    C.equal("n_dev", int(len(D)), F["n_dev"])
    lp_base, lp_comb, coef = None, {}, {}
    for w in MODELS:
        Dw = D.merge(dev[w][["subject_id", "rec"]], on="subject_id", validate="1:1")
        l0, l1, b0, b1, knots = ev.baseline_models(Dw, Dw.rec.to_numpy(), H, list(rec_hold_folds[w]))
        if lp_base is not None:
            assert np.array_equal(lp_base, l0), "age+sex model differs between the two fits"
        lp_base, lp_comb[w], coef[w], knots_g = l0, l1, b1, knots
        Fg = F["G_age"][w]
        blk = ev.auc_block(y, l1, with_ap=False)
        for k in ("auc", "auc_lo", "auc_hi"):
            C.close(f"G age+sex+{w} {k}", blk[k], Fg["age_sex_plus_ecg"][k])
        C.close(f"G coef_logit_score {w}", float(b1[-1]), Fg["coef_logit_score"])
        for f, s in enumerate(rec_hold_folds[w]):
            C.close(f"G per-fold AUC {w} fold {f}", float(roc_auc_score(y, ev.lp_logistic(b1, ev.age_sex_design(H, knots, s)))),
                    Fg["age_sex_plus_ecg_per_fold_auc"][f])
        d = st.delong_test(y, l1, l0)
        C.close(f"G delta vs age+sex {w}", d["diff"], Fg["delong_plus_ecg_vs_age_sex"]["diff"])
    C.true("G incremental AUCs round to the planned 0.865 / 0.848",
           round(F["G_age"]["12lead"]["age_sex_plus_ecg"]["auc"], 3) == 0.865 and round(F["G_age"]["lead1"]["age_sex_plus_ecg"]["auc"], 3) == 0.848)
    for k in ("auc", "auc_lo", "auc_hi"):
        C.close(f"G age+sex model {k}", ev.auc_block(y, lp_base, with_ap=False)[k], F["G_age"]["age_sex_model"][k])
    for i, kn in enumerate(knots):
        C.close(f"G age knot {i}", float(kn), F["G_age"]["age_knots"][i])
    ts = phc.DCA_THRESHOLDS
    C.equal("L threshold grid", ts.tolist(), F["L_decision_curve"]["thresholds"])
    treat_all = [float(y.mean() - (1 - y.mean()) * t / (1 - t)) for t in ts]
    nb_base = ev.decision_curve(y, ev._sigmoid(lp_base), ts)
    C.true("L treat-all curve reproduced", np.allclose(treat_all, F["L_decision_curve"]["treat_all"], rtol=0, atol=TOL))
    C.true("L age+sex curve reproduced", np.allclose(nb_base, F["L_decision_curve"]["age_sex"], rtol=0, atol=TOL))

    # ---------------- H2 (non-observation admission at any time)
    h2 = H.subject_id.isin(ev.nonobservation_admitted(hosp)).to_numpy()
    H2 = phc.subset_block(H, y, h2)
    C.block("H2", H2, F["H_admission"]["H2_any_nonobservation_admission"])
    C.true("H2 n 19,763 / cases 5,977 (plan)", H2["n"] == 19763 and H2["cases"] == 5977)
    C.true("H2 AUCs round to the planned 0.830 / 0.792",
           round(H2["12lead"]["auc"], 3) == 0.830 and round(H2["lead1"]["auc"], 3) == 0.792)
    I1 = phc.subset_block(H, y, np.ones(len(H), bool), H.hfref)
    for w in MODELS:
        C.close(f"I1 HFrEF (all) AUC {w}", I1[w]["auc"], F["I_ischaemic_specificity"]["I1_hfref_all"][w]["auc"])

    C.block("I2 CAD within heart failure (checks heart_failure column)",
            phc.subset_block(H, y, (H.heart_failure == 1).to_numpy()), F["I_ischaemic_specificity"]["I2_cad_within_heart_failure"])

    # ---------------- J2 (exclude cases with acute MI) and the acute-MI code list
    mif = phc.mi_flags(hosp, H.subject_id.tolist())
    assert (mif.index.to_numpy() == H.subject_id.to_numpy()).all()
    C.true("raw acute-MI flag (phenotypes list) == cohort myocardial_infarction, all holdout patients",
           (mif.acute_mi.to_numpy() == (H.myocardial_infarction == 1).to_numpy()).all())
    C.true("any-MI flag == acute MI OR old MI", (mif.any_mi == (mif.acute_mi | mif.old_mi)).all())
    J2 = phc.subset_block(H, y, ~(case & (H.myocardial_infarction == 1).to_numpy()))
    C.block("J2", J2, F["J_sensitivity"]["J2_exclude_cases_with_acute_MI"])
    C.true("J2 AUCs round to 0.846 / 0.815 (plan)", round(J2["12lead"]["auc"], 3) == 0.846 and round(J2["lead1"]["auc"], 3) == 0.815)
    C.true("type 2 MI I21.A1 is matched by the acute-MI list",
           phc.code_matches(ph.MYOCARDIAL_INFARCTION, 10, "I21.A1") and phc.code_matches(phc.ANY_MI, 10, "I21.A1"))
    C.true("every holdout patient with an I21.A1 code has the acute-MI flag", (~mif.type2_mi | mif.acute_mi).all())

    # ---------------- J4 (not yet coded at the index ECG)
    _, cor = ev.diagnosis_flags(hosp, H.subject_id)
    late = np.zeros(len(H), bool)
    late[case] = ev.not_yet_coded_at_ecg(H.loc[case, ["subject_id", "ecg_time", "hadm_id"]], cor).to_numpy()
    C.equal("J4 not-yet-coded count", int(late.sum()), F["J_sensitivity"]["J4_n_cases_not_yet_coded"])
    C.equal("J4 not-yet-coded count == 747 (plan)", int(late.sum()), 747)
    C.block("J4 exclusion", phc.subset_block(H, y, ~late), F["J_sensitivity"]["J4_exclude_cases_not_yet_coded_at_index_ECG"])
    print(f"all {len(C.passed)} reproduction checks passed; computing the post hoc analyses", flush=True)

    # =============================================================== new (post hoc) computations
    out.mkdir(parents=True)
    R = {"post_hoc": True, "plan": str(PLAN.relative_to(ROOT)), "mode": "test" if test else "full",
         "run": a.run_id, "seed": phc.SEED, "n_boot": n_boot,
         "n_holdout": int(len(H)), "holdout_cases": int(y.sum()),
         "reproduction_checks_passed": C.passed,
         "note": "post hoc analyses; no p-values; frozen development-fitted models only"}

    # (a) decision curve, age + sex + ECG versus age + sex
    A = {"thresholds": ts.tolist(), "treat_all": treat_all, "treat_none": [0.0] * len(ts), "age_sex": nb_base.tolist(),
         "models": "section G models: age (RCS, 4 knots) + sex [+ logit(Platt score)], fitted on development OOF; "
                   "combined model applied to each fold model's recalibrated holdout score, linear predictors averaged "
                   "over the 5 folds, probability = sigmoid(mean linear predictor)",
         "bootstrap": f"paired stratified bootstrap over holdout patients, {n_boot} replicates, seed {phc.SEED}, models fixed",
         "contrasts": {}, "calibration_combined": {}, "decision_rule_inputs": {},
         "secondary_perfold_mean_net_benefit": {"note": "SECONDARY (supplement): mean over the 5 fold models of the "
                                                "net benefit of sigmoid(lp_logistic(b1, age_sex_design(H, knots, "
                                                "Platt score of fold model f))), as frozen section L; curves only"}}
    for w in MODELS:
        A[f"age_sex_plus_{w}"] = ev.decision_curve(y, ev._sigmoid(lp_comb[w]), ts).tolist()
        A["contrasts"][w] = [phc.nb_contrast(y, lp_comb[w], lp_base, t, n_boot=n_boot) for t in phc.NB_CONTRAST_THRESHOLDS]
        A["calibration_combined"][w] = ev.calibration_block(y, ev._sigmoid(lp_comb[w]))
        cs_ = A["contrasts"][w]
        per_t = {f"{c['threshold']:.2f}": {"lo_gt_0": bool(c["nb_diff_lo"] > 0), "hi_lt_0": bool(c["nb_diff_hi"] < 0),
                                           "point_ge_1_per_100": bool(c["net_additional_tp_per_100"] >= 1)} for c in cs_}
        A["decision_rule_inputs"][w] = {
            "per_threshold": per_t,
            "supported": bool(all(v["lo_gt_0"] and v["point_ge_1_per_100"] for v in per_t.values())),
            "net_harm_at": [t for t, v in per_t.items() if v["hi_lt_0"]],
            "rule": "Rule fixed before the run: supported = at all of 0.10/0.20/0.30 lower CI limit > 0 AND point >= 1 net TP "
                    "per 100; hi_lt_0 at a threshold -> report net harm there"}
        # secondary: mean over the five fold models of per-fold net benefit, as frozen section L
        A["secondary_perfold_mean_net_benefit"][f"age_sex_plus_{w}"] = np.mean(
            [ev.decision_curve(y, ev._sigmoid(ev.lp_logistic(coef[w], ev.age_sex_design(H, knots_g, s))), ts)
             for s in rec_hold_folds[w]], axis=0).tolist()
    R["a_decision_curve_age_sex_ecg"] = A

    # (c) exclude cases with any myocardial infarction (acute or old)
    anymi = mif.any_mi.to_numpy(); acute = mif.acute_mi.to_numpy()
    R["c_exclude_cases_with_any_MI"] = {
        "codes": {"acute_mi_phenotypes_list": {str(k): list(v) for k, v in ph.MYOCARDIAL_INFARCTION.items()},
                  "old_mi": {str(k): list(v) for k, v in phc.OLD_MI.items()},
                  "matching": "prefix on de-dotted code, any encounter"},
        "result": phc.subset_block(H, y, ~(case & anymi)),
        "n_cases_excluded": int((case & anymi).sum()),
        "n_cases_excluded_acute_mi_J2": int((case & acute).sum()),
        "n_cases_old_mi_without_acute_mi": int((case & anymi & ~acute).sum()),
        "type2_mi_I21A1_in_acute_mi_list": True,
        "n_holdout_cases_with_I21A1_code": int((case & mif.type2_mi.to_numpy()).sum())}

    # (b) HFrEF and heart failure within the H2 admitted group
    R["b_heart_failure_in_admitted_H2"] = {
        "population": "H2: >= 1 non-observation admission at any time (frozen evaluation group; may follow the ECG)",
        "note": "difference_12lead_minus_lead1 within each block is DESCRIPTIVE only; "
                "all-admitted HFrEF AUCs are descriptive; the rule uses admitted patients without CAD/CHD",
        "comparator_H2_cad_chd": H2,
        "hfref_all_admitted": phc.subset_block(H, y, h2, H.hfref),
        "hfref_admitted_without_cad_chd": phc.subset_block(H, y, h2 & ctrl, H.hfref),
        "heart_failure_all_admitted": phc.subset_block(H, y, h2, H.heart_failure),
        "heart_failure_admitted_without_cad_chd": phc.subset_block(H, y, h2 & ctrl, H.heart_failure)}

    # (g) not-yet-coded cases versus all controls
    m = late | ctrl
    R["g_not_yet_coded_vs_controls"] = {
        "population": "J4 not-yet-coded cases versus all holdout controls",
        "n": int(m.sum()), "cases": int(y[m].sum()),
        **{w: ev.auc_block(y[m], H.loc[m, c], with_ap=False) for w, c in (("12lead", "p12"), ("lead1", "p1"))},
        "age_sex": ev.auc_block(y[m], lp_base[m], with_ap=False)}

    figure(out, R)
    (out / "results.json").write_text(json.dumps(R, indent=2, default=float))

    inputs = [run / w / f"fold{f}_{k}_predictions.csv" for w in MODELS for f in range(5) for k in ("val", "holdout")] + \
             [run / w / "run_config.json" for w in MODELS] + \
             [frozen_dir / "results.json", frozen_dir / "provenance.json",
              data / "metadata/cohort_rebuilt_labels.csv", data / "metadata/ecg_care_setting_rebuilt.csv",
              hosp / "diagnoses_icd.csv.gz", hosp / "admissions.csv.gz"]
    prov = {"run": a.run_id, "mode": R["mode"], "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "script": {"analyse_posthoc.py": sha(ROOT / "analyse_posthoc.py")},
            "plan": {str(p.relative_to(ROOT)): sha(p) for p in (PLAN, PLAN.with_name("IMPLEMENTATION.md"),
                                                                 PLAN.with_name("EXPERT_SELECTION.md")) if p.exists()},
            "config": {f: sha(ROOT / f) for f in ("config/posthoc.py", "config/evaluation.py", "config/stats.py",
                                                   "config/phenotypes.py", "evaluate_holdout.py")},
            "inputs": {str(p.relative_to(ROOT)): sha(p) for p in inputs},
            "seed": phc.SEED, "n_boot": n_boot, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "versions": versions()}
    (out / "provenance.json").write_text(json.dumps(prov, indent=2))
    out.rename(final)
    print("written:", final)


def versions():
    import matplotlib, scipy, sklearn
    return {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__}


def figure(out, R):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    A = R["a_decision_curve_age_sex_ecg"]
    fig, ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)
    ax.plot(A["thresholds"], A["treat_all"], "k:", label="treat all"); ax.axhline(0, color="k", lw=0.6, label="treat none")
    ax.plot(A["thresholds"], A["age_sex"], color="0.5", label="age + sex")
    curves = [A["treat_all"], A["age_sex"]]
    for i, w in enumerate(MODELS):
        ax.plot(A["thresholds"], A[f"age_sex_plus_{w}"], color=f"C{i}", label=f"age + sex + {NAME[w]}")
        sec = A["secondary_perfold_mean_net_benefit"][f"age_sex_plus_{w}"]
        ax.plot(A["thresholds"], sec, color=f"C{i}", ls="--", lw=0.9, label=f"age + sex + {NAME[w]} (mean of fold models, secondary)")
        curves += [A[f"age_sex_plus_{w}"], sec]
    # upper limit over every plotted curve and lower limit fixed as in the frozen figure (treat-all falls far below 0)
    ax.set_ylim(-0.02, max(max(c) for c in curves) * 1.15)
    ax.set_xlabel("threshold probability"); ax.set_ylabel("net benefit")
    ax.set_title("Decision curve (holdout; post hoc): age + sex with and without the ECG", fontsize=9); ax.legend(fontsize=8)
    fig.savefig(out / "decision_curve_age_sex_ecg.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
