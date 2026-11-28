#!/usr/bin/env python3
"""
run_paper_analyses.py. Runs the original manuscript's remaining descriptive
analyses (defined in config/paper_analyses.py) for one experiment.

  python run_paper_analyses.py --run-id rebuild1

Requires that the frozen holdout evaluation of that run already exists (runs/<run>/evaluation/),
so these descriptive analyses never precede the pre-specified evaluation. Writes
runs/<run>/analyses/paper_parity/ (results.json, tables, figures, provenance.json) and refuses to
overwrite an existing output folder.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parent)).resolve()
sys.path.insert(0, str(ROOT / "config"))
import evaluation as ev
import paper_analyses as pa
import stats as st

MODELS = ("12lead", "lead1")
NAME = {"12lead": "12-lead", "lead1": "Lead I"}


def main():
    ap_ = argparse.ArgumentParser(); ap_.add_argument("--run-id", default="rebuild1"); a = ap_.parse_args()
    run = ROOT / "runs" / a.run_id; data = ROOT / "data"
    if not (run / "evaluation" / "results.json").exists():
        sys.exit("the frozen holdout evaluation must be run first (evaluate_holdout.py)")
    out = run / "analyses" / "paper_parity"
    if out.exists():
        sys.exit(f"{out} exists - move it aside deliberately to re-run")
    from sklearn.metrics import roc_auc_score, average_precision_score

    # ---------------- load (same leakage-checked loader as the evaluation)
    P = {w: ev.load_fold_predictions(run, w) for w in MODELS}
    lab = pd.read_csv(data / "metadata/cohort_rebuilt_labels.csv")
    cs = pd.read_csv(data / "metadata/ecg_care_setting_rebuilt.csv")
    for w in MODELS:
        o, h = P[w]
        for frame, split in ((o, "trainval"), (h, "test")):
            chk = frame.merge(lab[["subject_id", "study_id", "cad_chd", "split"]], on="subject_id", suffixes=("", "_lab"), validate="1:1")
            assert (chk.study_id == chk.study_id_lab).all() and (chk.y_true == chk.cad_chd).all() and (chk.split == split).all()
    assert set(P["12lead"][1].subject_id) == set(P["lead1"][1].subject_id)
    out.mkdir(parents=True)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    (out / "provenance.json").write_text(json.dumps({"run": a.run_id, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "code": {f: sha(ROOT / f) for f in ("config/paper_analyses.py", "config/evaluation.py", "config/stats.py", "run_paper_analyses.py")}}, indent=2))

    H = P["12lead"][1][["subject_id", "study_id", "y_true"]].copy()
    for w, c in (("12lead", "p12"), ("lead1", "p1")):
        H = H.merge(P[w][1][["subject_id", "p_ens"]].rename(columns={"p_ens": c}), on="subject_id", validate="1:1")
    H = H.merge(lab.drop(columns=["study_id"]), on="subject_id", validate="1:1").merge(cs, on="subject_id", how="left", validate="1:1")
    H = H.sort_values("subject_id").reset_index(drop=True)
    y = H.y_true.to_numpy().astype(int); col = {"12lead": "p12", "lead1": "p1"}
    maps, rec_oof, rec_hold_folds = {}, {}, {}
    for w in MODELS:
        o, h = P[w]; hh = h.set_index("subject_id").loc[H.subject_id].reset_index()
        maps[w] = ev.fit_platt_maps(o); rec_oof[w] = ev.platt_oof(o, maps[w]); rec_hold_folds[w] = ev.platt_holdout_per_fold(hh, maps[w])
    R = {"n_holdout": int(len(H)), "holdout_cases": int(y.sum()), "note": "all p-values descriptive"}

    # ---------------- P1 agreement
    bins = []
    for f in range(5):
        thr = {}
        for w in MODELS:
            o = P[w][0]; m = (o.fold == f).to_numpy()
            thr[w] = ev.youden_threshold(o.y_true.to_numpy()[m], rec_oof[w][m])
        bins.append(pa.binary_agreement(rec_hold_folds["12lead"][f] >= thr["12lead"], rec_hold_folds["lead1"][f] >= thr["lead1"], y))
    summ = {k: {"mean": float(np.mean([b[k] for b in bins])), "min": float(min(b[k] for b in bins)), "max": float(max(b[k] for b in bins))}
            for k in ("observed_agreement", "cohens_kappa", "positive_agreement", "negative_agreement")}
    R["P1_agreement"] = {"continuous_ensemble_probabilities": pa.continuous_agreement(H.p12, H.p1),
                         "continuous_platt_ensemble": pa.continuous_agreement(rec_hold_folds["12lead"].mean(0), rec_hold_folds["lead1"].mean(0)),
                         "binary_per_fold_pair": bins, "binary_summary": summ}

    # ---------------- P2 subgroups
    groups = [("sex", f"gender={g}", (H.gender == g).to_numpy()) for g in ("F", "M")]
    groups += [("age", f"age {lo}-{hi - 1}" if hi < 200 else f"age {lo}+", ((H.age_at_ecg >= lo) & (H.age_at_ecg < hi)).to_numpy()) for lo, hi in pa.AGE_GROUPS]
    groups += [("race", f"race={r}", (H.race6 == r).to_numpy()) for r in sorted(H.race6.unique())]
    for c in pa.COMORBID:
        groups += [(c, f"{c}={v}", (H[c] == v).to_numpy()) for v in (0, 1)]
    rows, blocks = [], {}
    for fam, name, m in groups:
        b = {w: pa.auc_or_none(y[m], H.loc[m, col[w]]) for w in MODELS}
        for w in MODELS:
            if "auc" in b[w]:
                b[w]["se"] = pa.auc_se(y[m], H.loc[m, col[w]].to_numpy())
        blocks[name] = b
        row = {"family": fam, "subgroup": name, "n": int(m.sum()), "cases": int(y[m].sum())}
        for w in MODELS:
            row.update({f"{w}_auc": b[w].get("auc"), f"{w}_lo": b[w].get("auc_lo"), f"{w}_hi": b[w].get("auc_hi")})
        if "auc" in b["12lead"]:
            d = st.delong_test(y[m], H.loc[m, "p12"], H.loc[m, "p1"])
            row.update({"delta_auc": d["diff"], "delta_lo": d["diff_lo"], "delta_hi": d["diff_hi"], "delta_p_descriptive": d["p"]})
        rows.append(row)
    sub = pd.DataFrame(rows); sub.to_csv(out / "P2_subgroups.csv", index=False)
    between = []
    for c in ["gender"] + pa.COMORBID:
        lv = ("gender=F", "gender=M") if c == "gender" else (f"{c}=1", f"{c}=0")
        for w in MODELS:
            t = pa.independent_auc_diff(blocks[lv[0]][w], blocks[lv[1]][w])
            if t:
                between.append({"characteristic": c, "model": w, "levels": f"{lv[0]} vs {lv[1]}", **t})
    pd.DataFrame(between).to_csv(out / "P2_between_levels.csv", index=False)
    R["P2_subgroups"] = {"table": rows, "between_levels": between}

    # ---------------- P3 cross-phenotype
    cross = []
    for scope, m in (("all", np.ones(len(H), bool)), ("excluding_cad", (H.cad_chd == 0).to_numpy())):
        for ph in pa.CROSS:
            yy = H.loc[m, ph].to_numpy().astype(int)
            row = {"scope": scope, "phenotype": ph, "n": int(m.sum()), "positives": int(yy.sum())}
            for w in MODELS:
                b = pa.auc_or_none(yy, H.loc[m, col[w]], with_ap=True)
                row.update({f"{w}_{k}": b.get(k) for k in ("auc", "auc_lo", "auc_hi", "ap", "ap_lo", "ap_hi")})
            if row["12lead_auc"] is not None:
                d = st.delong_test(yy, H.loc[m, "p12"], H.loc[m, "p1"])
                row.update({"delta_auc": d["diff"], "delta_lo": d["diff_lo"], "delta_hi": d["diff_hi"], "delta_p_descriptive": d["p"]})
            cross.append(row)
    pd.DataFrame(cross).to_csv(out / "P3_cross_phenotype.csv", index=False)
    R["P3_cross_phenotype"] = cross

    # ---------------- P4 incremental value (LightGBM)
    D = lab[lab.subject_id.isin(P["12lead"][0].subject_id)].sort_values("subject_id").reset_index(drop=True)
    assert not set(D.subject_id) & set(H.subject_id)
    adm = pa.admitted_subjects(data / "raw/mimic-iv-3.1/hosp")
    D["admitted"] = D.subject_id.isin(adm); H["admitted"] = H.subject_id.isin(adm)
    race_levels = sorted(lab.race6.unique())
    oof_rec = {w: P[w][0].assign(rec=rec_oof[w]).set_index("subject_id").loc[D.subject_id].rec.to_numpy() for w in MODELS}

    def incremental(dmask, hmask, tag):
        Dd, Hh = D[dmask].reset_index(drop=True), H[hmask].reset_index(drop=True); yy = Hh.y_true.to_numpy().astype(int)
        Xd, Xh = pa.demographic_matrix(Dd, race_levels), pa.demographic_matrix(Hh, race_levels)
        tr = Dd.cv_fold.isin([0, 1, 2, 3]).to_numpy(); es = (Dd.cv_fold == 4).to_numpy()
        base = pa.fit_lgbm(Xd[tr], Dd.cad_chd[tr], Xd[es], Dd.cad_chd[es], seed=ev.SEED)
        p_base = base.predict_proba(Xh)[:, 1]
        res = {"scope": tag, "n_dev": int(len(Dd)), "n_holdout": int(len(Hh)), "holdout_cases": int(yy.sum()),
               "demographics": {**ev.auc_block(yy, p_base), "best_iteration": int(base.best_iteration_)}}
        shp = {}
        for w in MODELS:
            Xd2 = Xd.assign(ecg_logit=ev._logit(oof_rec[w][dmask]))
            aug = pa.fit_lgbm(Xd2[tr], Dd.cad_chd[tr], Xd2[es], Dd.cad_chd[es], seed=ev.SEED)
            folds_h = rec_hold_folds[w][:, hmask]
            p_aug = np.mean([aug.predict_proba(Xh.assign(ecg_logit=ev._logit(s)))[:, 1] for s in folds_h], axis=0)
            d = st.delong_test(yy, p_aug, p_base)
            bap = st.paired_bootstrap_diff(yy, p_aug, p_base, average_precision_score, n_boot=2000, seed=ev.SEED)
            res[w] = {"augmented": {**ev.auc_block(yy, p_aug), "best_iteration": int(aug.best_iteration_)},
                      "delta_auc_delong": d, "delta_ap_bootstrap_ci": {k: v for k, v in bap.items() if k != "p"}}
            import shap
            Xs = Xh.assign(ecg_logit=ev._logit(folds_h.mean(0)))
            sv = shap.TreeExplainer(aug).shap_values(Xs)
            sv = sv[1] if isinstance(sv, list) else sv
            mabs = np.abs(sv).mean(0); shp[w] = (Xs, sv)
            res[w]["shap_mean_abs"] = {c: float(v) for c, v in zip(Xs.columns, mabs)}
            res[w]["shap_share_pct"] = {c: float(100 * v / mabs.sum()) for c, v in zip(Xs.columns, mabs)}
        return res, shp

    P4, shap_out = incremental(np.ones(len(D), bool), np.ones(len(H), bool), "all (parity with the original paper; race 'Unspecified' proxies never-admitted)")
    P4["design"] = "train CV folds 0-3, early stopping fold 4; ECG score = logit(Platt-recalibrated OOF); holdout = mean over fold models"
    P4b, shap_out_b = incremental(D.admitted.to_numpy(), H.admitted.to_numpy(), "admitted patients only (>= 1 hospital admission)")
    allp = pd.concat([D, H])
    race_break = (allp.groupby(["race6", "admitted"]).agg(n=("subject_id", "size"), cases=("cad_chd", "sum")).reset_index())
    race_break["prevalence_pct"] = 100 * race_break.cases / race_break.n
    race_break.to_csv(out / "P4_race_by_admission.csv", index=False)
    R["P4_incremental_lightgbm"] = P4; R["P4b_incremental_lightgbm_admitted"] = P4b
    R["P4_race_by_admission"] = race_break.to_dict("records")

    # ---------------- P5 Table 1 (QC-passing cohort)
    man = ev_apply_qc(data)
    T = lab.merge(cs, on="subject_id", how="left").merge(man, on="study_id")
    T = T[T.ok].copy(); T["admitted"] = T.subject_id.isin(adm)
    pa.table1(T).to_csv(out / "P5_table1.csv")
    R["P5_table1_n"] = {"qc_passing": int(len(T))}

    (out / "results.json").write_text(json.dumps(R, indent=2, default=float))
    figures(out, H, y, R, {**shap_out, **{f"{w}_admitted": v for w, v in shap_out_b.items()}})
    print("written:", out)


def ev_apply_qc(data):
    import ecg_preprocess as ep
    from ecg_dataset import MANIFEST_REL
    m = ep.apply_qc(pd.read_csv(data / MANIFEST_REL))
    return m[["study_id", "ok"]]


def figures(out, H, y, R, shap_out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ca = R["P1_agreement"]["continuous_ensemble_probabilities"]; bs = R["P1_agreement"]["binary_summary"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    ax[0].scatter(H.p12, H.p1, s=1, alpha=0.15); ax[0].plot([0, 1], [0, 1], "k--", lw=0.7)
    ax[0].set_xlabel("12-lead probability (ensemble)"); ax[0].set_ylabel("Lead I probability (ensemble)")
    ax[0].set_title(f"Pearson {ca['pearson_r']:.3f}, Spearman {ca['spearman_rho']:.3f}, Lin CCC {ca['lin_ccc']:.3f}", fontsize=9)
    dec = pd.DataFrame(ca["abs_diff_by_mean_risk_decile"])
    ax[1].plot(dec.mean_risk, dec.mean_abs_diff, marker="o")
    ax[1].set_xlabel("mean predicted risk (decile)"); ax[1].set_ylabel("mean |Lead I - 12-lead|")
    ax[1].set_title(f"Binary agreement {100*bs['observed_agreement']['mean']:.1f}% (kappa {bs['cohens_kappa']['mean']:.3f}; per-fold mean)", fontsize=9)
    fig.savefig(out / "P1_agreement.png", dpi=120); plt.close(fig)

    s = pd.DataFrame(R["P2_subgroups"]["table"]); s = s[s["12lead_auc"].notna()]
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(s) + 1), constrained_layout=True)
    for j, w in enumerate(MODELS):
        yy = np.arange(len(s))[::-1] + (j - 0.5) * 0.25
        ax.errorbar(s[f"{w}_auc"], yy, xerr=[s[f"{w}_auc"] - s[f"{w}_lo"], s[f"{w}_hi"] - s[f"{w}_auc"]], fmt="o", ms=3, label=NAME[w])
    ax.set_yticks(np.arange(len(s))[::-1]); ax.set_yticklabels([f"{g} (n={n:,}, {c:,})" for g, n, c in zip(s.subgroup, s.n, s.cases)], fontsize=7)
    ax.set_xlabel("AUC (DeLong 95% CI)"); ax.set_title("Subgroups (holdout; descriptive)", fontsize=9); ax.legend(fontsize=8)
    fig.savefig(out / "P2_subgroups.png", dpi=120); plt.close(fig)

    c = pd.DataFrame(R["P3_cross_phenotype"]); c = c[c["12lead_auc"].notna()]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True, sharex=True)
    for i, scope in enumerate(("all", "excluding_cad")):
        cc = c[c.scope == scope].reset_index(drop=True)
        for j, w in enumerate(MODELS):
            yy = np.arange(len(cc))[::-1] + (j - 0.5) * 0.25
            ax[i].errorbar(cc[f"{w}_auc"], yy, xerr=[cc[f"{w}_auc"] - cc[f"{w}_auc_lo"], cc[f"{w}_auc_hi"] - cc[f"{w}_auc"]], fmt="o", ms=3, label=NAME[w])
        ax[i].set_yticks(np.arange(len(cc))[::-1]); ax[i].set_yticklabels([f"{p} ({n:,})" for p, n in zip(cc.phenotype, cc.positives)], fontsize=7)
        ax[i].set_title(f"CAD/CHD score vs other phenotypes ({scope.replace('_', ' ')})", fontsize=9); ax[i].set_xlabel("AUC")
    ax[0].legend(fontsize=8); fig.savefig(out / "P3_cross_phenotype.png", dpi=120); plt.close(fig)

    import shap
    for w, (Xs, sv) in shap_out.items():
        base_w = w.replace("_admitted", ""); scope = " - admitted patients only" if w.endswith("_admitted") else " - all patients"
        plt.figure(); shap.summary_plot(sv, Xs, show=False, max_display=12)
        plt.title(f"SHAP, demographics + {NAME[base_w]} score (LightGBM; holdout{scope})", fontsize=9); plt.tight_layout()
        plt.savefig(out / f"P4_shap_{w}.png", dpi=120); plt.close("all")


if __name__ == "__main__":
    main()
