#!/usr/bin/env python3
"""
evaluate_leads.py. Frozen holdout evaluation of the lead-subset study.
The analysis was fixed, and this script written, before the first lead-subset fold finished. It is run once, after
all included subsets are complete.

  python evaluate_leads.py                 # all subsets with 5 complete folds, and refuses if any started subset is incomplete

Reads runs/leads1/leads_<subset>/ (fold{f}_holdout_predictions.csv, fold{f}_complete.json, run_config.json) and the
rebuild1 references (12-lead, Lead I). Writes runs/leads1/evaluation/ (results.json, summary.csv, figure). Descriptive
apart from the two Holm-corrected families fixed in advance.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
import pandas as pd

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parent)).resolve()
sys.path.insert(0, str(ROOT / "config"))
import evaluation as ev
import stats as st
import lead_subsets as ls

RUN = ROOT / "runs" / "leads1"
REF = ROOT / "runs" / "rebuild1"
SEED = 20261119
NBOOT = 1000
FAMILY_B = ("pair_I_II", "limb6", "precordial6")


def holm(pvals: dict, m_total: int) -> dict:
    """Holm step-down adjusted p-values (monotone) with the family size fixed at m_total (pre-specified 11 / 6). Any
    comparison not run is treated as having p = 1 (ranked last), which is the conservative choice."""
    keys = sorted(pvals, key=lambda k: pvals[k]); m = m_total; out, run = {}, 0.0
    assert len(keys) <= m_total
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * pvals[k])); out[k] = run
    return out


def load_subset(name):
    d = RUN / f"leads_{name}"
    cfg = json.loads((d / "run_config.json").read_text())
    leads = cfg.get("settings", {}).get("leads") or {}
    if leads.get("subset") != name:
        raise SystemExit(f"{d}: run_config settings.leads does not name subset {name!r}")
    if leads.get("channels") != ls.channels(name):
        raise SystemExit(f"{d}: channels {leads.get('channels')} differ from config/lead_subsets.py {ls.channels(name)}")
    hold, best = None, []
    for f in range(5):                      # complete = marker and both prediction files (train.py writes the marker first)
        if not all((d / x).exists() for x in (f"fold{f}_complete.json", f"fold{f}_holdout_predictions.csv", f"fold{f}_val_predictions.csv")):
            return None
        best.append(json.loads((d / f"fold{f}_complete.json").read_text()))
        h = pd.read_csv(d / f"fold{f}_holdout_predictions.csv")[["subject_id", "study_id", "y_true", "y_prob"]].rename(columns={"y_prob": f"p{f}"})
        n0 = len(h) if hold is None else len(hold)
        hold = h if hold is None else hold.merge(h, on=["subject_id", "study_id", "y_true"], how="inner", validate="1:1")
        if len(hold) != n0:
            raise SystemExit(f"{name}: fold {f} holdout rows do not match fold 0 ({len(hold)} vs {n0})")
    fps = {b.get("fingerprint") for b in best}
    if len(fps) != 1 or fps != {cfg.get("fingerprint")}:
        raise SystemExit(f"{name}: fold fingerprints differ from each other or from run_config")
    hold = hold.sort_values("subject_id").reset_index(drop=True)
    hold["p_ens"] = hold[[f"p{f}" for f in range(5)]].mean(1)
    return hold, best, cfg


def main():
    out = RUN / "evaluation"
    if (out / "results.json").exists():
        sys.exit("results exist - this evaluation is run once; move aside deliberately")
    # references (rebuild1, unchanged)
    refs = {}
    for w in ("12lead", "lead1"):
        _, h = ev.load_fold_predictions(REF, w)
        refs[w] = h.sort_values("subject_id").reset_index(drop=True)
    y = refs["lead1"].y_true.to_numpy().astype(int)
    for c in ("subject_id", "study_id", "y_true"):
        assert (refs["12lead"][c].to_numpy() == refs["lead1"][c].to_numpy()).all(), f"references differ in {c}"
    ref_cfg = json.loads((REF / "12lead" / "run_config.json").read_text())
    unknown = [p.name for p in RUN.glob("leads_*") if p.name[len("leads_"):] not in ls.SUBSETS]
    if unknown:
        sys.exit(f"unknown subset folders in {RUN}: {unknown}")
    subsets, incomplete = {}, []
    for name in ls.SUBSETS:
        d = RUN / f"leads_{name}"
        if not d.exists():
            continue
        r = load_subset(name)
        if r is None:
            incomplete.append(name); continue
        hold, best, cfg = r
        if len(hold) != len(y) or any(not (hold[c].to_numpy() == refs["lead1"][c].to_numpy()).all() for c in ("subject_id", "study_id", "y_true")):
            sys.exit(f"{name}: holdout patients/ECGs/labels do not match the rebuild1 holdout")
        s_sub = {k: v for k, v in cfg["settings"].items() if k != "leads"}
        if s_sub != ref_cfg["settings"]:
            sys.exit(f"{name}: training settings differ from rebuild1 12-lead beyond the lead subset: "
                     f"{ {k for k in set(s_sub) | set(ref_cfg['settings']) if s_sub.get(k) != ref_cfg['settings'].get(k)} }")
        if cfg.get("holdout_n") != len(y) or cfg.get("holdout_cases") != int(y.sum()):
            sys.exit(f"{name}: run_config holdout counts differ")
        subsets[name] = (hold, best)
    if incomplete:
        sys.exit(f"subsets started but incomplete: {incomplete} - finish or move aside deliberately before evaluating")
    not_run = [n for n in ls.SUBSETS if n not in subsets]
    from sklearn.metrics import roc_auc_score
    R = {"n": int(len(y)), "cases": int(y.sum()), "spec": "config/lead_subsets.py",
         "subsets_not_run": not_run, "references": {}, "subsets": {}, "family_A": {}, "family_B": {}, "reproducibility": {}}
    ens = {"ref_12lead": refs["12lead"].p_ens.to_numpy(), "ref_lead1": refs["lead1"].p_ens.to_numpy()}
    for k, v in (("ref_12lead", "12lead"), ("ref_lead1", "lead1")):
        R["references"][k] = ev.auc_block(y, ens[k])
    for name, (hold, best) in subsets.items():
        p = hold.p_ens.to_numpy(); ens[name] = p
        per = [float(roc_auc_score(y, hold[f"p{f}"])) for f in range(5)]
        R["subsets"][name] = {**ev.auc_block(y, p), "leads": list(ls.SUBSETS[name]),
                              "per_fold_auc_mean": float(np.mean(per)), "per_fold_auc_range": [min(per), max(per)],
                              "val_best_auc": [b["best_val_auc"] for b in best], "best_epoch": [b["best_epoch"] for b in best],
                              "delta_vs_lead1": st.delong_test(y, p, ens["ref_lead1"]),
                              "delta_vs_12lead": st.delong_test(y, p, ens["ref_12lead"])}
    # Family A: each single lead other than I vs rebuild1 Lead I (Holm over those available)
    fa = {n: R["subsets"][n]["delta_vs_lead1"] for n in subsets if n.startswith("single_") and n != "single_I"}
    adj = holm({n: d["p"] for n, d in fa.items()}, 11) if fa else {}
    R["family_A"] = {n: {**fa[n], "p_holm": adj[n]} for n in fa}
    R["family_A_m_run"] = len(fa); R["family_A_m_holm"] = 11
    # Family B: pair/limb6/precordial6 vs 12-lead and vs Lead I (Holm over those available, up to 6)
    fb = {}
    for n in FAMILY_B:
        if n in subsets:
            fb[f"{n}_vs_12lead"] = R["subsets"][n]["delta_vs_12lead"]; fb[f"{n}_vs_lead1"] = R["subsets"][n]["delta_vs_lead1"]
    adjb = holm({k: d["p"] for k, d in fb.items()}, 6) if fb else {}
    R["family_B"] = {k: {**fb[k], "p_holm": adjb[k]} for k in fb}
    R["family_B_m_run"] = len(fb); R["family_B_m_holm"] = 6
    # bootstrap rank intervals of single leads (patient-level, trained models treated as fixed)
    singles = [n for n in subsets if n.startswith("single_")]
    if singles:
        rng = np.random.default_rng(SEED); ranks = {n: [] for n in singles}
        P = np.stack([ens[n] for n in singles])
        for _ in range(NBOOT):
            ix = rng.integers(0, len(y), len(y)); yy = y[ix]
            if yy.min() == yy.max():
                continue
            a = np.array([roc_auc_score(yy, P[j, ix]) for j in range(len(singles))])
            order = rankdata(-a, method="min")
            for j, n in enumerate(singles):
                ranks[n].append(int(order[j]))
        pt = rankdata(-np.array([R["subsets"][m]["auc"] for m in singles]), method="min")
        R["single_lead_rank"] = {n: {"rank_point": int(pt[i]),
                                     "rank_95": [int(v) for v in np.quantile(ranks[n], [0.025, 0.975], method="inverted_cdf")]}
                                 for i, n in enumerate(singles)}
        R["single_lead_rank_note"] = "patient-level bootstrap with trained models fixed; understates training variability"
    # reproducibility references
    if "single_I" in subsets:
        R["reproducibility"]["single_I_vs_rebuild1_lead1"] = {**st.delong_test(y, ens["single_I"], ens["ref_lead1"]),
                                                             "pearson_r": float(np.corrcoef(ens["single_I"], ens["ref_lead1"])[0, 1])}
    if "limb6" in subsets and "pair_I_II" in subsets:
        R["reproducibility"]["limb6_vs_pair_I_II"] = {**st.delong_test(y, ens["limb6"], ens["pair_I_II"]),
                                                     "pearson_r": float(np.corrcoef(ens["limb6"], ens["pair_I_II"])[0, 1])}
    R["reproducibility"]["fold_model_auc_spread"] = {n: R["subsets"][n]["per_fold_auc_range"] for n in subsets}
    out.mkdir(parents=True, exist_ok=True)
    rows = [{"model": k, "auc": v["auc"], "lo": v["auc_lo"], "hi": v["auc_hi"], "ap": v.get("ap")} for k, v in R["references"].items()]
    rows += [{"model": n, "auc": v["auc"], "lo": v["auc_lo"], "hi": v["auc_hi"], "ap": v.get("ap"),
              "d_vs_lead1": v["delta_vs_lead1"]["diff"], "d_vs_12lead": v["delta_vs_12lead"]["diff"]} for n, v in R["subsets"].items()]
    df = pd.DataFrame(rows); df.to_csv(out / "summary.csv", index=False)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    d2 = df.sort_values("auc")
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(d2) + 1.2), constrained_layout=True)
    ax.errorbar(d2.auc, range(len(d2)), xerr=[d2.auc - d2.lo, d2.hi - d2.auc], fmt="o", color="#2c7fb8")
    ax.set_yticks(range(len(d2))); ax.set_yticklabels(d2.model, fontsize=8)
    ax.axvline(0.792, color="0.5", ls="-.", lw=1, label="age and sex only 0.792")
    ax.set_xlabel("holdout AUC (ensemble, DeLong 95% CI)"); ax.legend(fontsize=7)
    fig.savefig(out / "lead_subsets.png", dpi=140); plt.close(fig)
    (out / "results.json").write_text(json.dumps(R, indent=2, default=float))            # last: marks completion
    print(json.dumps({k: R[k] for k in ("subsets_not_run", "family_A_m_run", "family_B_m_run")}, indent=1))
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
