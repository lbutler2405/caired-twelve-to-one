#!/usr/bin/env python3
"""
compare_cnn.py. Post hoc architecture-robustness analysis (run cnn1, a small 1D CNN in place of the
1D ResNet-50, everything else identical to rebuild1).

Follows compare_s1.py. Helpers in config/arch_compare.py, DeLong in config/stats.py.

Reads, for rebuild1 (ResNet) and cnn1 (CNN), the frozen outputs of evaluate_holdout.py (run once per run):
runs/<run>/evaluation/{holdout_predictions_ensemble.csv, results.json}, plus each fold's run_config.json,
fold{f}_val_predictions.csv, fold{f}_complete.json, fold{f}_history.csv and train.log. It checks first that the runs
differ in settings only by arch/arch_params, that the training cohorts are equal (n_index, qc_excluded, holdout_n,
holdout_cases, identical OOF subjects and fold assignments) and that the holdout ECGs, patients and labels are the
same. Each failure stops with an explicit message. It then reports the following, with no p-values anywhere.
  - AUC with DeLong 95% CI of each model of each architecture, and the relative loss of Lead I (AUC12 - AUCI)/(AUC12 - 0.5);
  - primary: CNN 12-lead minus CNN Lead I, paired DeLong difference with 95% CI. It persists if the lower bound > 0,
    is reversed if the upper bound < 0, otherwise inconclusive (the ResNet gap alongside);
  - difference-in-differences (CNN gap minus ResNet gap) with a 95% CI by patient-level paired bootstrap stratified by
    outcome (2,000 replicates, seed 20261123, models fixed). "Similar" if the whole CI lies within -0.015..+0.015,
    otherwise described as larger or smaller (by the point estimate);
  - the five fold-paired gaps (fold-k 12-lead minus fold-k Lead I holdout AUC) per architecture, and whether all five
    are positive;
  - CNN minus ResNet for each model (paired DeLong, 95% CI), flagged "not interpreted" if smaller than
    max(range of the five CNN fold-model holdout AUCs, range of the five ResNet ones) for that model;
  - training adequacy (epochs run, best epoch, train vs validation AUC at the best epoch, OOF AUC) and parameter
    counts (from train.log, with rebuilt models only as a labelled fallback).
Writes runs/cnn1/analyses/compare_rebuild1/{results.json, provenance.json} via .partial + rename and refuses to
overwrite.

  python compare_cnn.py                 # the real analysis (after evaluate_holdout.py --run-id cnn1)
  python compare_cnn.py --cnn-run X     # testing only (e.g. on a scratch root via CAIRED_ROOT)
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parent)).resolve()
CODE_ROOT = Path(__file__).resolve().parent          # code hashed and imported from here
sys.path.insert(0, str(CODE_ROOT / "config"))
import stats as st
import arch_compare as ac

PRIMARY = "rebuild1"
MODELS = {"12lead": "p12", "lead1": "p1"}
N_LEADS = {"12lead": 12, "lead1": 1}
PLAN = CODE_ROOT / "checks/2026-11-23_step31_cnn/PLAN.md"


def fail(msg):
    sys.exit(f"compare_cnn: {msg}")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def diff_block(y, a, b):
    """Paired DeLong difference AUC(a) - AUC(b) with its 95% CI (no p, no z)."""
    d = st.delong_test(y, a, b)
    return {"diff": d["diff"], "ci": [d["diff_lo"], d["diff_hi"]], "se": d["se"]}


def param_counts(runs):
    """From train.log ('model params: N'). A missing value falls back to rebuilding the model (labelled)."""
    out = {}
    for arch, r in runs.items():
        for w in MODELS:
            n = ac.params_from_log(ROOT / "runs" / r / w / "train.log")
            src = "train.log"
            if n is None:
                os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
                if arch == "cnn":
                    import cnn1d; n = int(cnn1d.build_cnn1d(N_LEADS[w]).count_params())
                else:
                    import resnet1d; n = int(resnet1d.build_resnet1d(N_LEADS[w]).count_params())
                src = "rebuilt model (train.log had no 'model params' line)"
            out.setdefault(arch, {})[w] = {"params": int(n), "source": src}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cnn-run", default="cnn1")
    CNN = ap.parse_args().cnn_run
    RUNS = {"cnn": CNN, "resnet": PRIMARY}
    ev = {a: ROOT / "runs" / r / "evaluation" for a, r in RUNS.items()}
    out = ROOT / "runs" / CNN / "analyses/compare_rebuild1"
    if out.exists():
        fail(f"{out} exists - this comparison is run once; move it aside deliberately to re-run.")
    for a in RUNS:
        for f in ("holdout_predictions_ensemble.csv", "results.json"):
            if not (ev[a] / f).exists():
                fail(f"missing {ev[a] / f}: run evaluate_holdout.py for that run first")

    # ---- the two runs must differ only in architecture (same x5 input scale)
    cfg = {a: {w: json.loads((ROOT / "runs" / r / w / "run_config.json").read_text()) for w in MODELS}
           for a, r in RUNS.items()}
    for w in MODELS:
        sp, sc = cfg["resnet"][w]["settings"], cfg["cnn"][w]["settings"]
        if "arch" in sp or sc.get("arch") != "cnn":
            fail(f"{w}: unexpected architectures (rebuild1 {sp.get('arch', 'resnet')}, {CNN} {sc.get('arch', 'resnet')})")
        differing = sorted(k for k in set(sp) | set(sc) if sp.get(k) != sc.get(k))
        if differing != ["arch", "arch_params"]:
            fail(f"{w}: runs differ in settings {differing}, expected only ['arch', 'arch_params']")
        if cfg["cnn"][w].get("smoke") and not CNN.endswith("_smoke"):
            fail("smoke run given as the real CNN run")
        # ---- equal training cohorts
        for k in ("n_index", "qc_excluded", "holdout_n", "holdout_cases"):
            if cfg["resnet"][w].get(k) != cfg["cnn"][w].get(k):
                fail(f"{w}: training cohorts differ in {k}: {cfg['resnet'][w].get(k)} vs {cfg['cnn'][w].get(k)}")
        oof = {}
        for a, r in RUNS.items():
            oof[a] = pd.concat([pd.read_csv(ROOT / "runs" / r / w / f"fold{f}_val_predictions.csv",
                                            usecols=["subject_id", "study_id", "y_true"]).assign(fold=f)
                                for f in range(5)]).sort_values("subject_id").reset_index(drop=True)
        if not oof["cnn"].equals(oof["resnet"]):
            fail(f"{w}: OOF subjects, ECGs, labels or fold assignments differ between the runs")

    P, C = pd.read_csv(ev["resnet"] / "holdout_predictions_ensemble.csv"), pd.read_csv(ev["cnn"] / "holdout_predictions_ensemble.csv")
    for name, d in (("ResNet", P), ("CNN", C)):
        if not (d.study_id.is_unique and d.subject_id.is_unique):
            fail(f"{name}: duplicate ECG or patient rows in the holdout predictions")
    if len(P) != len(C) or set(P.study_id) != set(C.study_id):
        fail("the two runs were not evaluated on the same holdout ECGs")
    if set(P.subject_id) != set(C.subject_id):
        fail("the two runs were not evaluated on the same holdout patients")
    M = P.merge(C, on="study_id", suffixes=("_r", "_c"), validate="one_to_one")
    if len(M) != len(P) or not (M.subject_id_r == M.subject_id_c).all():
        fail("study_id maps to different patients")
    if not (M.y_true_r == M.y_true_c).all():
        fail("labels differ between runs")
    if len(M) != cfg["resnet"]["12lead"]["holdout_n"] or int(M.y_true_r.sum()) != cfg["resnet"]["12lead"]["holdout_cases"]:
        fail("holdout size or case count differs from the run configs")
    y = M.y_true_r.to_numpy().astype(int)
    S = {a: {w: M[f"{c}{sfx}"].to_numpy() for w, c in MODELS.items()} for a, sfx in (("cnn", "_c"), ("resnet", "_r"))}

    A = {a: json.loads((ev[a] / "results.json").read_text())["A_training"] for a in RUNS}
    R = {"analysis": "post hoc architecture robustness (fixed before the comparison was run); secondary; no architecture "
                     "selected; no other architecture tried",
         "n_ecgs": int(len(M)), "n_cases": int(y.sum()), "note": "descriptive; no p-values reported",
         "auc": {}, "relative_loss_lead1": {}}

    # ---- absolute AUCs and relative loss
    for a in RUNS:
        for w in MODELS:
            auc, ci = st.roc_auc_delong(y, S[a][w])
            if abs(auc - A[a][w]["holdout_auc_ensemble"]) > 1e-6:      # cross-check with evaluate_holdout.py
                fail(f"{a} {w}: recomputed ensemble AUC {auc} != evaluate_holdout's {A[a][w]['holdout_auc_ensemble']}")
            R["auc"].setdefault(a, {})[w] = {"auc": auc, "ci": list(ci)}
        R["relative_loss_lead1"][a] = ac.relative_loss(R["auc"][a]["12lead"]["auc"], R["auc"][a]["lead1"]["auc"])
    R["relative_loss_lead1"]["definition"] = "(AUC12 - AUCI) / (AUC12 - 0.5), ensemble holdout AUCs"

    # ---- primary: CNN 12-lead minus CNN Lead I
    gap = {a: diff_block(y, S[a]["12lead"], S[a]["lead1"]) for a in RUNS}
    R["PRIMARY_gap_12lead_minus_lead1"] = {
        "cnn": gap["cnn"], "resnet": gap["resnet"], **ac.primary_flags(*gap["cnn"]["ci"]),
        "rule": "Rule fixed before the run: persists if the lower 95% bound > 0; reversed if the upper bound < 0; else inconclusive"}

    # ---- difference in differences
    did = ac.did_bootstrap(y, S["cnn"]["12lead"], S["cnn"]["lead1"], S["resnet"]["12lead"], S["resnet"]["lead1"])
    if abs(did["did"] - (gap["cnn"]["diff"] - gap["resnet"]["diff"])) > 1e-9:
        fail("difference-in-differences point estimate inconsistent with the two DeLong gaps")
    similar = bool(did["lo"] >= -ac.SIMILAR_MARGIN and did["hi"] <= ac.SIMILAR_MARGIN)
    did["similar_ci_within_margin"] = similar
    did["margin"] = ac.SIMILAR_MARGIN
    did["description"] = "similar to the ResNet" if similar else \
        ("CNN gap larger than the ResNet gap" if did["did"] > 0 else "CNN gap smaller than the ResNet gap")
    did["rule"] = "Rule fixed before the run: similar if the whole 95% CI lies within -0.015..+0.015; otherwise larger or smaller"
    R["difference_in_differences_cnn_gap_minus_resnet_gap"] = did

    # ---- fold-paired gaps
    R["fold_paired_gaps_12lead_minus_lead1"] = {}
    for a in RUNS:
        g = [float(x12 - x1) for x12, x1 in zip(A[a]["12lead"]["holdout_auc_per_fold_model"],
                                                A[a]["lead1"]["holdout_auc_per_fold_model"])]
        if len(g) != 5:
            fail(f"{a}: expected 5 fold models, found {len(g)}")
        R["fold_paired_gaps_12lead_minus_lead1"][a] = {"gaps": g, "min": min(g), "max": max(g),
                                                        "positive_in_all_five_folds": bool(all(x > 0 for x in g))}

    # ---- CNN minus ResNet per model, with the spread guard
    R["cnn_minus_resnet"], R["per_fold_model_holdout_auc"] = {}, {}
    for w in MODELS:
        pf = {a: A[a][w]["holdout_auc_per_fold_model"] for a in RUNS}
        rng_ = {a: float(max(v) - min(v)) for a, v in pf.items()}
        d = diff_block(y, S["cnn"][w], S["resnet"][w])
        d["guard_max_fold_range"] = max(rng_.values())
        d["not_interpreted_smaller_than_fold_range"] = bool(abs(d["diff"]) < d["guard_max_fold_range"])
        R["cnn_minus_resnet"][w] = d
        R["per_fold_model_holdout_auc"][w] = {**pf, "range_max_minus_min": rng_}

    # ---- training adequacy and parameter counts
    R["training_adequacy"] = {a: {w: {"per_fold": ac.training_adequacy(ROOT / "runs" / r / w),
                                      "oof_auc_per_fold": A[a][w]["oof_auc_per_fold"],
                                      "oof_auc_pooled": A[a][w]["oof_auc_pooled"]} for w in MODELS}
                              for a, r in RUNS.items()}
    R["training_adequacy"]["note"] = "train AUC is Keras' running mean over the epoch with dropout active"
    R["parameter_counts"] = param_counts(RUNS)
    R["primary_C_section_for_crosscheck"] = ac.strip_pvalues(
        json.loads((ev["resnet"] / "results.json").read_text())["C_primary_comparison"]["delong"])
    if ac.has_pvalues(R):
        fail("a p-value or z statistic reached the output")

    tmp = out.with_name(out.name + ".partial")
    if tmp.exists():
        tmp.rename(out.with_name(out.name + f".crashed_{time.strftime('%Y%m%d-%H%M%S')}"))
    tmp.mkdir(parents=True)
    (tmp / "results.json").write_text(json.dumps(R, indent=2))
    inputs = [*(ev[a] / f for a in RUNS for f in ("holdout_predictions_ensemble.csv", "results.json", "provenance.json")),
              *(ROOT / "runs" / r / w / f for r in RUNS.values() for w in MODELS
                for f in ("run_config.json", "train.log", *[f"fold{k}_{s}" for k in range(5)
                                                            for s in ("val_predictions.csv", "complete.json", "history.csv")]))]
    code = [Path(__file__).resolve(), CODE_ROOT / "config/stats.py", CODE_ROOT / "config/arch_compare.py",
            CODE_ROOT / "config/cnn1d.py", CODE_ROOT / "config/resnet1d.py", CODE_ROOT / "train.py",
            CODE_ROOT / "evaluate_holdout.py", CODE_ROOT / "config/evaluation.py"]
    prov = {"run_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "root": str(ROOT), "cnn_run": CNN,
            "inputs_sha256": {str(p.relative_to(ROOT)): sha(p) for p in inputs if p.exists()},
            "code_sha256": {str(p.relative_to(CODE_ROOT)): sha(p) for p in code},
            "plan_sha256": {str(PLAN.relative_to(CODE_ROOT)): sha(PLAN)} if PLAN.exists() else {},
            "fingerprints": {r: {w: cfg[a][w]["fingerprint"] for w in MODELS} for a, r in RUNS.items()}}
    (tmp / "provenance.json").write_text(json.dumps(prov, indent=2))
    tmp.rename(out)
    print(json.dumps(R, indent=2))
    print("written:", out)


if __name__ == "__main__":
    main()
