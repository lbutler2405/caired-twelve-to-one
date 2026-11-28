#!/usr/bin/env python3
"""Test of compare_cnn.py on a scratch root. Nothing is written under the project's runs/.

Fixture. The ResNet side is rebuild1's real run folders and evaluation, symlinked read-only. The CNN side is a
fake run assembled in the scratch root:
  - run_config.json, train.log, fold{f}_complete.json and fold{f}_history.csv come from the CNN smoke run
    (runs/cnn_smoke2_smoke);
  - the holdout ensemble and A_training are built from that run's fold holdout predictions, in
    evaluate_holdout.py's format. evaluate_holdout.py itself cannot run on 1-epoch smoke models, because their Platt
    fit stops with a separation error;
  - fold{f}_val_predictions.csv uses rebuild1's OOF rows (subjects, ECGs, labels and folds), because a smoke run
    validates on only 128 ECGs per fold. y_prob is rebuild1's plus noise. Only the identity columns are checked.
The numbers are meaningless. Only the code path is tested.

Checks.
 1. Normal run:
    - AUCs, relative loss, the DeLong gaps and CNN-minus-ResNet match sklearn;
    - the DiD point estimate and bootstrap CI match an independent re-implementation (rank-based AUC, same seed
      and stratified scheme);
    - primary flags (exactly one set) and the similar flag agree with the CIs;
    - fold-paired gaps and the all-positive flag are correct, as is the spread guard (max of the two ranges);
    - training adequacy comes from the markers and histories, and parameter counts from train.log;
    - there is no 'p' or 'z' key anywhere, and provenance includes the plan hash, arch_compare.py and cnn1d.py.
 2. A second run refuses to overwrite.
 3-9. Refused, with nothing written: changed labels; a missing ECG; a non-CNN run; the earlier settings without
    input rescaling (input_scale_per_mv None); a different n_index; a different holdout_cases; one OOF patient moved to another
    fold.
 10. A train.log without 'model params' falls back to the rebuilt model, labelled as such.
 11. arch_compare.primary_flags on boundary cases.
Usage: CUDA_VISIBLE_DEVICES="" .venv/bin/python checks/2026-11-23_step31_cnn/test_compare_cnn.py <scratch_dir>
"""
import json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "config"))
import arch_compare as ac   # noqa: E402

SMOKE = ROOT / "runs/cnn_smoke2_smoke"
S = Path(sys.argv[1]).resolve() / "compare_cnn_test_root"
if S.exists():
    shutil.rmtree(S)                                  # scratch only
(S / "runs/rebuild1").mkdir(parents=True)
for sub in ("12lead", "lead1", "evaluation"):
    os.symlink(ROOT / "runs/rebuild1" / sub, S / "runs/rebuild1" / sub)


def make_cnn(run, tamper=None):
    d = S / "runs" / run
    (d / "evaluation").mkdir(parents=True)
    A, H = {}, None
    rng = np.random.default_rng(1)
    for w, col in (("12lead", "p12"), ("lead1", "p1")):
        (d / w).mkdir()
        cfg = json.loads((SMOKE / w / "run_config.json").read_text())
        if tamper == "resnet":
            cfg["settings"].pop("arch"); cfg["settings"].pop("arch_params")
        if tamper == "prescale":
            cfg["settings"]["input_scale_per_mv"] = None
        if tamper == "n_index":
            cfg["n_index"] += 1
        if tamper == "cases":
            cfg["holdout_cases"] += 1
        (d / w / "run_config.json").write_text(json.dumps(cfg))
        log = (SMOKE / w / "train.log").read_text()
        if tamper == "nolog":
            log = "\n".join(l for l in log.splitlines() if "model params" not in l)
        (d / w / "train.log").write_text(log)
        vs = []
        for f in range(5):
            for s in ("complete.json", "history.csv"):
                shutil.copy(SMOKE / w / f"fold{f}_{s}", d / w / f"fold{f}_{s}")
            v = pd.read_csv(ROOT / "runs/rebuild1" / w / f"fold{f}_val_predictions.csv")
            v["y_prob"] = np.clip(v.y_prob + rng.normal(0, 0.05, len(v)), 1e-4, 1 - 1e-4)
            if tamper == "fold" and w == "12lead" and f == 0:
                v = v.iloc[1:]                         # first OOF patient of fold 0 moved to fold 1
            if tamper == "fold" and w == "12lead" and f == 1:
                v0 = pd.read_csv(ROOT / "runs/rebuild1" / w / "fold0_val_predictions.csv").iloc[:1]
                v = pd.concat([v0, v])
            v.to_csv(d / w / f"fold{f}_val_predictions.csv", index=False); vs.append(v)
        hs = [pd.read_csv(SMOKE / w / f"fold{f}_holdout_predictions.csv") for f in range(5)]
        h = hs[0][["subject_id", "study_id", "y_true"]].copy()
        h[col] = np.mean([x.y_prob.to_numpy() for x in hs], axis=0)
        oof = pd.concat(vs)
        A[w] = {"holdout_auc_per_fold_model": [float(roc_auc_score(x.y_true, x.y_prob)) for x in hs],
                "oof_auc_per_fold": [float(roc_auc_score(v.y_true, v.y_prob)) for v in vs],
                "oof_auc_pooled": float(roc_auc_score(oof.y_true, oof.y_prob))}
        H = h if H is None else H.merge(h, on=["subject_id", "study_id", "y_true"], validate="1:1")
    if tamper == "labels":
        H.loc[H.index[:10], "y_true"] = 1 - H.loc[H.index[:10], "y_true"]
    if tamper == "drop":
        H = H.iloc[1:]
    H.to_csv(d / "evaluation/holdout_predictions_ensemble.csv", index=False)
    Hr = pd.read_csv(d / "evaluation/holdout_predictions_ensemble.csv")      # as evaluate_holdout's file is read
    for w, col in (("12lead", "p12"), ("lead1", "p1")):
        A[w]["holdout_auc_ensemble"] = float(roc_auc_score(Hr.y_true, Hr[col]))
    (d / "evaluation/results.json").write_text(json.dumps({"A_training": A}))
    (d / "evaluation/provenance.json").write_text("{}")
    return Hr, A


def run(r):
    env = {**os.environ, "CAIRED_ROOT": str(S), "CUDA_VISIBLE_DEVICES": "", "TF_CPP_MIN_LOG_LEVEL": "3"}
    return subprocess.run([sys.executable, str(ROOT / "compare_cnn.py"), "--cnn-run", r], env=env,
                          capture_output=True, text=True)


def auc_rank(y, s):                                   # independent AUC (Mann-Whitney, ties averaged)
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def keys_anywhere(d):
    if isinstance(d, dict):
        return set(d) | set().union(*[keys_anywhere(v) for v in d.values()]) if d else set()
    if isinstance(d, list):
        return set().union(*[keys_anywhere(v) for v in d]) if d else set()
    return set()


# ---------------- 1. normal run
H, Ac = make_cnn("cnnfake_smoke")
p = run("cnnfake_smoke")
assert p.returncode == 0, p.stderr[-3000:]
od = S / "runs/cnnfake_smoke/analyses/compare_rebuild1"
R = json.loads((od / "results.json").read_text()); prov = json.loads((od / "provenance.json").read_text())
P = pd.read_csv(ROOT / "runs/rebuild1/evaluation/holdout_predictions_ensemble.csv")
Ar = json.loads((ROOT / "runs/rebuild1/evaluation/results.json").read_text())["A_training"]
M = P.merge(H, on="study_id", suffixes=("_r", "_c")); y = M.y_true_r.to_numpy()
sc = {("cnn", w): M[f"{c}_c"].to_numpy() for w, c in (("12lead", "p12"), ("lead1", "p1"))}
sc.update({("resnet", w): M[f"{c}_r"].to_numpy() for w, c in (("12lead", "p12"), ("lead1", "p1"))})
auc = {k: roc_auc_score(y, v) for k, v in sc.items()}
for (a, w), v in auc.items():
    assert abs(R["auc"][a][w]["auc"] - v) < 1e-9
for a in ("cnn", "resnet"):
    assert abs(R["relative_loss_lead1"][a] - (auc[a, "12lead"] - auc[a, "lead1"]) / (auc[a, "12lead"] - 0.5)) < 1e-9
    assert abs(R["PRIMARY_gap_12lead_minus_lead1"][a]["diff"] - (auc[a, "12lead"] - auc[a, "lead1"])) < 1e-9
for w in ("12lead", "lead1"):
    assert abs(R["cnn_minus_resnet"][w]["diff"] - (auc["cnn", w] - auc["resnet", w])) < 1e-9
g = R["PRIMARY_gap_12lead_minus_lead1"]
lo, hi = g["cnn"]["ci"]
assert [g["persists_lower_bound_gt_0"], g["reversed_upper_bound_lt_0"], g["inconclusive"]] == [lo > 0, hi < 0, not (lo > 0 or hi < 0)]
assert sum([g["persists_lower_bound_gt_0"], g["reversed_upper_bound_lt_0"], g["inconclusive"]]) == 1
assert abs(g["resnet"]["diff"] - 0.03292906522051342) < 1e-12
# DiD: independent re-implementation of the bootstrap
D = R["difference_in_differences_cnn_gap_minus_resnet_gap"]
rng = np.random.default_rng(20261123); pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
reps = []
for b in range(2000):
    i = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
    a_ = {k: auc_rank(y[i], v[i]) for k, v in sc.items()}
    reps.append((a_["cnn", "12lead"] - a_["cnn", "lead1"]) - (a_["resnet", "12lead"] - a_["resnet", "lead1"]))
lo2, hi2 = np.percentile(reps, [2.5, 97.5])
pt = (auc["cnn", "12lead"] - auc["cnn", "lead1"]) - (auc["resnet", "12lead"] - auc["resnet", "lead1"])
assert abs(D["did"] - pt) < 1e-9 and abs(D["lo"] - lo2) < 1e-9 and abs(D["hi"] - hi2) < 1e-9, (D, lo2, hi2)
assert D["n_boot"] == 2000 and D["seed"] == 20261123 and D["margin"] == 0.015
assert D["similar_ci_within_margin"] == (D["lo"] >= -0.015 and D["hi"] <= 0.015)
# fold-paired gaps and the spread guard
for a, AA in (("cnn", Ac), ("resnet", Ar)):
    gg = [x - z for x, z in zip(AA["12lead"]["holdout_auc_per_fold_model"], AA["lead1"]["holdout_auc_per_fold_model"])]
    fg = R["fold_paired_gaps_12lead_minus_lead1"][a]
    assert np.allclose(fg["gaps"], gg, atol=1e-12) and fg["positive_in_all_five_folds"] == all(x > 0 for x in gg)
for w in ("12lead", "lead1"):
    rg = max(np.ptp(Ac[w]["holdout_auc_per_fold_model"]), np.ptp(Ar[w]["holdout_auc_per_fold_model"]))
    d = R["cnn_minus_resnet"][w]
    assert abs(d["guard_max_fold_range"] - rg) < 1e-12
    assert d["not_interpreted_smaller_than_fold_range"] == (abs(d["diff"]) < rg)
# training adequacy and parameter counts
for a, src in (("cnn", SMOKE), ("resnet", ROOT / "runs/rebuild1")):
    for w in ("12lead", "lead1"):
        rows = R["training_adequacy"][a][w]["per_fold"]
        for f, r in enumerate(rows):
            mk = json.loads((src / w / f"fold{f}_complete.json").read_text())
            assert r["best_epoch"] == mk["best_epoch"] and r["epochs_run"] == mk["epochs_run"]
            assert abs(r["val_auc_at_best"] - mk["best_val_auc"]) < 1e-6
assert R["parameter_counts"]["cnn"]["12lead"] == {"params": 187617, "source": "train.log"}
assert R["parameter_counts"]["cnn"]["lead1"]["params"] == 185153
assert R["parameter_counts"]["resnet"]["12lead"]["params"] == 21035009 and R["parameter_counts"]["resnet"]["lead1"]["params"] == 21024449
assert not ({"p", "z"} & keys_anywhere(R)), "p-value or z in output"
assert {"config/cnn1d.py", "config/arch_compare.py"} <= set(prov["code_sha256"])
print("1. normal run OK:")
print(f"   gaps CNN {g['cnn']['diff']:.4f} ({lo:.4f}..{hi:.4f}) -> {g['result']}; ResNet {g['resnet']['diff']:.4f}")
print(f"   DiD {D['did']:.4f} ({D['lo']:.4f}..{D['hi']:.4f}) = independent re-implementation; "
      f"similar={D['similar_ci_within_margin']} ({D['description']})")
print(f"   ResNet fold-paired gaps {np.round(R['fold_paired_gaps_12lead_minus_lead1']['resnet']['gaps'], 4).tolist()}, "
      f"relative loss ResNet {R['relative_loss_lead1']['resnet']:.3f}")
print(f"   params {R['parameter_counts']}; ResNet training adequacy 12-lead best epochs "
      f"{[r['best_epoch'] for r in R['training_adequacy']['resnet']['12lead']['per_fold']]}; no p/z keys")

# ---------------- 2. overwrite
p = run("cnnfake_smoke")
assert p.returncode != 0 and "exists" in p.stderr, p.stderr[-500:]
print("2. second run refused (no overwrite)")

# ---------------- 3-9. refusals
for i, (tamper, msg) in enumerate((("labels", "labels differ"), ("drop", "same holdout ECGs"),
                                   ("resnet", "unexpected architectures"), ("prescale", "'input_scale_per_mv'], expected only ['arch', 'arch_params']"),
                                   ("n_index", "differ in n_index"), ("cases", "differ in holdout_cases"),
                                   ("fold", "fold assignments differ")), start=3):
    make_cnn(f"cnnfake_{tamper}_smoke", tamper)
    p = run(f"cnnfake_{tamper}_smoke")
    assert p.returncode != 0 and msg in p.stderr, (tamper, p.stderr[-800:])
    assert "Traceback" not in p.stderr, (tamper, "assert/exception instead of an explicit exit")
    assert not (S / f"runs/cnnfake_{tamper}_smoke/analyses/compare_rebuild1").exists()
    print(f"{i}. {tamper}: refused with explicit message: {p.stderr.strip()[:150]}")

# ---------------- 10. parameter-count fallback
make_cnn("cnnfake_nolog_smoke", "nolog")
p = run("cnnfake_nolog_smoke")
assert p.returncode == 0, p.stderr[-2000:]
pc = json.loads((S / "runs/cnnfake_nolog_smoke/analyses/compare_rebuild1/results.json").read_text())["parameter_counts"]
assert pc["cnn"]["12lead"]["params"] == 187617 and pc["cnn"]["12lead"]["source"].startswith("rebuilt model")
assert pc["resnet"]["12lead"]["source"] == "train.log"
print(f"10. no 'model params' in train.log -> {pc['cnn']}")

# ---------------- 11. primary flags
assert ac.primary_flags(0.001, 0.05)["result"] == "persists"
assert ac.primary_flags(-0.05, -0.001)["result"] == "reversed"
assert ac.primary_flags(-0.01, 0.02)["result"] == "inconclusive" and ac.primary_flags(0.0, 0.02)["result"] == "inconclusive"
print("11. primary_flags: (0.001,0.05) persists; (-0.05,-0.001) reversed; (-0.01,0.02) and (0,0.02) inconclusive")
print("ALL compare_cnn TESTS PASSED")
