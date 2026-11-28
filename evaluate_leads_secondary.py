#!/usr/bin/env python3
"""
evaluate_leads_secondary.py. Lead-subset secondary analyses (descriptive).

These analyses were named as secondary in advance and fixed before any result was seen.

  python evaluate_leads_secondary.py --part seeds        # CPU: second seeds of pair_I_II and precordial6
  python evaluate_leads_secondary.py --part occlusion    # GPU: rebuild1 12-lead fold models, each lead zeroed in turn

Each part runs once and refuses to overwrite its output folder. No p-value is used for any decision.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parent)).resolve()
sys.path.insert(0, str(ROOT / "config"))
import stats as st
import evaluation as ev
import ecg_preprocess as ep
import lead_subsets as ls

REF = ROOT / "runs" / "rebuild1"
SEED1, SEED2 = ROOT / "runs" / "leads1", ROOT / "runs" / "leads1_seed2"
SEED_SUBSETS = ("pair_I_II", "precordial6")
TEST = 0            # --test N: first N holdout ECGs, output to a scratch folder, no metrics printed (code check only)
TOL = 1e-3          # max abs difference allowed when reproducing saved fold predictions
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def reference():
    """rebuild1 ensemble holdout predictions (frozen evaluation output): study_id, subject_id, y_true, p12, p1."""
    R = pd.read_csv(REF / "evaluation/holdout_predictions_ensemble.csv")
    assert R.study_id.is_unique and R.subject_id.is_unique
    R = R[["subject_id", "study_id", "y_true", "p12", "p1"]].sort_values("study_id").reset_index(drop=True)
    return R.head(TEST).copy() if TEST else R


def outdir(real: Path) -> Path:
    return Path(os.environ["CAIRED_TEST_OUT"]) / real.name if TEST else real


def auc(y, p):
    a, ci = st.roc_auc_delong(y, p)
    return {"auc": float(a), "auc_lo": float(ci[0]), "auc_hi": float(ci[1])}


def diff(y, s1, s2):
    """paired DeLong, s1 minus s2 (descriptive)."""
    d = st.delong_test(y, s1, s2)
    return {"diff": float(d["diff"]), "diff_lo": float(d["diff_lo"]), "diff_hi": float(d["diff_hi"])}


def finish(out: Path, results: dict, prov: dict, npz: dict | None = None):
    tmp = out.with_name(out.name + ".partial")
    if tmp.exists():
        tmp.rename(out.with_name(out.name + f".crashed_{time.strftime('%Y%m%d-%H%M%S')}"))
    tmp.mkdir(parents=True)
    for k, v in (npz or {}).items():
        np.savez(tmp / f"{k}.npz", **v)
    (tmp / "results.json").write_text(json.dumps(results, indent=2))
    prov["run_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    prov["sha256"].update({"evaluate_leads_secondary.py": sha(Path(__file__).resolve()),
                           "config/stats.py": sha(ROOT / "config/stats.py")})
    import tensorflow as tf, keras
    prov["versions"] = {"tensorflow": tf.__version__, "keras": keras.__version__, "numpy": np.__version__}
    (tmp / "provenance.json").write_text(json.dumps(prov, indent=2))
    if out.exists():
        sys.exit(f"{out} appeared during the run - results left in {tmp}")
    tmp.rename(out)


# ------------------------------------------------------------------ part 1: second seeds
def load_run(d: Path, name: str):
    cfg = json.loads((d / "run_config.json").read_text())
    L = cfg.get("settings", {}).get("leads") or {}
    if L.get("channels") != ls.channels(name) or L.get("subset") != name:
        sys.exit(f"{d}: subset/channels do not match config/lead_subsets.py for {name}")
    hold, per = None, []
    for f in range(5):
        if not all((d / x).exists() for x in (f"fold{f}_complete.json", f"fold{f}_holdout_predictions.csv")):
            sys.exit(f"{d}: fold {f} incomplete")
        if json.loads((d / f"fold{f}_complete.json").read_text()).get("fingerprint") != cfg.get("fingerprint"):
            sys.exit(f"{d}: fold {f} fingerprint differs from run_config")
        h = pd.read_csv(d / f"fold{f}_holdout_predictions.csv")[["subject_id", "study_id", "y_true", "y_prob"]]
        h = h.rename(columns={"y_prob": f"p{f}"})
        n0 = len(h) if hold is None else len(hold)
        hold = h if hold is None else hold.merge(h, on=["subject_id", "study_id", "y_true"], how="inner", validate="1:1")
        assert len(hold) == n0, f"{d}: fold {f} holdout rows differ"
    hold["p_ens"] = hold[[f"p{f}" for f in range(5)]].mean(axis=1)
    hold = hold.sort_values("study_id").reset_index(drop=True)
    return cfg, (hold[hold.study_id.isin(reference().study_id)].reset_index(drop=True) if TEST else hold)


def part_seeds():
    out = outdir(SEED2 / "evaluation")
    if out.exists():
        sys.exit(f"{out} exists - run once; move aside deliberately to re-run")
    R = reference(); y = R.y_true.to_numpy()
    res = {"n": int(len(R)), "cases": int(y.sum()), "note": "descriptive; secondary; no p-values used", "subsets": {}}
    prov = {"sha256": {}, "fingerprints": {}}
    for name in SEED_SUBSETS:
        c1, h1 = load_run(SEED1 / f"leads_{name}", name)
        c2, h2 = load_run(SEED2 / f"leads_{name}", name)
        strip = lambda c: {**c, "settings": {k: v for k, v in c.get("settings", {}).items() if k != "seed"}}
        s1, s2 = strip(c1), strip(c2)
        diffcfg = {k for k in set(s1) | set(s2) if k not in ("run_id", "seed", "fingerprint", "started", "resumed")
                   and s1.get(k) != s2.get(k)}
        if diffcfg or c2.get("seed") != 20271116 or c2["settings"].get("seed") != 20271116 or c1.get("seed") == c2.get("seed"):
            sys.exit(f"{name}: run_config differs from leads1 beyond the seed: {sorted(diffcfg)}")
        for h in (h1, h2):
            assert (h.study_id.to_numpy() == R.study_id.to_numpy()).all(), f"{name}: holdout ECGs differ from rebuild1"
            assert (h.subject_id.to_numpy() == R.subject_id.to_numpy()).all() and (h.y_true.to_numpy() == y).all()
        p1, p2 = h1.p_ens.to_numpy(), h2.p_ens.to_numpy()
        per2 = [float(st.roc_auc_delong(y, h2[f"p{f}"].to_numpy())[0]) for f in range(5)]
        per1 = [float(st.roc_auc_delong(y, h1[f"p{f}"].to_numpy())[0]) for f in range(5)]
        res["subsets"][name] = {
            "seed1": {**auc(y, p1), "seed": c1["seed"], "per_fold_auc": per1,
                      "per_fold_auc_mean": float(np.mean(per1)), "per_fold_auc_range": [min(per1), max(per1)]},
            "seed2": {**auc(y, p2), "seed": c2["seed"], "per_fold_auc": per2,
                      "per_fold_auc_mean": float(np.mean(per2)), "per_fold_auc_range": [min(per2), max(per2)]},
            "seed2_minus_seed1": {**diff(y, p2, p1), "pearson_r": float(np.corrcoef(p1, p2)[0, 1])},
            "seed2_minus_12lead": diff(y, p2, R.p12.to_numpy()),
            "seed2_minus_lead1": diff(y, p2, R.p1.to_numpy()),
            "seed1_minus_12lead": diff(y, p1, R.p12.to_numpy()),
            "seed1_minus_lead1": diff(y, p1, R.p1.to_numpy()),
        }
        prov["fingerprints"][name] = {"seed1": c1["fingerprint"], "seed2": c2["fingerprint"]}
        for d in (SEED1, SEED2):
            for f in range(5):
                p = d / f"leads_{name}" / f"fold{f}_holdout_predictions.csv"
                prov["sha256"][str(p.relative_to(ROOT))] = sha(p)
    prov["sha256"]["runs/rebuild1/evaluation/holdout_predictions_ensemble.csv"] = sha(REF / "evaluation/holdout_predictions_ensemble.csv")
    finish(out, res, prov)
    if not TEST:
        print(json.dumps(res, indent=2))


# ------------------------------------------------------------------ part 2: lead occlusion
def part_occlusion():
    out = outdir(REF / "analyses" / "lead_occlusion")
    if out.exists():
        sys.exit(f"{out} exists - run once; move aside deliberately to re-run")
    import ecg_dataset as ds
    R = reference(); y = R.y_true.to_numpy()
    index = ds.build_index(ROOT / "data", which="12lead")
    H = ds.holdout_frame(index).sort_values("study_id").reset_index(drop=True)
    if TEST:
        H = H[H.study_id.isin(R.study_id)].reset_index(drop=True)
    assert (H.study_id.to_numpy() == R.study_id.to_numpy()).all(), "holdout index differs from rebuild1 evaluation"
    assert (H.cad_chd.to_numpy() == y).all(), "labels differ"
    log(f"loading {len(H)} cached 12-lead holdout arrays")
    with ThreadPoolExecutor(8) as tp:
        X = np.stack(list(tp.map(ds.load_array, H.npy.to_numpy())), axis=0)
    assert X.ndim == 3 and X.shape[2] == 12 and np.isfinite(X).all(), X.shape
    log(f"inputs {X.shape} {X.dtype}")
    leads = list(ep.EXPECT_LEADS)
    conds = ["clean"] + [f"zero_{l}" for l in leads]
    P = np.zeros((len(conds), 5, len(H)), np.float32)

    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    for f in range(5):
        m = tf.keras.models.load_model(REF / "12lead" / f"fold{f}.keras")
        P[0, f] = m.predict(X, batch_size=256, verbose=0).ravel()
        saved = pd.read_csv(REF / "12lead" / f"fold{f}_holdout_predictions.csv").set_index("study_id").loc[H.study_id, "y_prob"].to_numpy()
        d = float(np.abs(P[0, f] - saved).max())
        log(f"fold {f}: clean vs saved holdout predictions max diff {d:.2e}")
        if d > TOL:
            sys.exit(f"fold {f}: clean predictions do not reproduce saved predictions - stop")
        for i, l in enumerate(leads):
            col = X[:, :, i].copy(); X[:, :, i] = 0.0
            P[i + 1, f] = m.predict(X, batch_size=256, verbose=0).ravel()
            X[:, :, i] = col
        tf.keras.backend.clear_session(); del m
    assert np.isfinite(P).all()
    ens = P.astype(np.float64).mean(axis=1)
    dd = float(np.abs(ens[0] - R.p12.to_numpy()).max())
    log(f"clean ensemble vs rebuild1 p12 max diff {dd:.2e}")
    if dd > TOL:
        sys.exit("clean ensemble does not reproduce the rebuild1 12-lead ensemble - stop")
    res = {"n": int(len(H)), "cases": int(y.sum()), "note": "descriptive; secondary; attribution with known limits "
           "(zeroed inputs out of distribution; derived limb leads under-credited)",
           "clean": auc(y, ens[0]), "reproduce_max_diff_vs_saved_ensemble": dd, "leads": {}}
    for i, l in enumerate(leads):
        res["leads"][l] = {**auc(y, ens[i + 1]), "drop_clean_minus_occluded": diff(y, ens[0], ens[i + 1])}
    res["order_by_drop"] = sorted(leads, key=lambda l: -res["leads"][l]["drop_clean_minus_occluded"]["diff"])
    prov = {"sha256": {f"runs/rebuild1/12lead/fold{f}.keras": sha(REF / "12lead" / f"fold{f}.keras") for f in range(5)},
            "conditions": conds, "lead_order": leads,
            "cache_params": ep.check_cache_params(ROOT / "data" / ds.CACHE_SUBDIR), "holdout_ids_sha256": hashlib.sha256(H.study_id.to_numpy().tobytes()).hexdigest()}
    for f in range(5):
        q = REF / "12lead" / f"fold{f}_holdout_predictions.csv"; prov["sha256"][str(q.relative_to(ROOT))] = sha(q)
    for q in (REF / "evaluation/holdout_predictions_ensemble.csv", ROOT / "config/ecg_dataset.py", ROOT / "config/ecg_preprocess.py"):
        prov["sha256"][str(q.relative_to(ROOT))] = sha(q)
    finish(out, res, prov, npz={"predictions": dict(P=P, study_id=H.study_id.to_numpy(), conditions=np.array(conds))})
    if not TEST:
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["seeds", "occlusion"], required=True)
    ap.add_argument("--test", type=int, default=0)
    a = ap.parse_args()
    TEST = a.test
    if TEST and "CAIRED_TEST_OUT" not in os.environ:
        sys.exit("--test needs CAIRED_TEST_OUT (a scratch folder)")
    part_seeds() if a.part == "seeds" else part_occlusion()
