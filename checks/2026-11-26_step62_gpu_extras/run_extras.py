#!/usr/bin/env python3
"""
run_extras.py. Four post hoc, inference-only analyses added during the revision.

  python checks/2026-11-26_step62_gpu_extras/run_extras.py --part tta        # E1 holdout sign-flip TTA
  python checks/2026-11-26_step62_gpu_extras/run_extras.py --part augnoise   # E2 fold-0 validation, s2aug vs primary
  python checks/2026-11-26_step62_gpu_extras/run_extras.py --part retest     # E3 development, two ECGs within 24 h
  python checks/2026-11-26_step62_gpu_extras/run_extras.py --part altindex   # E4 holdout, alternative index ECG
  smoke: CUDA_VISIBLE_DEVICES="" ... --part X --limit 40 --out /some/scratch/dir

Frozen models, Platt maps and thresholds only. Nothing is fitted or chosen. Every part starts with an identity check
(saved inputs -> saved predictions, max |diff| <= 5e-3) and stops otherwise. Terminal output and results.json are
aggregates only. Patient-level scores go to predictions_patient_level_DO_NOT_SHARE.npz.
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parents[2])).resolve()
sys.path.insert(0, str(ROOT / "config"))
import ecg_preprocess as ep          # noqa: E402
import ecg_dataset as ds             # noqa: E402
import evaluation as ev              # noqa: E402
import stats as st                   # noqa: E402
import stress_test as stt            # noqa: E402

DATA = ROOT / "data"
RUN = ROOT / "runs" / "rebuild1"
RUN_AUG = ROOT / "runs" / "s2aug"
RAWECG = DATA / "raw/mimic-iv-ecg-diagnostic-electrocardiogram"
HOSP = DATA / "raw/mimic-iv-3.1/hosp"
NSTDB = DATA / "raw/nstdb"
CACHE_PRIMARY = DATA / ds.CACHE_SUBDIR
SPLITS = DATA / "splits/cad_chd_rebuilt/subject_split_assignments_cad_chd_rebuilt.csv"
DEFAULT_OUT = RUN / "analyses" / "gpu_extras"
NEW_CACHE = {"retest": DATA / "cache/gpu_extras_retest_dev_preproc_250hz_bp0p5_40_mv",
             "altindex": DATA / "cache/gpu_extras_altindex_holdout_preproc_250hz_bp0p5_40_mv"}
MODELS = ("12lead", "lead1")
NCH = {"12lead": 12, "lead1": 1}
IDENTITY_TOL = 5e-3
PREPROC_TOL = 1e-5
SEED = ev.SEED
N_BOOT = 2000
E2_CONDITIONS = ("clean", "em_6dB", "em_0dB", "bw_6dB", "bw_0dB", "ma_6dB", "ma_0dB", "polarity_inverted")
INPUT_FILES = []   # files read, hashed into provenance


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def stop(m):
    log("STOP: " + m)
    sys.exit(2)


def read_csv(path, **kw):
    INPUT_FILES.append(Path(path))
    return pd.read_csv(path, **kw)


def sha256(p, block=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while True:
            b = fh.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ output handling
class Output:
    """Writes into <base>/<part>.partial and renames to <base>/<part> on success. Refuses to overwrite."""

    def __init__(self, base, part):
        self.final = Path(base) / part
        self.tmp = Path(base) / f"{part}.partial"
        if self.final.exists() or self.tmp.exists():
            stop(f"{self.final} (or .partial) exists - move it aside deliberately to re-run")
        self.tmp.mkdir(parents=True)

    def finish(self, results, arrays, args, model_files):
        (self.tmp / "results.json").write_text(json.dumps(results, indent=2, default=_json_default))
        np.savez_compressed(self.tmp / "predictions_patient_level_DO_NOT_SHARE.npz", **arrays)
        code = {}
        for m in list(sys.modules.values()):
            f = getattr(m, "__file__", None)
            if f and f.endswith(".py") and Path(f).resolve().is_relative_to(ROOT) and not any(
                    x in Path(f).resolve().parts for x in (".venv", "site-packages")):
                code[str(Path(f).resolve().relative_to(ROOT))] = sha256(f)
        prov = {"finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "argv": sys.argv, "args": vars(args),
                "host": platform.node(), "python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
                "tensorflow": sys.modules["tensorflow"].__version__ if "tensorflow" in sys.modules else None,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "code_sha256": dict(sorted(code.items())),
                "model_sha256": {str(Path(p).relative_to(ROOT)): sha256(p) for p in sorted(set(model_files))},
                "input_sha256": {str(Path(p).resolve().relative_to(ROOT)) if Path(p).resolve().is_relative_to(ROOT) else str(p):
                                 sha256(p) for p in sorted(set(map(str, INPUT_FILES)))},
                "plan": "checks/2026-11-26_step62_gpu_extras/PLAN.md", "plan_sha256": sha256(Path(__file__).parent / "PLAN.md") if (Path(__file__).parent / "PLAN.md").exists() else None}
        (self.tmp / "provenance.json").write_text(json.dumps(prov, indent=2, default=_json_default))
        self.tmp.rename(self.final)
        log(f"written {self.final}")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


# ------------------------------------------------------------------------------------------------ frozen elements
def frozen():
    """Platt maps and Youden thresholds from the frozen evaluation. Re-derived from OOF and compared (stop if not)."""
    INPUT_FILES.append(RUN / "evaluation/results.json")
    E = json.loads((RUN / "evaluation/results.json").read_text())
    maps = {w: {int(f): np.asarray(b, float) for f, b in E["platt_maps"][w].items()} for w in MODELS}
    thr = {w: [float(r["threshold"]) for r in E["D_operating"][w]["youden"]["holdout_per_fold"]] for w in MODELS}
    for w in MODELS:
        oof, _ = fold_preds(w)
        m2 = ev.fit_platt_maps(oof)
        rec = ev.platt_oof(oof, maps[w])
        for f in range(5):
            if not np.allclose(m2[f], maps[w][f], rtol=0, atol=1e-6):
                stop(f"{w} fold {f}: Platt map does not reproduce from OOF")
            msk = (oof.fold == f).to_numpy()
            t = ev.youden_threshold(oof.y_true.to_numpy()[msk], rec[msk])
            if abs(t - thr[w][f]) > 1e-9:
                stop(f"{w} fold {f}: Youden threshold does not reproduce from OOF")
    log("frozen Platt maps and Youden thresholds reproduce from the saved OOF predictions")
    return maps, thr


def fold_preds(w, run=RUN):
    """ev.load_fold_predictions, recording the files read for provenance."""
    for f in range(5):
        INPUT_FILES.extend([Path(run) / w / f"fold{f}_val_predictions.csv", Path(run) / w / f"fold{f}_holdout_predictions.csv"])
    return ev.load_fold_predictions(run, w)


def recal_logit(beta, p):
    return ev.lp_logistic(beta, ev._logit(p))


def recal_prob(beta, p):
    return ev._sigmoid(recal_logit(beta, p))


def split_table():
    return read_csv(SPLITS)


# ------------------------------------------------------------------------------------------------ TF and scoring
_TF = None


def tf_setup():
    global _TF
    if _TF is None:
        import tensorflow as tf
        for g in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(g, True)
        log(f"tensorflow {tf.__version__}; GPUs visible: {len(tf.config.list_physical_devices('GPU'))}")
        _TF = tf
    return _TF


def load_models(run_dir, which, folds):
    tf = tf_setup()
    return {f: tf.keras.models.load_model(Path(run_dir) / which / f"fold{f}.keras") for f in folds}


def free_models(models):
    tf = tf_setup()
    models.clear()
    tf.keras.backend.clear_session()


def _load(path, n_ch):
    a = np.load(path).astype(np.float32)
    if a.shape != (ep.FS_OUT * ep.SECONDS, n_ch):
        raise ValueError(f"unexpected cached array shape {a.shape}")
    return a


def iter_chunks(src, n_ch, chunk):
    """src: list of .npy paths or an array (n, 2500, C). Yields (start, X)."""
    from concurrent.futures import ThreadPoolExecutor
    n = len(src)
    if isinstance(src, np.ndarray):
        for i in range(0, n, chunk):
            yield i, np.ascontiguousarray(src[i:i + chunk], dtype=np.float32)
        return
    with ThreadPoolExecutor(8) as pool:
        for i in range(0, n, chunk):
            yield i, np.stack(list(pool.map(lambda p: _load(p, n_ch), src[i:i + chunk])))


def predict_many(models, src, n_ch, transforms=None, chunk=4096, batch_size=256):
    """Score every model in `models` {key: model} on every transform {name: fn or None}. Inputs are read once per chunk.
    Returns {(key, name): (n,) float64}."""
    transforms = transforms or {"x": None}
    out = {(k, t): np.empty(len(src)) for k in models for t in transforms}
    for i, X in iter_chunks(src, n_ch, chunk):
        for t, fn in transforms.items():
            Xt = X if fn is None else fn(X)
            for k, m in models.items():
                out[(k, t)][i:i + len(X)] = m.predict(Xt, batch_size=batch_size, verbose=0).ravel()
    return out


def identity(pred, saved, label):
    pred = np.asarray(pred, float); saved = np.asarray(saved, float)
    d = float(np.abs(pred - saved).max()) if len(pred) else float("nan")
    r = float(np.corrcoef(pred, saved)[0, 1]) if len(pred) > 2 else float("nan")
    log(f"identity {label}: n {len(pred)}, max |diff| {d:.2e}, r {r:.8f}")
    if not d <= IDENTITY_TOL:
        stop(f"identity check failed for {label} (max |diff| {d:.2e} > {IDENTITY_TOL})")
    return {"n": int(len(pred)), "max_abs_diff": d, "r": r}


def preproc_reproduction(study_ids, paths_by_study, cache_root, label, n=10):
    """Re-preprocess up to n records from raw with the frozen pipeline and compare with the cache."""
    worst = 0.0; k = 0
    for s in list(study_ids)[:n]:
        r = ep.preprocess_record(RAWECG / paths_by_study[s])
        if not r.get("cacheable"):
            stop(f"{label}: a cached record is not cacheable when re-preprocessed")
        for w in MODELS:
            c = np.load(ds.cache_path(cache_root, w, s))
            worst = max(worst, float(np.abs(c - (r["x12"] if w == "12lead" else r["lead1"])).max()))
        k += 1
    log(f"preprocessing reproduction ({label}): {k} records, max |diff| vs cache {worst:.2e}")
    if worst > PREPROC_TOL:
        stop(f"{label}: frozen preprocessing does not reproduce the cached inputs")
    return {"n": k, "max_abs_diff": worst}


MARKER = {
    "retest": "Step 62 E3 (retest) cache: earlier ECGs (<= 24 h before the index ECG) of DEVELOPMENT patients, frozen "
              "preprocessing. Evaluation only. DO NOT USE FOR TRAINING.\n",
    "altindex": "Step 62 E4 (altindex) cache: one alternative (earliest non-index adult) ECG per HOLDOUT patient, read under "
                "checks/2026-11-26_step62_gpu_extras/EXCEPTION.md. Evaluation only, Supplementary Table S1. DO NOT USE FOR "
                "TRAINING, tuning, threshold or model selection, or any other analysis.\n"}


def preprocess_new(rows, cache_dir, workers, marker=None):
    """rows: DataFrame subject_id, study_id, path. Preprocess into cache_dir (new folder, same params) with
    ecg_preprocess.process_one. Returns a manifest with ok/reason (frozen QC)."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    cache_dir = Path(cache_dir)
    if cache_dir.resolve() == CACHE_PRIMARY.resolve():
        stop("refusing to write into the primary cache")
    ep.check_cache_params(cache_dir, create=True)
    if marker and not (cache_dir / "DO_NOT_USE_FOR_TRAINING.txt").exists():
        (cache_dir / "DO_NOT_USE_FOR_TRAINING.txt").write_text(MARKER[marker])
    tasks = [(str(RAWECG), r.path, int(r.study_id), str(cache_dir), ep.ZSCORE) for r in rows.itertuples(index=False)]
    log(f"preprocessing {len(tasks)} ECGs into {cache_dir} with {workers} workers")
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            recs = list(ex.map(ep.process_one, tasks, chunksize=16))
    else:
        recs = [ep.process_one(t) for t in tasks]
    man = pd.DataFrame(recs)
    man = rows[["subject_id", "study_id"]].merge(man, on="study_id", how="left", validate="1:1")
    man = ep.apply_qc(man)
    log(f"preprocessing status {man.status.value_counts().to_dict()}; QC {man.reason.value_counts().to_dict()}")
    return man


# ------------------------------------------------------------------------------------------------ statistics
def has_both(y):
    y = np.asarray(y)
    return len(y) > 1 and 0 < y.sum() < len(y)


def auc(y, p):
    return ev.auc_block(np.asarray(y).astype(int), p, with_ap=False) if has_both(y) else None


def delong(y, a, b):
    return st.delong_test(np.asarray(y).astype(int), a, b) if has_both(y) else None


def delong_contrast(y, scores, weights):
    """AUC contrast sum_j w_j AUC(score_j) with SE/95% CI from the joint DeLong covariance (same patients)."""
    if not has_both(y):
        return None
    from scipy import stats as sps
    preds, m = st._prep(np.asarray(y).astype(int), *scores)
    aucs, cov = st._fast_delong(preds, m)
    w = np.asarray(weights, float)
    est = float(w @ aucs); var = float(w @ cov @ w); se = float(np.sqrt(var)) if var > 0 else 0.0
    z = sps.norm.ppf(0.975)
    return {"diff": est, "se": se, "diff_lo": est - z * se, "diff_hi": est + z * se,
            "p": float(2 * sps.norm.sf(abs(est / se))) if se > 0 else float("nan")}


def icc_2_1(X):
    """ICC(2,1), two-way random effects, absolute agreement, single measurement (Shrout & Fleiss 1979).
    X: (n subjects, k occasions)."""
    X = np.asarray(X, float); n, k = X.shape
    g = X.mean(); r = X.mean(1); c = X.mean(0)
    ssr = k * ((r - g) ** 2).sum(); ssc = n * ((c - g) ** 2).sum(); sst = ((X - g) ** 2).sum()
    sse = sst - ssr - ssc
    msr = ssr / (n - 1); msc = ssc / (k - 1); mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def icc_selftest():
    # Shrout & Fleiss (1979) Table 2: 6 targets x 4 judges, ICC(2,1) = 0.29
    sf = np.array([[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]], float)
    v = icc_2_1(sf)
    if abs(v - 0.29) > 0.005:
        stop(f"ICC(2,1) self-test failed ({v:.4f} vs 0.29)")
    rng = np.random.default_rng(0); s = rng.normal(size=(20000, 1)); x = s + rng.normal(size=(20000, 2))
    v2 = icc_2_1(x)
    if abs(v2 - 0.5) > 0.02:
        stop(f"ICC(2,1) synthetic self-test failed ({v2:.4f} vs 0.5)")
    return {"shrout_fleiss_table2": v, "synthetic_expected_0p5": v2}


def icc_boot(X, n_boot=N_BOOT, seed=SEED):
    X = np.asarray(X, float); n = len(X)
    pt = icc_2_1(X)
    if n < 3:
        return {"icc": pt, "lo": None, "hi": None}
    rng = np.random.default_rng(seed)
    vals = np.array([icc_2_1(X[rng.integers(0, n, n)]) for _ in range(n_boot)])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return {"icc": pt, "lo": float(lo), "hi": float(hi), "n_boot": n_boot}


def koo_li(v):
    return None if v is None or not np.isfinite(v) else ("poor" if v < 0.5 else "moderate" if v < 0.75 else
                                                          "good" if v <= 0.9 else "excellent")


def summ(x):
    x = np.asarray(x, float)
    if not len(x):
        return None
    q = np.percentile(x, [25, 50, 75, 90])
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else None,
            "p25": float(q[0]), "median": float(q[1]), "p75": float(q[2]), "p90": float(q[3])}


# ================================================================================================ E1 tta
NEG = {"x": None, "neg": lambda X: -X}


def tta_reading(d):
    """Three-way reading of TTA minus primary (point estimate)."""
    if d is None:
        return None
    return "no material change" if abs(d["diff"]) < 0.005 else ("cost" if d["diff"] <= -0.005 else "gain")


def part_tta(a, out):
    maps, thr = frozen()
    sp = split_table()
    H = read_csv(RUN / "evaluation/holdout_predictions_ensemble.csv").sort_values("subject_id").reset_index(drop=True)
    if not H.subject_id.isin(set(sp.loc[sp.split == "test", "subject_id"])).all():
        stop("holdout file contains non-holdout patients")
    if a.limit:
        H = H.head(a.limit).reset_index(drop=True)
    y = H.y_true.to_numpy().astype(int)
    R = {"part": "E1 tta", "population": "holdout, QC-passing, index ECG; plus development OOF (each patient scored by its "
                                         "validation-fold model, pooled)",
         "n": int(len(H)), "cases": int(y.sum()),
         "definition": "p_f = mean(f(x), f(-x)) per fold model; holdout ensemble = mean over 5 folds",
         "reading_rule": "Fixed before the run: d = AUC_TTA - AUC_primary (point estimate): |d| < 0.005 no material change; "
                         "d <= -0.005 cost; d >= 0.005 gain. TTA would only ever be adopted on the DEVELOPMENT (OOF) "
                         "result, never on the holdout result.",
         "limit": a.limit, "identity": {}, "models": {}}
    arrays = {"subject_id": H.subject_id.to_numpy(), "study_id": H.study_id.to_numpy(), "y_true": y}
    model_files = []
    for w in MODELS:
        oof, hold = fold_preds(w)
        hh = hold.set_index("subject_id").loc[H.subject_id]
        if not (hh.study_id.to_numpy() == H.study_id.to_numpy()).all():
            stop("holdout study_ids disagree between files")
        paths = [ds.cache_path(CACHE_PRIMARY, w, s) for s in H.study_id]
        models = load_models(RUN, w, range(5)); model_files += [RUN / w / f"fold{f}.keras" for f in range(5)]
        pr = predict_many(models, paths, NCH[w], NEG)              # holdout cache read once (x and -x)
        R["identity"][w] = {f: identity(pr[(f, "x")], hh[f"p{f}"], f"{w} fold {f} holdout") for f in range(5)}
        F = np.stack([pr[(f, "x")] for f in range(5)]); N = np.stack([pr[(f, "neg")] for f in range(5)])
        prim = H["p12" if w == "12lead" else "p1"].to_numpy()
        identity(F.mean(0), prim, f"{w} ensemble vs saved ensemble")
        # development OOF: each patient scored by its validation-fold model
        O = oof.sort_values(["fold", "subject_id"]).reset_index(drop=True)
        if a.limit:
            O = O.groupby("fold", group_keys=False).head(max(2, a.limit // 5)).reset_index(drop=True)
        if set(O.subject_id) & set(sp.loc[sp.split == "test", "subject_id"]):
            stop("holdout patient in the OOF set")
        oF = np.empty(len(O)); oN = np.empty(len(O)); R["identity"].setdefault(f"{w}_oof", {})
        for f in range(5):
            m = (O.fold == f).to_numpy()
            po = predict_many({f: models[f]}, [ds.cache_path(CACHE_PRIMARY, w, s) for s in O.study_id[m]], NCH[w], NEG)
            R["identity"][f"{w}_oof"][f] = identity(po[(f, "x")], O.y_prob[m], f"{w} fold {f} OOF validation")
            oF[m] = po[(f, "x")]; oN[m] = po[(f, "neg")]
        free_models(models)
        yo = O.y_true.to_numpy().astype(int); oT = (oF + oN) / 2
        d_dev = delong(yo, oT, O.y_prob.to_numpy())
        T = (F + N) / 2
        ens_t = T.mean(0)
        dlt = delong(y, ens_t, prim)
        per_p = [auc(y, F[f]) for f in range(5)]; per_t = [auc(y, T[f]) for f in range(5)]
        recl = []
        for f in range(5):
            c0 = recal_prob(maps[w][f], F[f]) >= thr[w][f]; c1 = recal_prob(maps[w][f], T[f]) >= thr[w][f]
            recl.append((float((c0 != c1).mean()), float(c1[y == 1].mean()) if y.sum() else None,
                         float(1 - c1[y == 0].mean()) if (y == 0).sum() else None,
                         float(c0[y == 1].mean()) if y.sum() else None, float(1 - c0[y == 0].mean()) if (y == 0).sum() else None))
        M = {"development_oof": {"n": int(len(O)), "cases": int(yo.sum()), "auc_primary_pooled": auc(yo, O.y_prob),
                                 "auc_tta_pooled": auc(yo, oT), "delta_tta_minus_primary": d_dev,
                                 "reading": tta_reading(d_dev)},
             "clean_primary": auc(y, prim), "clean_tta": auc(y, ens_t), "delta_tta_minus_primary": dlt,
             "reading": tta_reading(dlt),
             "per_fold_auc_primary": [b["auc"] if b else None for b in per_p],
             "per_fold_auc_tta": [b["auc"] if b else None for b in per_t],
             "mean_pred_primary": float(prim.mean()), "mean_pred_tta": float(ens_t.mean()),
             "mean_abs_diff_tta_vs_primary": float(np.abs(ens_t - prim).mean()),
             "youden_per_fold_descriptive": {
                 "caveat": "frozen Platt maps/thresholds were fitted without TTA",
                 "reclassified_share_mean": float(np.mean([r[0] for r in recl])),
                 "sens_tta_mean": _mean([r[1] for r in recl]), "spec_tta_mean": _mean([r[2] for r in recl]),
                 "sens_primary_mean": _mean([r[3] for r in recl]), "spec_primary_mean": _mean([r[4] for r in recl])}}
        if w == "lead1":
            rev_p = N.mean(0); rev_t = ((N + F) / 2).mean(0)
            S = read_csv(RUN / "analyses/stress_test/predictions.csv", usecols=["subject_id", "p_polarity_inverted"])
            S = S.set_index("subject_id").loc[H.subject_id]
            R["identity"]["lead1_reversed_vs_stress_test"] = identity(rev_p, S.p_polarity_inverted,
                                                                      "lead1 ensemble f(-x) vs stress-test polarity_inverted")
            M["reversed"] = {"note": "TTA(-x) equals TTA(x) by construction (reported once, as clean_tta); the informative "
                                     "contrast is TTA(-x) minus primary(-x)",
                             "primary_reversed": auc(y, rev_p),
                             "delta_tta_minus_primary_reversed": delong(y, rev_t, rev_p),
                             "max_abs_diff_tta_reversed_vs_tta_clean": float(np.abs(rev_t - ens_t).max())}
        R["models"][w] = M
        arrays[f"{w}_f_x"] = F.astype(np.float32); arrays[f"{w}_f_negx"] = N.astype(np.float32)
        arrays[f"{w}_oof_subject_id"] = O.subject_id.to_numpy()
        arrays[f"{w}_oof_f_x"] = oF.astype(np.float32); arrays[f"{w}_oof_f_negx"] = oN.astype(np.float32)
        log(f"{w}: TTA scored (holdout {len(H)}, development {len(O)}); results in results.json only")
    out.finish(R, arrays, a, model_files)


def _mean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


# ================================================================================================ E2 augnoise
_G = {}


def _e2_init(nstdb_dir):
    _G["noise"] = stt.load_noise(nstdb_dir)
    _G["specs"] = {n: s for n, s in stt.conditions() if n in E2_CONDITIONS}


def _e2_build(task):
    """As run_stress_test._build_one, restricted to E2_CONDITIONS."""
    study_id, path = task
    import wfdb
    rec = wfdb.rdrecord(str(RAWECG / path))
    if rec.fs != stt.FS_RAW or rec.p_signal.shape[0] != stt.N_RAW:
        raise ValueError("unexpected record format")
    names = list(rec.sig_name)
    lead_i = rec.p_signal[:, names.index("I")]; avf = rec.p_signal[:, names.index("aVF")]
    if not (np.isfinite(lead_i).all() and np.isfinite(avf).all()):
        raise ValueError("non-finite raw Lead I/aVF for a QC-passing record")
    out = {}
    for name in E2_CONDITIONS:
        x = stt.degrade(lead_i, avf, _G["specs"][name], _G["noise"], study_id, ep._bandpass)
        out[name] = ep._finish(ep._bandpass(x[:, None], stt.FS_RAW), stt.FS_RAW, zscore=False)[:, 0]
    return out


def e2_equivalence(rl, n=5):
    """Stop rule. The E2 builder must reproduce the saved stress-test inputs (all 8 conditions) for the
    first n stress-test patients (holdout index ECGs, which the stress test already used)."""
    st_dir = RUN / "analyses/stress_test"
    ids = read_csv(st_dir / "ids.csv").head(n)
    _e2_init(str(NSTDB)); worst = 0.0
    arrs = {c: np.load(st_dir / "inputs" / f"{c}.npy", mmap_mode="r") for c in E2_CONDITIONS}
    for i, s_ in enumerate(ids.study_id):
        b = _e2_build((int(s_), rl[s_]))
        for c in E2_CONDITIONS:
            worst = max(worst, float(np.abs(np.asarray(arrs[c][i, :, 0]) - b[c]).max()))
    log(f"E2 degradation equivalence vs stress-test inputs: {len(ids)} ECGs x {len(E2_CONDITIONS)} conditions, max |diff| {worst:.2e}")
    if worst > 1e-6:
        stop("E2 degradation does not reproduce the stress-test inputs")
    return {"n": int(len(ids)), "max_abs_diff": worst}


def part_augnoise(a, out):
    specs = dict(stt.conditions())
    if not all(c in specs for c in E2_CONDITIONS):
        stop("an E2 condition is not in stress_test.conditions()")
    sp = split_table()
    V = read_csv(RUN / "lead1/fold0_val_predictions.csv").sort_values("subject_id").reset_index(drop=True)
    VA = read_csv(RUN_AUG / "lead1/fold0_val_predictions.csv").set_index("subject_id")
    chk = V.merge(sp, on="subject_id", validate="1:1")
    if not ((chk.split == "trainval") & (chk.cv_fold == 0)).all():
        stop("fold-0 validation set contains patients outside development fold 0")
    if set(VA.index) != set(V.subject_id):
        stop("primary and s2aug fold-0 validation sets differ")
    if a.limit:
        V = V.head(a.limit).reset_index(drop=True)
    VA = VA.loc[V.subject_id]
    if not (VA.study_id.to_numpy() == V.study_id.to_numpy()).all():
        stop("study_ids differ between primary and s2aug validation files")
    y = V.y_true.to_numpy().astype(int)
    paths = [ds.cache_path(CACHE_PRIMARY, "lead1", s) for s in V.study_id]
    model_files = [RUN / "lead1/fold0.keras", RUN_AUG / "lead1/fold0.keras"]
    tf_setup()
    models = {"primary": load_models(RUN, "lead1", [0])[0], "aug": load_models(RUN_AUG, "lead1", [0])[0]}
    pc = predict_many(models, paths, 1)
    R = {"part": "E2 augnoise", "population": "development fold-0 validation patients, index ECG, Lead I",
         "n": int(len(V)), "cases": int(y.sum()), "limit": a.limit, "conditions": list(E2_CONDITIONS),
         "reading_rule": "Fixed before the run: mitigates if the difference in degradation (extra AUC loss of the primary model "
                         "minus that of the augmented model, = [AUC_aug(c)-AUC_aug(clean)] - [AUC_prim(c)-AUC_prim(clean)]) "
                         ">= 0.01 with its joint-DeLong 95% CI excluding zero; the clean gap is reported alongside",
         "scope_note": "Lead I only (stress-test degradation code is single-lead)",
         "caveats": ["single training run per model: CIs ignore training variability",
                     "fold-0 validation was also the S2 selection set and the early-stopping set of both models",
                     "training wander (0.05-0.5 Hz) was added after the 0.5-40 Hz filter, so NSTDB baseline wander is only "
                     "partly in-distribution; electrode motion, muscle artefact and polarity inversion are not covered "
                     "by the training augmentation",
                     "E2 AUCs are compared only within E2 (development fold-0 population, single models)"],
         "identity": {"primary_fold0": identity(pc[("primary", "x")], V.y_prob, "lead1 primary fold 0 validation"),
                      "s2aug_fold0": identity(pc[("aug", "x")], VA.y_prob, "lead1 s2aug fold 0 validation")}}
    # build degraded inputs (CPU) exactly as the stress test
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    rl = read_csv(RAWECG / "record_list.csv", usecols=["study_id", "path"]).set_index("study_id").path
    R["identity"]["degradation_equivalence_vs_stress_test"] = e2_equivalence(rl)
    tasks = [(int(s), rl[s]) for s in V.study_id]
    X = {c: np.empty((len(V), 2500, 1), np.float32) for c in E2_CONDITIONS}
    log(f"building {len(E2_CONDITIONS)} conditions for {len(V)} ECGs with {a.workers} workers")
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn"),
                             initializer=_e2_init, initargs=(str(NSTDB),)) as ex:
        for i, res in enumerate(ex.map(_e2_build, tasks, chunksize=16)):
            for c in E2_CONDITIONS:
                X[c][i, :, 0] = res[c]
    for f in ("bw.dat", "em.dat", "ma.dat"):
        INPUT_FILES.append(NSTDB / f)
    cached = np.stack([np.load(p) for p in paths])
    d = float(np.abs(cached - X["clean"]).max())
    log(f"rebuilt clean Lead I vs cached input: max |diff| {d:.2e}")
    if d > PREPROC_TOL:
        stop("rebuilt clean Lead I does not match the cached model input")
    R["identity"]["clean_rebuild_vs_cache_max_abs_diff"] = d
    P = {c: predict_many(models, X[c], 1) for c in E2_CONDITIONS}
    free_models(models)
    pr = {c: P[c][("primary", "x")] for c in E2_CONDITIONS}; au = {c: P[c][("aug", "x")] for c in E2_CONDITIONS}
    R["clean_gap_aug_minus_primary"] = delong(y, au["clean"], pr["clean"])
    R["conditions_results"] = {}
    for c in E2_CONDITIONS:
        dd = delong(y, au[c], pr[c])
        did = delong_contrast(y, [au[c], au["clean"], pr[c], pr["clean"]], [1, -1, -1, 1])
        R["conditions_results"][c] = {
            "difference_in_degradation": did,
            "mitigates": None if did is None or c == "clean" else bool(did["diff"] >= 0.01 and did["diff_lo"] > 0),
            "auc_primary": auc(y, pr[c]), "auc_aug": auc(y, au[c]), "delta_aug_minus_primary": dd,
            "clean_gap_aug_minus_primary": None if R["clean_gap_aug_minus_primary"] is None else R["clean_gap_aug_minus_primary"]["diff"],
            "primary_vs_own_clean": delong(y, pr[c], pr["clean"]), "aug_vs_own_clean": delong(y, au[c], au["clean"]),
            "mean_pred_primary": float(pr[c].mean()), "mean_pred_aug": float(au[c].mean())}
    arrays = {"subject_id": V.subject_id.to_numpy(), "study_id": V.study_id.to_numpy(), "y_true": y,
              **{f"primary_{c}": pr[c].astype(np.float32) for c in E2_CONDITIONS},
              **{f"aug_{c}": au[c].astype(np.float32) for c in E2_CONDITIONS}}
    out.finish(R, arrays, a, model_files)


# ================================================================================================ E3 retest
def part_retest(a, out):
    maps, thr = frozen()
    R = {"part": "E3 retest", "icc_selftest": icc_selftest(), "limit": a.limit,
         "population": "development patients; index ECG plus the closest other adult ECG 0-24 h before it",
         "reading_rule": "lead with within-patient SD and class-change share; ICC categories after Koo and Li 2016 "
                         "from the point estimate (secondary)"}
    sp = split_table(); test = set(sp.loc[sp.split == "test", "subject_id"])
    L = read_csv(DATA / "metadata/allecg_trainval_ecgs.csv", parse_dates=["ecg_time"])
    if set(L.subject_id) & test:
        stop("all-ECG list contains holdout patients")
    oof = {w: fold_preds(w)[0].set_index("subject_id") for w in MODELS}
    if set(oof["12lead"].index) != set(oof["lead1"].index):
        stop("12-lead and Lead I OOF sets differ")
    idx = L[L.is_index].set_index("subject_id")
    dev = idx.loc[idx.index.isin(oof["12lead"].index)]
    if not (dev.study_id.to_numpy() == oof["12lead"].loc[dev.index, "study_id"].to_numpy()).all():
        stop("index study_ids in the all-ECG list disagree with the OOF predictions")
    oth = L[~L.is_index].merge(dev[["study_id", "ecg_time"]].rename(columns={"study_id": "index_study", "ecg_time": "index_time"}),
                               left_on="subject_id", right_index=True)
    oth["gap_h"] = (oth.index_time - oth.ecg_time).dt.total_seconds() / 3600
    oth = oth[(oth.gap_h >= 0) & (oth.gap_h <= 24) & (oth.study_id != oth.index_study) & (oth.age_at_ecg >= 18)]
    pri = oth.sort_values(["subject_id", "ecg_time", "study_id"], kind="mergesort").groupby("subject_id").tail(1)
    pri = pri.sort_values("subject_id").reset_index(drop=True)
    R["n_dev_analysed"] = int(len(dev)); R["n_with_prior_within_24h"] = int(len(pri))
    if a.limit:
        pri = pri.head(a.limit).reset_index(drop=True)
    if set(pri.subject_id) & test:
        stop("holdout patient in the retest set")
    pri["fold"] = oof["12lead"].loc[pri.subject_id, "fold"].to_numpy()
    chk = pri[["subject_id", "fold"]].merge(sp[["subject_id", "split", "cv_fold"]], on="subject_id", how="left", validate="1:1")
    if not ((chk.split == "trainval") & (chk.cv_fold == chk.fold)).all():
        stop("fold assignment disagrees with the splits file")
    # ---- identity check first: each fold model on its validation patients' index ECGs
    model_files = []; scores_idx = {}
    tf_setup()
    for w in MODELS:
        models = load_models(RUN, w, range(5)); model_files += [RUN / w / f"fold{f}.keras" for f in range(5)]
        s = np.empty(len(pri)); R.setdefault("identity", {})[w] = {}
        for f in range(5):
            m = (pri.fold == f).to_numpy()
            if not m.any():
                continue
            p = predict_many({f: models[f]}, [ds.cache_path(CACHE_PRIMARY, w, x) for x in pri.index_study[m]], NCH[w])[(f, "x")]
            R["identity"][w][f] = identity(p, oof[w].loc[pri.subject_id[m], "y_prob"], f"{w} fold {f} validation index ECG")
            s[m] = p
        scores_idx[w] = s
        free_models(models)
    # ---- earlier ECG: from the S1 all-ECG cache if present there, else preprocess into a new folder
    rl = read_csv(RAWECG / "record_list.csv", usecols=["study_id", "path"]).set_index("study_id").path
    man = read_csv(DATA / ds.ALLECG_MANIFEST_REL)
    if set(man.cache_params_sha.dropna().astype(str)) != {ep.cache_params_sha()}:
        stop("all-ECG manifest built with other preprocessing parameters")
    man = ep.apply_qc(man).set_index("study_id")
    in_man = pri.study_id.isin(man.index) & pri.study_id.map(man.status).isin(["processed", "cached"]).fillna(False)
    q = pd.DataFrame({"study_id": pri.study_id, "ok": False, "reason": "", "src": ""})
    q.loc[in_man, "ok"] = pri.loc[in_man, "study_id"].map(man.ok).astype(bool).to_numpy()
    q.loc[in_man, "reason"] = pri.loc[in_man, "study_id"].map(man.reason).to_numpy()
    q.loc[in_man, "src"] = "primary"
    if in_man.any():
        okp = pri.study_id[in_man & q.ok.astype(bool)]
        if not all(ds.cache_path(CACHE_PRIMARY, "lead1", s).exists() and ds.cache_path(CACHE_PRIMARY, "12lead", s).exists() for s in okp):
            stop("QC-passing ECG of the all-ECG manifest missing from the primary cache")
        R["preproc_reproduction_cached_prior"] = preproc_reproduction(okp, rl, CACHE_PRIMARY, "cached earlier ECGs")
    new_cache = Path(a.cache_root) if a.cache_root else (out.tmp / "cache" if a.limit else NEW_CACHE["retest"])
    if (~in_man).any():
        rows = pri.loc[~in_man, ["subject_id", "study_id"]].assign(path=lambda d: d.study_id.map(rl))
        mn = preprocess_new(rows, new_cache, a.workers, marker="retest").set_index("study_id")
        q.loc[~in_man, "ok"] = pri.loc[~in_man, "study_id"].map(mn.ok).astype(bool).to_numpy()
        q.loc[~in_man, "reason"] = pri.loc[~in_man, "study_id"].map(mn.reason).to_numpy()
        q.loc[~in_man, "src"] = "new"
    q["ok"] = q.ok.astype(bool)
    R["prior_source_counts"] = q.src.value_counts().to_dict()
    R["excluded_prior_qc"] = q.loc[~q.ok, "reason"].value_counts().to_dict()
    keep = q.ok.to_numpy()
    pri = pri[keep].reset_index(drop=True); q = q[keep].reset_index(drop=True)
    scores_idx = {w: v[keep] for w, v in scores_idx.items()}
    croot = {"primary": CACHE_PRIMARY, "new": new_cache}
    # byte-identical pairs (12-lead arrays, max |diff| < 1e-6) are the same recording -> excluded
    dup = max_abs_diff_pairs([ds.cache_path(CACHE_PRIMARY, "12lead", x) for x in pri.index_study],
                             [ds.cache_path(croot[src], "12lead", x) for src, x in zip(q.src, pri.study_id)]) < 1e-6
    R["excluded_duplicate_recording"] = int(dup.sum())
    pri = pri[~dup].reset_index(drop=True); q = q[~dup].reset_index(drop=True)
    scores_idx = {w: v[~dup] for w, v in scores_idx.items()}
    scores_pri = {}
    for w in MODELS:
        models = load_models(RUN, w, range(5)); s = np.empty(len(pri))
        for f in range(5):
            m = (pri.fold == f).to_numpy()
            if m.any():
                ps = [ds.cache_path(croot[src], w, x) for src, x in zip(q.src[m], pri.study_id[m])]
                s[m] = predict_many({f: models[f]}, ps, NCH[w])[(f, "x")]
        scores_pri[w] = s
        free_models(models)
    # ---- metrics (within-patient SD and class change first, then gap strata, Bland-Altman, per-fold ICC)
    y = oof["12lead"].loc[pri.subject_id, "y_true"].to_numpy().astype(int)
    fold = pri.fold.to_numpy(); gap = pri.gap_h.to_numpy()
    strata = {"overall": np.ones(len(pri), bool), "same_minute": gap == 0,
              "gt0_to_1h": (gap > 0) & (gap <= 1), "gt1_to_24h": (gap > 1) & (gap <= 24)}
    R.update({"n": int(len(pri)), "cases": int(y.sum()), "n_per_fold": {int(f): int((fold == f).sum()) for f in range(5)},
              "gap_hours": summ(gap), "n_same_minute": int((gap == 0).sum()),
              "n_per_gap_stratum": {k: int(m.sum()) for k, m in strata.items()},
              "caveats": ["agreement at longer gaps is short-interval agreement within an acute episode, not stable-state "
                          "test-retest reliability",
                          "index ECGs were the early-stopping validation set of their fold model, so the prior-minus-index "
                          "AUC difference is biased against the earlier ECG",
                          "patients with two ECGs within 24 h are a selected (largely acute) subgroup"],
              "models": {}})
    arrays = {"subject_id": pri.subject_id.to_numpy(), "index_study_id": pri.index_study.to_numpy(),
              "prior_study_id": pri.study_id.to_numpy(), "fold": fold, "y_true": y, "gap_h": gap}
    for w in MODELS:
        zi = np.empty(len(pri)); zp = np.empty(len(pri)); ci = np.empty(len(pri), bool); cp = np.empty(len(pri), bool)
        for f in range(5):
            m = fold == f
            zi[m] = recal_logit(maps[w][f], scores_idx[w][m]); zp[m] = recal_logit(maps[w][f], scores_pri[w][m])
            ci[m] = ev._sigmoid(zi[m]) >= thr[w][f]; cp[m] = ev._sigmoid(zp[m]) >= thr[w][f]
        pi, pp = ev._sigmoid(zi), ev._sigmoid(zp)
        li, lp = ev._logit(scores_idx[w]), ev._logit(scores_pri[w])
        M = {"by_gap_stratum": {k: agreement(zi[m], zp[m], ci[m], cp[m]) for k, m in strata.items()}}
        ov = M["by_gap_stratum"]["overall"]
        pf = [icc_2_1(np.column_stack([zi[fold == f], zp[fold == f]])) for f in range(5) if (fold == f).sum() > 2]
        M.update({
            "icc21_recal_logit_per_fold": {"mean": _mean(pf), "min": min(pf) if pf else None, "max": max(pf) if pf else None,
                                           "values": pf},
            "icc21_raw_logit": icc_boot(np.column_stack([li, lp])) if len(pri) > 2 else None,
            "within_patient_sd_raw_logit": float(np.sqrt(((li - lp) ** 2).sum() / (2 * len(pri)))) if len(pri) else None,
            "abs_diff_recal_prob": summ(np.abs(pi - pp)),
            "mean_diff_recal_prob_index_minus_prior": float((pi - pp).mean()) if len(pri) else None,
            "auc_index_ecg": auc(y, pi), "auc_prior_ecg": auc(y, pp), "delta_prior_minus_index": delong(y, pp, pi),
            "koo_li_category_overall": koo_li((ov.get("icc21_recal_logit") or {}).get("icc") if ov else None)})
        R["models"][w] = M
        arrays[f"{w}_p_index"] = scores_idx[w].astype(np.float32); arrays[f"{w}_p_prior"] = scores_pri[w].astype(np.float32)
    out.finish(R, arrays, a, model_files)


def agreement(zi, zp, ci, cp):
    """Agreement block on the recalibrated logit (index zi, prior zp) and fold-threshold classes (ci, cp)."""
    n = len(zi)
    if n == 0:
        return None
    d = zi - zp; k = int((ci != cp).sum()); wil = ev.wilson(k, n)
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    return {"n": int(n),
            "within_patient_sd_recal_logit": float(np.sqrt((d ** 2).sum() / (2 * n))),
            "class_change_at_fold_youden": {"n": k, "pct": 100 * wil[0], "pct_lo": 100 * wil[1], "pct_hi": 100 * wil[2]},
            "bland_altman_recal_logit_index_minus_prior": {"mean_diff": float(d.mean()), "sd_diff": sd,
                                                           "loa_lo": float(d.mean() - 1.96 * sd), "loa_hi": float(d.mean() + 1.96 * sd)},
            "icc21_recal_logit": icc_boot(np.column_stack([zi, zp])) if n > 2 else None}


def max_abs_diff_pairs(paths_a, paths_b):
    """Per-pair max |a - b| of cached arrays (threaded reads)."""
    from concurrent.futures import ThreadPoolExecutor
    def one(pq):
        return float(np.abs(np.load(pq[0]).astype(np.float64) - np.load(pq[1]).astype(np.float64)).max())
    with ThreadPoolExecutor(8) as pool:
        return np.fromiter(pool.map(one, zip(paths_a, paths_b)), float, count=len(paths_a))


# ================================================================================================ E4 altindex
def part_altindex(a, out):
    # E4 is the only analysis that uses non-index ECGs of holdout patients (Supplementary Section S15).
    if (Path(__file__).parent / "EXCEPTION.md").exists():
        INPUT_FILES.append(Path(__file__).parent / "EXCEPTION.md")
    sp = split_table()
    H = read_csv(RUN / "evaluation/holdout_predictions_ensemble.csv").sort_values("subject_id").reset_index(drop=True)
    if not H.subject_id.isin(set(sp.loc[sp.split == "test", "subject_id"])).all():
        stop("holdout file contains non-holdout patients")
    if a.limit:
        H = H.head(a.limit).reset_index(drop=True)
    R = {"part": "E4 altindex", "exception": "holdout non-index ECGs, evaluation only (Supplementary Section S15)", "limit": a.limit, "n_considered": int(len(H)),
         "population": "holdout; earliest adult ECG differing from the index ECG (one per patient, no fallback)"}
    # ---- metadata only: choose the alternative ECG
    rl = read_csv(RAWECG / "record_list.csv", usecols=["subject_id", "study_id", "ecg_time", "path"], parse_dates=["ecg_time"])
    rl = rl[rl.subject_id.isin(set(H.subject_id))]
    pt = read_csv(HOSP / "patients.csv.gz", usecols=["subject_id", "anchor_age", "anchor_year"])
    rl = rl.merge(pt, on="subject_id", how="inner", validate="m:1")
    rl["age_at_ecg"] = rl.anchor_age + (rl.ecg_time.dt.year - rl.anchor_year)
    ix = H[["subject_id", "study_id"]].merge(rl[["study_id", "ecg_time", "path"]], on="study_id", how="left", validate="1:1")
    if ix.ecg_time.isna().any():
        stop("index ECG missing from record_list")
    ix = ix.set_index("subject_id")
    cand = rl[(rl.age_at_ecg >= 18) & ~rl.study_id.isin(set(H.study_id))]
    alt = cand.sort_values(["subject_id", "ecg_time", "study_id"], kind="mergesort").groupby("subject_id").head(1)
    alt = alt.set_index("subject_id")
    has = H.subject_id.isin(alt.index).to_numpy()
    R["excluded_no_other_adult_ecg"] = int((~has).sum())
    later = alt.ecg_time.to_numpy() > ix.loc[alt.index, "ecg_time"].to_numpy()
    R["n_alt_later_than_index"] = int(later.sum())
    if later.any():
        stop("an alternative ECG is later than the index ECG (index must be the latest adult ECG)")
    G = H[has].reset_index(drop=True)
    G["alt_study"] = alt.loc[G.subject_id, "study_id"].to_numpy(); G["alt_time"] = alt.loc[G.subject_id, "ecg_time"].to_numpy()
    G["alt_path"] = alt.loc[G.subject_id, "path"].to_numpy(); G["index_time"] = ix.loc[G.subject_id, "ecg_time"].to_numpy()
    if not G.alt_study.is_unique or (G.alt_study.isin(set(H.study_id))).any():
        stop("alternative ECG selection is not one distinct non-index ECG per patient")
    # ---- identity check first: index ECGs (cached) of the patients with an alternative ECG
    tf_setup(); model_files = []; R["identity"] = {}
    for w in MODELS:
        _, hold = fold_preds(w)
        hh = hold.set_index("subject_id").loc[G.subject_id]
        models = load_models(RUN, w, range(5)); model_files += [RUN / w / f"fold{f}.keras" for f in range(5)]
        p = predict_many(models, [ds.cache_path(CACHE_PRIMARY, w, s) for s in G.study_id], NCH[w])
        R["identity"][w] = {f: identity(p[(f, "x")], hh[f"p{f}"], f"{w} fold {f} holdout index ECG") for f in range(5)}
        free_models(models)
    R["preproc_reproduction_index"] = preproc_reproduction(G.study_id, rl.set_index("study_id").path, CACHE_PRIMARY, "holdout index ECGs")
    # ---- preprocess the alternative ECGs (exactly one per patient) into a new cache folder
    new_cache = Path(a.cache_root) if a.cache_root else (out.tmp / "cache" if a.limit else NEW_CACHE["altindex"])
    mn = preprocess_new(G[["subject_id", "alt_study", "alt_path"]].rename(columns={"alt_study": "study_id", "alt_path": "path"}),
                        new_cache, a.workers, marker="altindex").set_index("study_id")
    ok = G.alt_study.map(mn.ok).astype(bool).to_numpy()
    R["excluded_alt_qc_or_missing"] = mn.loc[~mn.ok.astype(bool), "reason"].value_counts().to_dict()
    G = G[ok].reset_index(drop=True)
    # ---- score
    S = {}
    for w in MODELS:
        models = load_models(RUN, w, range(5))
        p = predict_many(models, [ds.cache_path(new_cache, w, s) for s in G.alt_study], NCH[w])
        S[w] = np.stack([p[(f, "x")] for f in range(5)])
        free_models(models)
    # ---- alternative ECG byte-identical to the index ECG (flagged, with a sensitivity analysis without them)
    same = max_abs_diff_pairs([ds.cache_path(CACHE_PRIMARY, "12lead", x) for x in G.study_id],
                              [ds.cache_path(new_cache, "12lead", x) for x in G.alt_study]) < 1e-6
    # ---- labels
    y = G.y_true.to_numpy().astype(int)
    _, cor = ev.diagnosis_flags(HOSP, G.subject_id)
    INPUT_FILES.extend([HOSP / "diagnoses_icd.csv.gz", HOSP / "admissions.csv.gz"])
    if set(cor.subject_id) != set(G.subject_id[y == 1]):
        stop("coronary-coded encounters do not match the ever-coded cases of this population")
    # link each ECG to an encounter with the care-setting window rule, validated on the index ECGs
    adm = read_csv(HOSP / "admissions.csv.gz", usecols=["subject_id", "hadm_id", "admittime", "dischtime", "edregtime", "edouttime"],
                   parse_dates=["admittime", "dischtime", "edregtime", "edouttime"])
    adm = adm[adm.subject_id.isin(set(G.subject_id))]
    R["linkage_validation_index_ecg"] = validate_linkage(G[["subject_id"]].assign(ecg_time=G.index_time), adm)
    lk = link_encounter(G[["subject_id"]].assign(ecg_time=G.alt_time), adm)
    R["alt_ecg_setting_counts"] = lk.setting.value_counts().to_dict()
    c = cor.merge(G[["subject_id", "alt_time"]], on="subject_id").merge(lk[["subject_id", "hadm_id"]].rename(
        columns={"hadm_id": "alt_hadm"}), on="subject_id", how="left")
    c["early"] = (c.start <= c.alt_time) | (c.hadm_id == c.alt_hadm)
    coded = c.groupby("subject_id").early.any()
    yb = (G.subject_id.isin(set(coded.index[coded.to_numpy()])).to_numpy() & (y == 1)).astype(int)
    future = (y == 1) & (yb == 0)
    never = y == 0
    gap_d = (G.index_time - G.alt_time).dt.total_seconds().to_numpy() / 86400
    e12, e1 = S["12lead"].mean(0), S["lead1"].mean(0)
    bprime = (yb == 1) | never                       # (b'): coded-by-alt cases vs never-cases, future cases excluded
    fut_m = future | never                           # pre-diagnosis contrast: future cases vs never-cases

    def block(mask, lab):
        mask = np.asarray(mask, bool); yy = np.asarray(lab)[mask].astype(int)
        return {"n": int(mask.sum()), "cases": int(yy.sum()), "12lead": auc(yy, e12[mask]), "lead1": auc(yy, e1[mask]),
                "delta_12lead_minus_lead1": delong(yy, e12[mask], e1[mask])}

    def all_labels(m):
        m = np.asarray(m, bool)
        return {"a_ever_coded": block(m, y), "b_coded_by_encounter_under_way": block(m, yb),
                "b_prime_coded_vs_never_future_excluded": block(m & bprime, yb),
                "future_vs_never_prediagnosis": block(m & fut_m, future)}

    allm = np.ones(len(G), bool)
    strata = {"le_1day": gap_d <= 1, "gt1day_le_1year": (gap_d > 1) & (gap_d <= 365.25), "gt_1year": gap_d > 365.25}
    R.update({"n_analysed": int(len(G)), "cases_a_ever_coded": int(y.sum()), "cases_b_coded_by_alt_ecg": int(yb.sum()),
              "future_cases": int(future.sum()), "gap_days_index_minus_alt": summ(gap_d), "n_same_minute": int((gap_d == 0).sum()),
              "n_alt_byte_identical_to_index": int(same.sum()),
              "label_b_wording": "coronary disease coded in an encounter already under way at the ECG (prevalent or "
                                 "concurrent): a coronary-coded encounter that started at or before the alternative ECG, or "
                                 "the alternative ECG's own linked encounter",
              "reading_rule": "relative comparison (12-lead minus Lead I keeps its sign with CI excluding zero under (a) and "
                              "(b)) read separately from the absolute AUC change alternative vs index (described only)",
              "labels": all_labels(allm),
              "by_gap_stratum": {k: {"n": int(m.sum()), **all_labels(m)} for k, m in strata.items()},
              "sensitivity_excluding_byte_identical": all_labels(~same),
              "reference_index_ecg_same_patients_labels_a": {
                  "12lead": auc(y, G.p12), "lead1": auc(y, G.p1), "delta_12lead_minus_lead1": delong(y, G.p12, G.p1),
                  "delta_alt_minus_index": {"12lead": delong(y, e12, G.p12), "lead1": delong(y, e1, G.p1)}},
              "mean_ensemble_prob": {g: {"12lead": float(e12[m].mean()) if m.any() else None,
                                         "lead1": float(e1[m].mean()) if m.any() else None}
                                     for g, m in (("never_case", never), ("case_coded_by_alt_ecg", yb == 1), ("future_case", future))}})
    arrays = {"subject_id": G.subject_id.to_numpy(), "index_study_id": G.study_id.to_numpy(), "alt_study_id": G.alt_study.to_numpy(),
              "y_ever": y, "y_coded_by_alt": yb, "gap_days": gap_d, "alt_byte_identical": same,
              "p12_alt_folds": S["12lead"].astype(np.float32), "p1_alt_folds": S["lead1"].astype(np.float32)}
    log(f"E4: {len(G)} patients analysed; results in results.json only")
    out.finish(R, arrays, a, model_files)


def link_encounter(e, adm):
    """Link ECGs (subject_id, ecg_time) to a hosp admission with the care-setting window rule of notebook 04.
    Inpatient if admittime <= t <= dischtime, else ED if edregtime <= t <= edouttime, else
    pre-admission if admittime - 24 h <= t < admittime. Priority inpatient > ED > pre-admission, then nearest admittime,
    then lowest hadm_id. Returns subject_id, hadm_id (NaN if unlinked), setting."""
    m = e.merge(adm, on="subject_id")
    t = m.ecg_time
    inp = (t >= m.admittime) & (t <= m.dischtime)
    ed = (t >= m.edregtime) & (t <= m.edouttime) & ~inp
    pre = (t >= m.admittime - pd.Timedelta(hours=24)) & (t < m.admittime) & ~inp & ~ed
    m["prio"] = np.select([inp, ed, pre], [0, 1, 2], 9)
    m = m[m.prio < 9].assign(dist=lambda d: (d.ecg_time - d.admittime).abs())
    m = m.sort_values(["subject_id", "prio", "dist", "hadm_id"], kind="mergesort").groupby("subject_id").head(1).set_index("subject_id")
    out = e[["subject_id"]].copy()
    out["hadm_id"] = out.subject_id.map(m.hadm_id)
    out["setting"] = out.subject_id.map(m.prio.map({0: "inpatient", 1: "ed", 2: "pre_admission"})).fillna("outpatient_or_unmatched")
    return out


def validate_linkage(e_index, adm):
    """Stop rule: link_encounter on the index ECGs must reproduce data/metadata/ecg_care_setting_rebuilt.csv exactly."""
    ref = read_csv(DATA / "metadata/ecg_care_setting_rebuilt.csv", usecols=["subject_id", "hadm_id", "setting"])
    o = link_encounter(e_index, adm).merge(ref, on="subject_id", how="left", suffixes=("", "_ref"), validate="1:1")
    same = ((o.hadm_id == o.hadm_id_ref) | (o.hadm_id.isna() & o.hadm_id_ref.isna())) & (o.setting == o.setting_ref)
    log(f"encounter linkage vs care-setting file (index ECGs): {int(same.sum())}/{len(o)} agree")
    if not same.all():
        stop("encounter linkage does not reproduce the care-setting file on the index ECGs")
    return {"n": int(len(o)), "agree": int(same.sum())}


# ================================================================================================ main
def main():
    ap = argparse.ArgumentParser(description="CAIRED GPU extras (post hoc, inference only)")
    ap.add_argument("--part", choices=["tta", "augnoise", "retest", "altindex"], required=True)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N patients (needs --out)")
    ap.add_argument("--out", default=None, help=f"output base (default {DEFAULT_OUT})")
    ap.add_argument("--workers", type=int, default=8, help="CPU workers for signal building/preprocessing")
    ap.add_argument("--cache-root", default=None, help="override the new cache folder (E3/E4); only with --limit")
    a = ap.parse_args()
    if bool(a.limit) != bool(a.out):
        ap.error("--limit and --out are smoke-test options and must be given together")
    base = Path(a.out).resolve() if a.out else DEFAULT_OUT
    if a.limit and base.is_relative_to(DEFAULT_OUT):
        ap.error("a --limit run must not write under the real output folder")
    if a.cache_root:
        cr = Path(a.cache_root).resolve()
        if cr == CACHE_PRIMARY.resolve():
            ap.error("--cache-root must not be the primary cache")
        if not a.limit and (a.part not in NEW_CACHE or cr != NEW_CACHE[a.part].resolve()):
            ap.error("--cache-root is allowed only with --limit, or when it equals the part's designated new cache")
    if not (RUN / "evaluation/results.json").exists():
        sys.exit("the frozen holdout evaluation must exist first")
    out = Output(base, a.part)
    log(f"part {a.part}; output {out.final}; limit {a.limit}")
    t0 = time.time()
    {"tta": part_tta, "augnoise": part_augnoise, "retest": part_retest, "altindex": part_altindex}[a.part](a, out)
    log(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
