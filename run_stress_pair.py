#!/usr/bin/env python3
"""
run_stress_pair.py. Post hoc and descriptive. Leads I and II under six-lead-handheld-like
recording conditions. Settings in config/stress_pair.py.

  python run_stress_pair.py --stage build   [--workers 8]   # CPU: two-lead degraded inputs (n, 2500, 2)
  python run_stress_pair.py --stage infer                   # GPU: Lead I, Leads I+II and limb6 (calculated leads)
  python run_stress_pair.py --stage analyse                 # CPU: metrics, gain, bootstrap, summary

Writes runs/leads1/analyses/stress_pair/ (local, patient-level arrays stay on the analysis machine). --limit/--out for tests.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parent)).resolve()
sys.path.insert(0, str(ROOT / "config"))
import stress_pair as sp
import stress_test as stt
import ecg_preprocess as ep
import evaluation as ev
import stats as st

RAW = ROOT / "data/raw/mimic-iv-ecg-diagnostic-electrocardiogram"
CALIB = ROOT / "checks/2026-11-19_step11_stress_device/calibration_cinc.json"
FROZEN = ROOT / "runs/rebuild1/analyses"
MODELS = {"pair": ROOT / "runs/leads1/leads_pair_I_II", "lead1": ROOT / "runs/rebuild1/lead1", "limb6": ROOT / "runs/leads1/leads_limb6"}
_G = {}
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)


def _pipeline(x):
    return ep._finish(ep._bandpass(x[:, None], 500), 500, zscore=False)[:, 0]


def _build_one(args):
    study_id, path = args
    import wfdb
    rec = wfdb.rdrecord(str(RAW / path))
    if rec.fs != 500 or rec.p_signal.shape[0] != 5000:
        raise ValueError(f"unexpected record format for {study_id}")
    leads = {n: rec.p_signal[:, i] for i, n in enumerate(rec.sig_name)}
    for n in ("I", "II", "III", "aVF"):
        if n not in leads or not np.isfinite(leads[n]).all():
            raise ValueError(f"lead {n} missing or non-finite for {study_id}")
    out, info = {}, {}
    for name, spec, _ in _G["conds"]:
        a, b, inf = sp.make_pair(leads, spec, study_id, _G["noise"], _G["calib"], ep._bandpass)
        out[name] = np.stack([_pipeline(a), _pipeline(b)], axis=-1).astype(np.float32)
        if inf:
            info[name] = inf
    iii = np.corrcoef(leads["III"], leads["II"] - leads["I"])[0, 1]
    return out, info, float(iii)


def build(H, out, workers):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    import ecg_dataset as ds
    inp = out / "inputs"
    if inp.exists() or (out / "inputs.partial").exists():
        sys.exit(f"{inp} exists - move it aside deliberately to rebuild")
    tmp = out / "inputs.partial"; tmp.mkdir(parents=True)
    rl = pd.read_csv(RAW / "record_list.csv", usecols=["study_id", "path"]).set_index("study_id").path
    _G["conds"] = sp.conditions(); _G["noise"] = stt.load_noise(ROOT / "data/raw/nstdb"); _G["calib"] = json.loads(CALIB.read_text())
    names = [n for n, _, _ in _G["conds"]]
    arrs = {n: np.lib.format.open_memmap(tmp / f"{n}.npy", mode="w+", dtype=np.float32, shape=(len(H), 2500, 2)) for n in names}
    diag = {n: [] for n in names}; iii = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
        for i, (res, info, c3) in enumerate(ex.map(_build_one, [(int(s), rl[s]) for s in H.study_id], chunksize=32)):
            for n in names:
                arrs[n][i] = res[n]
            for n, v in info.items():
                diag[n].append((v["snr_I"], v["snr_II"], v["corr"]))
            iii.append(c3)
            if (i + 1) % 5000 == 0:
                log(f"built {i + 1}/{len(H)}")
    for n in names:
        arrs[n].flush()
    # checks: clean equals the cached 12-lead channels [0, 1]; Lead I channel equals the frozen stress inputs
    d12 = 0.0
    for i0 in range(0, len(H), 5000):
        sl = list(H.study_id[i0:i0 + 5000])
        c = np.stack([np.load(ds.cache_path(ROOT / "data" / ds.CACHE_SUBDIR, "12lead", s))[:, :2] for s in sl])
        d12 = max(d12, float(np.abs(c - arrs["clean"][i0:i0 + len(sl)]).max()))
    log(f"clean vs cached 12-lead channels I, II: max abs diff {d12:.2e}")
    if d12 > 1e-5:
        sys.exit("clean two-lead input does not match the cached model input - stop")
    frozen_diff = {}
    for n, _, fz in _G["conds"]:
        if fz is None:
            continue
        ref = np.load(FROZEN / fz[0] / "inputs" / f"{fz[1]}.npy", mmap_mode="r")
        if ref.shape[0] != len(H):
            ref = ref[:len(H)]
        d = 0.0
        for i0 in range(0, len(H), 5000):
            d = max(d, float(np.abs(ref[i0:i0 + 5000, :, 0] - arrs[n][i0:i0 + 5000, :, 0]).max()))
        frozen_diff[n] = d
    bad = {n: d for n, d in frozen_diff.items() if d > 1e-5}
    log(f"Lead I channel vs frozen inputs: max abs diff {max(frozen_diff.values()):.2e}")
    if bad:
        sys.exit(f"Lead I channel does not reproduce the frozen inputs: {bad}")
    del arrs
    tmp.rename(inp)
    q = lambda a: [float(np.percentile(a, p)) for p in (25, 50, 75)]
    D = {n: {"snr_I_q": q([v[0] for v in diag[n]]), "snr_II_q": q([v[1] for v in diag[n]]), "corr_q": q([v[2] for v in diag[n]]),
             "share_II_lower_snr": float(np.mean([v[1] < v[0] for v in diag[n]]))} for n in names if diag[n]}
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    (out / "build.json").write_text(json.dumps({"built": time.strftime("%Y-%m-%dT%H:%M:%S"), "n": int(len(H)),
        "conditions": [(n, s, f) for n, s, f in _G["conds"]], "clean_vs_cache_maxdiff": d12,
        "leadI_vs_frozen_maxdiff": frozen_diff, "noise_diagnostics": D,
        "mimic_III_vs_II_minus_I_corr_q": q(iii), "calibration": _G["calib"],
        "code": {f: sha(ROOT / f) for f in ("config/stress_pair.py", "run_stress_pair.py", "config/stress_test.py",
                                             "config/stress_device.py", "config/ecg_preprocess.py")}}, indent=2, default=str))
    H[["subject_id", "study_id", "y_true"]].to_csv(out / "ids.csv", index=False)
    log("build complete")


def _saved_fold(model, f, H):
    if model == "lead1":
        P = ev.load_fold_predictions(ROOT / "runs/rebuild1", "lead1")[1].set_index("subject_id").loc[H.subject_id]
        return P[f"p{f}"].to_numpy()
    s = pd.read_csv(MODELS[model] / f"fold{f}_holdout_predictions.csv").set_index("subject_id").loc[H.subject_id]
    assert (s.study_id.to_numpy() == H.study_id.to_numpy()).all()
    return s.y_prob.to_numpy()


def infer(H, out, only=None):
    """only: re-runs inference for these models only and replaces their entries in predictions.npz (others kept)."""
    keep = {}
    if (out / "predictions.npz").exists():
        if not only:
            sys.exit("predictions exist - move aside deliberately to re-run")
        P0 = np.load(out / "predictions.npz"); keep = {k: P0[k] for k in P0.files if k.split("|")[0] not in only}
    ids = pd.read_csv(out / "ids.csv"); assert (ids.subject_id.to_numpy() == H.subject_id.to_numpy()).all()
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    names = [n for n, _, _ in sp.conditions()]
    run_models = [m for m in MODELS if not only or m in only]
    preds = {f"{m}|{n}": np.zeros((5, len(H)), np.float32) for m in run_models for n in names}
    shape = lambda m, X: X[..., :1] if m == "lead1" else (sp.derived_limb(X) if m == "limb6" else X)
    for m in run_models:
        for f in range(5):
            mdl = tf.keras.models.load_model(MODELS[m] / f"fold{f}.keras")
            for n in names:
                X = np.load(out / "inputs" / f"{n}.npy", mmap_mode="r"); p = []
                for i0 in range(0, len(H), 4096):
                    p.append(mdl.predict(shape(m, np.asarray(X[i0:i0 + 4096])), batch_size=256, verbose=0).ravel())
                preds[f"{m}|{n}"][f] = np.concatenate(p)
            ref = _saved_fold(m, f, H); c = preds[f"{m}|clean"][f]
            d, r = float(np.abs(c - ref).max()), float(np.corrcoef(c, ref)[0, 1])
            log(f"{m} fold {f}: clean vs saved holdout predictions max diff {d:.2e}, r {r:.8f}")
            if m != "limb6" and (d > 5e-3 or r < 0.99999):
                sys.exit(f"{m} clean predictions do not reproduce the saved predictions - stop")
            if m == "limb6" and r < 0.99:   # calculated vs recorded limb leads: close but not identical
                sys.exit("limb6 clean predictions (calculated leads) far from saved (recorded leads) - check lead order")
            tf.keras.backend.clear_session(); del mdl
    np.savez_compressed(out / "predictions.npz", **keep, **preds)
    log("inference complete")


def analyse(H, out):
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    y = H.y_true.to_numpy().astype(int)
    P = np.load(out / "predictions.npz"); names = [n for n, _, _ in sp.conditions()]
    ens = {k: P[k].mean(0) for k in P.files}
    frozen = {}
    for fz in ("stress_test", "stress_device"):
        R = json.loads((FROZEN / fz / "results.json").read_text())["conditions"]
        frozen[fz] = {k: v["auc"] for k, v in R.items()}
    # same bootstrap resamples for all conditions (stratified by outcome)
    rng = np.random.default_rng(20261125); pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    B = [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(2000)]
    def gain_boot(a, b):
        return np.array([roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]) for i in B])
    gc = {"pair": gain_boot(ens["pair|clean"], ens["lead1|clean"]), "limb6": gain_boot(ens["limb6|clean"], ens["lead1|clean"])}
    gain_clean = {m: float(roc_auc_score(y, ens[f"{m}|clean"]) - roc_auc_score(y, ens["lead1|clean"])) for m in ("pair", "limb6")}
    rows, R = [], {"n": int(len(H)), "cases": int(y.sum()), "plan": "checks/2026-11-25_step49_stress_pair",
                   "gain_clean": gain_clean, "conditions": {}}
    for n, spec, fz in sp.conditions():
        rec = {}
        for m in ("lead1", "pair", "limb6"):
            e = ens[f"{m}|{n}"]; b = ev.auc_block(y, e, with_ap=False)
            dc = st.delong_test(y, e, ens[f"{m}|clean"])
            rec[m] = {**b, "delta_vs_clean": dc, "mean_pred": float(e.mean()), "spearman_vs_clean": float(spearmanr(e, ens[f"{m}|clean"])[0])}
        if fz is not None and fz[1] in frozen[fz[0]]:
            rec["lead1"]["frozen_auc"] = frozen[fz[0]][fz[1]]
            rec["lead1"]["frozen_absdiff"] = abs(rec["lead1"]["auc"] - frozen[fz[0]][fz[1]])
        for m in ("pair", "limb6"):
            g = st.delong_test(y, ens[f"{m}|{n}"], ens[f"lead1|{n}"])
            gb = gain_boot(ens[f"{m}|{n}"], ens[f"lead1|{n}"]) - gc[m]
            ch = g["diff"] - gain_clean[m]
            tier = ("reversed" if g["diff"] < 0 and g["diff_hi"] < 0 else "not shown" if g["diff_lo"] <= 0 <= g["diff_hi"]
                    else "largely preserved" if g["diff"] >= 0.015 else "reduced but present")
            rec[f"gain_{m}"] = {**g, "fraction_of_clean": g["diff"] / gain_clean[m], "change_vs_clean": ch,
                                "change_boot_ci": [float(np.percentile(gb, 2.5)), float(np.percentile(gb, 97.5))], "tier": tier}
        R["conditions"][n] = rec
        rows.append({"condition": n, "auc_lead1": rec["lead1"]["auc"], "auc_pair": rec["pair"]["auc"], "auc_limb6": rec["limb6"]["auc"],
                     "gain_pair": rec["gain_pair"]["diff"], "gain_lo": rec["gain_pair"]["diff_lo"], "gain_hi": rec["gain_pair"]["diff_hi"],
                     "change": rec["gain_pair"]["change_vs_clean"], "change_lo": rec["gain_pair"]["change_boot_ci"][0],
                     "change_hi": rec["gain_pair"]["change_boot_ci"][1], "tier_pair": rec["gain_pair"]["tier"],
                     "gain_limb6": rec["gain_limb6"]["diff"], "tier_limb6": rec["gain_limb6"]["tier"],
                     "lead1_frozen_absdiff": rec["lead1"].get("frozen_absdiff")})
    df = pd.DataFrame(rows); df.to_csv(out / "summary.csv", index=False)
    fd = df.lead1_frozen_absdiff.dropna()
    R["lead1_vs_frozen_max_absdiff"] = float(fd.max())
    (out / "results.json").write_text(json.dumps(R, indent=2, default=float))
    log(f"Lead I AUC vs frozen stress results: max abs diff {fd.max():.2e}")
    with pd.option_context("display.width", 220, "display.max_rows", 100):
        print(df.drop(columns=["lead1_frozen_absdiff"]).round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["build", "infer", "analyse"], required=True)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--limit", type=int); ap.add_argument("--out")
    ap.add_argument("--only", nargs="+", choices=["pair", "lead1", "limb6"], help="infer: re-run these models only")
    a = ap.parse_args()
    if bool(a.limit) != bool(a.out):
        ap.error("--limit and --out are test options and must be given together")
    out = Path(a.out) if a.out else ROOT / "runs/leads1/analyses/stress_pair"; out.mkdir(parents=True, exist_ok=True)
    H = pd.read_csv(ROOT / "runs/rebuild1/evaluation/holdout_predictions_ensemble.csv").sort_values("subject_id").reset_index(drop=True)
    L = pd.read_csv(ROOT / "runs/leads1/leads_pair_I_II/fold0_holdout_predictions.csv").sort_values("subject_id").reset_index(drop=True)
    assert (L.subject_id.to_numpy() == H.subject_id.to_numpy()).all() and (L.study_id.to_numpy() == H.study_id.to_numpy()).all()
    if a.limit:
        H = H.head(a.limit).reset_index(drop=True)
    {"build": lambda: build(H, out, a.workers), "infer": lambda: infer(H, out, a.only), "analyse": lambda: analyse(H, out)}[a.stage]()


if __name__ == "__main__":
    main()
