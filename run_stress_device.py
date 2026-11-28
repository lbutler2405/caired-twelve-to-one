#!/usr/bin/env python3
"""
run_stress_device.py. Second set of Lead I robustness conditions, device-like (defined in config/stress_device.py).

  python scripts/stress_calibration_cinc.py                         # CPU, first: set K -> calibration_cinc.json
  python run_stress_device.py --stage build-holdout [--workers 6]   # CPU: all holdout conditions
  python run_stress_device.py --stage build-dev     [--workers 6]   # CPU: set R conditions, development OOF
  python run_stress_device.py --stage build-cinc                    # CPU: AliveCor windows (set K prediction)
  python run_stress_device.py --stage infer                          # GPU: all predictions (per fold, saved)
  python run_stress_device.py --stage analyse                        # CPU: metrics, subgroups, recalibration

Writes runs/rebuild1/analyses/stress_device/. Reads (never writes) the verified stress test outputs in
runs/rebuild1/analyses/stress_test/. Test options --limit/--out (and --calib) for development only.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parent)).resolve()
sys.path.insert(0, str(ROOT / "config"))
import stress_test as stt
import stress_device as sd
import ecg_preprocess as ep
import evaluation as ev
import stats as st

RAW = ROOT / "data/raw/mimic-iv-ecg-diagnostic-electrocardiogram"
CALIB = ROOT / "checks/2026-11-19_step11_stress_device/calibration_cinc.json"
A1 = dict(stt.conditions())
TOL = 1e-3                      # max abs difference allowed when reproducing saved predictions
_G = {}
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
bp = lambda x, fs=sd.FS: ep._bandpass(x, fs)


def _a2_conditions(calib):
    return sd.conditions(calib)


def _spec(name):
    if name in A1:
        return "a1", A1[name]
    return "a2", dict(_G["a2"])[name]


def _pipeline(x):
    return ep._finish(ep._bandpass(x[:, None], sd.FS), sd.FS, zscore=False)[:, 0]


def _build_one(args):
    study_id, path = args
    import wfdb
    rec = wfdb.rdrecord(str(RAW / path))
    if rec.fs != sd.FS or rec.p_signal.shape[0] != sd.N:
        raise ValueError(f"unexpected record format for {study_id}")
    leads = {n: rec.p_signal[:, i] for i, n in enumerate(rec.sig_name)}
    for n in ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"):
        if n not in leads or not np.isfinite(leads[n]).all():
            raise ValueError(f"lead {n} missing or non-finite for QC-passing record {study_id}")
    out = {}
    for name in _G["names"]:
        kind, spec = _spec(name)
        if kind == "a1":
            x = stt.degrade(leads["I"], leads["aVF"], spec, _G["noise"], study_id, ep._bandpass)
        else:
            x = sd.degrade(leads, spec, study_id, _G["noise"], ep._bandpass)
        out[name] = _pipeline(x)
    return out


def _check_clean(arrs_clean, study_ids):
    import ecg_dataset as ds
    d = 0.0
    for i0 in range(0, len(study_ids), 5000):                          # chunked: bounded memory
        sl = study_ids[i0:i0 + 5000]
        cached = np.stack([np.load(ds.cache_path(ROOT / "data" / ds.CACHE_SUBDIR, "lead1", s)) for s in sl])
        d = max(d, float(np.abs(cached - arrs_clean[i0:i0 + len(sl)]).max()))
    return d


def _build(H, names, outdir, workers):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    if outdir.exists() or outdir.with_name(outdir.name + ".partial").exists():
        sys.exit(f"{outdir} (or .partial) exists - move it aside deliberately to rebuild")
    tmp = outdir.with_name(outdir.name + ".partial"); tmp.mkdir(parents=True)
    rl = pd.read_csv(RAW / "record_list.csv", usecols=["study_id", "path"]).set_index("study_id").path
    _G["names"] = names
    _G["noise"] = stt.load_noise(ROOT / "data/raw/nstdb")
    arrs = {n: np.lib.format.open_memmap(tmp / f"{n}.npy", mode="w+", dtype=np.float32, shape=(len(H), 2500, 1)) for n in names}
    tasks = [(int(s), rl[s]) for s in H.study_id]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
        for i, res in enumerate(ex.map(_build_one, tasks, chunksize=32)):
            for n in names:
                arrs[n][i, :, 0] = res[n]
            if (i + 1) % 10000 == 0:
                log(f"built {i + 1}/{len(H)}")
    d = _check_clean(arrs["clean"], list(H.study_id))
    log(f"clean vs cached Lead I input: max abs diff {d:.2e}")
    if d > 1e-5:
        sys.exit("rebuilt clean Lead I does not match the cached model input - stop")
    for n in names:
        arrs[n].flush()
    del arrs
    tmp.rename(outdir)


def _holdout_frame(run, limit):
    H = pd.read_csv(run / "evaluation" / "holdout_predictions_ensemble.csv").sort_values("subject_id").reset_index(drop=True)
    return H.head(limit).reset_index(drop=True) if limit else H


def _dev_frame(run, limit):
    oof = ev.load_fold_predictions(run, "lead1")[0].sort_values("subject_id").reset_index(drop=True)
    return oof.head(limit).reset_index(drop=True) if limit else oof


def _cinc_windows(limit=None):
    """AliveCor Normal and AF recordings >= 12 s: 10-s window from 2 s, 300 -> 500 Hz, identical pipeline."""
    import scipy.io
    from scipy.signal import resample_poly
    d = ROOT / "data/raw/cinc2017/training2017"
    ref = pd.read_csv(d / "REFERENCE.csv", header=None, names=["rec", "label"])
    ref = ref[ref.label.isin(["N", "A"])]
    if limit:
        ref = ref.head(limit)
    rows, X = [], []
    for rec, lab in ref.itertuples(index=False):
        x = scipy.io.loadmat(d / f"{rec}.mat")["val"][0].astype(np.float64) / 1000.0
        if len(x) < 12 * 300:
            continue
        w = resample_poly(x[600:3600], 5, 3)
        X.append(_pipeline(w)); rows.append((rec, lab))
    return pd.DataFrame(rows, columns=["rec", "label"]), np.stack(X)[:, :, None].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["build-holdout", "build-dev", "build-cinc", "infer", "analyse"], required=True)
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--run-id", default="rebuild1")
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--out", default=None)
    ap.add_argument("--calib", default=None, help="test only: alternative calibration_cinc.json")
    a = ap.parse_args()
    if bool(a.limit) != bool(a.out) or (a.calib and not a.limit):
        ap.error("--limit, --out (and --calib) are test options and must be given together")
    run = ROOT / "runs" / a.run_id
    a1dir = run / "analyses" / "stress_test"
    if not (a1dir / "results.json").exists():
        sys.exit("first-set results must exist first")
    cpath = Path(a.calib) if a.calib else CALIB
    if not cpath.exists():
        sys.exit(f"set K calibration must be run first ({cpath})")
    calib = json.loads(cpath.read_text())
    _G["a2"] = _a2_conditions(calib)
    out = Path(a.out) if a.out else run / "analyses" / "stress_device"
    out.mkdir(parents=True, exist_ok=True)
    H = _holdout_frame(run, a.limit)
    hold_names = [n for n, _ in _G["a2"]]
    recal = sd.recal_conditions(hold_names)

    if a.stage == "build-holdout":
        _build(H, hold_names, out / "inputs", a.workers)
        H[["subject_id", "study_id", "y_true"]].to_csv(out / "ids.csv", index=False)
        _provenance(out, "build-holdout", calib); log("holdout build complete"); return

    if a.stage == "build-dev":
        D = _dev_frame(run, a.limit)
        _build(D, ["clean", *recal], out / "dev_inputs", a.workers)
        D[["subject_id", "study_id", "y_true", "fold"]].to_csv(out / "dev_ids.csv", index=False)
        _provenance(out, "build-dev", calib); log("development build complete"); return

    if a.stage == "build-cinc":
        if (out / "cinc_inputs.npy").exists():
            sys.exit("CinC inputs exist - move aside deliberately to rebuild")
        meta, X = _cinc_windows(a.limit)
        np.save(out / "cinc_inputs.npy", X); meta.to_csv(out / "cinc_ids.csv", index=False)
        _provenance(out, "build-cinc", calib); log(f"CinC build complete: {meta.label.value_counts().to_dict()}"); return

    if a.stage == "infer":
        if (out / "predictions_holdout.npz").exists():
            sys.exit("predictions exist - move aside deliberately to re-run")
        import tensorflow as tf
        for g in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(g, True)
        ids = pd.read_csv(out / "ids.csv"); assert (ids.subject_id.to_numpy() == H.subject_id.to_numpy()).all()
        a1ids = pd.read_csv(a1dir / "ids.csv").head(len(H)); assert (a1ids.subject_id.to_numpy() == H.subject_id.to_numpy()).all()
        a1pred = pd.read_csv(a1dir / "predictions.csv").head(len(H)); assert (a1pred.subject_id.to_numpy() == H.subject_id.to_numpy()).all()
        D = pd.read_csv(out / "dev_ids.csv")
        P_oof, P_hold = ev.load_fold_predictions(run, "lead1")
        ref_h = P_hold.set_index("subject_id").loc[H.subject_id]
        ref_o = P_oof.set_index("subject_id").loc[D.subject_id]
        a1_recal = [n for n in recal if n in A1]
        hold_src = {n: out / "inputs" / f"{n}.npy" for n in hold_names}
        hold_src.update({n: a1dir / "inputs" / f"{n}.npy" for n in a1_recal})     # read-only, stress test inputs
        ph = {n: np.zeros((5, len(H)), np.float32) for n in hold_src}
        po = {n: np.full(len(D), np.nan, np.float32) for n in ["clean", *recal]}
        Xc = np.load(out / "cinc_inputs.npy"); pc = np.zeros((5, len(Xc)), np.float32)
        for f in range(5):
            m = tf.keras.models.load_model(run / "lead1" / f"fold{f}.keras")
            for n, src in hold_src.items():
                X = np.load(src, mmap_mode="r")[:len(H)]
                ph[n][f] = m.predict(X, batch_size=256, verbose=0).ravel()
            d = float(np.abs(ph["clean"][f] - ref_h[f"p{f}"].to_numpy()).max())
            sel = np.flatnonzero(D.fold.to_numpy() == f)
            for n in po:
                X = np.load(out / "dev_inputs" / f"{n}.npy", mmap_mode="r")
                po[n][sel] = m.predict(np.asarray(X[sel]), batch_size=256, verbose=0).ravel()
            d2 = float(np.abs(po["clean"][sel] - ref_o.y_prob.to_numpy()[sel]).max()) if sel.size else 0.0
            pc[f] = m.predict(Xc, batch_size=256, verbose=0).ravel()
            log(f"fold {f}: holdout clean max diff {d:.2e}; development OOF clean max diff {d2:.2e}")
            if d > TOL or d2 > TOL:
                sys.exit(f"fold {f}: clean predictions do not reproduce saved predictions - stop")
            tf.keras.backend.clear_session(); del m
        for n in a1_recal:                                          # stress test inputs must reproduce its ensemble
            dd = float(np.abs(ph[n].mean(0) - a1pred[f"p_{n}"].to_numpy()).max())
            log(f"{n}: ensemble vs first-set saved ensemble max diff {dd:.2e}")
            if dd > TOL:
                sys.exit(f"{n} does not reproduce first-set predictions - stop")
        assert all(np.isfinite(v).all() for v in po.values()), "unscored development patient"
        np.savez(out / "predictions_holdout.npz", **ph); np.savez(out / "predictions_dev.npz", **po)
        np.save(out / "predictions_cinc.npy", pc)
        log("inference complete"); return

    analyse(run, out, H, hold_names, recal, calib, full=not a.limit)


def _provenance(out, stage, calib):
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    p = out / "provenance.json"
    P = json.loads(p.read_text()) if p.exists() else {}
    P[stage] = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "calibration": calib,
                "code": {f: sha(ROOT / f) for f in ("config/stress_device.py", "config/stress_test.py", "run_stress_device.py",
                                                     "config/ecg_preprocess.py", "scripts/stress_calibration_cinc.py")}}
    p.write_text(json.dumps(P, indent=2, default=str))


def _subgroups(run, H):
    """Subgroup labels for holdout patients (index ECG): QRS axis, low voltage, machine statements, sex, age."""
    cols = ["study_id", "qrs_axis"] + [f"report_{i}" for i in range(18)]
    mm = pd.read_csv(RAW / "machine_measurements.csv", usecols=cols, low_memory=False)
    mm = mm[mm.study_id.isin(set(H.study_id))].set_index("study_id")
    txt = mm.filter(like="report_").fillna("").astype(str).agg(" ".join, axis=1).str.lower()
    ax = pd.to_numeric(mm.qrs_axis, errors="coerce")
    ax = ax.where(~ax.between(180, 270, inclusive="right"), ax - 360)       # (180, 270] -> a - 360
    ax = ax.where(ax.between(-180, 180))                                     # codes 999, 29999 etc. -> missing
    lab = pd.read_csv(ROOT / "data/metadata/cohort_rebuilt_labels.csv", usecols=["subject_id", "age_at_ecg", "gender"]).set_index("subject_id")
    a1ids = pd.read_csv(run / "analyses" / "stress_test" / "ids.csv").head(len(H))
    assert (a1ids.subject_id.to_numpy() == H.subject_id.to_numpy()).all(), "first-set row order differs"
    G = pd.DataFrame(index=H.index)
    a_ = ax.reindex(H.study_id).to_numpy()
    G["qrs_axis"] = np.select([a_ < -30, (a_ >= -30) & (a_ <= 90), a_ > 90], ["< -30", "-30 to 90", "> 90"], default="missing")
    clean = np.load(run / "analyses" / "stress_test" / "inputs" / "clean.npy", mmap_mode="r")[:len(H)]
    G["low_voltage"] = np.where(np.var(np.asarray(clean)[:, :, 0], axis=1) < sd.LOW_VOLTAGE_VAR, "yes", "no")
    t = txt.reindex(H.study_id).fillna("")
    pats = {"bundle_branch_block": r"bundle branch block|\bi?[rl]bbb\b",
            "paced": r"paced|pacing|sequential pacemaker|dual chamber pacemaker|pacemaker rhythm|electronic pacemaker|implanted pacemaker",
            "atrial_fibrillation": r"atrial fibrillation"}
    for k, pat in pats.items():
        src = t.str.replace("wandering atrial pacemaker", "", regex=False) if k == "paced" else t   # native rhythm
        hit = src.str.contains(pat, regex=True)
        G[k] = np.where(hit.to_numpy(), "yes", "no")
    L = lab.reindex(H.subject_id)
    G["sex"] = L.gender.to_numpy()
    age = L.age_at_ecg.to_numpy()
    G["age"] = np.select([age < 60, age < 75], ["< 60", "60-74"], default=">= 75")
    return G


def analyse(run, out, H, hold_names, recal, calib, full=True):
    from scipy.stats import spearmanr
    E = json.loads((run / "evaluation" / "results.json").read_text())
    maps = {int(k): np.asarray(v, float) for k, v in E["platt_maps"]["lead1"].items()}
    thr = [float(r["threshold"]) for r in E["D_operating"]["lead1"]["youden"]["holdout_per_fold"]]
    platt = lambda b, p: ev._sigmoid(ev.lp_logistic(b, ev._logit(p)))
    y = H.y_true.to_numpy().astype(int)
    ph = dict(np.load(out / "predictions_holdout.npz")); po = dict(np.load(out / "predictions_dev.npz"))
    D = pd.read_csv(out / "dev_ids.csv"); yd = D.y_true.to_numpy().astype(int)
    ens0 = ph["clean"].mean(0)
    R = {"n": int(len(H)), "cases": int(y.sum()), "plan": "config/stress_device.py", "calibration": calib,
         "conditions": {}, "recalibration": {}, "subgroups": {}}
    for n in hold_names:
        ens = ph[n].mean(0); b = ev.auc_block(y, ens, with_ap=False); dc = st.delong_test(y, ens, ens0)
        cls = [platt(maps[f], ph[n][f]) >= thr[f] for f in range(5)]; cls0 = [platt(maps[f], ph["clean"][f]) >= thr[f] for f in range(5)]
        R["conditions"][n] = {**b, "delta_vs_clean": dc, "spearman_vs_clean": float(spearmanr(ens, ens0)[0]),
                              "reclassified_mean": float(np.mean([(c != c0).mean() for c, c0 in zip(cls, cls0)])),
                              "sens_mean": float(np.mean([c[y == 1].mean() for c in cls])),
                              "spec_mean": float(np.mean([1 - c[y == 0].mean() for c in cls])), "mean_pred": float(ens.mean())}
    if full:
        E1 = json.loads((run / "analyses" / "stress_test" / "results.json").read_text())["conditions"]
        assert abs(R["conditions"]["clean"]["auc"] - E1["clean"]["auc"]) < 1e-6, "clean AUC differs from the first set"
        R["design_check_vs_first_set"] = {n2: {"first_set": n1, "auc_first_set": float(E1[n1]["auc"]), "auc_second_set": R["conditions"][n2]["auc"]}
                                           for n2, n1 in (("filt_hi05_causal", "devfilter_causal_0p5_40Hz"), ("filt_hi1_25_causal", "devfilter_causal_1_25Hz"))}
    # set G: subgroups (ensemble predictions, stress test conditions from its saved ensemble predictions)
    a1p = pd.read_csv(run / "analyses" / "stress_test" / "predictions.csv").head(len(H))
    G = _subgroups(run, H)
    sub_conds = list(sd.SUBGROUP_CONDITIONS) + [n for n in hold_names if n.startswith("prof_")]
    ensp = {n: (ph[n].mean(0) if n in ph else a1p[f"p_{n}"].to_numpy()) for n in sub_conds}
    for var in G.columns:
        for lev in sorted(G[var].unique()):
            m = (G[var] == lev).to_numpy()
            if m.sum() < 50 or y[m].min() == y[m].max():
                continue
            row = {"n": int(m.sum()), "cases": int(y[m].sum())}
            for n in sub_conds:
                b = ev.auc_block(y[m], ensp[n][m], with_ap=False)
                row[n] = {"auc": b["auc"], "auc_lo": b["auc_lo"], "auc_hi": b["auc_hi"]}
                if n != "clean":
                    row[n]["delta_vs_clean"] = st.delong_test(y[m], ensp[n][m], ensp["clean"][m])["diff"]
            R["subgroups"][f"{var}={lev}"] = row
    # set R: device-specific recalibration (development OOF only) with patient-level bootstrap
    rng = np.random.default_rng(sd.SEED_BOOT); B = 1000
    boot_idx = [rng.integers(0, len(y), len(y)) for _ in range(B)]
    for n in recal:
        per = {k: [] for k in ("original", "device_map_device_thr", "device_map_original_thr")}
        cls = {k: [] for k in per}
        for f in range(5):
            m = D.fold.to_numpy() == f
            b_dev = ev.fit_logistic(ev._logit(po[n][m]), yd[m])
            t_dev = ev.youden_threshold(yd[m], platt(b_dev, po[n][m]))
            for tag, bb, tt in (("original", maps[f], thr[f]), ("device_map_device_thr", b_dev, t_dev), ("device_map_original_thr", b_dev, thr[f])):
                p = platt(bb, ph[n][f]); cal = ev.calibration_block(y, p); pr = p >= tt
                per[tag].append({"sensitivity": float(pr[y == 1].mean()), "specificity": float(1 - pr[y == 0].mean()),
                                 "cal_slope": cal["cal_slope"], "cal_intercept": cal["cal_intercept"], "brier": cal["brier"],
                                 "mean_pred": cal["mean_pred"], "threshold": float(tt)})
                cls[tag].append(pr)
        summ = {tag: {k: {"mean": float(np.mean([r[k] for r in rows])), "min": float(np.min([r[k] for r in rows])),
                          "max": float(np.max([r[k] for r in rows]))} for k in rows[0]} for tag, rows in per.items()}
        # bootstrap of (device map + device threshold) minus (original): sensitivity and specificity, mean over folds
        dsens, dspec = [], []
        A_, B_ = np.stack(cls["device_map_device_thr"]), np.stack(cls["original"])
        for ix in boot_idx:
            yy = y[ix]; a_ = A_[:, ix]; b_ = B_[:, ix]
            dsens.append(float((a_[:, yy == 1].mean(1) - b_[:, yy == 1].mean(1)).mean()))
            dspec.append(float(((1 - a_[:, yy == 0].mean(1)) - (1 - b_[:, yy == 0].mean(1))).mean()))
        summ["device_minus_original_bootstrap95"] = {"sensitivity": [float(np.percentile(dsens, 2.5)), float(np.percentile(dsens, 97.5))],
                                                     "specificity": [float(np.percentile(dspec, 2.5)), float(np.percentile(dspec, 97.5))],
                                                     "n_boot": B, "seed": sd.SEED_BOOT}
        R["recalibration"][n] = summ
    # set K: model output on real AliveCor recordings (descriptive)
    cm = pd.read_csv(out / "cinc_ids.csv"); pc = np.load(out / "predictions_cinc.npy").mean(0)
    R["cinc_predictions"] = {lab: {"n": int((cm.label == lab).sum()), "mean_pred": float(pc[(cm.label == lab).to_numpy()].mean()),
                                   "median_pred": float(np.median(pc[(cm.label == lab).to_numpy()]))} for lab in ("N", "A")}
    R["cinc_predictions"]["mimic_holdout_clean_ensemble"] = {"n": int(len(ens0)), "mean_pred": float(ens0.mean()),
                                                             "median_pred": float(np.median(ens0))}       # same 5-model ensemble
    R["observed_prevalence"] = float(y.mean())
    (out / "results.json").write_text(json.dumps(R, indent=2, default=float))
    log(f"written {out / 'results.json'}")


if __name__ == "__main__":
    main()
