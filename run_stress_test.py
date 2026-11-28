#!/usr/bin/env python3
"""
run_stress_test.py. Lead I stress test (defined in config/stress_test.py).

  python run_stress_test.py --stage build   [--workers 8]   # CPU: degraded inputs -> cache
  python run_stress_test.py --stage infer                   # GPU: fold models -> predictions + results

Requires the frozen evaluation of rebuild1. Writes runs/rebuild1/analyses/stress_test/
(inputs/<condition>.npy (n, 2500, 1) float32 in holdout order of ids.csv, predictions.csv,
results.json, figure, provenance.json). Test options --limit/--out for development only.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parent)).resolve()
sys.path.insert(0, str(ROOT / "config"))
import stress_test as stt
import ecg_preprocess as ep
import evaluation as ev
import stats as st

RAW = ROOT / "data/raw/mimic-iv-ecg-diagnostic-electrocardiogram"
_G = {}


def _build_one(args):
    """Worker: read one raw record, return {condition: (2500,) float32} for all conditions."""
    study_id, path = args
    import wfdb
    rec = wfdb.rdrecord(str(RAW / path))
    if rec.fs != stt.FS_RAW or rec.p_signal.shape[0] != stt.N_RAW:
        raise ValueError(f"unexpected record format for {study_id}")
    names = list(rec.sig_name)
    lead_i = rec.p_signal[:, names.index("I")]; avf = rec.p_signal[:, names.index("aVF")]
    if not (np.isfinite(lead_i).all() and np.isfinite(avf).all()):
        raise ValueError(f"non-finite raw Lead I/aVF for QC-passing record {study_id}")
    out = {}
    for name, spec in stt.conditions():
        x = stt.degrade(lead_i, avf, spec, _G["noise"], study_id, ep._bandpass)
        out[name] = ep._finish(ep._bandpass(x[:, None], stt.FS_RAW), stt.FS_RAW, zscore=False)[:, 0]
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["build", "infer"], required=True)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--run-id", default="rebuild1")
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if bool(a.limit) != bool(a.out):
        ap.error("--limit and --out are test options and must be given together")
    run = ROOT / "runs" / a.run_id
    if not (run / "evaluation" / "results.json").exists():
        sys.exit("the frozen holdout evaluation must exist first")
    out = Path(a.out) if a.out else run / "analyses" / "stress_test"
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    H = pd.read_csv(run / "evaluation" / "holdout_predictions_ensemble.csv").sort_values("subject_id").reset_index(drop=True)
    if a.limit:
        H = H.head(a.limit).reset_index(drop=True)
    names = [n for n, _ in stt.conditions()]

    if a.stage == "build":
        if (out / "inputs").exists() or (out / "inputs.partial").exists():
            sys.exit(f"{out / 'inputs'} (or inputs.partial) exists - move it aside deliberately to rebuild")
        tmp = out / "inputs.partial"; tmp.mkdir(parents=True)
        rl = pd.read_csv(RAW / "record_list.csv", usecols=["study_id", "path"]).set_index("study_id").path
        _G["noise"] = stt.load_noise(ROOT / "data/raw/nstdb")
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing as mp
        tasks = [(int(s), rl[s]) for s in H.study_id]
        # written straight to disk (memory-mapped .npy). Holding all conditions in RAM (~11 GB) alongside
        # training caused an out-of-memory kill
        arrs = {n: np.lib.format.open_memmap(tmp / f"{n}.npy", mode="w+", dtype=np.float32, shape=(len(H), 2500, 1)) for n in names}
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("fork")) as ex:
            for i, res in enumerate(ex.map(_build_one, tasks, chunksize=32)):
                for n in names:
                    arrs[n][i, :, 0] = res[n]
                if (i + 1) % 5000 == 0:
                    log(f"built {i + 1}/{len(H)}")
        # sanity: the rebuilt 'clean' input must equal the cached Lead I input used in evaluation
        import ecg_dataset as ds
        cached = np.stack([np.load(ds.cache_path(ROOT / "data" / ds.CACHE_SUBDIR, "lead1", s)) for s in H.study_id])
        d = float(np.abs(cached - arrs["clean"]).max())
        log(f"clean condition vs cached Lead I input: max abs diff {d:.2e}")
        if d > 1e-5:
            sys.exit("rebuilt clean Lead I does not match the cached model input - stop")
        for n in names:
            arrs[n].flush()
        del arrs
        tmp.rename(out / "inputs")
        H[["subject_id", "study_id", "y_true"]].to_csv(out / "ids.csv", index=False)
        sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
        (out / "provenance.json").write_text(json.dumps({"built": time.strftime("%Y-%m-%dT%H:%M:%S"), "conditions": stt.conditions(),
            "code": {f: sha(ROOT / f) for f in ("config/stress_test.py", "run_stress_test.py", "config/ecg_preprocess.py")},
            "nstdb_sha256": {f: sha(ROOT / "data/raw/nstdb" / f) for f in ("bw.dat", "em.dat", "ma.dat")}}, indent=2, default=str))
        log("build complete")
        return

    # ---------------- infer (GPU)
    if (out / "results.json").exists():
        sys.exit("results exist - move aside deliberately to re-run")
    ids = pd.read_csv(out / "ids.csv"); assert (ids.subject_id.to_numpy() == H.subject_id.to_numpy()).all()
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    y = H.y_true.to_numpy().astype(int)
    P = ev.load_fold_predictions(run, "lead1")
    ref = P[1].set_index("subject_id").loc[H.subject_id]
    preds = {n: np.zeros((5, len(H))) for n in names}
    for f in range(5):
        m = tf.keras.models.load_model(run / "lead1" / f"fold{f}.keras")
        for n in names:
            X = np.load(out / "inputs" / f"{n}.npy", mmap_mode="r")
            preds[n][f] = m.predict(X, batch_size=256, verbose=0).ravel()
        d = float(np.abs(preds["clean"][f] - ref[f"p{f}"].to_numpy()).max()); r = float(np.corrcoef(preds["clean"][f], ref[f"p{f}"])[0, 1])
        log(f"fold {f}: clean predictions vs saved holdout predictions: max diff {d:.2e}, r {r:.8f}")
        if d > 5e-3 or r < 0.99999:
            sys.exit("clean-condition predictions do not reproduce the saved predictions - stop")
        tf.keras.backend.clear_session(); del m
    p12 = H.p12.to_numpy()
    E = json.loads((run / "evaluation" / "results.json").read_text())
    thr = [float(r["threshold"]) for r in E["D_operating"]["lead1"]["youden"]["holdout_per_fold"]]
    assert len(thr) == 5
    # thresholds are on the per-fold Platt-recalibrated scale (frozen evaluation), so raw scores are mapped first
    pmaps = {int(k): np.asarray(v, float) for k, v in E["platt_maps"]["lead1"].items()}
    platt = lambda f, p: ev._sigmoid(ev.lp_logistic(pmaps[f], ev._logit(p)))
    ref_op = E["D_operating"]["lead1"]["youden"]["holdout_per_fold"]
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    R = {"n": int(len(H)), "cases": int(y.sum()), "note": "descriptive; plan in config/stress_test.py", "conditions": {}}
    rows = []
    for n in names:
        ens = preds[n].mean(0)
        b = ev.auc_block(y, ens, with_ap=False)
        dc = st.delong_test(y, ens, preds["clean"].mean(0)); d12 = st.delong_test(y, ens, p12)
        per = [float(roc_auc_score(y, preds[n][f])) for f in range(5)]
        ens0 = preds["clean"].mean(0); ad = np.abs(ens - ens0)
        op = []
        for f in range(5):
            c1 = platt(f, preds[n][f]) >= thr[f]; c0 = platt(f, preds["clean"][f]) >= thr[f]
            if n == "clean" and not a.limit:
                s_, sp_ = float(c0[y == 1].mean()), float(1 - c0[y == 0].mean())
                if abs(s_ - ref_op[f]["sensitivity"]) > 2e-3 or abs(sp_ - ref_op[f]["specificity"]) > 2e-3:
                    sys.exit(f"fold {f}: clean operating point does not reproduce the frozen evaluation - stop")
            op.append((float((c1 != c0).mean()), float(c1[y == 1].mean()), float(1 - c1[y == 0].mean())))
        op = np.array(op)
        agree = {"spearman_vs_clean": float(spearmanr(ens, ens0)[0]), "mean_abs_diff": float(ad.mean()),
                 "median_abs_diff": float(np.median(ad)),
                 "youden_per_fold": {k: {"mean": float(op[:, j].mean()), "min": float(op[:, j].min()), "max": float(op[:, j].max())}
                                     for j, k in enumerate(("reclassified", "sensitivity", "specificity"))}}
        R["conditions"][n] = {**b, "delta_vs_clean_lead1": dc, "delta_vs_clean_12lead": d12,
                              "per_fold_auc_mean": float(np.mean(per)), "per_fold_auc_range": [min(per), max(per)],
                              "mean_pred": float(ens.mean()), **agree}
        rows.append({"condition": n, "auc": b["auc"], "lo": b["auc_lo"], "hi": b["auc_hi"], "delta_vs_clean": dc["diff"],
                     "delta_lo": dc["diff_lo"], "delta_hi": dc["diff_hi"], "mean_pred": float(ens.mean()),
                     "spearman": agree["spearman_vs_clean"], "mean_abs_diff": agree["mean_abs_diff"],
                     "reclassified": agree["youden_per_fold"]["reclassified"]["mean"],
                     "sens": agree["youden_per_fold"]["sensitivity"]["mean"], "spec": agree["youden_per_fold"]["specificity"]["mean"]})
    pd.DataFrame(rows).to_csv(out / "stress_summary.csv", index=False)
    R["reference_12lead_clean_auc"] = float(ev.auc_block(y, p12, with_ap=False)["auc"])
    (out / "results.json").write_text(json.dumps(R, indent=2, default=float))
    pd.DataFrame({"subject_id": H.subject_id, **{f"p_{n}": preds[n].mean(0) for n in names}}).to_csv(out / "predictions.csv", index=False)
    figure(out, pd.DataFrame(rows), R)
    log(f"written: {out}")


def figure(out, df, R):
    """Figure from stress_summary.csv/results.json only (can be regenerated without re-running inference)."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.4), constrained_layout=True, sharey=True)
    clean = df[df.condition == "clean"].iloc[0]; ref12 = R["reference_12lead_clean_auc"]
    for a_ in ax:
        a_.axhline(ref12, color="0.25", ls=":", lw=1, label=f"clean 12-lead {ref12:.3f}")
        a_.axhline(clean.auc, color="0.25", ls="--", lw=1, label=f"clean Lead I {clean.auc:.3f}")
        a_.axhline(0.792, color="0.55", ls="-.", lw=1, label="age and sex only 0.792")
    ax_ = pd.concat([df[df.condition.str.startswith("axis")], df[df.condition == "clean"]])
    th = [0 if c == "clean" else int(c.split("_")[1].replace("deg", "")) for c in ax_.condition]
    ax_ = ax_.assign(theta=th).sort_values("theta")
    ax[0].errorbar(ax_.theta, ax_.auc, yerr=[ax_.auc - ax_.lo, ax_.hi - ax_.auc], fmt="o-", color="#7b3294")
    ax[0].set_xlabel("axis deviation from Lead I (degrees)\n(positive = inferior; 60 = approx. Lead II)")
    ax[0].set_title("A. Electrode-axis deviation\n(mixed lead)", fontsize=9)
    cols = {"bw": "#1b9e77", "em": "#d95f02", "ma": "#386cb0"}
    for nt in ("bw", "em", "ma"):
        d = pd.concat([df[df.condition.str.startswith(nt + "_") & ~df.condition.str.contains("fixed")]])
        snr = [int(c.split("_")[1].replace("dB", "")) for c in d.condition]
        ax[1].errorbar(snr, d.auc, yerr=[d.auc - d.lo, d.hi - d.auc], fmt="o-", color=cols[nt],
                       label={"bw": "baseline wander", "em": "electrode motion", "ma": "muscle artefact"}[nt])
    ax[1].invert_xaxis(); ax[1].set_xlabel("in-band SNR (dB)\n(reversed: more noise to the right)")
    ax[1].set_title("B. Recorded noise (MIT-BIH NSTDB),\nrelative to each patient's signal", fontsize=9)
    lab = {"amp_x0.75": "amplitude x0.75", "amp_x0.5": "amplitude x0.5", "polarity_inverted": "polarity inverted",
           "devfilter_causal_0p5_40Hz": "causal filter 0.5-40 Hz", "devfilter_causal_1_25Hz": "causal filter 1-25 Hz",
           "mains_50Hz": "mains 50 Hz", "mains_60Hz": "mains 60 Hz", "bw_fixed12dB": "baseline wander, fixed",
           "em_fixed12dB": "electrode motion, fixed", "ma_fixed12dB": "muscle artefact, fixed", "combined_wearable": "combined scenario"}
    oth = df[df.condition.isin(list(lab))].set_index("condition").loc[list(lab)].reset_index()
    ax[2].errorbar(range(len(oth)), oth.auc, yerr=[oth.auc - oth.lo, oth.hi - oth.auc], fmt="o", color="#b2182b")
    ax[2].set_xticks(range(len(oth))); ax[2].set_xticklabels([lab[c] for c in oth.condition], rotation=55, ha="right", fontsize=8)
    ax[2].set_title("C. Amplitude, polarity, device filters,\nmains, fixed-level noise, combined", fontsize=9)
    ax[0].set_ylabel("AUC, Lead I ensemble (holdout, DeLong 95% CI)")
    for a_ in ax: a_.legend(fontsize=7, loc="lower left")
    fig.suptitle(f"Lead I robustness analysis (holdout n={R['n']:,}; trained models applied unchanged)", fontsize=10)
    fig.savefig(out / "stress_test.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
