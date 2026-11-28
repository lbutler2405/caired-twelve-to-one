#!/usr/bin/env python3
"""
run_stress_device_a3.py. Third set of Lead I robustness conditions (defined in config/stress_device_a3.py).

  python run_stress_device_a3.py --stage build [--workers 6]   # CPU: all conditions, holdout
  python run_stress_device_a3.py --stage infer                  # GPU: 5 fold models
  python run_stress_device_a3.py --stage analyse                # CPU: metrics

Writes runs/rebuild1/analyses/stress_device_a3/. Reads (never writes) the verified device-condition outputs in
runs/rebuild1/analyses/stress_device/. Test options --limit/--out for development only.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parent)).resolve()
sys.path.insert(0, str(ROOT / "config")); sys.path.insert(0, str(ROOT))
import run_stress_device as rsd          # helpers only: _pipeline, _check_clean, _holdout_frame, RAW
import stress_device_a3 as a3
import evaluation as ev
import stats as st

TOL = rsd.TOL
NAMES = [n for n, _ in a3.conditions()]
SPECS = dict(a3.conditions())
log = rsd.log


def _build_one(args):
    study_id, path = args
    import wfdb
    rec = wfdb.rdrecord(str(rsd.RAW / path))
    if rec.fs != a3.FS or rec.p_signal.shape[0] != a3.sd.N:
        raise ValueError(f"unexpected record format for {study_id}")
    i = rec.sig_name.index("I")
    x = rec.p_signal[:, i]
    if not np.isfinite(x).all():
        raise ValueError(f"Lead I non-finite for QC-passing record {study_id}")
    return {n: rsd._pipeline(a3.degrade({"I": x}, SPECS[n])) for n in NAMES}


def _build(H, outdir, workers, a2dir):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    if outdir.exists() or outdir.with_name(outdir.name + ".partial").exists():
        sys.exit(f"{outdir} (or .partial) exists - move it aside deliberately to rebuild")
    tmp = outdir.with_name(outdir.name + ".partial"); tmp.mkdir(parents=True)
    rl = pd.read_csv(rsd.RAW / "record_list.csv", usecols=["study_id", "path"]).set_index("study_id").path
    arrs = {n: np.lib.format.open_memmap(tmp / f"{n}.npy", mode="w+", dtype=np.float32, shape=(len(H), 2500, 1)) for n in NAMES}
    tasks = [(int(s), rl[s]) for s in H.study_id]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
        for i, res in enumerate(ex.map(_build_one, tasks, chunksize=32)):
            for n in NAMES:
                arrs[n][i, :, 0] = res[n]
            if (i + 1) % 10000 == 0:
                log(f"built {i + 1}/{len(H)}")
    d = rsd._check_clean(arrs["clean"], list(H.study_id))
    log(f"clean vs cached Lead I input: max abs diff {d:.2e}")
    if d > 1e-5:
        sys.exit("rebuilt clean Lead I does not match the cached model input - stop")
    ref = np.load(a2dir / "inputs" / "filt_hi05_causal.npy", mmap_mode="r")
    d2 = max(float(np.abs(np.asarray(ref[i0:min(i0 + 5000, len(H))]) - arrs["a3_repro_hi05_causal"][i0:min(i0 + 5000, len(H))]).max())
             for i0 in range(0, len(H), 5000))
    log(f"repro hi05 causal vs second-set input: max abs diff {d2:.2e}")
    if d2 > 1e-6:
        sys.exit("rebuilt hi05 causal does not match the second-set input - stop")
    for n in NAMES:
        arrs[n].flush()
    del arrs
    tmp.rename(outdir)


def _provenance(out, stage):
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    p = out / "provenance.json"
    P = json.loads(p.read_text()) if p.exists() else {}
    P[stage] = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "W6": a3.W6, "self_check": a3.self_check(),
                "code": {f: sha(ROOT / f) for f in ("config/stress_device_a3.py", "config/stress_device.py",
                                                     "run_stress_device_a3.py", "run_stress_device.py", "config/ecg_preprocess.py",
                                                     "config/evaluation.py", "config/stats.py")}}
    p.write_text(json.dumps(P, indent=2, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["build", "infer", "analyse"], required=True)
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--run-id", default="rebuild1")
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if bool(a.limit) != bool(a.out):
        ap.error("--limit and --out are test options and must be given together")
    a3.self_check()
    run = ROOT / "runs" / a.run_id
    a2dir = run / "analyses" / "stress_device"
    if not (a2dir / "results.json").exists():
        sys.exit("second-set results must exist first")
    out = Path(a.out) if a.out else run / "analyses" / "stress_device_a3"
    out.mkdir(parents=True, exist_ok=True)
    H = rsd._holdout_frame(run, a.limit)
    a2ids = pd.read_csv(a2dir / "ids.csv").head(len(H))
    assert (a2ids.subject_id.to_numpy() == H.subject_id.to_numpy()).all(), "second-set row order differs"
    assert (a2ids.study_id.to_numpy() == H.study_id.to_numpy()).all(), "second-set study_id differs"

    if a.stage == "build":
        _build(H, out / "inputs", a.workers, a2dir)
        H[["subject_id", "study_id", "y_true"]].to_csv(out / "ids.csv", index=False)
        _provenance(out, "build"); log("build complete"); return

    if a.stage == "infer":
        if (out / "predictions_holdout.npz").exists():
            sys.exit("predictions exist - move aside deliberately to re-run")
        import tensorflow as tf
        for g in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(g, True)
        ids = pd.read_csv(out / "ids.csv"); assert (ids.subject_id.to_numpy() == H.subject_id.to_numpy()).all()
        assert (ids.study_id.to_numpy() == H.study_id.to_numpy()).all()
        _, P_hold = ev.load_fold_predictions(run, "lead1")
        ref_h = P_hold.set_index("subject_id").loc[H.subject_id]
        a2ph = np.load(a2dir / "predictions_holdout.npz")["filt_hi05_causal"][:, :len(H)]
        ph = {n: np.zeros((5, len(H)), np.float32) for n in NAMES}
        for f in range(5):
            m = tf.keras.models.load_model(run / "lead1" / f"fold{f}.keras")
            for n in NAMES:
                X = np.load(out / "inputs" / f"{n}.npy", mmap_mode="r")[:len(H)]
                ph[n][f] = m.predict(X, batch_size=256, verbose=0).ravel()
            d = float(np.abs(ph["clean"][f] - ref_h[f"p{f}"].to_numpy()).max())
            d2 = float(np.abs(ph["a3_repro_hi05_causal"][f] - a2ph[f]).max())
            log(f"fold {f}: clean vs saved max diff {d:.2e}; repro hi05 causal vs the second set max diff {d2:.2e}")
            if d > TOL or d2 > TOL:
                sys.exit(f"fold {f}: reproduction check failed - stop")
            tf.keras.backend.clear_session(); del m
        np.savez(out / "predictions_holdout.npz", **ph)
        _provenance(out, "infer"); log("inference complete"); return

    analyse(run, out, H, a2dir, full=not a.limit)


def analyse(run, out, H, a2dir, full=True):
    from scipy.stats import spearmanr
    E = json.loads((run / "evaluation" / "results.json").read_text())
    maps = {int(k): np.asarray(v, float) for k, v in E["platt_maps"]["lead1"].items()}
    thr = [float(r["threshold"]) for r in E["D_operating"]["lead1"]["youden"]["holdout_per_fold"]]
    platt = lambda b, p: ev._sigmoid(ev.lp_logistic(b, ev._logit(p)))
    y = H.y_true.to_numpy().astype(int)
    ph = dict(np.load(out / "predictions_holdout.npz"))
    ens0 = ph["clean"].mean(0)
    R = {"n": int(len(H)), "cases": int(y.sum()), "plan": "config/stress_device_a3.py", "conditions": {}}
    cls0 = [platt(maps[f], ph["clean"][f]) >= thr[f] for f in range(5)]
    for n in NAMES:
        ens = ph[n].mean(0); b = ev.auc_block(y, ens, with_ap=False); dc = st.delong_test(y, ens, ens0)
        cls = [platt(maps[f], ph[n][f]) >= thr[f] for f in range(5)]
        R["conditions"][n] = {**b, "delta_vs_clean": dc, "spearman_vs_clean": float(spearmanr(ens, ens0)[0]),
                              "reclassified_mean": float(np.mean([(c != c0).mean() for c, c0 in zip(cls, cls0)])),
                              "sens_mean": float(np.mean([c[y == 1].mean() for c in cls])),
                              "spec_mean": float(np.mean([1 - c[y == 0].mean() for c in cls])), "mean_pred": float(ens.mean())}
    if full:
        C2 = json.loads((a2dir / "results.json").read_text())["conditions"]
        assert abs(R["conditions"]["clean"]["auc"] - C2["clean"]["auc"]) < 1e-6, "clean AUC differs from the second set"
        assert abs(R["conditions"]["a3_repro_hi05_causal"]["auc"] - C2["filt_hi05_causal"]["auc"]) < 1e-4, "repro AUC differs"
        loss = lambda n, src=R["conditions"]: src["clean"]["auc"] - src[n]["auc"]
        def band_phase(sec):
            c, mg, pn = loss(f"a3_{sec}_causal"), loss(f"a3_{sec}_magnitude"), loss(f"a3_{sec}_phase_nodelay")
            if c <= 0.010:
                return "not classified (causal loss <= 0.010)"
            if pn >= 0.8 * c and mg <= 0.010:
                return "phase"
            if mg >= 0.8 * c and pn <= 0.010:
                return "band"
            return "mixed"
        attr = {}
        for casc, (hp, lp) in (("hi05", ("hp05o4", "lp40o4")), ("hi1_25", ("hp1o4", "lp25o4"))):
            L = loss(f"filt_{casc}_causal", C2)
            row = {"cascade_causal_loss": L}
            for sec in (hp, lp):
                l = loss(f"a3_{sec}_causal"); c = R["conditions"][f"a3_{sec}_causal"]["delta_vs_clean"]
                row[sec] = {"causal_loss": l, "causal_delta_ci": [float(c["diff_lo"]), float(c["diff_hi"])],
                            "magnitude_loss": loss(f"a3_{sec}_magnitude"),
                            "phase_nodelay_loss": loss(f"a3_{sec}_phase_nodelay"), "fraction_of_cascade": l / L,
                            "accounts_for": bool(l >= 0.8 * L), "contributes": bool(l > 0.010),
                            "band_or_phase": band_phase(sec)}
            A, B = row[hp], row[lp]
            if A["accounts_for"] and B["accounts_for"]:
                j = "either corner alone suffices"
            elif A["accounts_for"] and not B["contributes"]:
                j = f"attributable to {hp}"
            elif B["accounts_for"] and not A["contributes"]:
                j = f"attributable to {lp}"
            elif A["contributes"] and B["contributes"]:
                j = "both corners"
            elif not A["contributes"] and not B["contributes"]:
                j = "not attributable to a single corner"
            else:
                j = "one corner contributes without accounting for the loss; the other does not contribute"
            row["joint_reading"] = j
            row["sum_of_section_losses"] = A["causal_loss"] + B["causal_loss"]
            attr[casc] = row
        R["attribution_Q1"] = attr
        R["order_Q2"] = {f"order_{k}": loss(f"a3_hp05o{k}_causal") for k in (1, 2, 4)}
        R["order_Q2"]["second_set_lo05_causal_loss"] = loss("filt_lo05_causal", C2)     # hp05o1 = HP section of lo05
        o = R["order_Q2"]; R["order_Q2"]["monotone_in_point_estimates"] = bool(o["order_1"] <= o["order_2"] <= o["order_4"])
        lo05 = np.load(a2dir / "predictions_holdout.npz")["filt_lo05_causal"][:, :len(H)].mean(0)
        R["watch_Q3"] = {f"o{k}": {"causal_loss": loss(f"a3_watchm_o{k}_causal"), "magnitude_loss": loss(f"a3_watchm_o{k}_magnitude"),
                                   "causal_vs_lo05_causal": st.delong_test(y, ph[f"a3_watchm_o{k}_causal"].mean(0), lo05)}
                         for k in a3.WATCH_ORDERS}
        R["watch_Q3"]["second_set_lo05_causal_loss"] = loss("filt_lo05_causal", C2)
        R["watch_design"] = a3.watch_design()
    (out / "results.json").write_text(json.dumps(R, indent=2, default=float))
    log(f"written {out / 'results.json'}")


if __name__ == "__main__":
    main()
