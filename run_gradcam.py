#!/usr/bin/env python3
"""
run_gradcam.py. Grad-CAM + morphology-aligned attribution (method in
config/gradcam.py) for one experiment, on its holdout index ECGs.

  python run_gradcam.py --run-id rebuild1 [--workers 16]

Requires the frozen evaluation of the run (runs/<run>/evaluation/) to exist. Writes
runs/<run>/analyses/gradcam/ with gradcam_<model>.npy (ensemble profiles, float16, rows = ids.csv),
beats.json (usable beats per recording), regional_<model>.csv (per-recording regional means),
summary.json, figures and provenance.json. The steps run one after another, GPU Grad-CAM, then CPU
delineation, then alignment. Refuses to overwrite an existing output folder.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parent)).resolve()
sys.path.insert(0, str(ROOT / "config"))
import evaluation as ev
import gradcam as gc
import ecg_dataset as ds

MODELS = ("12lead", "lead1")
NAME = {"12lead": "12-lead", "lead1": "Lead I"}
GROUPS = ("TP", "FP", "TN", "FN")


def _delineate_task(path):
    sig = np.load(path)[:, 0].astype(float)
    return gc.delineate_lead1(sig)


def main():
    ap_ = argparse.ArgumentParser(); ap_.add_argument("--run-id", default="rebuild1")
    ap_.add_argument("--workers", type=int, default=16); ap_.add_argument("--batch", type=int, default=128)
    ap_.add_argument("--limit", type=int, default=None, help="TEST ONLY: first N holdout patients; needs --out")
    ap_.add_argument("--out", default=None, help="TEST ONLY: output folder")
    a = ap_.parse_args()
    if bool(a.limit) != bool(a.out):
        ap_.error("--limit and --out are test options and must be given together")
    run = ROOT / "runs" / a.run_id; data = ROOT / "data"
    if not (run / "evaluation" / "results.json").exists():
        sys.exit("the frozen holdout evaluation must exist first")
    out = Path(a.out) if a.out else run / "analyses" / "gradcam"
    if out.exists():
        sys.exit(f"{out} exists - move it aside deliberately to re-run")
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)

    H = pd.read_csv(run / "evaluation" / "holdout_predictions_ensemble.csv").sort_values("subject_id").reset_index(drop=True)
    lab = pd.read_csv(data / "metadata/cohort_rebuilt_labels.csv", usecols=["subject_id", "study_id", "split", "cad_chd"])
    chk = H.merge(lab, on="subject_id", suffixes=("", "_l"), validate="1:1")
    assert (chk.split == "test").all() and (chk.study_id == chk.study_id_l).all() and (chk.y_true == chk.cad_chd).all()
    P = {w: ev.load_fold_predictions(run, w) for w in MODELS}
    if a.limit:
        H = H.head(a.limit).reset_index(drop=True)
    y = H.y_true.to_numpy().astype(int)

    # groups from development-derived thresholds (mean of own-fold Youden on recalibrated OOF)
    thr, grp = {}, {}
    platt_col = {"12lead": "p12_platt", "lead1": "p1_platt"}
    for w in MODELS:
        o = P[w][0]; maps = ev.fit_platt_maps(o); rec = ev.platt_oof(o, maps)
        t = [ev.youden_threshold(o.y_true.to_numpy()[(o.fold == f).to_numpy()], rec[(o.fold == f).to_numpy()]) for f in range(5)]
        thr[w] = float(np.mean(t)); pos = H[platt_col[w]].to_numpy() >= thr[w]
        grp[w] = np.where(pos & (y == 1), "TP", np.where(pos & (y == 0), "FP", np.where(~pos & (y == 0), "TN", "FN")))
    out.mkdir(parents=True)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    (out / "provenance.json").write_text(json.dumps({"run": a.run_id, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "code": {f: sha(ROOT / f) for f in ("config/gradcam.py", "run_gradcam.py", "config/evaluation.py")},
        "group_thresholds_platt_scale": thr}, indent=2))
    H[["subject_id", "study_id", "y_true"]].assign(group_12lead=grp["12lead"], group_lead1=grp["lead1"]).to_csv(out / "ids.csv", index=False)

    # ---------------- 1. Grad-CAM on the GPU (one model at a time)
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    cache_root = data / ds.CACHE_SUBDIR
    for w in MODELS:
        paths = [ds.cache_path(cache_root, w, s) for s in H.study_id]
        acc = {L: np.zeros((len(H), 2500), np.float32) for L in gc.LAYERS}; maxdiff = 0.0
        for f in range(5):
            model = tf.keras.models.load_model(run / w / f"fold{f}.keras")
            ref = P[w][1].set_index("subject_id").loc[H.subject_id, f"p{f}"].to_numpy()
            recomputed = np.zeros(len(H))
            for i in range(0, len(H), a.batch):
                X = np.stack([np.load(p) for p in paths[i:i + a.batch]]).astype(np.float32)
                for L in gc.LAYERS:
                    prof, prob = gc.gradcam_batch(model, X, layer=L)
                    acc[L][i:i + a.batch] += prof
                    recomputed[i:i + a.batch] = prob
            # Identity check: the maps must come from exactly the evaluated model and patient order.
            # GPU arithmetic is not bit-reproducible (differences up to ~1e-3 observed). A wrong model
            # or row order gives differences ~1e-1 and visibly lower correlation.
            maxdiff = float(np.abs(recomputed - ref).max()); r = float(np.corrcoef(recomputed, ref)[0, 1])
            log(f"{w} fold {f}: Grad-CAM done | max |recomputed - saved prob| = {maxdiff:.2e}, Pearson = {r:.8f}")
            if maxdiff > 5e-3 or r < 0.99999:
                sys.exit(f"recomputed probabilities do not match the saved predictions (max {maxdiff}, r {r}) - stop")
            tf.keras.backend.clear_session(); del model
        for L in gc.LAYERS:
            np.save(out / f"gradcam_{w}_{L}.npy", (acc[L] / 5).astype(np.float16))
    log("Grad-CAM complete")

    # ---------------- 2. delineation on the CPU (Lead I of the cached input)
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    l1 = [str(ds.cache_path(cache_root, "lead1", s)) for s in H.study_id]
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("fork")) as ex:
        dl = list(ex.map(_delineate_task, l1, chunksize=64))
    (out / "beats.json").write_text(json.dumps({str(s): b for s, b in zip(H.study_id, dl)}))
    S = {"n_recordings": int(len(H)), "group_thresholds_platt_scale": thr, "layers": gc.LAYERS}
    if a.limit:
        S["TEST_RUN"] = f"first {a.limit} holdout patients only - not a result"

    # ---------------- 3. alignment and summaries: definition x layer (+ shifted-landmark control)
    SHIFT = int(0.4 * gc.FS)
    for DEF in ("fixed", "dwt"):
        beats = [d[DEF] for d in dl]
        usable = np.array([len(b) > 0 for b in beats])
        allb = np.array([b for bb in beats for b in bb], float)
        med = np.median(np.diff(allb, axis=1), axis=0); pts = gc.segment_points(med)
        SD = {"n_usable": int(usable.sum()), "n_excluded_no_beat": int((~usable).sum()), "n_beats": int(len(allb)),
              "median_durations_ms": {r: float(1000 * d / gc.FS) for r, d in zip(gc.REGIONS, med)},
              "duration_p5_p95_ms": {r: [float(1000 * np.percentile(np.diff(allb, axis=1)[:, k], q) / gc.FS) for q in (5, 95)]
                                     for k, r in enumerate(gc.REGIONS)},
              "aligned_points": {r: int(p) for r, p in zip(gc.REGIONS, pts)}}
        log(f"{DEF}: {usable.sum()} of {len(H)} recordings with >= 1 usable beat; median ms {SD['median_durations_ms']}")
        for L in gc.LAYERS:
            mean_prof = {}; SL = {}
            for w in MODELS:
                G = np.load(out / f"gradcam_{w}_{L}.npy").astype(np.float32)
                aligned = np.full((len(H), gc.N_ALIGNED), np.nan, np.float32); rows = []; shifted = []
                for i in np.where(usable)[0]:
                    aligned[i] = np.mean([gc.align_beat(G[i], b, pts) for b in beats[i]], axis=0)
                    rm = gc.regional_means(aligned[i], pts)
                    rows.append({"subject_id": int(H.subject_id[i]), "group": grp[w][i], **rm, **gc.regional_shares(rm)})
                    Gs = np.roll(G[i], -SHIFT)                       # landmarks +400 ms <=> profile shifted back
                    rms = gc.regional_means(np.mean([gc.align_beat(Gs, b, pts) for b in beats[i]], axis=0), pts)
                    shifted.append({"group": grp[w][i], **rms, **gc.regional_shares(rms)})
                reg = pd.DataFrame(rows); reg.to_csv(out / f"regional_{w}_{DEF}_{L}.csv", index=False)
                shf = pd.DataFrame(shifted)
                SL[w] = {g: {"n": int((reg.group == g).sum()),
                             **{r: {"mean": float(reg.loc[reg.group == g, r].mean()), "sd": float(reg.loc[reg.group == g, r].std()),
                                    "share_mean": float(reg.loc[reg.group == g, f"{r}_share"].mean()),
                                    "share_n": int(reg.loc[reg.group == g, f"{r}_share"].notna().sum()),
                                    "share_sd": float(reg.loc[reg.group == g, f"{r}_share"].std()),
                                    "shifted_control_mean": float(shf.loc[shf.group == g, r].mean()),
                                    "shifted_control_share_mean": float(shf.loc[shf.group == g, f"{r}_share"].mean())} for r in gc.REGIONS}}
                         for g in GROUPS}
                mean_prof[w] = {g: np.nanmean(aligned[(grp[w] == g) & usable], axis=0) for g in GROUPS}
                np.save(out / f"aligned_mean_{w}_{DEF}_{L}.npy", np.stack([mean_prof[w][g] for g in GROUPS]))
            SL["pearson_between_models"] = {g: float(np.corrcoef(mean_prof["12lead"][g], mean_prof["lead1"][g])[0, 1]) for g in GROUPS}
            SL["pearson_between_groups"] = {w: {f"{g1}-{g2}": float(np.corrcoef(mean_prof[w][g1], mean_prof[w][g2])[0, 1])
                                                for i, g1 in enumerate(GROUPS) for g2 in GROUPS[i + 1:]} for w in MODELS}
            SD[L] = SL
            figures(out, mean_prof, pts, SL, f"{DEF}_{L}")
        S[DEF] = SD
    S["primary"] = "fixed (R/QRS-anchored) regions; dwt regions are a sensitivity analysis"
    (out / "summary.json").write_text(json.dumps(S, indent=2))
    log(f"written: {out}")


def figures(out, mean_prof, pts, S, L):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    edges = np.concatenate([[0], np.cumsum(pts)])
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), constrained_layout=True, sharey=True)
    for i, w in enumerate(MODELS):
        for r in range(5):
            ax[i].axvspan(edges[r], edges[r + 1], color=f"C{r}", alpha=0.07)
            ax[i].text((edges[r] + edges[r + 1]) / 2, 1.02, gc.REGIONS[r], ha="center", fontsize=8, transform=ax[i].get_xaxis_transform())
        for g in GROUPS:
            ax[i].plot(mean_prof[w][g], label=f"{g} (n={S[w][g]['n']:,})")
        ax[i].set_title(f"{NAME[w]}: mean aligned Grad-CAM by outcome (holdout; {L})", fontsize=9, pad=14)
        ax[i].set_xlabel("normalised cardiac cycle (200 points)"); ax[i].legend(fontsize=7)
    ax[0].set_ylabel("mean normalised Grad-CAM")
    fig.savefig(out / f"gradcam_aligned_profiles_{L}.png", dpi=120); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), constrained_layout=True, sharey=True)
    for i, w in enumerate(MODELS):
        xs = np.arange(5)
        for j, g in enumerate(GROUPS):
            ax[i].bar(xs + (j - 1.5) * 0.2, [S[w][g][r]["share_mean"] for r in gc.REGIONS], 0.2,
                      yerr=[S[w][g][r]["share_sd"] for r in gc.REGIONS], capsize=2, label=g, error_kw={"lw": 0.6})
        ax[i].set_xticks(xs); ax[i].set_xticklabels(gc.REGIONS); ax[i].set_title(f"{NAME[w]}: regional SHARE of attribution, {L} (mean +/- SD)", fontsize=9)
        ax[i].legend(fontsize=7)
    fig.savefig(out / f"gradcam_regional_{L}.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
