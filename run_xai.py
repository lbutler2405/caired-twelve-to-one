#!/usr/bin/env python3
"""
run_xai.py. Explainability tests T1-T4 (settings in config/xai.py).
Post hoc and descriptive. The holdout is used for evaluation only.

  python run_xai.py --part occlusion       (GPU)  -> runs/rebuild1/analyses/xai/occlusion/
  python run_xai.py --part randomisation   (GPU)  -> runs/rebuild1/analyses/xai/randomisation/
  python run_xai.py --part focality        (CPU)  -> runs/rebuild1/analyses/xai/focality/
  python run_xai.py --part statements      (CPU)  -> runs/rebuild1/analyses/xai/statements/
  test: add --limit N --out <folder>

Each part writes results.json (aggregates only) and provenance.json. Patient-level arrays are named predictions_*.npz
(do not share). Refuses to overwrite an existing output folder.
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
import stats as st
import xai

RUN = ROOT / "runs" / "rebuild1"
GC = RUN / "analyses" / "gradcam"
MODELS = ("12lead", "lead1")
GROUPS = ("TP", "FP", "TN", "FN")
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_common(limit=None):
    H = pd.read_csv(RUN / "evaluation" / "holdout_predictions_ensemble.csv").sort_values("subject_id").reset_index(drop=True)
    ids = pd.read_csv(GC / "ids.csv")                          # same order as the Grad-CAM arrays (sorted subject_id)
    assert (ids.subject_id.to_numpy() == H.subject_id.to_numpy()).all() and (ids.study_id.to_numpy() == H.study_id.to_numpy()).all()
    B = json.loads((GC / "beats.json").read_text())
    beats = [B[str(s)]["fixed"] for s in H.study_id]
    usable = np.array([len(b) > 0 for b in beats])
    assert usable.sum() == 31357 or limit, usable.sum()
    allb = np.array([b for bb in beats for b in bb], float)
    pts = gc.segment_points(np.median(np.diff(allb, axis=1), axis=0))
    return H, ids, beats, usable, pts


def auc_ci(y, s):
    a, (lo, hi) = st.roc_auc_delong(y, s)
    return {"auc": a, "lo": lo, "hi": hi}


def paired(y, s1, s2):
    d = st.delong_test(y, s1, s2)
    return {"diff": d["diff"], "lo": d["diff_lo"], "hi": d["diff_hi"], "p": d["p"]}


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


# ------------------------------------------------------------------------------------------------ T1 occlusion
def part_occlusion(out, limit, batch):
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    H, ids, beats, usable, _ = load_common(limit)
    idx = np.where(usable)[0][:limit] if limit else np.where(usable)[0]
    y = H.y_true.to_numpy().astype(int)[idx]
    sets = list(xai.REGION_SETS)
    conds = ["clean"] + sets + [f"{r}_shift" for r in sets] + [f"{r}_tp" for r in sets]
    W = {}
    for c in conds[1:]:
        rs, ctl = (c.rsplit("_", 1) if c.endswith(("_shift", "_tp")) else (c, None))
        W[c] = [xai.windows(beats[i], rs, ctl) for i in idx]
    interior = 2500 - 2 * xai.EDGE
    frac = {c: float(np.mean([sum(e - a for a, e in w) for w in W[c]]) / interior) for c in W}
    nb = np.array([len(beats[i]) for i in idx])
    tp_cov = {r: float(np.mean([len(W[f"{r}_tp"][j]) / nb[j] for j in range(len(idx))])) for r in sets}
    log(f"{len(idx)} ECGs; fraction of interior occluded: " + ", ".join(f"{c} {v:.3f}" for c, v in frac.items()))
    cache = ROOT / "data" / ds.CACHE_SUBDIR
    P, energy = {}, {}
    CH = 2048
    for w in MODELS:
        C = 12 if w == "12lead" else 1
        X = np.empty((len(idx), 2500, C), np.float32)
        for j, s in enumerate(H.study_id.to_numpy()[idx]):
            X[j] = np.load(ds.cache_path(cache, w, s))
        _, hold = ev.load_fold_predictions(RUN, w)
        ref = hold.set_index("subject_id").loc[H.subject_id.to_numpy()[idx]]
        assert (ref.y_true.to_numpy().astype(int) == y).all()
        models = [tf.keras.models.load_model(RUN / w / f"fold{f}.keras") for f in range(5)]
        P[w] = np.zeros((5, len(conds), len(idx)), np.float32)
        en = np.zeros((len(conds), len(idx)), np.float32)
        buf = np.empty((CH, 2500, C), np.float32)
        for i0 in range(0, len(idx), CH):
            i1 = min(i0 + CH, len(idx)); m_ = i1 - i0
            tot = np.square(X[i0:i1, xai.EDGE:2500 - xai.EDGE]).sum(axis=(1, 2))
            for ci, c in enumerate(conds):
                buf[:m_] = X[i0:i1]
                if c != "clean":
                    for j in range(m_):
                        xai.occlude(buf[j], W[c][i0 + j], inplace=True)
                    en[ci, i0:i1] = np.square(buf[:m_] - X[i0:i1]).sum(axis=(1, 2)) / np.maximum(tot, 1e-12)
                for f, m in enumerate(models):
                    P[w][f, ci, i0:i1] = m.predict(buf[:m_], batch_size=batch, verbose=0).ravel()
            log(f"{w}: {i1} of {len(idx)} ECGs")
        for f in range(5):     # identity check against the saved holdout predictions of each fold model
            d = float(np.abs(P[w][f, 0] - ref[f"p{f}"].to_numpy()).max()); r = float(np.corrcoef(P[w][f, 0], ref[f"p{f}"])[0, 1])
            log(f"{w} fold {f}: clean max |diff| vs saved = {d:.2e}, r = {r:.7f}")
            if d > 5e-3 or r < 0.99999:
                sys.exit("clean predictions do not match the saved holdout predictions - stop")
        energy[w] = {c: float(np.mean(en[ci])) for ci, c in enumerate(conds)}
        np.savez_compressed(out / f"predictions_occlusion_{w}.npz", subject_id=H.subject_id.to_numpy()[idx], y=y,
                            conds=np.array(conds), P=P[w])
        del X, buf, models; tf.keras.backend.clear_session()
    R = {"n": int(len(idx)), "cases": int(y.sum()), "note": "AUCs on the 31,357 holdout ECGs with >= 1 usable beat",
         "fraction_interior_occluded": frac, "tp_control_beat_coverage": tp_cov,
         "usable_beats_per_ecg_median": float(np.median(nb)), "relative_energy_removed": energy, "conditions": conds,
         "qrs_pad_ms": xai.QRS_PAD * 4}
    lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
    for w in MODELS:
        E = P[w].mean(axis=0)                                    # ensemble = mean probability of the 5 fold models
        clean = E[0]; Rw = {"clean": auc_ci(y, clean)}
        for ci, c in enumerate(conds[1:], start=1):
            d = {**auc_ci(y, E[ci]), "vs_clean": paired(y, E[ci], clean), "spearman_vs_clean": spearman(E[ci], clean),
                 "mean_logit_change_cases": float(np.mean(lg(E[ci][y == 1]) - lg(clean[y == 1]))),
                 "mean_logit_change_controls": float(np.mean(lg(E[ci][y == 0]) - lg(clean[y == 0]))),
                 "mean_prob": float(E[ci].mean())}
            if c in sets:
                d["vs_shift_control"] = paired(y, E[ci], E[conds.index(c + "_shift")])
                d["vs_tp_control"] = paired(y, E[ci], E[conds.index(c + "_tp")])
            Rw[c] = d
        R[w] = Rw
    (out / "results.json").write_text(json.dumps(R, indent=1))


# ------------------------------------------------------------------------------------------------ T2 randomisation
def part_randomisation(out, limit, batch):
    import tensorflow as tf
    from scipy.stats import spearmanr
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    tf.keras.utils.set_random_seed(xai.SEED)
    H, ids, beats, usable, pts = load_common(limit)
    rng = np.random.default_rng(xai.SEED)
    pool = np.where(usable)[0]
    n = min(limit or xai.N_RANDOMISATION, len(pool))
    idx = np.sort(rng.choice(pool, n, replace=False))
    cache = ROOT / "data" / ds.CACHE_SUBDIR
    L = "s3_b6_add"; R = {"n": int(n), "layer": L}
    for w in MODELS:
        X = np.stack([np.load(ds.cache_path(cache, w, s)) for s in H.study_id.to_numpy()[idx]]).astype(np.float32)
        trained = tf.keras.models.load_model(RUN / w / "fold0.keras")
        full = tf.keras.models.clone_model(trained)              # fresh initialisers = all weights re-initialised
        top = tf.keras.models.clone_model(trained)
        cut = [l.name for l in trained.layers].index(L)
        for k, (lt, lr) in enumerate(zip(trained.layers, top.layers)):
            if k <= cut:
                lr.set_weights(lt.get_weights())                 # keep up to s3_b6_add and re-initialise everything after
        maps = {}
        for name, m in (("trained", trained), ("top_randomised", top), ("all_randomised", full)):
            maps[name] = np.concatenate([gc.gradcam_batch(m, X[i:i + batch], layer=L)[0] for i in range(0, n, batch)])
        def shares(M):
            S = []
            for j, i in enumerate(idx):
                a = np.mean([gc.align_beat(M[j], b, pts) for b in beats[i]], axis=0)
                rm = gc.regional_means(a, pts); S.append([gc.regional_shares(rm)[f"{r}_share"] for r in gc.REGIONS])
            return np.array(S)
        sh = {k: shares(v) for k, v in maps.items()}
        inner = slice(gc.EDGE, 2500 - gc.EDGE)
        Rw = {}
        for name in ("top_randomised", "all_randomised"):
            rho = np.array([spearmanr(maps["trained"][j, inner], maps[name][j, inner]).statistic for j in range(n)])
            n_nan = int((~np.isfinite(rho)).sum()); rho = np.where(np.isfinite(rho), rho, 0.0)   # constant map = no similarity
            Rw[name] = {"spearman_median": float(np.median(rho)), "spearman_iqr": [float(np.percentile(rho, 25)), float(np.percentile(rho, 75))],
                        "n_constant_map_set_to_0": n_nan,
                        "mean_abs_share_diff": float(np.nanmean(np.abs(sh[name] - sh["trained"]))),
                        "mean_shares": dict(zip(gc.REGIONS, map(float, np.nanmean(sh[name], axis=0))))}
        Rw["trained_mean_shares"] = dict(zip(gc.REGIONS, map(float, np.nanmean(sh["trained"], axis=0))))
        R[w] = Rw
        log(f"{w}: " + json.dumps({k: v["spearman_median"] for k, v in Rw.items() if isinstance(v, dict) and "spearman_median" in v}))
        del trained, top, full; tf.keras.backend.clear_session()
    (out / "results.json").write_text(json.dumps(R, indent=1))


# ------------------------------------------------------------------------------------------------ T3 focality
def part_focality(out, limit):
    H, ids, beats, usable, pts = load_common(limit)
    idx = np.where(usable)[0][:limit] if limit else np.where(usable)[0]
    inner = slice(gc.EDGE, 2500 - gc.EDGE)
    R = {"n": int(len(idx))}
    for w in MODELS:
        G = np.load(GC / f"gradcam_{w}_s3_b6_add.npy").astype(np.float32)
        grp = ids[f"group_{w}"].to_numpy()
        rows = []
        for i in idx:
            g = G[i]
            rp = np.array([b[0] for b in beats[i]]) + int(0.22 * xai.FS)          # R peak = P start + 220 ms
            rr = int(np.median(np.diff(rp))) if len(rp) > 1 else None
            sh_true = gc.regional_shares(gc.regional_means(np.mean([gc.align_beat(g, b, pts) for b in beats[i]], axis=0), pts))
            bs = [tuple(v + xai.SHIFT for v in b) if b[5] + xai.SHIFT < 2500 - xai.EDGE else tuple(v - xai.SHIFT for v in b) for b in beats[i]]
            sh_shift = gc.regional_shares(gc.regional_means(np.mean([gc.align_beat(g, b, pts) for b in bs], axis=0), pts))
            v = np.array([sh_true[f"{r}_share"] for r in gc.REGIONS]); vs = np.array([sh_shift[f"{r}_share"] for r in gc.REGIONS])
            ent = lambda p: float(-(p * np.log(np.clip(p, 1e-12, 1))).sum() / np.log(5))
            x = g[inner]; x0 = x - x.mean()
            def ac(lag):
                return float(np.dot(x0[:-lag], x0[lag:]) / np.sqrt(np.dot(x0[:-lag], x0[:-lag]) * np.dot(x0[lag:], x0[lag:]))) if lag and lag < len(x0) - 10 and x0.std() > 0 else np.nan
            rows.append({"group": grp[i], "frac_above_half": float((x >= 0.5).mean()),
                         "max_share": float(v.max()), "max_share_shift": float(vs.max()),
                         "entropy": ent(v), "entropy_shift": ent(vs),
                         "periodicity": (ac(rr) - ac(rr // 2)) if rr else np.nan})
        D = pd.DataFrame(rows)
        def summ(d):
            q = lambda c: [float(d[c].quantile(.25)), float(d[c].median()), float(d[c].quantile(.75))]
            return {"n": int(len(d)), "frac_above_half_q": q("frac_above_half"), "max_share_q": q("max_share"),
                    "max_share_shift_q": q("max_share_shift"), "entropy_q": q("entropy"), "entropy_shift_q": q("entropy_shift"),
                    "pct_max_share_over_0.4": float((d.max_share > 0.4).mean() * 100),
                    "pct_max_share_over_0.4_shift": float((d.max_share_shift > 0.4).mean() * 100),
                    "periodicity_q": [float(d.periodicity.quantile(.25)), float(d.periodicity.median()), float(d.periodicity.quantile(.75))],
                    "pct_periodicity_over_0.2": float((d.periodicity.dropna() > 0.2).mean() * 100)}
        R[w] = {"all": summ(D), **{g: summ(D[D.group == g]) for g in GROUPS},
                "predicted_positive": summ(D[D.group.isin(["TP", "FP"])]), "predicted_negative": summ(D[D.group.isin(["TN", "FN"])])}
        log(f"{w}: median frac>=0.5 {R[w]['all']['frac_above_half_q'][1]:.2f}, median periodicity {R[w]['all']['periodicity_q'][1]:.2f}")
    (out / "results.json").write_text(json.dumps(R, indent=1))


# ------------------------------------------------------------------------------------------------ T4 statements
def part_statements(out, limit):
    import paper_analyses as pa
    from sklearn.linear_model import LinearRegression
    lab = pd.read_csv(ROOT / "data/metadata/cohort_rebuilt_labels.csv", usecols=["subject_id", "study_id", "age_at_ecg", "gender", "split", "cv_fold", "cad_chd"])
    H = pd.read_csv(RUN / "evaluation" / "holdout_predictions_ensemble.csv").sort_values("subject_id").reset_index(drop=True)
    oof = {w: ev.load_fold_predictions(RUN, w) for w in MODELS}
    dev = lab[lab.subject_id.isin(oof["12lead"][0].subject_id)].copy()
    hol = lab[lab.subject_id.isin(H.subject_id)].copy()
    assert len(dev) == 127190 and len(hol) == 31777 and (hol.split == "test").all() and not set(dev.subject_id) & set(hol.subject_id)
    if limit:
        dev, hol = dev.sample(min(limit * 4, len(dev)), random_state=0), hol.sample(min(limit, len(hol)), random_state=0)
    need = set(dev.study_id) | set(hol.study_id)                 # index ECGs only
    mm = pd.read_csv(ROOT / "data/raw/mimic-iv-ecg-diagnostic-electrocardiogram/machine_measurements.csv", dtype=str)
    mm["study_id"] = mm.study_id.astype(int); mm = mm[mm.study_id.isin(need)].drop_duplicates("study_id").set_index("study_id")
    feats = lambda df: pd.concat([xai.statement_flags(mm.loc[df.study_id]).reset_index(drop=True),
                                  xai.interval_features(mm.loc[df.study_id]).reset_index(drop=True)], axis=1)
    dev = dev[dev.study_id.isin(mm.index)].reset_index(drop=True); hol = hol[hol.study_id.isin(mm.index)].reset_index(drop=True)
    Fd, Fh = feats(dev), feats(hol)
    for F, df in ((Fd, dev), (Fh, hol)):
        F["age"] = df.age_at_ecg.to_numpy(float); F["male"] = (df.gender == "M").to_numpy(float)
    flags = list(xai.STATEMENT_FLAGS) + ["normal_ecg"]
    yh, yd = hol.cad_chd.to_numpy(int), dev.cad_chd.to_numpy(int)
    R = {"n_dev": int(len(dev)), "n_holdout": int(len(hol)), "holdout_cases": int(yh.sum()),
         "missing_machine_measurements": {"dev": int(127190 - len(dev)) if not limit else None, "holdout": int(31777 - len(hol)) if not limit else None}}
    Hh = H.set_index("subject_id").loc[hol.subject_id]
    pens = {"12lead": Hh.p12.to_numpy(), "lead1": Hh.p1.to_numpy()}
    # (i) flags: prevalence and mean prediction with/without, in cases and controls
    R["flags"] = {}
    for k in flags:
        f = Fh[k].to_numpy().astype(bool)
        R["flags"][k] = {"prev_cases_pct": float(f[yh == 1].mean() * 100), "prev_controls_pct": float(f[yh == 0].mean() * 100),
                         **{f"{w}_mean_pred": {f"{lab_}_{'with' if v else 'without'}": float(pens[w][(yh == c) & (f == v)].mean()) if ((yh == c) & (f == v)).sum() else None
                                               for c, lab_ in ((1, "cases"), (0, "controls")) for v in (True, False)} for w in MODELS}}
    # (ii) LightGBM: age+sex+flags+intervals, with and without the ECG-AI logit
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    tr, es = (dev.cv_fold != 4).to_numpy(), (dev.cv_fold == 4).to_numpy()
    base_cols = ["age", "male"] + flags + ["rr", "pr", "qrs", "qt", "qtc", "p_axis", "qrs_axis", "t_axis"]
    m0 = pa.fit_lgbm(Fd.loc[tr, base_cols], yd[tr], Fd.loc[es, base_cols], yd[es], seed=xai.SEED)
    p0 = m0.predict_proba(Fh[base_cols])[:, 1]
    R["lgbm"] = {"machine_age_sex": auc_ci(yh, p0)}
    for w in MODELS:
        o = oof[w][0].set_index("subject_id").loc[dev.subject_id]
        Fd["ecg_ai"] = lg(o.y_prob.to_numpy())
        m1 = pa.fit_lgbm(Fd.loc[tr, base_cols + ["ecg_ai"]], yd[tr], Fd.loc[es, base_cols + ["ecg_ai"]], yd[es], seed=xai.SEED)
        hp = oof[w][1].set_index("subject_id").loc[hol.subject_id]
        p1 = np.mean([m1.predict_proba(Fh[base_cols].assign(ecg_ai=lg(hp[f"p{f}"].to_numpy())))[:, 1] for f in range(5)], axis=0)
        R["lgbm"][f"machine_age_sex_plus_{w}"] = {**auc_ci(yh, p1), "gain_vs_machine": paired(yh, p1, p0)}
        R["lgbm"][f"{w}_alone"] = auc_ci(yh, pens[w])
        R["lgbm"][f"{w}_alone_vs_machine_age_sex"] = paired(yh, pens[w], p0)
        # (iii) variance of the ECG-AI logit explained by machine findings + age + sex (fitted in development)
        Xd = Fd[base_cols].copy(); Xh = Fh[base_cols].copy()
        for c in ["rr", "pr", "qrs", "qt", "qtc", "p_axis", "qrs_axis", "t_axis"]:
            med = Xd[c].median(); Xd[c + "_miss"] = Xd[c].isna().astype(float); Xh[c + "_miss"] = Xh[c].isna().astype(float)
            Xd[c] = Xd[c].fillna(med); Xh[c] = Xh[c].fillna(med)
        lr = LinearRegression().fit(Xd, Fd["ecg_ai"])
        pred = lr.predict(Xh); pg = None
        import lightgbm as lgb
        rg = lgb.LGBMRegressor(n_estimators=5000, learning_rate=0.02, num_leaves=15, min_child_samples=100, subsample=0.8,
                               subsample_freq=1, random_state=xai.SEED, verbose=-1)
        rg.fit(Fd.loc[tr, base_cols], Fd.loc[tr, "ecg_ai"], eval_set=[(Fd.loc[es, base_cols], Fd.loc[es, "ecg_ai"])],
               callbacks=[lgb.early_stopping(200, verbose=False)])
        pg = rg.predict(Fh[base_cols])
        r2 = lambda yy, pp: float(1 - np.sum((yy - pp) ** 2) / np.sum((yy - yy.mean()) ** 2))
        fold_logits = [lg(hp[f"p{f}"].to_numpy()) for f in range(5)]          # same scale as the OOF logits
        r2_lin = float(np.mean([r2(z, pred) for z in fold_logits])); r2_gb = float(np.mean([r2(z, pg) for z in fold_logits]))
        R["lgbm"][f"{w}_logit_r2_explained"] = {"linear": r2_lin, "lightgbm": r2_gb, "scale": "per-fold holdout logits, mean over folds"}
        # (iv) discrimination within ECGs with no abnormal statement flag, and within 'normal ECG'
        noab = (Fh[xai.ABNORMAL_FLAGS].sum(axis=1) == 0).to_numpy()
        norm = Fh["normal_ecg"].to_numpy().astype(bool)
        paced = Fh["paced"].to_numpy().astype(bool); af = Fh["atrial_fibrillation_flutter"].to_numpy().astype(bool)
        bbb = (Fh["lbbb"] | Fh["rbbb"]).to_numpy().astype(bool); wide = (Fh["qrs"] >= 120).to_numpy()
        hr_d = 60000 / Fd["rr"]; t1, t2 = np.nanpercentile(hr_d, [100 / 3, 200 / 3])        # tertile cuts from development
        hr = (60000 / Fh["rr"]).to_numpy()
        strata = (("none_of_the_prespecified_flags", noab), ("normal_ecg_statement", norm),
                  ("not_paced", ~paced), ("not_af_flutter", ~af), ("no_bbb_and_qrs_lt_120", ~bbb & ~wide),
                  ("not_paced_not_af_no_bbb_qrs_lt_120", ~paced & ~af & ~bbb & ~wide),
                  ("hr_tertile_low", hr < t1), ("hr_tertile_mid", (hr >= t1) & (hr < t2)), ("hr_tertile_high", hr >= t2))
        R["hr_tertile_cuts_bpm_dev"] = [float(t1), float(t2)]
        for nm, msk in strata:
            yy = yh[msk]
            R.setdefault("subsets", {}).setdefault(nm, {"n": int(msk.sum()), "cases": int(yy.sum())})
            if 0 < yy.sum() < len(yy):
                R["subsets"][nm][w] = auc_ci(yy, pens[w][msk])
                R["subsets"][nm]["age_auc"] = auc_ci(yy, Fh.age.to_numpy()[msk])
    for nm, msk in strata:
        if 0 < yh[msk].sum() < msk.sum():
            R["subsets"][nm]["delta_12lead_minus_lead1"] = paired(yh[msk], pens["12lead"][msk], pens["lead1"][msk])
    (out / "results.json").write_text(json.dumps(R, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["occlusion", "randomisation", "focality", "statements"])
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--out", default=None)
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    if bool(a.limit) != bool(a.out):
        ap.error("--limit and --out are test options and must be given together")
    out = Path(a.out) if a.out else RUN / "analyses" / "xai" / a.part
    if out.exists():
        sys.exit(f"{out} exists - move it aside deliberately to re-run")
    out.mkdir(parents=True)
    (out / "provenance.json").write_text(json.dumps({"part": a.part, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "limit": a.limit,
        "code": {f: sha(ROOT / f) for f in ("config/xai.py", "run_xai.py", "config/gradcam.py", "config/evaluation.py", "config/stats.py", "config/paper_analyses.py", "config/ecg_dataset.py")}}, indent=2))
    {"occlusion": lambda: part_occlusion(out, a.limit, a.batch), "randomisation": lambda: part_randomisation(out, a.limit, 64),
     "focality": lambda: part_focality(out, a.limit), "statements": lambda: part_statements(out, a.limit)}[a.part]()
    log(f"written: {out}")


if __name__ == "__main__":
    main()
