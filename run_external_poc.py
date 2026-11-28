"""
run_external_poc.py. Proof-of-concept external evaluation on two open datasets
(PTB Diagnostic, Chongqing ACS). Labels and selection are frozen first by
checks/2026-11-25_step50_external_poc/build_labels.py (hashes asserted here).

The stages run in order.
  freeze   (CPU) reproduce the development age+sex models b0/b1, assert their holdout AUCs, save coefficients, Platt maps,
                 Youden thresholds and file hashes -> OUT/frozen.json
  inputs   (CPU) build preprocessed arrays with the development code path, run input checks 1-4 -> OUT/inputs_*.npy,
                 CHK/input_checks.json (aggregates)
  dry      (CPU) run the analysis on synthetic scores (code test, no model loaded)
  score    (GPU) apply the 10 fold models -> OUT/predictions.npz
  analyse  (CPU) metrics -> CHK/results.json (aggregates only)
OUT = runs/rebuild1/analyses/external_poc (local, patient level); CHK = checks/2026-11-25_step50_external_poc.
"""
import argparse, hashlib, json, re, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "config"))
import ecg_preprocess as pp
import evaluation as ev
import stats as st

OUT = ROOT / "runs/rebuild1/analyses/external_poc"
CHK = ROOT / "checks/2026-11-25_step50_external_poc"
PTB = ROOT / "data/external/ptbdb/ptb-diagnostic-ecg-database-1.0.0"
CQ = ROOT / "data/external/chongqing/row_data"
RAW = ROOT / "data/raw/mimic-iv-ecg-diagnostic-electrocardiogram"
MODELS = {"12lead": ROOT / "runs/rebuild1/12lead", "lead1": ROOT / "runs/rebuild1/lead1"}
LABEL_SHA = {"labels_ptb.csv": "afe1adf62c9df37b06587f9f09cba3d496a67d93ba0774626fcee5dd3de82a91",
             "labels_chongqing.csv": "454e45da2ca0bc898c5e5d5b41296f45e74053b35efaa4df63066705f82db227"}
SEED = 20261125
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def labels():
    for f, h in LABEL_SHA.items():
        assert sha(OUT / f) == h, f"{f} changed since it was frozen - stop"
    return pd.read_csv(OUT / "labels_ptb.csv"), pd.read_csv(OUT / "labels_chongqing.csv")


# ------------------------------------------------------------------------------------------------ signal reading
def canonical(sig, names):
    """Map leads by name (case-insensitive) to the development order I, II, III, aVR, aVF, aVL, V1-V6."""
    low = [n.strip().lower() for n in names]
    idx = [low.index(l.lower()) for l in pp.EXPECT_LEADS]           # raises if a lead is missing
    assert [names[i].strip().lower() for i in idx] == [l.lower() for l in pp.EXPECT_LEADS]
    return sig[:, idx]


def qc(x_raw, fs):
    """Development QC and preprocessing on exactly 10 s of raw signal (mV). Returns (array (2500,12) or None, reason)."""
    if not np.isfinite(x_raw).all():
        return None, "nonfinite"
    xf = pp._bandpass(x_raw.astype(np.float64), fs=fs)
    m = pp.qc_metrics_filtered(xf)
    if m["n_flat_leads"] > 0:
        return None, "flat_lead"
    ok, reason = pp.qc_decision(0, 0, m["max_abs_mv"])
    if not ok:
        return None, reason
    return pp._finish(xf, fs), "ok"


def ptb_windows(record):
    import wfdb
    rec = wfdb.rdrecord(str(PTB / record), channel_names=None)
    x = canonical(rec.p_signal, rec.sig_name); fs = int(rec.fs); assert fs == 1000
    starts = list(range(fs, x.shape[0] - 10 * fs + 1, 10 * fs))      # complete non-overlapping 10 s windows from 1 s
    return [x[s:s + 10 * fs] for s in starts], fs


def cq_signal(rec_file):
    import wfdb
    rec = wfdb.rdrecord(str(CQ / rec_file.replace(".dat", "")))
    assert int(rec.fs) == 500 and rec.p_signal.shape[0] == 5000 and all(u.lower() == "mv" for u in rec.units)
    return canonical(rec.p_signal, rec.sig_name), 500


# ------------------------------------------------------------------------------------------------ freeze
def freeze():
    from sklearn.metrics import roc_auc_score
    R = json.loads((ROOT / "runs/rebuild1/evaluation/results.json").read_text())
    data = ROOT / "data"
    P = {w: ev.load_fold_predictions(ROOT / "runs/rebuild1", w) for w in MODELS}
    lab = pd.read_csv(data / "metadata/cohort_rebuilt_labels.csv")
    H = P["12lead"][1][["subject_id", "y_true"]].merge(lab.drop(columns=["study_id"]), on="subject_id", validate="1:1")
    H = H.sort_values("subject_id").reset_index(drop=True); y = H.y_true.to_numpy().astype(int)
    D = lab[lab.subject_id.isin(P["12lead"][0].subject_id)].reset_index(drop=True)
    F = {"models": {w: {f"fold{f}": sha(MODELS[w] / f"fold{f}.keras") for f in range(5)} for w in MODELS},
         "code": {f: sha(ROOT / f) for f in ("config/ecg_preprocess.py", "config/evaluation.py", "config/stats.py",
                                             "run_external_poc.py", "checks/2026-11-25_step50_external_poc/build_labels.py")},
         "labels": LABEL_SHA, "platt_maps": R["platt_maps"],
         "youden_per_fold": {w: [r["threshold"] for r in R["D_operating"][w]["youden"]["holdout_per_fold"]] for w in MODELS},
         "age": {}}
    for w in MODELS:
        o, h = P[w]
        maps = ev.fit_platt_maps(o)
        assert all(np.allclose(maps[f], R["platt_maps"][w][str(f)]) for f in range(5)), "Platt maps not reproduced"
        hh = h.set_index("subject_id").loc[H.subject_id].reset_index()
        rec_hold = ev.platt_holdout_per_fold(hh, maps)
        Dw = D.merge(o.assign(rec=ev.platt_oof(o, maps))[["subject_id", "rec"]], on="subject_id", validate="1:1")
        l0, l1, b0, b1, knots = ev.baseline_models(Dw, Dw.rec.to_numpy(), H, list(rec_hold))
        a0, a1 = roc_auc_score(y, l0), roc_auc_score(y, l1)
        assert abs(a0 - R["G_age"]["age_sex_model"]["auc"]) < 1e-4, f"b0 not reproduced ({a0})"
        assert abs(a1 - R["G_age"][w]["age_sex_plus_ecg"]["auc"]) < 1e-4, f"b1 {w} not reproduced ({a1})"
        F["age"][w] = {"b0": [float(v) for v in b0], "b1": [float(v) for v in b1], "knots": [float(k) for k in knots],
                       "holdout_auc_b0": float(a0), "holdout_auc_b1": float(a1)}
        log(f"{w}: age+sex AUC {a0:.5f}, age+sex+ECG {a1:.5f} reproduced; Platt maps reproduced")
    (OUT / "frozen.json").write_text(json.dumps(F, indent=2))
    (CHK / "frozen_sha256.txt").write_text(sha(OUT / "frozen.json") + "  frozen.json\n")
    log("frozen.json written, sha256", sha(OUT / "frozen.json"))


# ------------------------------------------------------------------------------------------------ inputs
def _amp(x):           # x (n, 2500, 12) preprocessed; Lead I in-band SD and peak-to-peak
    return np.median(x[:, :, 0].std(1)), np.median(x[:, :, 0].max(1) - x[:, :, 0].min(1))


def _limb_checks(x):
    I, II, III, aVF = x[:, :, 0], x[:, :, 1], x[:, :, 2], x[:, :, 4]
    c = lambda a, b: np.array([np.corrcoef(a[i], b[i])[0, 1] for i in range(len(a))])
    out = {"III_vs_II_minus_I": float(np.nanmedian(c(III, II - I))), "aVF_vs_II_minus_I_half": float(np.nanmedian(c(aVF, II - I / 2)))}
    out["precordial_adjacent_corr"] = [float(np.nanmedian(c(x[:, :, 6 + k], x[:, :, 7 + k]))) for k in range(5)]
    return out


def _band_power(x_raw_leadI, fs):
    from scipy.signal import welch
    f, p = welch(x_raw_leadI - x_raw_leadI.mean(), fs=fs, nperseg=min(len(x_raw_leadI), 4 * fs))
    tot = p.sum()
    return [float(p[f < 0.5].sum() / tot), float(p[(f >= 0.5) & (f <= 40)].sum() / tot), float(p[f > 40].sum() / tot)]


def inputs():
    import wfdb
    import ecg_dataset as ds
    ptb, cq = labels(); C = {}
    # --- check 4: preprocessing reproduction (500 Hz and the 1 kHz path) on 20 MIMIC holdout records
    H = pd.read_csv(ROOT / "runs/rebuild1/evaluation/holdout_predictions_ensemble.csv").sort_values("subject_id")
    rl = pd.read_csv(RAW / "record_list.csv", usecols=["study_id", "path"]).set_index("study_id").path
    from scipy.signal import resample_poly
    sids = H.study_id.sample(20, random_state=SEED).tolist(); d500, d1k, e1k, r1k, mim_bp = [], [], [], [], []
    for s in sids:
        rec = wfdb.rdrecord(str(RAW / rl[s])); x = pp._reorder(rec.p_signal, list(rec.sig_name))
        a = pp.preprocess_signal(x, rec.fs)
        c = np.load(ds.cache_path(ROOT / "data" / ds.CACHE_SUBDIR, "12lead", s))
        d500.append(float(np.abs(a - c).max()))
        b = pp.preprocess_signal(resample_poly(x, 2, 1, axis=0), 1000)
        d1k.append(float(np.abs(a - b)[25:-25].max())); e1k.append(float(np.abs(a - b).max()))
        r1k.append(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]))
        mim_bp.append(_band_power(x[:, 0], 500))
    C["check4"] = {"max_diff_500Hz_vs_cache": max(d500), "max_diff_1kHz_vs_native": max(d1k),   # interior, 0.1 s edges excluded
                   "max_diff_1kHz_vs_native_incl_edges": max(e1k), "min_corr_1kHz": min(r1k)}
    assert C["check4"]["max_diff_500Hz_vs_cache"] < 1e-5, "preprocessing does not reproduce the cache - stop"
    assert C["check4"]["max_diff_1kHz_vs_native"] < 0.01 and C["check4"]["min_corr_1kHz"] > 0.999, "1 kHz path differs - stop"
    log("check 4 passed", C["check4"])
    # MIMIC reference amplitudes from the cache (2,000 holdout patients)
    ref = np.stack([np.load(ds.cache_path(ROOT / "data" / ds.CACHE_SUBDIR, "12lead", s))
                    for s in H.study_id.sample(2000, random_state=SEED)])
    C["mimic"] = {"leadI_sd": float(_amp(ref)[0]), "leadI_p2p": float(_amp(ref)[1]), **_limb_checks(ref),
                  "raw_power_share_lt0p5_0p5to40_gt40": np.median(mim_bp, 0).tolist()}

    # --- PTB: primary window and all windows, every subject with a summary
    keep = ptb[ptb.group.isin(["MI", "other_cardiac_no_known_cad", "healthy"])].reset_index(drop=True)
    X, ok, Xall, owner, bp = [], [], [], [], []
    for i, r in keep.iterrows():
        wins, fs = ptb_windows(r.record)
        a, why = qc(wins[0], fs); ok.append(why); X.append(a if a is not None else np.zeros((2500, 12), np.float32))
        bp.append(_band_power(wins[0][:, 0], fs))
        for w in wins:
            b, wy = qc(w, fs)
            if b is not None:
                Xall.append(b); owner.append(i)
    keep["qc"] = ok; keep.to_csv(OUT / "ptb_analysed.csv", index=False)
    np.save(OUT / "inputs_ptb.npy", np.stack(X)); np.save(OUT / "inputs_ptb_allwin.npy", np.stack(Xall))
    np.save(OUT / "inputs_ptb_allwin_owner.npy", np.array(owner))
    good = keep.qc.eq("ok").to_numpy(); Xp = np.stack(X)[good]
    C["ptb"] = {"n": int(len(keep)), "qc": keep.groupby(["group", "qc"]).size().unstack(fill_value=0).to_dict(),
                "leadI_sd": float(_amp(Xp)[0]), "leadI_p2p": float(_amp(Xp)[1]), **_limb_checks(Xp),
                "raw_power_share_lt0p5_0p5to40_gt40": np.median(bp, 0).tolist(), "n_windows_all": len(Xall)}
    # --- Chongqing: earliest and closest ECG per patient
    for kind in ("earliest", "closest"):
        X, ok, bp = [], [], []
        for f in cq[f"ecg_{kind}"]:
            try:
                x, fs = cq_signal(f)
            except ValueError:                                   # unreadable file: development rule (read_error)
                ok.append("read_error"); X.append(np.zeros((2500, 12), np.float32)); continue
            a, why = qc(x, fs); ok.append(why)
            X.append(a if a is not None else np.zeros((2500, 12), np.float32))
            if kind == "earliest" and len(bp) < 2000:
                bp.append(_band_power(x[:, 0], fs))
        cq[f"qc_{kind}"] = ok; np.save(OUT / f"inputs_cq_{kind}.npy", np.stack(X))
        if kind == "earliest":
            Xc = np.stack(X)[np.array(ok) == "ok"]
            C["chongqing"] = {"n": int(len(cq)), "qc_earliest": pd.Series(ok).value_counts().to_dict(),
                              "leadI_sd": float(_amp(Xc)[0]), "leadI_p2p": float(_amp(Xc)[1]), **_limb_checks(Xc),
                              "raw_power_share_lt0p5_0p5to40_gt40_first2000": np.median(bp, 0).tolist()}
        else:
            C["chongqing"]["qc_closest"] = pd.Series(ok).value_counts().to_dict()
    cq.to_csv(OUT / "cq_analysed.csv", index=False)
    # --- checks 1 and 3
    for k in ("ptb", "chongqing"):
        for m in ("leadI_sd", "leadI_p2p"):
            ratio = C[k][m] / C["mimic"][m]; C[k][f"{m}_ratio_vs_mimic"] = ratio
            assert 0.5 <= ratio <= 2, f"{k} {m} ratio {ratio:.2f} outside 0.5-2 - unit/gain error, stop"
            if not 0.8 <= ratio <= 1.25:
                log(f"FLAG {k} {m} ratio {ratio:.2f} outside 0.8-1.25 - inspect")
        assert C[k]["III_vs_II_minus_I"] > 0.95 and C[k]["aVF_vs_II_minus_I_half"] > 0.95, f"{k} lead order check failed - stop"
    (CHK / "input_checks.json").write_text(json.dumps(C, indent=2, default=float))
    log("inputs built; checks 1, 3, 4 passed"); print(json.dumps(C, indent=2, default=float))


# ------------------------------------------------------------------------------------------------ score
def score():
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    if (OUT / "predictions.npz").exists():
        sys.exit("predictions exist - the scoring is run once; move aside deliberately")
    F = json.loads((OUT / "frozen.json").read_text())
    sets = ["ptb", "ptb_allwin", "cq_earliest", "cq_closest"]
    preds = {}
    for w in MODELS:
        for f in range(5):
            assert sha(MODELS[w] / f"fold{f}.keras") == F["models"][w][f"fold{f}"]
            mdl = tf.keras.models.load_model(MODELS[w] / f"fold{f}.keras")
            for s in sets:
                X = np.load(OUT / f"inputs_{s}.npy", mmap_mode="r")
                p = []
                for i0 in range(0, len(X), 4096):
                    xb = np.asarray(X[i0:i0 + 4096]); xb = xb[..., :1] if w == "lead1" else xb
                    p.append(mdl.predict(xb, batch_size=256, verbose=0).ravel())
                preds.setdefault(f"{w}|{s}", np.zeros((5, len(X)), np.float32))[f] = np.concatenate(p)
            tf.keras.backend.clear_session(); del mdl
            log(f"{w} fold {f} scored")
    np.savez_compressed(OUT / "predictions.npz", **preds)
    log("scoring complete")


# ------------------------------------------------------------------------------------------------ analyse
def _lp_b1(b1, knots, age, male, platt_folds):
    df = pd.DataFrame({"age_at_ecg": age, "gender": np.where(male == 1, "M", "F")})
    return np.mean([ev.lp_logistic(np.asarray(b1), ev.age_sex_design(df, knots, s)) for s in platt_folds], axis=0)


def _lp_b0(b0, knots, age, male):
    df = pd.DataFrame({"age_at_ecg": age, "gender": np.where(male == 1, "M", "F")})
    return ev.lp_logistic(np.asarray(b0), ev.age_sex_design(df, knots))


def _platt(F, w, folds):
    return np.stack([ev._sigmoid(ev.lp_logistic(np.asarray(F["platt_maps"][w][str(f)]), ev._logit(folds[f]))) for f in range(5)])


def _auc(y, p):
    b = ev.auc_block(y, p, with_ap=False); return {k: float(b[k]) for k in ("n", "cases", "auc", "auc_lo", "auc_hi")}


def contrast(y, P, F, age=None, male=None, full=True):
    """P: {model: (5, n) raw fold probabilities}. Returns the metric block for one contrast."""
    y = np.asarray(y).astype(int); ens = {w: P[w].mean(0) for w in P}
    out = {w: _auc(y, ens[w]) for w in P}
    out["mean_pred"] = {w: {"cases": float(ens[w][y == 1].mean()), "controls": float(ens[w][y == 0].mean())} for w in P}
    if not full:
        return out
    out["diff_12lead_minus_lead1"] = st.delong_test(y, ens["12lead"], ens["lead1"])
    m = np.isfinite(age) & np.isfinite(male)
    ym = y[m]; lp0 = _lp_b0(F["age"]["lead1"]["b0"], F["age"]["lead1"]["knots"], age[m], male[m])
    out["age_sex"] = {"n": int(m.sum()), **_auc(ym, lp0)}
    rng = np.random.default_rng(SEED); pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    B = [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(2000)]
    for w in P:
        pl = _platt(F, w, P[w])
        lp1 = _lp_b1(F["age"][w]["b1"], F["age"][w]["knots"], age[m], male[m], [pl[f][m] for f in range(5)])
        out[f"added_value_{w}"] = {"auc_b1": float(_auc(ym, lp1)["auc"]), **st.delong_test(ym, lp1, lp0)}
        thr = np.asarray(F["youden_per_fold"][w])[:, None]; pos_call = pl >= thr
        sens = lambda idx: float(np.mean([pos_call[f][idx][y[idx] == 1].mean() for f in range(5)]))
        spec = lambda idx: float(np.mean([(~pos_call[f][idx][y[idx] == 0]).mean() for f in range(5)]))
        allidx = np.arange(len(y)); sb = [sens(b) for b in B]; pb = [spec(b) for b in B]
        out[f"operating_{w}"] = {"sensitivity": sens(allidx), "sens_lo": float(np.percentile(sb, 2.5)), "sens_hi": float(np.percentile(sb, 97.5)),
                                 "specificity": spec(allidx), "spec_lo": float(np.percentile(pb, 2.5)), "spec_hi": float(np.percentile(pb, 97.5))}
        pe = np.clip(pl.mean(0), 1e-6, 1 - 1e-6); X1 = np.column_stack([np.ones(len(y)), np.log(pe / (1 - pe))])
        out[f"calibration_slope_{w}"] = float(ev.fit_logistic(X1[:, 1:], y)[-1])
    return out


def analyse(P=None, tag="results"):
    F = json.loads((OUT / "frozen.json").read_text())
    if P is None:
        Z = np.load(OUT / "predictions.npz"); P = {k: Z[k] for k in Z.files}
    ptb = pd.read_csv(OUT / "ptb_analysed.csv"); cq = pd.read_csv(OUT / "cq_analysed.csv")
    R = {"plan": "checks/2026-11-25_step50_external_poc", "frozen_sha256": sha(OUT / "frozen.json")}
    # ---- PTB
    ok = ptb.qc.eq("ok").to_numpy(); g = ptb.group.to_numpy()
    sel = lambda case, ctrl: ok & np.isin(g, case + ctrl)
    pr = {}
    for name, case, ctrl in (("primary_MI_vs_other_cardiac_no_known_cad", ["MI"], ["other_cardiac_no_known_cad"]),
                             ("secondary_MI_vs_healthy_upper_bound", ["MI"], ["healthy"])):
        m = sel(case, ctrl); y = (g[m] == "MI").astype(int)
        pr[name] = contrast(y, {w: P[f"{w}|ptb"][:, m] for w in MODELS}, F, full=False)
        mm = m & np.isfinite(ptb.age) & np.isfinite(ptb.male)
        pr[name]["age_sex_confounding_diagnostic"] = {"n": int(mm.sum()),
            **_auc((g[mm] == "MI").astype(int), _lp_b0(F["age"]["lead1"]["b0"], F["age"]["lead1"]["knots"], ptb.age[mm].to_numpy(), ptb.male[mm].to_numpy()))}
        # sensitivity: median over all windows
        own = np.load(OUT / "inputs_ptb_allwin_owner.npy")
        idx = np.where(m)[0]
        Pm = {w: np.stack([np.array([np.median(P[f"{w}|ptb_allwin"][f][own == i]) for i in idx]) for f in range(5)]) for w in MODELS}
        pr[name]["sensitivity_all_windows_median"] = {w: _auc(y, Pm[w].mean(0)) for w in MODELS}
    pr["age_by_group"] = ptb[ok].groupby("group").age.describe()[["count", "50%", "25%", "75%"]].round(1).to_dict("index")
    pr["qc_by_group"] = ptb.groupby(["group", "qc"]).size().unstack(fill_value=0).to_dict("index")
    R["ptb"] = pr
    # ---- Chongqing
    cr = {}
    for kind in ("earliest", "closest"):
        okq = cq[f"qc_{kind}"].eq("ok").to_numpy()
        for name, col in (("primary_stable_or_prior_cad_proxy", "primary_case"), ("secondary1_full_proxy", "full_case"),
                          ("secondary2_full_proxy_no_stemi", "full_nostemi_case"), ("secondary3_ua_only", "ua_only_case")):
            if kind == "closest" and not name.startswith("primary"):
                continue
            for excl in ((False, True) if kind == "earliest" and name.startswith("primary") else (False,)):
                m = okq & (cq[col].to_numpy() | cq.control.to_numpy())
                if excl:
                    m &= ~cq.paced_vfvt_selected.to_numpy()
                y = cq[col].to_numpy()[m].astype(int)
                key = name + ("" if kind == "earliest" else "_closest_ecg") + ("_excl_paced_vfvt" if excl else "")
                cr[key] = contrast(y, {w: P[f"{w}|cq_{kind}"][:, m] for w in MODELS}, F,
                                   cq.age.to_numpy()[m].astype(float), cq.male.to_numpy()[m].astype(float), full=True)
    cr["qc_earliest"] = cq.qc_earliest.value_counts().to_dict()
    R["chongqing"] = cr
    p = cr["primary_stable_or_prior_cad_proxy"]; a = p["lead1"]; av = p["added_value_lead1"]
    R["chongqing_primary_reading_lead1"] = ("supportive" if a["auc_lo"] > 0.55 and av["diff_lo"] > 0 else
                                           "against transport" if a["auc"] < 0.55 or av["diff"] <= 0 else "uninformative")
    R["ptb_failure_signal_lead1"] = bool(pr["primary_MI_vs_other_cardiac_no_known_cad"]["lead1"]["auc"] < 0.65)
    (CHK / f"{tag}.json").write_text(json.dumps(R, indent=2, default=float))
    log(f"{tag}.json written")
    return R


def dry():
    """Synthetic scores (random, unrelated to the data) through the full analysis, to test the code path."""
    rng = np.random.default_rng(1)
    n = {s: len(np.load(OUT / f"inputs_{s}.npy", mmap_mode="r")) for s in ("ptb", "ptb_allwin", "cq_earliest", "cq_closest")}
    P = {f"{w}|{s}": rng.uniform(0.05, 0.95, (5, k)).astype(np.float32) for w in MODELS for s, k in n.items()}
    R = analyse(P, tag="dry_run_synthetic")
    log("dry run OK; synthetic primary AUCs (expected about 0.5):",
        round(R["ptb"]["primary_MI_vs_other_cardiac_no_known_cad"]["lead1"]["auc"], 3),
        round(R["chongqing"]["primary_stable_or_prior_cad_proxy"]["lead1"]["auc"], 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=["freeze", "inputs", "dry", "score", "analyse"])
    a = ap.parse_args()
    {"freeze": freeze, "inputs": inputs, "dry": dry, "score": score, "analyse": analyse}[a.stage]()
