#!/usr/bin/env python3
"""Set K of config/stress_device.py. Matches the simulated noise to one public AliveCor dataset
(PhysioNet/CinC Challenge 2017, ODC-BY 1.0). Signals only, with no CAD labels, no holdout data and no model.
Writes checks/2026-11-19_step11_stress_device/calibration_cinc.json (+ figure, descriptor CSVs). Must run before
any device-condition inference. The runner reads AMP_CAL, SNR_CAL, SNR_CAL_ROBUST, NOISE_MIX and CINC_SNR_QUANTILES.

The procedure is listed below.
  CinC: Normal-rhythm recordings >= 12 s, the 10-s window from 2 s, 300 -> 500 Hz, identical pipeline band-pass,
        and beats detected (NeuroKit2) and aligned on the recording itself.
  MIMIC: Lead I of 5,000 seeded development patients, same processing.
  Symmetry: beats are re-detected and re-aligned on every degraded MIMIC signal, exactly as for CinC.
  NOISE_MIX: non-negative least squares fit of the CinC-minus-MIMIC excess median PSD (0.5-40 Hz) by the median
        in-band PSD shapes of unit-variance bw, em and ma segments. Weights are on power, converted to amplitude
        weights w with sum(w^2) = 1. Equal em+ma (w = 1/sqrt2 each) is the reference mix.
  Level L (dB): the total added in-band noise variance = REF_INBAND_VAR / 10^(L/10).
  AMP_CAL: CinC median QRS amplitude / median QRS amplitude of MIMIC degraded at the calibrated level (noise
        inflates measured amplitude, so the comparison is like for like). It is computed at the level found with amp = 1,
        then SNR_CAL is re-derived with AMP_CAL (one iteration).
  SNR_CAL / SNR_CAL_ROBUST: bisection over [-6, 30] dB on a seeded 2,000-patient subset, so that the median template
        SNR (variance-based / MAD-based) of degraded MIMIC equals the CinC median. The final value is reported on all 5,000.
  Distribution matching (for the 'distr' profiles): the monotone curve
        g(L) = median achieved template SNR of degraded MIMIC at level L (grid -10 to 30 dB, step 2, 2,000-patient
        subset, beats re-detected, cumulative maximum enforced) is stored, and a patient with seeded rank u gets
        L_i = g^-1(Q_CinC(u)), clipped to the grid. A 1-dB-per-dB offset was rejected because achieved SNR saturates at
        the clean-signal ceiling. Closure: the achieved SNR distribution of degraded MIMIC is compared with CinC
        (quantiles, KS statistic), for u ~ U(0,1) and for the truncated u ~ U(0.10,1). The gaps are reported.
  Diagnostics (reported, not used): NNLS fit R^2; a log-PSD-weighted NNLS fit as a sensitivity check of the mix;
        raw (pre-pipeline) peak-to-peak amplitude of the added noise and max |x| of the degraded signal at SNR_CAL
        (saturation is not modelled); counts of recordings without enough beats in CinC and in degraded MIMIC.
  Profile closure: the median achieved SNR through the full profile path (noise -> device filter -> resampling ->
        pipeline) for each prof_*_cal on a seeded 1,000-patient subset.
"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "config"))
import stress_device as sd, stress_test as stt, ecg_preprocess as ep
import scipy.io
from scipy.signal import resample_poly, welch
from scipy.optimize import nnls
from scipy.stats import ks_2samp

LIMIT = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None      # test only
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else ROOT / "checks/2026-11-19_step11_stress_device"
if bool(LIMIT) != ("--out" in sys.argv):
    sys.exit("--limit and --out are test options and must be given together")
OUT.mkdir(parents=True, exist_ok=True)
CINC = ROOT / "data/raw/cinc2017/training2017"
RAW = ROOT / "data/raw/mimic-iv-ecg-diagnostic-electrocardiogram"
bp = lambda x: ep._bandpass(np.asarray(x, np.float64)[:, None], sd.FS)[:, 0]
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
NT = ("bw", "em", "ma")


def psd(x):
    return welch(x, fs=sd.FS, nperseg=1000)[1]


def descr(x):
    d = sd.beat_descriptors(x)
    return None if d is None else (d[0], d[1], d[4])            # amplitude, snr, snr_robust


def degraded_stats(X, NZ, idx, level, amp, w):
    """Median amplitude, SNR and robust SNR of amp*x + noise (total in-band variance REF/10^(L/10)), with beats
    re-detected on each degraded signal. Returns (medians..., n_failed)."""
    k = np.sqrt(sd.REF_INBAND_VAR / 10 ** (level / 10))
    out = []
    for i in idx:
        n = sum(w[j] * NZ[i][j] for j in range(3))
        d = descr(amp * X[i] + k * n)
        if d is not None:
            out.append(d)
    a = np.asarray(out)
    return float(np.median(a[:, 0])), float(np.median(a[:, 1])), float(np.median(a[:, 2])), len(idx) - len(a)


def bisect(fn, target, lo=-6.0, hi=30.0, tol=0.1):
    flo, fhi = fn(lo), fn(hi)
    if not (flo <= target <= fhi):
        return None
    for _ in range(30):
        mid = (lo + hi) / 2; v = fn(mid)
        if abs(v - target) < tol:
            return mid
        lo, hi = (mid, hi) if v < target else (lo, mid)
    return (lo + hi) / 2


def main():
    import wfdb
    ref = pd.read_csv(CINC / "REFERENCE.csv", header=None, names=["rec", "label"])
    if LIMIT:
        ref = ref.head(LIMIT)
    rows, psd_c, excluded, n_af = [], [], {"short": 0, "no_beats": 0}, 0
    for rec, lab in ref.itertuples(index=False):
        if lab not in ("N", "A"):
            continue
        x = scipy.io.loadmat(CINC / f"{rec}.mat")["val"][0].astype(np.float64) / 1000.0
        if len(x) < 12 * 300:
            excluded["short"] += lab == "N"; continue
        if lab == "A":
            n_af += 1; continue
        xf = bp(resample_poly(x[600:3600], 5, 3)); d = descr(xf)
        if d is None:
            excluded["no_beats"] += 1; continue
        rows.append((rec, *d)); psd_c.append(psd(xf))
    C = pd.DataFrame(rows, columns=["rec", "qrs_amp", "snr", "snr_robust"])
    log(f"CinC Normal analysed {len(C)}; excluded {excluded}; AF windows {n_af}")

    sp = pd.read_csv(ROOT / "data/splits/cad_chd_rebuilt/subject_split_assignments_cad_chd_rebuilt.csv")
    qc = pd.read_csv(ROOT / "data/metadata/ecg_qc_manifest_rebuilt.csv", usecols=["subject_id", "study_id", "ok"])
    dev = sp[sp.split == "trainval"][["subject_id"]].merge(qc[qc.ok], on="subject_id")
    s = dev.sample(5000, random_state=sd.SEED_K).sort_values("subject_id")
    if LIMIT:
        s = s.head(LIMIT)
    rl = pd.read_csv(RAW / "record_list.csv", usecols=["study_id", "path"]).set_index("study_id").path
    noise = stt.load_noise(ROOT / "data/raw/nstdb")
    X, NZ, M, psd_m, psd_n = [], [], [], [], {t: [] for t in NT}
    for sid in s.study_id:
        r_ = wfdb.rdrecord(str(RAW / rl[sid])); x = r_.p_signal[:, list(r_.sig_name).index("I")]
        xf = bp(x); d = descr(xf)
        if d is None:
            continue
        segs = []
        for t in NT:
            g = bp(stt.noise_segment(noise, t, int(sid))); g = g / np.std(g); segs.append(g); psd_n[t].append(psd(g))
        X.append(xf); NZ.append(segs); M.append((int(sid), *d)); psd_m.append(psd(xf))
    Mdf = pd.DataFrame(M, columns=["study_id", "qrs_amp", "snr", "snr_robust"])
    log(f"MIMIC development Lead I analysed {len(Mdf)} of {len(s)}")

    # noise mix fitted to the excess spectrum
    f = np.fft.rfftfreq(1000, 1 / sd.FS); band = (f >= 0.5) & (f <= 40)
    excess = np.clip(np.median(psd_c, 0) - np.median(psd_m, 0), 0, None)[band]
    A = np.stack([np.median(psd_n[t], 0)[band] for t in NT], 1)
    c, _ = nnls(A, excess)
    r2 = float(1 - np.sum((A @ c - excess) ** 2) / np.sum((excess - excess.mean()) ** 2))
    wl = 1.0 / np.maximum(excess, excess[excess > 0].min() if (excess > 0).any() else 1e-12)        # ~ log weighting
    c_log, _ = nnls(A * wl[:, None], excess * wl)
    w_log = np.sqrt(c_log); w_log = w_log / np.sqrt((w_log ** 2).sum()) if w_log.sum() > 0 else w_log
    w = np.sqrt(c); w = w / np.sqrt((w ** 2).sum()) if w.sum() > 0 else np.array([0, 1, 1]) / np.sqrt(2)
    mix = dict(zip(NT, map(float, w)))
    log(f"noise mix (amplitude weights, sum w^2 = 1): {mix}")

    raw_noise = {t: [] for t in NT}
    for sid in s.study_id[:500]:
        for t in NT:
            seg = stt.noise_segment(noise, t, int(sid)); raw_noise[t].append((seg, float(np.std(bp(seg)))))
    rng = np.random.default_rng(sd.SEED_K)
    n = len(X); sub = np.sort(rng.choice(n, min(2000, n), replace=False)); allix = np.arange(n)
    target, target_r = float(C.snr.median()), float(C.snr_robust.median())
    snr_fn = lambda amp, j: (lambda L: degraded_stats(X, NZ, sub, L, amp, w)[j])
    L1 = bisect(snr_fn(1.0, 1), target)
    log(f"SNR_CAL with amp 1: {L1}")
    amp_cal, L = 1.0, L1
    if L1 is not None:
        amp_deg = degraded_stats(X, NZ, allix, L1, 1.0, w)[0]
        amp_cal = float(np.clip(C.qrs_amp.median() / amp_deg, 0.25, 1.5))
        L = bisect(snr_fn(amp_cal, 1), target)
    Lr = bisect(snr_fn(amp_cal, 2), target_r)
    log(f"AMP_CAL {amp_cal}; SNR_CAL {L}; SNR_CAL_ROBUST {Lr}")
    res = {"cinc_n_normal": int(len(C)), "cinc_excluded": excluded, "cinc_af_windows": n_af, "mimic_n": int(len(Mdf)),
           "mimic_sample_seed": sd.SEED_K, "bisection_subset_n": int(len(sub)),
           "cinc_qrs_amp_median_mV": float(C.qrs_amp.median()), "mimic_clean_qrs_amp_median_mV": float(Mdf.qrs_amp.median()),
           "cinc_template_snr_median_dB": target, "cinc_template_snr_robust_median_dB": target_r,
           "mimic_clean_template_snr_median_dB": float(Mdf.snr.median()), "mimic_clean_template_snr_robust_median_dB": float(Mdf.snr_robust.median()),
           "NOISE_MIX": mix, "noise_mix_fit_R2": r2, "NOISE_MIX_logweighted_sensitivity": dict(zip(NT, map(float, w_log))),
           "AMP_CAL": amp_cal, "SNR_CAL_amp1": L1, "SNR_CAL": L, "SNR_CAL_ROBUST": Lr,
           "CINC_SNR_QUANTILES": [float(q) for q in np.percentile(C.snr, np.arange(101))]}
    if L is not None:
        a_, s_, sr_, nf = degraded_stats(X, NZ, allix, L, amp_cal, w)
        res["closure_median_at_SNR_CAL_all"] = {"qrs_amp": a_, "snr": s_, "snr_robust": sr_, "n_no_beats": nf}
        Q = np.asarray(res["CINC_SNR_QUANTILES"])
        grid = np.arange(-10.0, 30.1, 2.0)
        gs = np.maximum.accumulate([degraded_stats(X, NZ, sub, g_, amp_cal, w)[1] for g_ in grid])
        res["G_CURVE"] = {"level_dB": [float(v) for v in grid], "median_snr_dB": [float(v) for v in gs]}
        log(f"g-curve: {dict(zip(grid.round(0), np.round(gs, 1)))}")
        # raw amplitude diagnostics at SNR_CAL (500 patients)
        k = np.sqrt(sd.REF_INBAND_VAR / 10 ** (L / 10)); p2p, mx = [], []
        for i in range(min(500, len(X))):
            nraw = sum(w[j] * raw_noise[NT[j]][i][0] / raw_noise[NT[j]][i][1] for j in range(3)) * k
            p2p.append(float(np.ptp(nraw)))
        res["raw_noise_peak_to_peak_mV_at_SNR_CAL"] = {"median": float(np.median(p2p)), "p90": float(np.percentile(p2p, 90)), "max": float(np.max(p2p))}
        for tag, lo in (("distr", 0.0), ("distr_trunc", 0.10)):
            ach = []
            for i in allix:
                u = sd.distr_u(int(Mdf.study_id.iloc[i]), lo)
                Li = sd.distr_level(np.interp(100 * u, np.arange(101), Q), grid, gs)
                k = np.sqrt(sd.REF_INBAND_VAR / 10 ** (Li / 10))
                d = descr(amp_cal * X[i] + k * sum(w[j] * NZ[i][j] for j in range(3)))
                if d is not None:
                    ach.append(d[1])
            ref_c = C.snr if lo == 0 else C.snr[C.snr >= np.percentile(C.snr, 100 * lo)]
            res[f"closure_{tag}"] = {"achieved_quantiles_10_25_50_75_90": [float(v) for v in np.percentile(ach, [10, 25, 50, 75, 90])],
                                     "cinc_quantiles_10_25_50_75_90": [float(v) for v in np.percentile(ref_c, [10, 25, 50, 75, 90])],
                                     "ks_statistic": float(ks_2samp(ach, ref_c).statistic), "n": len(ach)}
        sub1k = np.sort(rng.choice(n, min(1000, n), replace=False)); res["closure_profiles_cal"] = {}
        for p, (rate, filt) in sd.PROFILES.items():
            for ver in ("causal", "magnitude"):
                ach = []
                for i in sub1k:
                    k = np.sqrt(sd.REF_INBAND_VAR / 10 ** (L / 10))
                    sig = amp_cal * X[i] + k * sum(w[j] * NZ[i][j] for j in range(3))
                    d = descr(bp(sd.resample_round(sd.apply_filter(sig, filt, ver), rate)))
                    if d is not None:
                        ach.append(d[1])
                res["closure_profiles_cal"][f"{p}_{ver}"] = {"median_snr": float(np.median(ach)), "target": target, "n": len(ach)}
        log(f"closure: {res['closure_median_at_SNR_CAL_all']}; profiles {res['closure_profiles_cal']}")
    (OUT / "calibration_cinc.json").write_text(json.dumps(res, indent=2))
    C.to_csv(OUT / "cinc_normal_descriptors.csv", index=False); Mdf.to_csv(OUT / "mimic_dev_descriptors.csv", index=False)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    ax[0].hist(Mdf.qrs_amp, bins=60, range=(0, 3), alpha=.6, density=True, label="MIMIC Lead I (development, clean)")
    ax[0].hist(C.qrs_amp, bins=60, range=(0, 3), alpha=.6, density=True, label="AliveCor (CinC 2017, Normal)")
    ax[0].set_xlabel("QRS amplitude, template peak-to-peak (mV)"); ax[0].legend(fontsize=8)
    lo_ = min(-25.0, float(np.floor(C.snr.min())))
    ax[1].hist(Mdf.snr, bins=70, range=(lo_, 40), alpha=.6, density=True, label="MIMIC Lead I")
    ax[1].hist(C.snr, bins=70, range=(lo_, 40), alpha=.6, density=True, label="AliveCor")
    ax[1].set_xlabel("beat-template SNR (dB)"); ax[1].legend(fontsize=8)
    ax[2].semilogy(f, np.median(psd_m, 0), label="MIMIC Lead I"); ax[2].semilogy(f, np.median(psd_c, 0), label="AliveCor")
    ax[2].set_xlim(0, 60); ax[2].set_ylim(1e-9, 1e-1); ax[2].set_xlabel("Hz"); ax[2].set_ylabel("median PSD (mV$^2$/Hz)"); ax[2].legend(fontsize=8)
    fmt = lambda v: "undefined" if v is None else f"{v:.1f}"
    fig.suptitle(f"Matched to one public AliveCor dataset: AMP_CAL {amp_cal:.2f}; SNR_CAL {fmt(L)} dB; robust {fmt(Lr)} dB; "
                 f"noise mix {', '.join(f'{k} {v:.2f}' for k, v in mix.items())}", fontsize=9)
    fig.savefig(OUT / "calibration_cinc.png", dpi=130)
    print(json.dumps({k: v for k, v in res.items() if k != "CINC_SNR_QUANTILES"}, indent=2))


if __name__ == "__main__":
    main()
