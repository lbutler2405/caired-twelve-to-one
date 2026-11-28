"""
stress_device.py. Lead I robustness, device analysis (device bracketing, mechanism, calibration
against real handheld recordings, subgroups and recalibration). Runner: run_stress_device.py.
Builds on the first stress test (config/stress_test.py), which is unchanged and whose results stand.

These analyses were specified after the first stress-test results were seen and before any of them was run on the
full data. The paper describes them as additional analyses, specified after the initial robustness results and
before they were run, with all conditions reported. They are not called pre-specified. The design and code were
checked twice before any full run.

Questions raised by the first stress test.
 1. Is the device-filter effect due to the frequency band, to a pure time delay, or to phase distortion of the waveform?
 2. Where do published consumer-device specifications place the model, given that filter order and phase are not
    published?
 3. Chest-worn (torso) leads: is any loss due to morphology or to amplitude?
 4. How do the simulated noise and amplitude compare with one public dataset of real handheld single-lead recordings?
 5. Which patients are most affected? For example, does the axis effect depend on the baseline QRS axis?
 6. Can device-specific recalibration and thresholds, derived in development data, restore the operating point?

Population, models, preprocessing: identical to the first stress test.
 - The 31,777 holdout patients' index ECGs.
 - The 5 rebuild1 Lead I fold models, unchanged.
 - The raw 500 Hz signal is degraded, then passed through the identical 0.5-40 Hz zero-phase pipeline.
 - QC is not re-applied.
Development data (sets R and K only): the 127,190 QC-passing development patients' index ECGs. Each patient is scored
only by the fold model for which they were validation (out-of-fold), as in the main evaluation. Outcome labels of
development patients are used only in set R (recalibration fitting). The holdout is never used for fitting or
calibration of any setting.

Set F, filter mechanism (4 filters x 5 versions = 20 conditions).
  Filters are Butterworth. The high-pass and low-pass sections are designed separately and cascaded. The order is
  the scipy order of each section.
    lo005 : HP 0.05 Hz order 1 + LP 40 Hz order 2   (low-order, AHA diagnostic low cut-off)
    lo05  : HP 0.5 Hz  order 1 + LP 40 Hz order 2   (low-order, at the 0.5-40 Hz band published for KardiaMobile)
    hi05  : HP 0.5 Hz  order 4 + LP 40 Hz order 4   (steep, same band)
    hi1_25: HP 1 Hz    order 4 + LP 25 Hz order 4   (steep, narrow band)
  Order and phase are not published for consumer devices. The two orders and the causal/zero-phase versions span a
  plausible range. Proprietary or adaptive denoising and linear-phase FIR filters with delay are not covered, and no
  version is claimed to represent a particular device.
  Versions. H(f) is the complex response of the cascade at 500 Hz. All versions are applied to the signal extended by
  2 s of even (mirror) padding at each end, then cropped, so they share identical edge conditions.
    causal        : real-time single pass (sosfilt) over the padded signal. The filter is warmed up on the 2-s
                    lead-in, as for a device that was recording before the strip. This removes the start-up transient.
    full          : H(f) applied in the frequency domain (reference). It should equal 'causal' except for circular
                    wrap-around of the impulse response and the short warm-up of the 0.05 Hz high-pass (time
                    constant about 3 s). Ensemble AUCs agree to 1.6e-5.
    magnitude     : |H(f)| with zero phase (band effect only).
    phase         : H/|H| with unit magnitude (all-pass: delay plus phase distortion).
    phase_nodelay : as 'phase' with the bulk delay of this ECG removed, leaving phase distortion only. The delay tau
                    is the lag (+/-60 ms, parabolic sub-sample interpolation) maximising the cross-correlation between
                    the phase-only output and the input, both band-passed to the QRS band (5-30 Hz, zero-phase). A
                    high-pass advances low frequencies while delaying QRS frequencies, so a full-band estimate is
                    unstable. The QRS-band delay is what shifts the waveform. An |H|-weighted phase slope
                    over-corrected because the weighting is dominated by the cut-offs. Residual lag is within
                    +/-0.04 ms on test ECGs, and a lag at the search limit raises an error.
  Interpretation. A network with global pooling is nearly insensitive to small delays, so 'phase' minus
  'phase_nodelay' estimates the delay effect, and 'phase_nodelay' estimates the effect of waveform distortion. Because
  the model is nonlinear, AUC losses are not additive. The decomposition is exact in the frequency domain only.
Set N, other standard filters (3 conditions).
  aha067     : zero-phase high-pass, a 1st-order Butterworth with a 0.67 Hz corner applied forwards and backwards
               (Kligfield et al. 2007). This gives -6.0 dB at 0.67 Hz and -3 dB at 1.04 Hz, so it is stricter than
               an AHA 0.67 Hz -3 dB corner and is described as such.
  notch50 / notch60 : causal (warm-start) IIR notch, Q = 30.
Set L, recorded vs projected leads (identity check, 5 conditions).
  rec_-30 = aVL*2/sqrt3; rec_+30 = -aVR*2/sqrt3; rec_+60 = II; rec_+120 = III; proj_+120 = projection of I and aVF.
  In MIMIC-IV-ECG the limb leads are almost algebraically related (III ~ II - I). This set therefore checks
  consistency with the recorded (derived) leads. It is not an independent validation of the projection and is
  reported in one line.
Set C, bipolar chest leads (8 conditions).
  The difference between two precordial leads is exactly the bipolar lead between those electrode sites, because the
  Wilson central terminal cancels. Positive electrode lateral:
    V4-V2, V4-V1, V5-V3, V6-V1 (V6-V1 is closest to a horizontal chest strap).
  Each pair is run (a) as recorded and (b) amplitude-matched, scaled so its in-band (0.5-40 Hz) SD equals that of
  the same patient's Lead I. This separates the effect of morphology from that of gain. No pair reproduces a
  specific device.
Set S, sampling and quantisation (4 conditions, expected-null and conservative checks).
  Resampling to 300 and 512 Hz and back (resample_poly).
  Quantisation to an LSB of 10 and 25 uV, x_q = q*floor(x/q + 0.5). MIMIC-IV-ECG records are stored on a 5 uV grid
  or, for some records, a coarser grid. This is stated as observed. A 16-bit device over 10 mV has an LSB of about
  0.3 uV, so these levels are conservative. Floating-point error rounds 8% of exact ties down (DeltaAUC about 1e-4),
  which is immaterial.
Set K, noise level matched to one public AliveCor dataset (PhysioNet/CinC Challenge 2017, ODC-BY 1.0).
  Full procedure: scripts/stress_calibration_cinc.py. It was revised after smoke tests on these calibration data,
  but before any model inference on degraded signals.
  What is matched: the median beat-template SNR (noise level). Not matched: lead placement, temporal structure of
  the noise (CinC artefacts are burst-like, the simulated noise closer to stationary), or device processing.
  CinC: Normal-rhythm recordings of at least 12 s, the 10-s window from 2 s, 300 -> 500 Hz, identical pipeline
    band-pass, and beats detected (NeuroKit2) and aligned by cross-correlation on the recording itself. The recordings
    were already band-limited to 0.5-40 Hz by the device (filtered twice, which is harmless for an in-band ratio).
  MIMIC: Lead I of 5,000 seeded development patients (seed 20261118), same processing. Beats are re-detected on every
    degraded signal, exactly as for CinC. Recordings without at least 6 aligned beats are excluded, and the counts
    are reported for both datasets.
  Descriptors: QRS amplitude (peak-to-peak of the median template within +/-60 ms); template SNR =
    10 log10(var(template)/var(residual)), and a robust variant with residual scale 1.4826*MAD.
  Noise mix: NNLS fit of the CinC-minus-MIMIC median-PSD excess (0.5-40 Hz) with unit-variance bw, em and ma shapes.
    This describes the spectral shape of the excess only. The excess also contains signal-spectrum differences, and
    the linear-power fit is dominated by 0.5-3 Hz. R^2 and a log-weighted fit are reported as diagnostics.
  Level L: total added in-band noise variance = REF_INBAND_VAR / 10^(L/10).
  SNR_CAL / SNR_CAL_ROBUST: bisection on a seeded 2,000-patient subset so that the median (variance / MAD) template
    SNR of degraded MIMIC equals the CinC median. The two estimators disagree on noise character, so 'cal' and
    'calrobust' are presented as a bracket. The variance-based level spreads burst artefacts over the strip and is
    probably pessimistic.
  AMP_CAL: CinC median QRS amplitude / median amplitude of MIMIC degraded at the level found with amplitude 1, then
    the level is re-derived (one iteration). AMP_CAL was close to 1 in testing. Amplitude then effectively does not
    differ and is reported as such.
  Distribution matching: L_i = g^-1(Q_CinC(u_i)) using the empirical curve g (see the script), with closure checks.
  Not modelled: saturation of the front end (the raw noise amplitudes are reported). A heart-rate reweighting check
    was not reproduced in an analysis file and is not cited.
  Visual check: 30 random CinC 'Normal' windows with SNR < 0 dB. Most show genuine artefacts and baseline swings.
    Some show beat-finding errors, which the symmetric re-detection makes affect both datasets alike.
  Also reported, descriptively: the Lead I ensemble's predicted probability distribution on the CinC Normal and AF
    recordings vs the clean MIMIC holdout ensemble (no fitting, descriptive only).
Set P, device profiles (spanning published specifications, 20 conditions).
  Two published-specification archetypes, each with causal or zero-phase ('magnitude') filtering, at several noise
  levels:
    handheld : 300 Hz sampling; 0.5-40 Hz (hi05 band); KardiaMobile-published band and rate.
    watch    : 512 Hz sampling; assumed band 0.5-40 Hz at low order (lo05). Apple publishes 512 Hz only.
  Signal path: Lead I x AMP -> + noise -> device filter (causal or magnitude) -> resampling round trip at the device
  rate -> standard pipeline. AMP = AMP_CAL for the calibrated levels and 1.0 for ref12.
  Noise: total in-band variance REF_INBAND_VAR / 10^(L/10). Each NSTDB segment is scaled to unit in-band variance and
  the segments are combined with amplitude weights w (sum w^2 = 1).
  Levels (5):
    ref12      : L = 12 dB, equal em+ma;
    cal        : L = SNR_CAL, fitted mix (primary);
    calrobust  : L = SNR_CAL_ROBUST, fitted mix;
    distr      : per patient L_i = g^-1(Q_CinC(u_i)) as under set K, u_i ~ U(0,1) seeded by study_id, fitted mix;
    distrtrunc : as distr with u_i ~ U(0.10, 1). The noisiest 10% are omitted, as a device quality check would reject
                 some recordings.
  Names: prof_{handheld|watch}_{causal|zerophase}_{level}.
  Closure (from calibration_cinc.json, reported with the results): distr KS 0.035, distrtrunc KS 0.048, distr median
  0.53 dB below CinC. Profiles sit +0.35/+0.44 dB (handheld) and +0.76/+0.85 dB (watch) above the CinC median,
  because the device filters remove about 5% of the in-band noise.
  'distr' clipping: the g-curve spans L = -10..30 dB, so 10.25% of patients are assigned L = -10 dB (CinC's noisiest
  decile is below the lowest reachable SNR) and 6.7% L = 30 dB. distrtrunc (u >= 0.10) omits almost exactly the
  clipped lower tail, so the distr - distrtrunc difference reflects those floor-clipped patients.
Set G, subgroups (descriptive).
  For the conditions clean, axis_-30deg, axis_+30deg, polarity_inverted, combined_wearable (first stress test), and
  every set-P profile: ensemble AUC (DeLong CI) and paired delta vs clean within each of:
    - baseline QRS axis of the index ECG (machine measurement; values in (180, 270] wrapped to a - 360; categories
      < -30, -30 to 90, > 90 degrees; other values, e.g. the codes 999 and 29999, treated as missing);
    - low voltage (clean in-band Lead I variance below 0.0079 mV^2, the 25th percentile of the development
      reference sample);
    - machine statements, case-insensitive:
        bundle branch block: 'bundle branch block' or [i]rbbb/[i]lbbb as words (incomplete BBB included);
        paced: paced|pacing|sequential pacemaker|dual chamber pacemaker|pacemaker rhythm|electronic pacemaker|
               implanted pacemaker, after removing 'wandering atrial pacemaker' (a native rhythm). 'pacemaker
               spikes or artifacts' and 'pacer detection suspended' are deliberately not counted as paced;
        atrial fibrillation: 'atrial fibrillation';
    - sex; age < 60, 60-74, >= 75.
Set R, device-specific recalibration (development OOF only, optimistic estimate).
  Conditions: combined_wearable, axis_+60deg, amp_x0.5, em_fixed12dB (first stress test) and the four prof_*_cal
  profiles (prof_*_ref12 if SNR_CAL is undefined).
  Per fold model f, on its own validation fold's degraded OOF predictions:
    - a Platt map is fitted (evaluation.fit_logistic on logit p);
    - the Youden threshold is derived on that scale.
  On the degraded holdout, three evaluations: (i) original map and threshold; (ii) device map and threshold;
  (iii) device map with the original threshold.
  Metrics: sensitivity, specificity, calibration slope and intercept, Brier, mean predicted vs observed.
  Reported as the mean over the 5 models, with patient-level bootstrap 95% CIs (1,000 resamples of holdout patients,
  seed 20261119) for (ii) minus (i). These CIs are conditional on the fitted device maps and thresholds. They do not
  include development-sample uncertainty and are therefore somewhat narrow.
  Recalibration is monotonic and cannot change AUC. It assumes labelled data from the device and uses one simple
  method (Platt + Youden), so it is an optimistic estimate of what device-specific recalibration could achieve.
Metrics for F, N, L, C, S and P are as in the first stress test, each against clean Lead I:
  - ensemble AUC (DeLong CI) and paired delta;
  - Spearman correlation with the clean predictions;
  - for each fold model, at its original Youden threshold on the Platt scale: reclassified, sensitivity, specificity;
  - mean predicted probability.
Interpretation anchors are unchanged (a loss of 0.033 = Lead I vs 12-lead, and an AUC of 0.792 = age+sex). All
comparisons are descriptive. No p-values are reported for this analysis.
Presentation, named before the run:
  Main text: one table or forest plot (about 10 rows): clean; first-stress-test combined; hi05 causal / magnitude /
  phase_nodelay; V6-V1 raw and amplitude-matched; the four prof_*_cal profiles; prof_handheld_*_distrtrunc; and the
  recalibration gain.
  The message rests on three comparisons: causal vs zero-phase (does phase matter); calibrated profiles vs clean;
  recalibration (ii) minus (i).
  Supplement: full set F, sets N, L, S, the remaining profiles and the subgroup tables.
"""
from __future__ import annotations
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi, sosfreqz, resample_poly, iirnotch, tf2sos, sosfiltfilt

FS = 500
N = 5000
PAD = 1000                                   # 2 s at 500 Hz; = pipeline even padding
SEED_K = 20261118
SEED_BOOT = 20261119
REF_INBAND_VAR = 0.013904777355492115        # mV^2, dev median (scripts/stress_reference_power.py)
LOW_VOLTAGE_VAR = 0.007905304431915283       # mV^2, dev 25th percentile (same sample)
FILTERS = {"lo005": ((0.05, 1), (40.0, 2)), "lo05": ((0.5, 1), (40.0, 2)),
           "hi05": ((0.5, 4), (40.0, 4)), "hi1_25": ((1.0, 4), (25.0, 4))}
VERSIONS = ("causal", "full", "magnitude", "phase", "phase_nodelay")
REC_LEADS = {"rec_-30": ("aVL", 2 / np.sqrt(3)), "rec_+30": ("aVR", -2 / np.sqrt(3)),
             "rec_+60": ("II", 1.0), "rec_+120": ("III", 1.0)}
CHEST = (("V4", "V2"), ("V4", "V1"), ("V5", "V3"), ("V6", "V1"))
RESAMPLE = (300, 512)
LSB_UV = (10, 25)
PROFILES = {"handheld": (300, "hi05"), "watch": (512, "lo05")}
SUBGROUP_CONDITIONS = ("clean", "axis_-30deg", "axis_+30deg", "polarity_inverted", "combined_wearable")
RECAL_A1 = ("combined_wearable", "axis_+60deg", "amp_x0.5", "em_fixed12dB")


# ------------------------------------------------------------------ filters
def filter_sos(name):
    (hp, ohp), (lp, olp) = FILTERS[name]
    return np.vstack([butter(ohp, hp, btype="high", fs=FS, output="sos"),
                      butter(olp, lp, btype="low", fs=FS, output="sos")])


def _pad(x):
    return np.pad(np.asarray(x, np.float64), PAD, mode="reflect")       # = scipy 'even' extension


def _crop(y, n):
    return y[PAD:PAD + n]


def _response(sos, n):
    _, h = sosfreqz(sos, worN=np.fft.rfftfreq(n, d=1 / FS), fs=FS)
    return h


def _delay_seconds(sos):
    """|H|-weighted least-squares slope of the unwrapped phase over 0.5-40 Hz -> pure delay tau (s)."""
    f = np.linspace(0.5, 40, 800)
    _, h = sosfreqz(sos, worN=f, fs=FS)
    ph = np.unwrap(np.angle(h)); w = np.abs(h)
    A = np.vstack([f, np.ones_like(f)]).T * w[:, None]
    slope, _ = np.linalg.lstsq(A, ph * w, rcond=None)[0]
    return float(-slope / (2 * np.pi))


def _freq(xp, resp):
    X = np.fft.rfft(xp)
    return np.fft.irfft(X * resp, n=len(xp))


def _xcorr_lag(y, x, max_lag):
    """Sub-sample lag (samples) maximising the correlation of y with x (positive = y delayed)."""
    yc, xc = y - y.mean(), x - x.mean()
    lags = np.arange(-max_lag, max_lag + 1)
    c = np.array([np.dot(yc[max_lag + l:len(yc) - max_lag + l], xc[max_lag:len(xc) - max_lag]) for l in lags])
    if not np.isfinite(c).all() or c.max() <= 0:
        return 0.0                                     # flat / uncorrelated: no delay to remove
    i = int(np.argmax(c))
    if i in (0, len(c) - 1):
        raise ValueError("delay estimate at the search limit (+/-60 ms) - implausible for these filters")
    if 0 < i < len(c) - 1:
        den = c[i - 1] - 2 * c[i] + c[i + 1]
        return float(lags[i] + (0.5 * (c[i - 1] - c[i + 1]) / den if den != 0 else 0.0))
    return float(lags[i])


def apply_filter(x, name, version):
    sos = filter_sos(name); n = len(x); xp = _pad(x)
    if version == "causal":
        return _crop(sosfilt(sos, xp, zi=sosfilt_zi(sos) * xp[0])[0], n)
    h = _response(sos, len(xp)); m = np.abs(h)
    unit = np.ones_like(h); nz = m > 1e-12; unit[nz] = h[nz] / m[nz]
    if version == "full":
        return _crop(_freq(xp, h), n)
    if version == "magnitude":
        return _crop(_freq(xp, m), n)
    if version == "phase":
        return _crop(_freq(xp, unit), n)
    if version == "phase_nodelay":
        y = _freq(xp, unit)
        qrs = butter(2, [5.0, 30.0], btype="band", fs=FS, output="sos")    # QRS band: where the bulk delay matters
        b = lambda z: sosfiltfilt(qrs, z)
        lag = _xcorr_lag(b(y), b(xp), int(0.06 * FS))                       # samples; positive = y delayed
        f = np.fft.rfftfreq(len(xp), d=1 / FS)
        return _crop(_freq(xp, unit * np.exp(2j * np.pi * f * lag / FS)), n)    # advance by the measured delay
    raise ValueError(version)


def apply_named(x, cond):
    if cond == "aha067":
        sos = butter(1, 0.67, btype="high", fs=FS, output="sos")
        return _crop(sosfiltfilt(sos, _pad(x), padtype=None), len(x))
    if cond in ("notch50", "notch60"):
        b, a = iirnotch(float(cond[-2:]), 30.0, fs=FS); sos = tf2sos(b, a); xp = _pad(x)
        return _crop(sosfilt(sos, xp, zi=sosfilt_zi(sos) * xp[0])[0], len(x))
    raise ValueError(cond)


def resample_round(x, r):
    g = int(np.gcd(r, FS))
    return resample_poly(resample_poly(x, r // g, FS // g), FS // g, r // g)[:N]


# ------------------------------------------------------------------ conditions
def distr_u(study_id, lo=0.0):
    """Seeded per-patient rank for distribution matching, uniform on [lo, 1)."""
    import hashlib
    h = int(hashlib.sha256(f"{SEED_K}-{study_id}-distr".encode()).hexdigest()[:12], 16)
    return lo + (1 - lo) * np.random.default_rng(h).uniform()


EQUAL_EMMA = {"bw": 0.0, "em": 1 / np.sqrt(2), "ma": 1 / np.sqrt(2)}


def distr_level(target_snr, grid_L, curve_snr):
    """Invert the monotone calibration curve g (median achieved SNR vs level): L = g^-1(target), clipped to the grid.
    Flat stretches of g (saturation) are resolved to the lowest level achieving the target."""
    g = np.asarray(curve_snr, float); L = np.asarray(grid_L, float)
    if target_snr <= g[0]:
        return float(L[0])
    if target_snr >= g[-1]:
        return float(L[-1])
    j = int(np.searchsorted(g, target_snr))           # first index with g >= target
    g0, g1 = g[j - 1], g[j]
    return float(L[j - 1] + (L[j] - L[j - 1]) * ((target_snr - g0) / (g1 - g0) if g1 > g0 else 1.0))


def conditions(calib):
    """Complete set. calib = the set-K json (AMP_CAL, SNR_CAL, SNR_CAL_ROBUST, NOISE_MIX, CINC_SNR_QUANTILES),
    fixed before any inference."""
    out = [("clean", {})]
    out += [(f"filt_{f}_{v}", {"filter": (f, v)}) for f in FILTERS for v in VERSIONS]
    out += [(c, {"named": c}) for c in ("aha067", "notch50", "notch60")]
    out += [(k, {"rec_lead": k}) for k in REC_LEADS] + [("proj_+120", {"theta": 120})]
    for a, b in CHEST:
        out += [(f"chest_{a}-{b}", {"chest": (a, b)}), (f"chest_{a}-{b}_ampmatched", {"chest": (a, b), "ampmatch": True})]
    out += [(f"resample_{r}Hz", {"resample": r}) for r in RESAMPLE]
    out += [(f"quantise_{q}uV", {"lsb_uv": q}) for q in LSB_UV]
    amp, mix, L, Lr = calib["AMP_CAL"], calib["NOISE_MIX"], calib.get("SNR_CAL"), calib.get("SNR_CAL_ROBUST")
    Q = tuple(calib["CINC_SNR_QUANTILES"])
    G = calib.get("G_CURVE")
    curve = (tuple(G["level_dB"]), tuple(G["median_snr_dB"])) if G else None
    levels = [("ref12", 12.0, 1.0, EQUAL_EMMA)]
    if L is not None:
        levels += [("cal", L, amp, mix)]
        if curve is not None:
            levels += [("distr", ("distr", curve, Q, 0.0), amp, mix), ("distrtrunc", ("distr", curve, Q, 0.10), amp, mix)]
    if Lr is not None:
        levels += [("calrobust", Lr, amp, mix)]
    for p, (rate, filt) in PROFILES.items():
        for ver, v in (("causal", "causal"), ("zerophase", "magnitude")):
            for lname, lev, a, m in levels:
                out.append((f"prof_{p}_{ver}_{lname}", {"profile": (rate, filt, v, lev, float(a), dict(m))}))
    return out


def recal_conditions(names):
    """First-stress-test set plus the four profiles at the primary calibrated level (12 dB reference if uncalibrated)."""
    cal = [n for n in names if n.startswith("prof_") and n.endswith("_cal")]
    return list(RECAL_A1) + (cal if cal else [n for n in names if n.startswith("prof_") and n.endswith("_ref12")])


def degrade(leads, spec, study_id=None, noise=None, bandpass=None):
    """leads: lead name -> raw 500 Hz signal (mV). Returns the single-lead raw signal (mV)."""
    x = np.asarray(leads["I"], np.float64)
    if "filter" in spec:
        return apply_filter(x, *spec["filter"])
    if "named" in spec:
        return apply_named(x, spec["named"])
    if "rec_lead" in spec:
        name, k = REC_LEADS[spec["rec_lead"]]
        return np.asarray(leads[name], np.float64) * k
    if "theta" in spec:
        t = np.deg2rad(spec["theta"])
        return x * np.cos(t) + np.asarray(leads["aVF"], np.float64) * (2 / np.sqrt(3)) * np.sin(t)
    if "chest" in spec:
        a, b = spec["chest"]
        y = np.asarray(leads[a], np.float64) - np.asarray(leads[b], np.float64)
        if spec.get("ampmatch"):
            sx = float(np.std(bandpass(x[:, None], FS)[:, 0])); sy = float(np.std(bandpass(y[:, None], FS)[:, 0]))
            if not sy > 0:
                raise ValueError(f"flat chest lead {a}-{b} for {study_id}")
            y = y * (sx / sy)
        return y
    if "resample" in spec:
        return resample_round(x, spec["resample"])
    if "lsb_uv" in spec:
        q = spec["lsb_uv"] / 1000.0
        return q * np.floor(x / q + 0.5)
    if "profile" in spec:
        import stress_test as stt
        rate, filt, ver, lev, amp, mix = spec["profile"]
        if isinstance(lev, tuple):                                   # ("distr", (grid, curve), quantiles, lo)
            _, (gL, gS), Q, lo = lev
            q = np.interp(100 * distr_u(study_id, lo), np.arange(101), np.asarray(Q))
            level = distr_level(q, gL, gS)
        else:
            level = float(lev)
        k = np.sqrt(REF_INBAND_VAR / 10 ** (level / 10))
        y = x * amp
        for nt in ("bw", "em", "ma"):
            wgt = float(mix.get(nt, 0.0))
            if wgt == 0:
                continue
            seg = stt.noise_segment(noise, nt, study_id)
            sdv = float(np.std(bandpass(seg[:, None], FS)[:, 0]))
            if not sdv > 0:
                raise ValueError(f"degenerate noise segment ({nt}, {study_id})")
            y = y + k * wgt * seg / sdv
        y = apply_filter(y, filt, ver)
        return resample_round(y, rate)
    return x


# ------------------------------------------------------------------ set K descriptors
def align_beats(xf, r, fs=FS, max_lag_ms=40, iters=2):
    """Refine beat positions by cross-correlation with the median template (polarity-independent: the template
    carries the polarity). Returns refined positions (beats whose window leaves the signal are dropped)."""
    a, b = int(0.25 * fs), int(0.45 * fs); L = int(max_lag_ms * fs / 1000)
    r = np.asarray(r, int); r = r[(r - a - L >= 0) & (r + b + L < len(xf))]
    for _ in range(iters):
        if len(r) < 6:
            return r
        tmpl = np.median(np.stack([xf[i - a:i + b] for i in r]), 0); tz = tmpl - tmpl.mean()
        new = []
        for i in r:
            best = max(range(-L, L + 1), key=lambda k: float(np.dot(xf[i + k - a:i + k + b] - xf[i + k - a:i + k + b].mean(), tz)))
            new.append(i + best)
        r = np.asarray(new, int); r = r[(r - a - L >= 0) & (r + b + L < len(xf))]
    return r


def template_snr(xf, r, fs=FS):
    a, b = int(0.25 * fs), int(0.45 * fs)
    beats = np.stack([xf[i - a:i + b] for i in r]); tmpl = np.median(beats, 0)
    return float(10 * np.log10(np.var(np.tile(tmpl, (len(r), 1))) / np.var(beats - tmpl)))


def template_snr_robust(xf, r, fs=FS):
    """Robust variant: residual scale by 1.4826*MAD (insensitive to isolated artefacts). Reported alongside."""
    a, b = int(0.25 * fs), int(0.45 * fs)
    beats = np.stack([xf[i - a:i + b] for i in r]); tmpl = np.median(beats, 0); res = beats - tmpl
    s = 1.4826 * np.median(np.abs(res - np.median(res)))
    return float(10 * np.log10(np.var(np.tile(tmpl, (len(r), 1))) / s ** 2))


def qrs_amplitude(xf, r, fs=FS):
    """Peak-to-peak of the median template within +/-60 ms of the aligned beat position (mV)."""
    a, w = int(0.25 * fs), int(0.06 * fs)
    tmpl = np.median(np.stack([xf[i - a:i + int(0.45 * fs)] for i in r]), 0)
    seg = tmpl[a - w:a + w + 1]
    return float(seg.max() - seg.min())


def beat_descriptors(xf, fs=FS):
    """xf: pipeline-filtered single lead (mV). Returns (qrs_amp_mV, template_snr_dB, n_beats, aligned_positions)
    or None. Beats: NeuroKit2 R peaks refined by cross-correlation alignment (polarity-independent)."""
    import neurokit2 as nk
    try:
        _, info = nk.ecg_peaks(xf, sampling_rate=fs, method="neurokit")
    except Exception:
        return None
    r = align_beats(xf, info["ECG_R_Peaks"], fs)
    if len(r) < 6:
        return None
    return qrs_amplitude(xf, r, fs), template_snr(xf, r, fs), int(len(r)), r, template_snr_robust(xf, r, fs)
