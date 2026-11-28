"""
stress_device_a3.py. Lead I robustness, filter-corner follow-up (filter-corner attribution and a
measured watch response). Runner: run_stress_device_a3.py. Builds on the device analysis (config/stress_device.py),
which is unchanged and whose results stand.

Specified after the device-analysis results and a review of the filter-band literature, and before any analysis
below was run. The paper states this in the same words as for the device analysis, specified after earlier
robustness results and before being run, with all conditions reported.

Questions raised by the device analysis and the literature.
 1. The device analysis found that a causal 0.5-40 Hz 4th-order device filter lowers the Lead I AUC (0.823 -> 0.765)
    and that the loss is phase distortion, not the band or the bulk delay. The filter has two corners. Is the
    distortion from the 0.5 Hz high-pass, the 40 Hz low-pass, or both? (Same question for the 1-25 Hz filter.)
 2. Does the loss grow with the order of the causal 0.5 Hz high-pass (order 1, 2, 4)?
 3. The only measured smartwatch response found (Knecht et al. 2023, bench Bode plots of four watches, abstract only)
    is a band-pass with about -6 dB below 0.4 Hz and above 70 Hz, plus a mains notch. The device-analysis watch
    profile assumed 0.5-40 Hz. What happens under a response matched to those measured -6 dB points, causal or
    zero-phase?

Population, models, preprocessing, metrics: identical to the device analysis, set F.
 - The 31,777 holdout patients' index ECGs, raw 500 Hz Lead I; the 5 rebuild1 Lead I fold models, unchanged.
 - The degraded raw signal is passed through the identical 0.5-40 Hz zero-phase pipeline. QC is not re-applied.
 - No noise, no resampling, no amplitude change: filter only. No development data, no fitting of any kind.
 - Filtering versions, padding, warm start and delay removal are exactly those of config/stress_device.py
   (apply_filter: causal, magnitude, phase_nodelay), applied here to the cascades below.

Set H, corner isolation (4 sections x 3 versions = 12 conditions). Butterworth, scipy order of the section:
    hp05o4 : high-pass 0.5 Hz order 4 only   (the high-pass section of 'hi05')
    lp40o4 : low-pass 40 Hz order 4 only     (the low-pass section of 'hi05')
    hp1o4  : high-pass 1 Hz order 4 only     (the high-pass section of 'hi1_25')
    lp25o4 : low-pass 25 Hz order 4 only     (the low-pass section of 'hi1_25')
  Versions: causal, magnitude, phase_nodelay. Names: a3_{section}_{version}.
  By construction the cascade hp05o4 + lp40o4 is exactly the device-analysis 'hi05' (checked in code).
Set O, high-pass order (2 conditions): causal high-pass 0.5 Hz of order 1 and order 2 (a3_hp05o1_causal,
  a3_hp05o2_causal). With hp05o4 causal from set H this gives orders 1, 2, 4. hp05o1 is exactly the high-pass section
  of the device-analysis 'lo05' and is reported next to it. Raising the order also changes the in-band magnitude
  slightly (hp05o1 is about -1 dB at 1 Hz), so the order series is not a pure phase series.
Set W, measured watch response (3 orders x 2 versions = 6 conditions).
  Band-pass with -6 dB points at about 0.4 Hz and about 70 Hz (Knecht et al. 2023, abstract only, per-watch values not
  reported), cascaded with a 50 Hz IIR notch (Q = 30, as the study was done in Switzerland with 50 Hz mains). The order is not
  reported. Orders 1, 2 and 4 are run. With the -6 dB points held fixed, in-band phase distortion rises with order
  (rms deviation from linear phase over 0.5-40 Hz about 7, 10 and 16 degrees for orders 1, 2 and 4), so the set spans
  low to steep and does not bound a steeper filter. The -3 dB corner of each Butterworth section is solved
  numerically (brentq) so that each digital section (bilinear, 500 Hz) is exactly -6.02 dB at 0.4 Hz (high-pass)
  or 70 Hz (low-pass). The analogue formula fc * 3^(+-1/(2n)) is off at 70 Hz because of frequency warping. Corners:
    watchm_o1 : high-pass order 1 at 0.693 Hz; low-pass order 1 at 42.2 Hz
    watchm_o2 : high-pass order 2 at 0.526 Hz; low-pass order 2 at 54.7 Hz
    watchm_o4 : high-pass order 4 at 0.459 Hz; low-pass order 4 at 62.0 Hz
  Versions: causal and magnitude (zero phase). Names: a3_watchm_o{1,2,4}_{causal|magnitude}. Each section is checked
  in code to be -6.02 dB (to 0.01 dB) at its point. The corners and the gain of the whole cascade at 0.4 and 70 Hz are
  written to the results. The abstract does not say whether the stored waveform is filtered in real time, so the two
  versions cover both cases.
  What these conditions can show. The standard pipeline applies its own zero-phase 0.5-40 Hz band-pass afterwards,
  which removes most of the device filter's magnitude effect outside 0.5-40 Hz. The 70 Hz low-pass and the notch are
  therefore nearly inert (the device-analysis notch50/notch60 changed the AUC by less than 0.0005), and any causal
  loss comes almost entirely from the high-pass phase. watchm magnitude is not a pure no-op at order 1 (about -1.7 dB
  at 1 Hz and -2.8 dB at 40 Hz). At order 2 it is close to a negative control. A watchm result is not evidence about
  the 70 Hz corner. The same applies to the low-pass-only conditions of set H, whose causal effect is mainly a delay
  plus a small in-band attenuation.
Set Z, reproduction check (1 condition, not a result): a3_repro_hi05_causal = device-analysis hi05 causal, rebuilt
  by this code. At build, the rebuilt input must equal the saved device-analysis input to 1e-6. At inference, its fold
  predictions must equal the saved device-analysis predictions to 1e-3 (same tolerance as the clean check). Either
  failure stops the run.

Metrics, each against clean Lead I (as in the device analysis): ensemble AUC (DeLong CI) and paired delta (DeLong CI);
Spearman correlation with the clean predictions; at each fold's original Youden threshold on the Platt scale:
reclassified, sensitivity, specificity; mean predicted probability. For set W also the paired delta against the
device-analysis lo05 causal (same patients, saved predictions). Descriptive. The code computes DeLong p-values, but
none is reported.

How the answers will be read (named before the run, with anchors as before: 0.033 = Lead I vs 12-lead, 0.792 = age + sex).
All rules apply to point estimates. DeLong SEs are about 0.002, so values near a threshold are reported with their
CIs and described as near the threshold.
 Q1. The causal AUC loss of each section alone is compared with that of its full cascade (hi05 0.0586, hi1_25 0.0948,
     device analysis). A section 'accounts for' the loss if its causal loss is at least 80% of the cascade's
     (fractions above 1 are allowed), and 'contributes' if its causal loss exceeds 0.010 (a third of the 12-lead gap).
     Joint reading for each cascade: one section accounts for the loss and the other does not contribute ->
     'attributable to <that corner>'. Both contribute and neither accounts -> 'both corners'. Both account -> 'either
     corner alone suffices'. Neither contributes -> 'not attributable to a single corner'. Losses need not add
     (nonlinear model). The sum of the two section losses is reported next to the cascade loss, not used as a test.
     Band or phase, per section: 'phase' if the phase_nodelay loss is at least 80% of the causal loss and the magnitude
     loss is at most 0.010. The label is 'band' if the magnitude loss is at least 80% of the causal loss and the
     phase_nodelay loss is at most 0.010, and 'mixed' otherwise. Not classified if the causal loss is at most 0.010.
 Q2. Causal loss reported for orders 1, 2, 4, described as monotone or not in point estimates. No trend test.
 Q3. For each order, watchm causal vs magnitude, against clean and against the device-analysis lo05 causal (0.813).
     Reported as a measured-response range for a filter-only condition, not as a device profile. No noise or
     resampling is added, and only the magnitude at two points is known.
Presentation, named before the run: one short paragraph in the stress-test results and one supplementary table with
all 20 result conditions. The main text says that the effect of real-time filtering was explained by phase
distortion, and names no corner. Q1 therefore adds a clause naming the corner rather than correcting anything. That
sentence is corrected only if, for hi05, a set-H section that contributes is classified 'band' rather than 'phase'.
The main-text table and figure are otherwise unchanged. Every condition is reported.
"""
from __future__ import annotations
import numpy as np
from scipy.signal import butter, iirnotch, tf2sos, sosfilt, sosfilt_zi, sosfreqz

import stress_device as sd

FS = sd.FS
WATCH_ORDERS = (1, 2, 4)


def _corner(kind, n, f6):
    """-3 dB corner of a digital Butterworth section of order n that is -6.02 dB (|H| = 1/2) at f6."""
    from scipy.optimize import brentq
    def g(fc):
        _, h = sosfreqz(butter(n, fc, btype=kind, fs=FS, output="sos"), worN=[f6], fs=FS)
        return abs(h[0]) - 0.5
    lo, hi = (f6 * 1.0001, 10 * f6) if kind == "high" else (f6 / 10, f6 * 0.9999)
    return float(brentq(g, lo, hi, xtol=1e-12))


W6 = {k: (_corner("high", k, 0.4), _corner("low", k, 70.0)) for k in WATCH_ORDERS}
SECTIONS = {                        # name -> list of (btype, corner Hz, order), cascaded in this order
    "hp05o4": [("high", 0.5, 4)], "lp40o4": [("low", 40.0, 4)],
    "hp1o4": [("high", 1.0, 4)], "lp25o4": [("low", 25.0, 4)],
    "hp05o1": [("high", 0.5, 1)], "hp05o2": [("high", 0.5, 2)],
    "watchm_o1": [("high", W6[1][0], 1), ("low", W6[1][1], 1), ("notch", 50.0, 30.0)],
    "watchm_o2": [("high", W6[2][0], 2), ("low", W6[2][1], 2), ("notch", 50.0, 30.0)],
    "watchm_o4": [("high", W6[4][0], 4), ("low", W6[4][1], 4), ("notch", 50.0, 30.0)],
    "repro_hi05": [("high", 0.5, 4), ("low", 40.0, 4)],
}
SET_H = ("hp05o4", "lp40o4", "hp1o4", "lp25o4")
VERSIONS_H = ("causal", "magnitude", "phase_nodelay")


def sos_of(name):
    parts = []
    for kind, a, b in SECTIONS[name]:
        if kind == "notch":
            bb, aa = iirnotch(a, b, fs=FS); parts.append(tf2sos(bb, aa))
        else:
            parts.append(butter(b, a, btype=kind, fs=FS, output="sos"))
    return np.vstack(parts)


def apply_sos(x, sos, version):
    """Exactly the device-analysis versions (sd.apply_filter), for an arbitrary cascade."""
    n = len(x); xp = sd._pad(x)
    if version == "causal":
        return sd._crop(sosfilt(sos, xp, zi=sosfilt_zi(sos) * xp[0])[0], n)
    h = sd._response(sos, len(xp)); m = np.abs(h)
    unit = np.ones_like(h); nz = m > 1e-12; unit[nz] = h[nz] / m[nz]
    if version == "magnitude":
        return sd._crop(sd._freq(xp, m), n)
    if version == "phase_nodelay":
        y = sd._freq(xp, unit)
        qrs = butter(2, [5.0, 30.0], btype="band", fs=FS, output="sos")
        from scipy.signal import sosfiltfilt
        b = lambda z: sosfiltfilt(qrs, z)
        lag = sd._xcorr_lag(b(y), b(xp), int(0.06 * FS))
        f = np.fft.rfftfreq(len(xp), d=1 / FS)
        return sd._crop(sd._freq(xp, unit * np.exp(2j * np.pi * f * lag / FS)), n)
    raise ValueError(version)


def conditions():
    out = [("clean", {})]
    out += [(f"a3_{s}_{v}", {"a3": (s, v)}) for s in SET_H for v in VERSIONS_H]
    out += [(f"a3_hp05o{k}_causal", {"a3": (f"hp05o{k}", "causal")}) for k in (1, 2)]
    out += [(f"a3_watchm_o{k}_{v}", {"a3": (f"watchm_o{k}", v)}) for k in WATCH_ORDERS for v in ("causal", "magnitude")]
    out += [("a3_repro_hi05_causal", {"a3": ("repro_hi05", "causal")})]
    return out


def degrade(leads, spec):
    x = np.asarray(leads["I"], np.float64)
    if "a3" in spec:
        s, v = spec["a3"]
        return apply_sos(x, sos_of(s), v)
    return x


def self_check():
    """Design checks, run by the runner before building: cascade identity, -6 dB points, version identity."""
    assert np.array_equal(sos_of("repro_hi05"), sd.filter_sos("hi05")), "repro_hi05 differs from second-set hi05"
    assert np.array_equal(np.vstack([sos_of("hp05o4"), sos_of("lp40o4")]), sd.filter_sos("hi05"))
    assert np.array_equal(np.vstack([sos_of("hp1o4"), sos_of("lp25o4")]), sd.filter_sos("hi1_25"))
    for k in WATCH_ORDERS:                             # each Butterworth section alone: -6.02 dB at its point
        for (kind, a, b), f0 in zip(SECTIONS[f"watchm_o{k}"][:2], (0.4, 70.0)):
            _, h = sosfreqz(butter(b, a, btype=kind, fs=FS, output="sos"), worN=[f0], fs=FS)
            g = 20 * np.log10(abs(h[0]))
            assert abs(g + 6.0206) < 0.01, f"watchm_o{k} {kind}: {g:.3f} dB at {f0} Hz"
    rng = np.random.default_rng(0); x = np.cumsum(rng.normal(size=sd.N)) * 0.01
    for v in VERSIONS_H:
        assert np.allclose(apply_sos(x, sd.filter_sos("hi05"), v), sd.apply_filter(x, "hi05", v), atol=1e-12, rtol=0)
    return True


def watch_design():
    """Corners and whole-cascade gains (dB) at 0.4 and 70 Hz, written to the results."""
    out = {}
    for k in WATCH_ORDERS:
        _, h = sosfreqz(sos_of(f"watchm_o{k}"), worN=[0.4, 70.0], fs=FS)
        out[f"watchm_o{k}"] = {"hp_corner_hz": W6[k][0], "lp_corner_hz": W6[k][1],
                               "cascade_gain_db_0p4": float(20 * np.log10(abs(h[0]))),
                               "cascade_gain_db_70": float(20 * np.log10(abs(h[1])))}
    return out
