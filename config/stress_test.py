"""
stress_test.py. Lead I robustness ("wearable-like") stress test.
Fixed before any stress-test result. Evaluation only. The trained rebuild1 Lead I fold models are applied,
unchanged, to degraded versions of the holdout patients' Lead I.
Runner: run_stress_test.py. Descriptive (no p-value is inferential).

Population: the 31,777 QC-passing holdout patients (their index ECG). QC is not re-applied to the
degraded signals (same patients in every condition).

Degradation is applied to the raw 500 Hz signal (mV), before the identical preprocessing used for
training (4th-order Butterworth 0.5-40 Hz sos zero-phase with 2-s even padding, resample to 250 Hz,
mV, no normalisation), as a device would record it.

The conditions are listed below (each alone, plus one combined scenario).
  A. Electrode-axis deviation (wearable "mixed lead"): frontal-plane lead at angle theta from
     Lead I, built from the recorded limb leads using the hexaxial relation
         lead(theta) = I*cos(theta) + aVF*(2/sqrt(3))*sin(theta),
     theta in {-45, -30, -15, +15, +30, +45} degrees (theta = 0 is Lead I exactly).
  A2. theta = +60 deg: approximately Lead II (exact if aVF = II - I/2; MIMIC aVF is not exactly
      derived, in-band r with recorded II 0.996-0.99999), the lead recorded by a handheld device with the second
      electrode on the left leg (anchor for the axis range).
  B. Amplitude attenuation (wrist electrodes): Lead I x {0.75, 0.5}; polarity inversion (Lead I x -1,
     reversed handheld grip).
  C. Real recorded noise from the MIT-BIH Noise Stress Test Database (Moody, Muldrow & Mark 1984;
     PhysioNet): baseline wander (bw), electrode motion (em), muscle artefact (ma). Each is applied at
     SNR in {24, 12, 6, 0, -6} dB. Noise records (360 Hz, 2 channels, 30 min) are resampled to 500 Hz
     (resample_poly 25/18). Per patient and noise type, a 10-s segment and channel are drawn with a
     seeded generator (seed = 20261118 + study_id hash per type), mean removed, and scaled so that
         SNR = 10*log10( var(band-passed clean signal) / var(band-passed noise segment) ),
     i.e. in-band SNR after the identical 0.5-40 Hz filter. With raw-domain noise power, most baseline
     wander and much muscle noise would be removed by the filter, so nominal levels would overstate the
     degradation reaching the model. This variance-based SNR is about 9 dB lower than the
     NSTDB/nstdbgen convention (signal power from QRS amplitude, A^2/8). For example our 0 dB is roughly
     9 dB in NSTDB terms (IQR 8.1-9.6 dB), as stated in Methods.
     The same noise segment is used for all SNR levels of a type (only the scale changes).
  D. Combined wearable scenario: theta = +30 deg, amplitude x 0.75, plus bw, em and ma each at
     12 dB relative to the unattenuated signal (fixed absolute electrode noise, ~9.5 dB after
     attenuation), independent segments as in C. The total in-band SNR of three independent sources
     at 12 dB each is nominally (uncorrelated sources) 12 - 10*log10(3) = 7.2 dB relative to the
     unattenuated signal and 4.7 dB after x0.75 attenuation. Per patient it varies because 10-s segments
     are not orthogonal (on 20 random patients 5.7-8.5 / 3.2-6.0 dB, medians 7.19 / 4.69).
  E. Device filtering (filters change the signal): a causal (single-pass, real-time) 4th-order
     Butterworth band-pass applied to the raw signal before the standard pipeline, at
     (a) 0.5-40 Hz and (b) 1-25 Hz (a narrower band used by some consumer devices). Initial filter
     state set to the first sample (sosfilt_zi) to avoid a start-up step. Applied last in degrade().
     "4th-order" follows the training-filter convention (scipy butter N=4 band-pass, i.e. 8 poles).
  F. Mains interference: sinusoid of 0.5 mV peak at (a) 50 Hz and (b) 60 Hz, phase drawn per patient
     with the seeded generator (dry electrodes pick up mains strongly, and the 0.5-40 Hz filter attenuates
     50 Hz only partly).
  G. Fixed-absolute noise: bw, em and ma each scaled to a fixed in-band noise variance equal to
     REF_INBAND_VAR / 10^(12/10), where REF_INBAND_VAR = 0.013905 mV^2 is the median in-band Lead I
     variance of 5,000 seeded development patients (scripts/stress_reference_power.py).
     Unlike C, low-voltage patients receive the same absolute noise as others (real electrode noise
     does not scale with the patient's signal).
  Not simulated (stated in Methods): sampling rate, quantisation and recording length. Consumer
     devices sample at ~300-512 Hz with >= 10-bit-equivalent resolution and everything is band-limited
     to 40 Hz and resampled to 250 Hz. A 30-s strip contains 10-s windows. Only frontal-plane mixed
     leads are covered (not chest placements).

Metrics: AUC (DeLong 95% CI) of the Lead I ensemble (mean of the 5 fold models) per condition;
paired DeLong delta-AUC vs clean Lead I and vs the clean 12-lead model (descriptive); per-fold-model
AUC mean and range; mean predicted probability (shift in calibration-in-the-large).
Also, for all conditions: Spearman correlation and median/mean absolute difference between clean and
degraded ensemble probabilities; for each fold model at its own development Youden threshold, the
proportion of patients whose class changes vs clean, and sensitivity and specificity (mean and range
over the 5 fold models). Youden thresholds are on the per-fold Platt scale, so scores are mapped before
thresholding, and the clean condition must reproduce the primary evaluation's operating points.
Interpretation anchors (fixed in advance): a fall in AUC of 0.033 equals the loss from 12 leads to
Lead I. An AUC at or below 0.792 equals age and sex alone. Results are sensitivity bounds, not the
expected performance of any device.
"""
from __future__ import annotations
import hashlib
import numpy as np

SEED = 20261118
THETAS = (-45, -30, -15, 15, 30, 45, 60)
FILTERS = ((0.5, 40.0), (1.0, 25.0))
MAINS_HZ = (50, 60)
MAINS_PEAK_MV = 0.5
REF_INBAND_VAR = 0.013904777355492115     # mV^2, dev median (scripts/stress_reference_power.py)
FIXED_SNR = 12
AMPS = (0.75, 0.5)
NOISES = ("bw", "em", "ma")
SNRS = (24, 12, 6, 0, -6)
FS_RAW = 500
N_RAW = 5000


def conditions():
    """Ordered list of (name, spec) - the complete pre-specified set."""
    out = [("clean", {})]
    out += [(f"axis_{t:+d}deg", {"theta": t}) for t in THETAS]
    out += [(f"amp_x{a}", {"amp": a}) for a in AMPS]
    out += [("polarity_inverted", {"invert": True})]
    out += [(f"{n}_{s}dB", {"noise": {n: s}}) for n in NOISES for s in SNRS]
    out += [(f"devfilter_causal_{lo:g}_{hi:g}Hz".replace(".", "p"), {"devfilter": (lo, hi)}) for lo, hi in FILTERS]
    out += [(f"mains_{f}Hz", {"mains": f}) for f in MAINS_HZ]
    out += [(f"{n}_fixed{FIXED_SNR}dB", {"noise_fixed": {n: FIXED_SNR}}) for n in NOISES]
    out += [("combined_wearable", {"theta": 30, "amp": 0.75, "noise": {"bw": 12, "em": 12, "ma": 12}})]
    return out


def load_noise(nstdb_dir):
    """NSTDB bw/em/ma resampled to 500 Hz: {type: array (n, 2) mV}."""
    import wfdb
    from scipy.signal import resample_poly
    out = {}
    for n in NOISES:
        r = wfdb.rdrecord(f"{nstdb_dir}/{n}")
        assert r.fs == 360 and r.p_signal.shape[1] == 2
        out[n] = resample_poly(r.p_signal, 25, 18, axis=0)
    return out


def _rng(study_id, tag):
    h = int(hashlib.sha256(f"{SEED}-{study_id}-{tag}".encode()).hexdigest()[:12], 16)
    return np.random.default_rng(h)


def noise_segment(noise, ntype, study_id):
    """Seeded 10-s, single-channel, mean-removed noise segment for this patient and type."""
    rng = _rng(study_id, ntype)
    arr = noise[ntype]
    ch = int(rng.integers(arr.shape[1])); start = int(rng.integers(arr.shape[0] - N_RAW))
    seg = arr[start:start + N_RAW, ch].astype(np.float64)
    return seg - seg.mean()


def degrade(lead_i, avf, spec, noise, study_id, bandpass):
    """Return the degraded raw 500 Hz single-lead signal (mV) for one condition spec."""
    x = np.asarray(lead_i, np.float64)
    if "theta" in spec:
        t = np.deg2rad(spec["theta"])
        x = x * np.cos(t) + np.asarray(avf, np.float64) * (2 / np.sqrt(3)) * np.sin(t)
    if spec.get("invert"):
        x = -x
    # Noise level is fixed relative to the signal before attenuation (same electrode noise on a
    # smaller signal), so attenuation in the combined scenario genuinely lowers the SNR.
    p_sig = float(np.var(bandpass(x[:, None], FS_RAW)[:, 0])) if "noise" in spec else None
    if "amp" in spec:
        x = x * spec["amp"]
    if "noise_fixed" in spec:
        for ntype, snr in spec["noise_fixed"].items():
            seg = noise_segment(noise, ntype, study_id)
            v = float(np.var(bandpass(seg[:, None], FS_RAW)[:, 0]))
            if not v > 0:
                raise ValueError(f"degenerate noise segment ({ntype}, {study_id})")
            x = x + seg * np.sqrt(REF_INBAND_VAR / (v * 10 ** (snr / 10)))
    if "mains" in spec:
        ph = float(_rng(study_id, f"mains{spec['mains']}").uniform(0, 2 * np.pi))
        x = x + MAINS_PEAK_MV * np.sin(2 * np.pi * spec["mains"] * np.arange(N_RAW) / FS_RAW + ph)
    if "noise" in spec:
        for ntype, snr in spec["noise"].items():
            seg = noise_segment(noise, ntype, study_id)
            v = float(np.var(bandpass(seg[:, None], FS_RAW)[:, 0]))      # in-band noise power
            if not v > 0:
                raise ValueError(f"degenerate noise segment ({ntype}, {study_id})")
            x = x + seg * np.sqrt(p_sig / (v * 10 ** (snr / 10)))
    if "devfilter" in spec:
        from scipy.signal import butter, sosfilt, sosfilt_zi
        lo, hi = spec["devfilter"]
        sos = butter(4, [lo / (FS_RAW / 2), hi / (FS_RAW / 2)], btype="band", output="sos")
        x = sosfilt(sos, x, zi=sosfilt_zi(sos) * x[0])[0]
    return x
