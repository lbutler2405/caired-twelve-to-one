"""
stress_pair.py. Post hoc and descriptive. Does the Leads I and II gain survive
six-lead-handheld-like recording conditions? Conditions fixed before any code ran. Runner: run_stress_pair.py.

Lead I in every condition is produced by the frozen functions (config/stress_test.py degrade, config/stress_device.py
degrade), so it is identical to the frozen Lead I stress inputs. Lead II receives the same deterministic changes and,
for noise, the noise implied by a three-electrode model: n_II = 0.5 * n_I + r, r independent of n_I with in-band
variance var_inband(n_I) * (0.5 + k^2) / 2 (k = leg-electrode noise scale relative to the hand electrodes).
"""
from __future__ import annotations
import numpy as np
import stress_test as stt
import stress_device as sd

FS, N = 500, 5000
SNRS = stt.SNRS
NOISES = stt.NOISES


def conditions():
    """Ordered (name, spec, frozen) list; frozen = (folder, name) of the frozen Lead I input this condition reproduces."""
    T, D = "stress_test", "stress_device"
    out = [("clean", {}, (T, "clean"))]
    out += [(f"amp_x{a}", {"amp": a}, (T, f"amp_x{a}")) for a in stt.AMPS]
    for n in NOISES:
        for s in SNRS:
            out.append((f"{n}_{s}dB_k1", {"noise": (n, s), "k": 1.0}, (T, f"{n}_{s}dB")))
    for s in SNRS:
        out.append((f"em_{s}dB_k2", {"noise": ("em", s), "k": 2.0}, (T, f"em_{s}dB")))
    for n in NOISES:
        out.append((f"{n}_fixed12dB_k1", {"noise_fixed": (n, stt.FIXED_SNR), "k": 1.0}, (T, f"{n}_fixed12dB")))
    out.append(("em_fixed12dB_k2", {"noise_fixed": ("em", stt.FIXED_SNR), "k": 2.0}, (T, "em_fixed12dB")))
    out += [("devfilter_causal_0p5_40Hz", {"devfilter": (0.5, 40.0)}, (T, "devfilter_causal_0p5_40Hz")),
            ("devfilter_causal_1_25Hz", {"devfilter": (1.0, 25.0)}, (T, "devfilter_causal_1_25Hz")),
            ("filt_lo05_causal", {"filter": ("lo05", "causal")}, (D, "filt_lo05_causal"))]
    for f in stt.MAINS_HZ:
        for m in (1, 2):
            out.append((f"mains_{f}Hz_II_x{m}", {"mains": f, "mains_ii": float(m)}, (T, f"mains_{f}Hz")))
    for ver in ("causal", "zerophase"):
        for lev in ("cal", "calrobust"):
            for k in (1, 2):
                out.append((f"prof_handheld_{ver}_{lev}_k{k}", {"profile": ("hi05", ver, lev), "k": float(k)},
                            (D, f"prof_handheld_{ver}_{lev}")))
    out.append(("prof_handheld_lo005_causal_cal_k1", {"profile": ("lo005", "causal", "cal"), "k": 1.0}, None))
    out += [("reversed_grip", {"grip": True}, (T, "polarity_inverted")),
            ("bottom_on_left_hand", {"hand": True}, (T, "clean")),
            ("leg_contact_dropout", {"dropout": True}, (T, "clean"))]
    return out


def _inband_var(x, bandpass):
    return float(np.var(bandpass(np.asarray(x, np.float64)[:, None], FS)[:, 0]))


def leg_segment(noise, ntype, study_id):
    """Independent seeded 10-s NSTDB segment for the leg-electrode term: own seed tag, and a window that does not
    overlap in time the window of the frozen Lead I segment (both NSTDB channels are recorded simultaneously)."""
    r0 = stt._rng(study_id, ntype); _ = int(r0.integers(noise[ntype].shape[1])); s0 = int(r0.integers(noise[ntype].shape[0] - N))
    rng = stt._rng(study_id, f"{ntype}-LL"); arr = noise[ntype]
    for _ in range(1000):
        ch = int(rng.integers(arr.shape[1])); st = int(rng.integers(arr.shape[0] - N))
        if abs(st - s0) >= N:
            seg = arr[st:st + N, ch].astype(np.float64)
            return seg - seg.mean()
    raise RuntimeError("no non-overlapping noise window")


def leg_term(n_i, ntype, study_id, noise, k, bandpass):
    """r: independent of n_I, in-band variance var_inband(n_I) * (0.5 + k^2) / 2."""
    seg = leg_segment(noise, ntype, study_id)
    v_seg = _inband_var(seg, bandpass); v_i = _inband_var(n_i, bandpass)
    if not v_seg > 0:
        raise ValueError(f"degenerate leg noise segment ({ntype}, {study_id})")
    return seg * np.sqrt(v_i * (0.5 + k ** 2) / 2 / v_seg)


def _causal_band(x, lo, hi):
    from scipy.signal import butter, sosfilt, sosfilt_zi
    sos = butter(4, [lo / (FS / 2), hi / (FS / 2)], btype="band", output="sos")
    return sosfilt(sos, x, zi=sosfilt_zi(sos) * x[0])[0]


def make_pair(leads, spec, study_id, noise, calib, bandpass):
    """Return (lead_I_raw, lead_II_raw, info) at 500 Hz (mV). info: dict of noise diagnostics (or {})."""
    I = np.asarray(leads["I"], np.float64); II = np.asarray(leads["II"], np.float64); info = {}
    if not spec:
        return I, II, info
    if "amp" in spec:
        a = spec["amp"]
        return stt.degrade(I, leads["aVF"], {"amp": a}, noise, study_id, bandpass), II * a, info
    if "noise" in spec or "noise_fixed" in spec:
        key = "noise" if "noise" in spec else "noise_fixed"; ntype, snr = spec[key]
        xi = stt.degrade(I, leads["aVF"], {key: {ntype: snr}}, noise, study_id, bandpass)
        n_i = xi - I                                                   # the frozen Lead I noise term, exactly
        r = leg_term(n_i, ntype, study_id, noise, spec["k"], bandpass)
        n_ii = 0.5 * n_i + r
        info = {"snr_I": 10 * np.log10(_inband_var(I, bandpass) / _inband_var(n_i, bandpass)),
                "snr_II": 10 * np.log10(_inband_var(II, bandpass) / _inband_var(n_ii, bandpass)),
                "corr": float(np.corrcoef(bandpass(n_i[:, None], FS)[:, 0], bandpass(n_ii[:, None], FS)[:, 0])[0, 1])}
        return xi, II + n_ii, info
    if "devfilter" in spec:
        lo, hi = spec["devfilter"]
        return stt.degrade(I, leads["aVF"], {"devfilter": (lo, hi)}, noise, study_id, bandpass), _causal_band(II, lo, hi), info
    if "filter" in spec:
        return sd.degrade(leads, spec, study_id, noise, bandpass), sd.apply_filter(II, *spec["filter"]), info
    if "mains" in spec:
        f = spec["mains"]
        xi = stt.degrade(I, leads["aVF"], {"mains": f}, noise, study_id, bandpass)
        return xi, II + spec["mains_ii"] * (xi - I), info
    if "profile" in spec:
        filt, ver, lev = spec["profile"]; k = spec["k"]
        level = float(calib["SNR_CAL"] if lev == "cal" else calib["SNR_CAL_ROBUST"])
        amp = float(calib["AMP_CAL"]); mix = dict(calib["NOISE_MIX"]); v = "causal" if ver == "causal" else "magnitude"
        kk = np.sqrt(sd.REF_INBAND_VAR / 10 ** (level / 10))
        yi = I * amp; yii = II * amp; vi_tot = 0.0; vii_tot = 0.0
        for nt in ("bw", "em", "ma"):                                  # same loop and arithmetic as sd.degrade
            wgt = float(mix.get(nt, 0.0))
            if wgt == 0:
                continue
            seg = stt.noise_segment(noise, nt, study_id)
            sdv = float(np.std(bandpass(seg[:, None], FS)[:, 0]))
            if not sdv > 0:
                raise ValueError(f"degenerate noise segment ({nt}, {study_id})")
            n_i = kk * wgt * seg / sdv
            yi = yi + n_i
            yii = yii + 0.5 * n_i + leg_term(n_i, nt, study_id, noise, k, bandpass)
        out_i = sd.resample_round(sd.apply_filter(yi, filt, v), 300)
        out_ii = sd.resample_round(sd.apply_filter(yii, filt, v), 300)
        if filt == "hi05":                                             # must equal the frozen profile input
            ref = sd.degrade(leads, {"profile": (300, "hi05", v, level, amp, mix)}, study_id, noise, bandpass)
            if np.abs(ref - out_i).max() > 1e-9:
                raise RuntimeError(f"profile Lead I does not reproduce the frozen profile ({study_id})")
        return out_i, out_ii, info
    if spec.get("grip"):
        return stt.degrade(I, leads["aVF"], {"invert": True}, noise, study_id, bandpass), II - I, info
    if spec.get("hand"):
        return I, I.copy(), info
    if spec.get("dropout"):
        rng = stt._rng(study_id, "legdropout"); w = int(0.5 * FS); y = II.copy()
        while True:
            s = np.sort(rng.integers(FS, N - FS - w, size=2))
            if s[1] - s[0] >= w:
                break
        for a in s:
            y[a:a + w] = II[a] + 1.0
        return I, y, info
    raise ValueError(spec)


LIMB6_ORDER = ("I", "II", "III", "aVR", "aVL", "aVF")   # = lead_subsets.SUBSETS["limb6"], the order the limb6 model was trained on


def derived_limb(x2):
    """(n, T, 2) [I, II] -> (n, T, 6) in the limb6 training order I, II, III, aVR, aVL, aVF (lead_subsets.SUBSETS["limb6"]),
    calculated as a six-lead device does. A first version returned aVF before aVL (cache order), which is not the
    order the limb6 model was trained on. Those limb6 predictions were discarded (kept as predictions_v1_limb6_wrong_order)."""
    import lead_subsets as ls
    assert tuple(ls.SUBSETS["limb6"]) == LIMB6_ORDER
    I, II = x2[..., 0], x2[..., 1]
    return np.stack([I, II, II - I, -(I + II) / 2, I - II / 2, II - I / 2], axis=-1).astype(np.float32)
