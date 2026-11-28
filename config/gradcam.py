"""
gradcam.py. Grad-CAM explainability and morphology-aligned attribution
(manuscript section 2.11 / 3.4), re-run on the rebuilt models. Every choice is fixed here before
running. Descriptive only. Nothing feeds back into models or evaluation.
Runner: run_gradcam.py.

Design (as in the original manuscript unless stated).
  * Grad-CAM per fold model on the holdout index ECGs (positions mapped to their exact receptive-
    field centres, with profiles scaled by their maximum within [0.3 s, 9.7 s] because the outer 0.3 s
    carry a zero-padding edge artefact): gradient of the model's output logit with
    respect to the feature maps of two layers, both reported: 'post_relu' (final residual
    representation, 79 positions = ~127 ms per position - the original method) and 's3_b6_add'
    (end of stage 3, 157 positions = ~64 ms, matching the original network's final-layer
    resolution). Chosen on resolution grounds alone (the final layer is coarser than the QRS
    complex, so region-level attribution there is mostly smoothing), which is stated as a limitation. Channel weights =
    time-averaged gradients, then a weighted sum of feature maps, ReLU, linear interpolation to 2,500
    samples, scaled to [0, 1] within each recording (divided by its maximum). (The original used
    the softmax positive-class score. With a sigmoid output the logit gradient differs only by a
    positive per-recording factor, which the per-recording scaling removes.)
  * Ensemble profile per recording = mean of the 5 fold models' scaled profiles.
  * Outcome groups (TP/FP/TN/FN): ensemble of the per-fold Platt-recalibrated holdout scores
    against the mean of the 5 development (own-fold OOF) Youden thresholds - development-derived,
    so no holdout information chooses the grouping.
  * Delineation on Lead I of the cached 250 Hz input (mV) with NeuroKit2 0.2.13 (ecg_peaks, with QRS
    onset/offset from ecg_delineate method='dwt'), for both models (common morphological reference).
    Before the full run, dwt P/T onsets and offsets were found to be
    implausible (31% of P and 24% of T waves < 40 ms, with boundaries hugging the peaks), so the primary
    regions are anchored to the R peak and the QRS onset/offset with heart-rate-scaled windows (see
    delineate_lead1). The dwt-based regions are kept as a sensitivity analysis. Beats within 0.3 s
    of the recording ends are not used. A recording without a usable beat is excluded (counted).
  * Regions: P, PR, QRS, ST, T. Per beat, the profile is resampled piecewise-linearly onto a
    normalised 200-point cycle with segment lengths proportional to the median region durations
    over all usable holdout beats. Beat profiles are averaged within the recording first. Regional
    attribution = mean normalised Grad-CAM within each region (absolute level = amount of positive
    evidence, which tracks predicted risk) and regional share = region / sum of regions (location,
    used for between-group and between-model comparisons).
  * Control: landmarks shifted by +400 ms (circularly within the recording), and a beat-locked pattern
    should disappear.
  * Limitations (stated): Grad-CAM positions integrate several hundred ms (effective width ~0.4-0.85
    s, theoretical receptive field 3.1 s at s3_b6_add, 5.1 s at post_relu), so 'region' means
    beat-phase-locked emphasis, not wave-specific evidence.
  * Summaries: regional mean +/- SD per model x outcome group, population-mean aligned profiles and
    Pearson correlation of mean aligned profiles between models and between groups.
"""
from __future__ import annotations
import numpy as np

REGIONS = ("P", "PR", "QRS", "ST", "T")
LANDMARKS = ("ECG_P_Onsets", "ECG_P_Offsets", "ECG_R_Onsets", "ECG_R_Offsets", "ECG_T_Onsets", "ECG_T_Offsets")
N_ALIGNED = 200
FS = 250


LAYERS = {"post_relu": "final residual representation (79 positions, ~127 ms) - as in the original method",
          "s3_b6_add": "end of residual stage 3 (157 positions, ~64 ms) - higher temporal resolution"}


def gradcam_batch(model, X, layer="post_relu"):
    """Grad-CAM profiles for a batch X (B, 2500, C) at `layer`: (profiles scaled to [0,1] per
    recording, sigmoid(logit) recomputed - checked against model.predict by the runner).
    The model ends post_relu -> GlobalAveragePooling1D -> Dense(1, sigmoid) (no dropout at
    inference), so logit = mean_t(post_relu) @ W + b exactly, and gradients flow back to `layer`
    through the same forward pass."""
    import tensorflow as tf
    sub = tf.keras.Model(model.inputs, [model.get_layer(layer).output, model.get_layer("post_relu").output])
    dense = model.get_layer("cad_chd")
    W, b = dense.kernel, dense.bias
    with tf.GradientTape() as tape:
        feats, last = sub(tf.convert_to_tensor(X), training=False)
        logit = tf.squeeze(tf.matmul(tf.reduce_mean(last, axis=1), W) + b, axis=-1)
    grads = tape.gradient(logit, feats)                                 # (B, T', K)
    w = tf.reduce_mean(grads, axis=1, keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(w * feats, axis=-1)).numpy()         # (B, T')
    n = X.shape[1]
    # Exact receptive-field centres of the down-sampling path (stem conv k15 s2 'same', pool k3 s2,
    # then stride-2 stages): position j is centred at stride*j + 3 (stride 32 for post_relu, 79
    # positions; 16 for s3_b6_add, 157 positions). Checked numerically.
    stride = int(2 ** round(np.log2(n / cam.shape[1])))
    t_in = np.arange(cam.shape[1]) * stride + 3
    out = np.stack([np.interp(np.arange(n), t_in, c) for c in cam])
    # Scale by the maximum over the analysed interior only: the first/last 0.3 s carry a zero-padding
    # edge artefact that would otherwise set the scale in about half the recordings.
    mx = out[:, EDGE:n - EDGE].max(axis=1, keepdims=True)
    prof = np.where(mx > 0, out / np.where(mx > 0, mx, 1), 0.0)
    prof = np.clip(prof, 0.0, 1.0).astype(np.float32)        # outer 0.3 s (never analysed) can exceed 1
    return prof, tf.sigmoid(logit).numpy()


EDGE = int(0.3 * FS)          # beats within 0.3 s of either end of the 10 s recording are not used


def delineate_lead1(sig):
    """Delineate Lead I. Returns {'fixed': [...], 'dwt': [...]} - lists of usable beats, each a
    6-tuple of sample positions (start of P, P|PR, PR|QRS, QRS|ST, ST|T, end of T).
    'fixed' (primary): anchored to the R peak and the dwt QRS onset/offset, with heart-rate-scaled
      windows (RR = mean of the adjacent R-R intervals, s): P = [R-220 ms, R-120 ms];
      PR = [R-120 ms, QRS onset]; QRS = [onset, offset]; ST = [offset, R + 160*sqrt(RR) ms];
      T = [R + 160*sqrt(RR) ms, R + 360*sqrt(RR) ms].
    'dwt' (sensitivity): NeuroKit2 dwt P/T onsets and offsets (found to hug the wave peaks).
    A beat is usable if all its boundaries exist, are strictly increasing and lie within
    [EDGE, len - EDGE)."""
    import warnings
    import neurokit2 as nk
    res = {"fixed": [], "dwt": []}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            _, rp = nk.ecg_peaks(sig, sampling_rate=FS)
            r = np.asarray(rp["ECG_R_Peaks"], int)
            if len(r) < 3:
                return res
            _, w = nk.ecg_delineate(sig, rp, sampling_rate=FS, method="dwt")
        except Exception:
            return res
    L = {k: np.asarray(w[k], float) for k in LANDMARKS}
    if any(len(v) != len(r) for v in L.values()):
        return res
    n = len(sig); ms = FS / 1000.0
    ok = lambda b: all(np.isfinite(b)) and np.all(np.diff(b) > 0) and b[0] >= EDGE and b[-1] < n - EDGE
    for k in range(len(r)):
        rr = [r[k] - r[k - 1]] if k > 0 else []
        rr += [r[k + 1] - r[k]] if k + 1 < len(r) else []
        rr_s = np.mean(rr) / FS
        qon, qoff = L["ECG_R_Onsets"][k], L["ECG_R_Offsets"][k]
        st_end = r[k] + 160 * np.sqrt(rr_s) * ms; t_end = r[k] + 360 * np.sqrt(rr_s) * ms
        if k + 1 < len(r):                                   # never run into the next beat's P window
            t_end = min(t_end, r[k + 1] - 220 * ms)
        bf = np.array([r[k] - 220 * ms, r[k] - 120 * ms, qon, qoff, st_end, t_end])
        if np.all(np.isfinite(bf)):
            bf = np.round(bf)                                # round first, then apply the usability rule
            if ok(bf):
                res["fixed"].append(tuple(int(v) for v in bf))
        bd = np.array([L[x][k] for x in LANDMARKS])
        if ok(bd):
            res["dwt"].append(tuple(int(v) for v in bd))
    return res


def segment_points(median_durations):
    """Number of aligned points per region, proportional to median durations, summing to 200."""
    d = np.asarray(median_durations, float)
    raw = d / d.sum() * N_ALIGNED
    pts = np.maximum(1, np.floor(raw).astype(int))
    while pts.sum() < N_ALIGNED:
        pts[np.argmax(raw - pts)] += 1
    while pts.sum() > N_ALIGNED:
        pts[np.argmax(pts)] -= 1
    return pts


def align_beat(profile, beat, pts):
    """Resample a profile onto the normalised cycle: region r gets pts[r] points spaced uniformly
    from its start landmark to (excluding) its end landmark."""
    out = []
    for r in range(5):
        a, b = beat[r], beat[r + 1]
        x = np.linspace(a, b, pts[r], endpoint=False)
        out.append(np.interp(x, np.arange(len(profile)), profile))
    return np.concatenate(out)


def regional_means(aligned, pts):
    edges = np.concatenate([[0], np.cumsum(pts)])
    return {REGIONS[r]: float(aligned[edges[r]:edges[r + 1]].mean()) for r in range(5)}


def regional_shares(means):
    """Each region's share of the summed regional means (location, independent of overall level)."""
    tot = sum(means.values())
    return {f"{k}_share": (v / tot if tot > 0 else float("nan")) for k, v in means.items()}
