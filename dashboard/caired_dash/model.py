"""Inference with the two five-model ensembles, as evaluated in the paper.

For each fold model: raw probability -> its own Platt map (fitted on its out-of-fold development
predictions). The ensemble probability is the mean of the five recalibrated probabilities, and
the classification compares it with the mean of the five development Youden thresholds (the rule
used to group ECGs for the Grad-CAM analysis). Age and sex, and age, sex and the ECG together,
use the logistic models fitted on development patients (restricted cubic spline of age, 4 knots).
Weights are read from the local run folder and never leave this machine.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import numpy as np

from . import ROOT, ev, gc

RUN = Path(os.environ.get("CAIRED_RUN", ROOT / "runs/rebuild1"))
_PARAMS_FILE = Path(os.environ.get("CAIRED_PARAMS", Path(__file__).resolve().parents[1] / "params/caired_params.json"))
if not _PARAMS_FILE.exists():
    raise SystemExit(f"{_PARAMS_FILE} not found. The recalibration and age and sex parameters come with the model "
                     "weights, which are available on request to researchers with PhysioNet credentialed access to "
                     "MIMIC-IV, or can be rebuilt with export_params.py from the MIMIC data and a trained run.")
PARAMS = json.loads(_PARAMS_FILE.read_text())
GRADCAM_LAYER = "s3_b6_add"     # ~64 ms positions, the finer of the two layers in the paper
_lock = threading.Lock()
_models = {}


def _tf():
    import tensorflow as tf
    n = int(os.environ.get("CAIRED_THREADS", "4"))      # leave the rest of the CPU to other jobs
    try:
        tf.config.threading.set_intra_op_parallelism_threads(n)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:                                 # already initialised
        pass
    return tf


def _load(which):
    """Five fold models, each with its Grad-CAM sub-model built once (not per request)."""
    with _lock:
        if which not in _models:
            tf = _tf()
            entries = []
            for f in range(5):
                m = tf.keras.models.load_model(RUN / which / f"fold{f}.keras", compile=False)
                sub = tf.keras.Model(m.inputs, [m.get_layer(GRADCAM_LAYER).output, m.get_layer("post_relu").output])
                dense = m.get_layer("cad_chd")
                entries.append({"model": m, "sub": sub, "W": dense.kernel, "b": dense.bias})
            _models[which] = entries
        return _models[which]


def warm_up():
    """Load both ensembles and run one dummy ECG, so the first real request is not slow."""
    for w, c in (("12lead", 12), ("lead1", 1)):
        predict(w, np.zeros((2500, c), np.float32), with_gradcam=True)


def _gradcam(e, X):
    """Same computation as config/gradcam.gradcam_batch, with the sub-model reused."""
    tf = _tf()
    with tf.GradientTape() as tape:
        feats, last = e["sub"](tf.convert_to_tensor(X), training=False)
        logit = tf.squeeze(tf.matmul(tf.reduce_mean(last, axis=1), e["W"]) + e["b"], axis=-1)
    grads = tape.gradient(logit, feats)
    w = tf.reduce_mean(grads, axis=1, keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(w * feats, axis=-1)).numpy()
    n = X.shape[1]
    stride = int(2 ** round(np.log2(n / cam.shape[1])))
    t_in = np.arange(cam.shape[1]) * stride + 3
    out = np.stack([np.interp(np.arange(n), t_in, c) for c in cam])
    mx = out[:, gc.EDGE:n - gc.EDGE].max(axis=1, keepdims=True)
    prof = np.where(mx > 0, out / np.where(mx > 0, mx, 1), 0.0)
    return np.clip(prof, 0.0, 1.0).astype(np.float32), tf.sigmoid(logit).numpy()


def _sig(z):
    return 1 / (1 + np.exp(-z))


def _logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def age_sex_design(age, sex, score=None):
    k = PARAMS["age_knots"]
    cols = [ev._spline_design(np.array([float(age)]), k), np.array([[1.0 if sex == "M" else 0.0]])]
    if score is not None:
        cols.append(_logit(np.array([score]))[:, None])
    return np.column_stack(cols)


def predict(which, x, age=None, sex=None, with_gradcam=True):
    """x: (2500, C) in mV. Returns a dict for one ECG."""
    tf = _tf()
    P = PARAMS["models"][which]
    entries = _load(which)
    X = x[None].astype(np.float32)
    raw, cams = [], []
    for e in entries:
        if with_gradcam:
            prof, p = _gradcam(e, X)
            cams.append(prof[0])
            raw.append(float(p[0]))
        else:
            raw.append(float(e["model"](tf.convert_to_tensor(X), training=False).numpy()[0, 0]))
    raw = np.array(raw)
    rec = np.array([_sig(b[0] + b[1] * _logit(p)) for b, p in zip(P["platt"], raw)])
    thr = float(np.mean(P["youden"]))
    out = {"which": which, "raw_per_fold": raw.tolist(), "rec_per_fold": rec.tolist(),
           "probability": float(rec.mean()), "threshold": thr,
           "positive": bool(rec.mean() >= thr),
           "fold_positive": int(sum(r >= t for r, t in zip(rec, P["youden"])))}
    if age is not None and sex in ("M", "F"):
        b0 = np.array(PARAMS["age_sex_beta"])
        b1 = np.array(P["age_sex_ecg_beta"])
        out["age_sex_probability"] = float(_sig(ev.lp_logistic(b0, age_sex_design(age, sex)))[0])
        lp1 = np.mean([ev.lp_logistic(b1, age_sex_design(age, sex, r))[0] for r in rec])
        out["combined_probability"] = float(_sig(lp1))
    if with_gradcam:
        out["gradcam"] = np.mean(cams, axis=0)
    return out


def gradcam_regions(lead1, cam):
    """Mean normalised Grad-CAM in each wave region of this ECG's usable beats (R-anchored,
    heart-rate-scaled windows, as the primary regions in the paper)."""
    beats = gc.delineate_lead1(lead1[:, 0].astype(float))["fixed"]
    if not beats:
        return None
    regs = {r: [] for r in gc.REGIONS}
    for b in beats:
        for i, r in enumerate(gc.REGIONS):
            regs[r].append(float(cam[b[i]:b[i + 1]].mean()))
    means = {r: float(np.mean(v)) for r, v in regs.items()}
    tot = sum(means.values())
    return {"n_beats": len(beats), "means": means,
            "shares": {r: (v / tot if tot > 0 else float("nan")) for r, v in means.items()}, "beats": beats}
