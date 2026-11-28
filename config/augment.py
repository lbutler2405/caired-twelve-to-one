"""
augment.py. S2 candidate (a): training-time ECG data augmentation.

The parameters below were fixed before any augmented model was trained and are not tuned. Pure numpy, no
TensorFlow.

Applied to training batches only (config/ecg_dataset.make_sequence(..., augment=True), which refuses
augmentation on a non-shuffled validation, holdout or prediction sequence). Inputs are in mV (no z-score, the
model rescales x5 internally), so all amplitudes below are in mV.

Per training example, in this order.
  1. amplitude scaling: each lead multiplied by its own factor ~ U[0.8, 1.2] (independent per lead);
  2. circular time shift: one integer shift ~ U{-250, ..., +250} samples (+/- 1 s at 250 Hz), the same
     for all leads of the example (np.roll along time), so the leads stay time-aligned;
  3. additive baseline wander: an independent sinusoid per lead, A sin(2 pi f t + phi) with
     f ~ U[0.05, 0.5] Hz, A ~ U[0, 0.1] mV, phi ~ U[0, 2 pi), each drawn separately for every lead
     (chosen per lead, not common to all leads: real wander differs between electrodes);
  4. additive white Gaussian noise: one SD per example ~ U[0, 0.02] mV, noise i.i.d. over time and leads.
Scaling is applied first so the wander and noise amplitudes are the stated mV values.

Leads are treated identically and independently, so the augmentation of Lead I is the same
distribution whether Lead I is the only input (lead1 model) or one of 12 (12-lead model), and it
works unchanged for any channel subset (it is applied after channel selection).

Reproducibility: random draws come from batch_rng(seed, epoch, batch_index), a generator keyed on
(seed, epoch, batch) rather than one shared stream, so the result does not depend on the order in
which Keras' loader threads fetch batches. Shapes and dtype (float32) are preserved.
"""
from __future__ import annotations
import numpy as np

FS_HZ = 250
SCALE_RANGE = (0.8, 1.2)          # multiplicative, per lead
MAX_SHIFT_S = 1.0                 # +/- seconds, circular
WANDER_FREQ_HZ = (0.05, 0.5)
WANDER_MAX_AMP_MV = 0.1
NOISE_MAX_SD_MV = 0.02

PARAMS = {"scale_range": list(SCALE_RANGE), "max_shift_s": MAX_SHIFT_S, "fs_hz": FS_HZ,
          "wander_freq_hz": list(WANDER_FREQ_HZ), "wander_max_amp_mv": WANDER_MAX_AMP_MV,
          "wander": "independent_per_lead", "noise_max_sd_mv": NOISE_MAX_SD_MV,
          "order": ["scale", "shift", "wander", "noise"], "rng": "default_rng([seed, epoch, batch])"}


def batch_rng(seed: int, epoch: int, batch_index: int) -> np.random.Generator:
    """Generator for one batch of one epoch, independent of thread scheduling."""
    return np.random.default_rng([int(seed), int(epoch), int(batch_index)])


def draw_params(rng: np.random.Generator, n: int, n_leads: int, fs: int = FS_HZ) -> dict:
    """Draw all augmentation parameters for n examples (fixed draw order)."""
    max_shift = int(round(MAX_SHIFT_S * fs))
    return {
        "scale": rng.uniform(SCALE_RANGE[0], SCALE_RANGE[1], size=(n, n_leads)),
        "shift": rng.integers(-max_shift, max_shift + 1, size=n),
        "wander_freq": rng.uniform(WANDER_FREQ_HZ[0], WANDER_FREQ_HZ[1], size=(n, n_leads)),
        "wander_amp": rng.uniform(0.0, WANDER_MAX_AMP_MV, size=(n, n_leads)),
        "wander_phase": rng.uniform(0.0, 2 * np.pi, size=(n, n_leads)),
        "noise_sd": rng.uniform(0.0, NOISE_MAX_SD_MV, size=n),
    }


def augment_batch(X: np.ndarray, rng: np.random.Generator, fs: int = FS_HZ, return_params: bool = False):
    """Augment a batch X of shape (batch, time, leads) in mV. Returns a new float32 array of the same
    shape (X is not modified). With return_params=True the drawn parameters are returned too."""
    X = np.asarray(X)
    if X.ndim != 3:
        raise ValueError(f"expected (batch, time, leads), got shape {X.shape}")
    n, T, C = X.shape
    p = draw_params(rng, n, C, fs)
    Y = X.astype(np.float64) * p["scale"][:, None, :]
    for i in range(n):
        if p["shift"][i]:
            Y[i] = np.roll(Y[i], int(p["shift"][i]), axis=0)
    t = np.arange(T, dtype=np.float64)[None, :, None] / fs
    Y += p["wander_amp"][:, None, :] * np.sin(2 * np.pi * p["wander_freq"][:, None, :] * t
                                              + p["wander_phase"][:, None, :])
    Y += rng.standard_normal(size=Y.shape) * p["noise_sd"][:, None, None]
    Y = Y.astype(np.float32)
    return (Y, p) if return_params else Y
