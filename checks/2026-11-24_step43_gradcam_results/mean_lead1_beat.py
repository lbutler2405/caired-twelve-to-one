#!/usr/bin/env python3
"""Population-mean Lead I beat on the Grad-CAM normalised cycle (aggregate only), for display under the profiles.
Each beat of each usable holdout recording is aligned with config/gradcam.align_beat using the same stored landmarks
(runs/rebuild1/analyses/gradcam/beats.json, 'fixed') and region points (summary.json) as the Grad-CAM maps, averaged
within the recording, then across recordings. Input: the cached preprocessed Lead I (0.5-40 Hz, 250 Hz, mV)."""
import json, os, sys
from pathlib import Path
import numpy as np
ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "config"))
import gradcam as gc, ecg_dataset as ed  # noqa: E402
G = ROOT / "runs/rebuild1/analyses/gradcam"
S = json.loads((G / "summary.json").read_text())
pts = np.array([S["fixed"]["aligned_points"][r] for r in gc.REGIONS])
beats = json.loads((G / "beats.json").read_text())
cache = ROOT / "data" / ed.CACHE_SUBDIR
acc, n = np.zeros(gc.N_ALIGNED), 0
for sid, b in beats.items():
    bb = b["fixed"]
    if not bb:
        continue
    x = np.load(ed.cache_path(cache, "lead1", sid)).astype("float64").ravel()
    acc += np.mean([gc.align_beat(x, beat, pts) for beat in bb], axis=0); n += 1
mean = acc / n
np.save(Path(__file__).resolve().parent / "mean_lead1_beat_aligned.npy", mean)
print("recordings", n, "min %.3f max %.3f mV" % (mean.min(), mean.max()))
