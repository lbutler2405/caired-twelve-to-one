"""Supplementary figure. Grad-CAM cardiac-cycle regions on a synthetic Lead I-like ECG.
Region boundaries follow the formulas of the project's region code (config/gradcam.delineate_lead1, lines with
st_end / t_end / bf), reproduced in regions() below. The R peak and QRS onset/offset are taken from the synthetic
construction because the wavelet delineator (tuned for real recordings) does not return a QRS offset on this
idealised waveform. The synthetic ECG is passed through the production preprocessing (0.5-40 Hz zero-phase
band-pass at 500 Hz, resampled to 250 Hz, see config/ecg_preprocess). No patient data are used.
Panels: 60 bpm and 150 bpm (at 150 bpm the T region is cut off before the next beat's P region).
Output: figures/supp_gradcam_regions.{png,pdf}. Boundaries are also printed."""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "config"))
import ecg_preprocess as ep
import gradcam as gc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = ROOT / "figures"
FS_IN, FS = 500, gc.FS          # 500 Hz synthetic input, with regions computed at the model input rate (250 Hz)

QRS_HALF = 0.045   # QRS onset/offset of the synthetic beat: R -/+ 45 ms (triangular QRS, 90 ms)

def synth(hr, seconds=10, fs=FS_IN):
    """Lead I-like synthetic sinus ECG (mV): Gaussian P and T waves, triangular QRS. Returns signal and R times (s)."""
    t = np.arange(seconds * fs) / fs; x = np.zeros_like(t); rs = []
    g = lambda c, w, a: a * np.exp(-0.5 * ((t - c) / w) ** 2)
    for r in np.arange(0.5, seconds - 0.4, 60 / hr):
        x += g(r - 0.16, 0.025, 0.12)                                       # P
        x += np.clip(1 - np.abs(t - r) / QRS_HALF, 0, None) * 1.0           # QRS, R 1.0 mV
        x += g(r + 0.20 * np.sqrt(60 / hr), 0.04 * np.sqrt(60 / hr), 0.25)  # T (rate-scaled timing)
        rs.append(r)
    return x, np.array(rs)

def regions(r_s, k):
    """Boundaries (s) of beat k exactly as config/gradcam.delineate_lead1 'fixed' (RR = mean adjacent R-R)."""
    rr = [r_s[k] - r_s[k - 1]] if k > 0 else []
    rr += [r_s[k + 1] - r_s[k]] if k + 1 < len(r_s) else []
    rr_s = float(np.mean(rr)); r = r_s[k]
    st_end = r + 0.160 * np.sqrt(rr_s); t_end = r + 0.360 * np.sqrt(rr_s)
    if k + 1 < len(r_s):
        t_end = min(t_end, r_s[k + 1] - 0.220)                              # never into the next beat's P window
    return [r - 0.220, r - 0.120, r - QRS_HALF, r + QRS_HALF, st_end, t_end], rr_s

COL = {"P": "#2a78d6", "PR": "#eda100", "QRS": "#eb6834", "ST": "#1baf7a", "T": "#e87ba4"}
NAMES = ["P", "PR", "QRS", "ST", "T"]
fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True, sharey=True)
X0, X1 = -350, 600     # common time window relative to the R peak (ms)
record = {}
for ax, hr in zip(axes, (60, 150)):
    x500, r_s = synth(hr)
    x = ep._finish(ep._bandpass(x500[:, None], FS_IN), FS_IN)[:, 0]    # production filter + 250 Hz resampling
    kmid = len(r_s) // 2
    bs, rr_s = regions(r_s, kmid)
    b = [float(np.round(v * FS)) for v in bs]                            # samples at 250 Hz, rounded as in the analysis
    beats = [[float(np.round(v * FS)) for v in regions(r_s, j)[0]] for j in range(len(r_s))]
    t_end_uncapped = r_s[kmid] + 0.360 * np.sqrt(rr_s)
    t = np.arange(len(x)) / FS
    rpk = r_s[kmid]
    tm = (t - rpk) * 1000                                               # ms from R
    pr_level = np.median(x[(tm >= -110) & (tm <= -60)])                 # display only: PR-segment level -> 0 mV
    m = (tm >= X0) & (tm <= X1)
    ax.plot(tm[m], x[m] - pr_level, color="#2b2b2b", lw=1.6, zorder=4)
    ax.axhline(0, color="#9a9a9a", lw=0.6, zorder=2)
    ymin, ymax = -0.35, 1.35
    edges = [(v / FS - rpk) * 1000 for v in b]
    for i, name in enumerate(NAMES):
        ax.axvspan(edges[i], edges[i + 1], color=COL[name], alpha=0.38, lw=0, zorder=1)
        ax.text((edges[i] + edges[i + 1]) / 2, 1.06, name, ha="center", va="center", fontsize=9, color="#2b2b2b", zorder=5)
    for e in edges:                                                     # thin separators + boundary values (ms)
        ax.axvline(e, color="white", lw=1.0, zorder=1.5)
        ax.text(e, 1.24, f"{e:+.0f}" if abs(e) > 0.5 else "0", ha="center", va="center", fontsize=7, color="#444444", zorder=6, bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax.plot([0, 0], [ymin, 0.95], color="#2b2b2b", lw=0.6, ls=":", zorder=3)   # R peak, stopping below the labels
    nxt = [bb for bb in beats if bb[0] > b[0]]
    if nxt:
        xn = (nxt[0][0] / FS - rpk) * 1000
        if xn <= X1:
            ax.axvline(xn, color="#555555", lw=1, ls="--", zorder=3)
            ax.text(xn - 6, -0.31, "next R - 220 ms (T cap)", fontsize=7.5, color="#444444", ha="right", va="bottom")
    tu = (t_end_uncapped - rpk) * 1000
    if tu > edges[-1] + 1:                                              # cap active: mark the uncapped T end
        ax.plot([tu, tu], [ymin, 0.95], color="#b04a7a", lw=1.0, ls=(0, (2, 2)), zorder=3)
        ax.text(tu + 6, 0.55, f"uncapped T end\n(+{tu:.0f} ms)", fontsize=7.5, color="#8a3a60", ha="left", va="center")
    ax.set_xlim(X0, X1); ax.set_ylim(ymin, ymax)
    ax.set_ylabel("Lead I amplitude (mV)")
    ax.set_title(f"{hr} beats per minute (RR {rr_s * 1000:.0f} ms)", fontsize=10, loc="left")
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    rp = rpk
    record[f"{hr}bpm"] = {name: [round(edges[i]), round(edges[i + 1])] for i, name in enumerate(NAMES)}
    record[f"{hr}bpm"]["uncapped_T_end_ms"] = round(tu)
axes[-1].set_xlabel("Time from R peak (ms)")
fig.tight_layout()
OUT.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"supp_gradcam_regions.{ext}", dpi=300)
(Path(__file__).parent / "boundaries_ms_relative_to_R.json").write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
