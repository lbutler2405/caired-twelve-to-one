#!/usr/bin/env python3
"""
Figure script for the Grad-CAM profile figure. Plots the saved population-mean aligned profiles (run_gradcam.py output
runs/rebuild1/analyses/gradcam/aligned_mean_{model}_fixed_s3_b6_add.npy, rows in GROUPS order TP, FP, TN, FN) on the
normalised 200-point cycle. Region boundaries come from summary.json (fixed regions, aligned_points). Nothing is recomputed.
Colour shows the predicted class (blue positive, orange negative). Line style shows correct (solid) or incorrect (dashed).
"""
import json, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parents[2]))
G = ROOT / "runs/rebuild1/analyses/gradcam"
OUT = Path(__file__).resolve().parent
FIGDIR = ROOT / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
GROUPS = ("TP", "FP", "TN", "FN")
STYLE = {"TP": ("#2a78d6", "-", "True positive"), "FP": ("#2a78d6", (0, (4, 2)), "False positive"),
         "TN": ("#eb6834", "-", "True negative"), "FN": ("#eb6834", (0, (4, 2)), "False negative")}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8, "axes.edgecolor": "#555555",
                     "xtick.color": "#333333", "ytick.color": "#333333"})

S = json.loads((G / "summary.json").read_text())
pts = S["fixed"]["aligned_points"]
regions = ["P", "PR", "QRS", "ST", "T"]
edges = np.cumsum([0] + [pts[r] for r in regions])
assert edges[-1] == 200
prof = {w: np.load(G / f"aligned_mean_{w}_fixed_s3_b6_add.npy") for w in ("12lead", "lead1")}
ymax = 1.08 * max(p.max() for p in prof.values())

beat = np.load(OUT / "mean_lead1_beat_aligned.npy")   # population-mean Lead I beat, same alignment (mean_lead1_beat.py)
fig = plt.figure(figsize=(7.4, 3.9))
gsp = fig.add_gridspec(2, 2, height_ratios=[4, 1], hspace=0.06, wspace=0.12)
axes = [fig.add_subplot(gsp[0, 0]), None]
axes[1] = fig.add_subplot(gsp[0, 1], sharey=axes[0])
strips = [fig.add_subplot(gsp[1, j], sharex=axes[j]) for j in range(2)]
for ax, sx, (w, title) in zip(axes, strips, (("12lead", "(a) 12-lead model"), ("lead1", "(b) Lead I model"))):
    for k, r in enumerate(regions):
        if k % 2 == 0:
            ax.axvspan(edges[k], edges[k + 1], color="#f0f0f0", lw=0, zorder=0)
        ax.text((edges[k] + edges[k + 1]) / 2, ymax * 0.97, r, ha="center", va="top", fontsize=8, color="#555555")
    x = np.arange(200)
    for i, g in enumerate(GROUPS):
        c, ls, lab = STYLE[g]
        ax.plot(x, prof[w][i], color=c, ls=ls, lw=1.8, label=lab, zorder=2)
    ax.set_xlim(0, 199); ax.set_ylim(0, ymax)
    ax.tick_params(labelbottom=False, bottom=False)
    for k in range(5):
        if k % 2 == 0:
            sx.axvspan(edges[k], edges[k + 1], color="#f0f0f0", lw=0, zorder=0)
    sx.plot(np.arange(200), beat, color="#555555", lw=1.2)
    sx.set_xlim(0, 199); sx.set_xticks([]); sx.set_yticks([])
    y0 = beat.min() - 0.02                                   # 0.25 mV scale bar at the right edge
    sx.set_ylim(y0, max(beat.max(), y0 + 0.32) + 0.02)
    if w == "lead1":
        sx.plot([206, 206], [y0 + 0.05, y0 + 0.30], color="#222222", lw=1.2, clip_on=False)
        sx.text(209, y0 + 0.175, "0.25 mV", ha="left", va="center", fontsize=7, color="#222222", clip_on=False)
    for sp in ("top", "right", "left"):
        sx.spines[sp].set_visible(False)
    ax.set_title(title, loc="left", fontsize=10, color="#222222")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=3)
axes[0].set_ylabel("Mean scaled Grad-CAM intensity")
plt.setp(axes[1].get_yticklabels(), visible=False)
strips[0].set_ylabel("Mean\nLead I", fontsize=8, rotation=0, ha="right", va="center")
fig.supxlabel("Normalised cardiac cycle", y=0.03, fontsize=9)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, -0.07), ncol=4, frameon=False, fontsize=8, handlelength=2.6)
for ext, kw in (("png", {"dpi": 600}), ("pdf", {})):
    for d in (OUT, FIGDIR):
        fig.savefig(d / f"gradcam_profiles_v2.{ext}", bbox_inches="tight", **kw)
print("edges", edges.tolist())
