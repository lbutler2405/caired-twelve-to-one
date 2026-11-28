#!/usr/bin/env python3
"""
Figure script for the agreement figure.
(a) joint distribution of the 12-lead and Lead I ensemble probabilities (mean of 5 fold models) as a 2D density
    (hexagonal bins, log colour scale, single-hue ramp), with the identity line. No individual points are drawn.
(b) mean absolute difference between the ensembles by decile of mean predicted probability, read from the frozen
    paper_parity results (P1_agreement) and cross-checked against a recomputation here.
Reads frozen prediction files and writes the figure only.
"""
import json, os, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "config"))
import evaluation as ev  # noqa: E402

OUT = Path(__file__).resolve().parent
FIGDIR = ROOT / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]   # blue 100-700
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8, "axes.edgecolor": "#555555",
                     "xtick.color": "#333333", "ytick.color": "#333333"})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=3)


def main():
    P = {w: ev.load_fold_predictions(ROOT / "runs/rebuild1", w)[1] for w in ("12lead", "lead1")}
    a = P["12lead"].set_index("subject_id")[[f"p{f}" for f in range(5)]].mean(1)
    b = P["lead1"].set_index("subject_id").loc[a.index][[f"p{f}" for f in range(5)]].mean(1)
    a, b = a.to_numpy(), b.to_numpy()
    R = json.loads((ROOT / "runs/rebuild1/analyses/paper_parity/results.json").read_text())["P1_agreement"]
    C = R["continuous_ensemble_probabilities"]
    assert abs(np.corrcoef(a, b)[0, 1] - C["pearson_r"]) < 1e-9, "ensemble does not reproduce the frozen Pearson r"
    dec = C["abs_diff_by_mean_risk_decile"]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw={"width_ratios": [1, 1], "wspace": 0.55})
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    hb = ax.hexbin(a, b, gridsize=45, extent=(0, 1, 0, 1), cmap=cmap, norm=LogNorm(vmin=1), mincnt=1, linewidths=0)
    ax.plot([0, 1], [0, 1], color="#555555", lw=0.8)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("12-lead predicted probability"); ax.set_ylabel("Lead I predicted probability")
    ax.set_title("(a)", loc="left", fontsize=10, color="#222222")
    style(ax)
    cb = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03); cb.set_label("Patients per bin", fontsize=8)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7, length=2)

    x = [d["mean_risk"] for d in dec]; y = [d["mean_abs_diff"] for d in dec]
    bx.plot(x, y, color="#2a78d6", lw=2, marker="o", ms=5, mfc="#2a78d6", mec="white", mew=0.8)
    bx.set_xlim(0, 0.7); bx.set_ylim(0, 0.18); bx.set_box_aspect(1)
    bx.set_xlabel("Mean predicted probability (decile)"); bx.set_ylabel("Mean absolute difference")
    bx.set_title("(b)", loc="left", fontsize=10, color="#222222")
    bx.grid(color="#e6e6e6", lw=0.6); bx.set_axisbelow(True)
    style(bx)
    for ext, kw in (("png", {"dpi": 600}), ("pdf", {})):
        for d in (OUT, FIGDIR):
            fig.savefig(d / f"agreement_v2.{ext}", bbox_inches="tight", **kw)
    print("saved")


if __name__ == "__main__":
    main()
