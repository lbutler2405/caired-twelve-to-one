#!/usr/bin/env python3
"""Figure for the device-acquisition stress analysis, drawn only from the verified results.
Reads runs/rebuild1/analyses/stress_device/results.json (and the stress test results for the 12-lead reference)
and writes runs/rebuild1/analyses/stress_device/stress_device.png. Read-only on results.

Panel A: the four device filters, each as recorded (causal), magnitude only (zero phase) and phase only with the
bulk delay removed. Panel B: the four device profiles at five noise levels, ordered from least to most noise.
Panel A uses categorical slots 1-3 of the reference palette (checked for colour-vision deficiency in light mode).
Panel B uses a single-hue blue ramp starting at the 250 shade.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/rebuild1/analyses/stress_device"
C = json.load(open(OUT / "results.json"))["conditions"]
A1 = json.load(open(ROOT / "runs/rebuild1/analyses/stress_test/results.json"))
REF12, CLEAN, AGESEX = A1["reference_12lead_clean_auc"], C["clean"]["auc"], 0.792   # 0.792: pre-specified anchor

INK, MUTED, GRID = "#0b0b0b", "#5f5e58", "#e1e0d9"
CAT = ["#2a78d6", "#eb6834", "#1baf7a"]
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]

FILTERS = [("lo005", "0.05-40 Hz, low order"), ("lo05", "0.5-40 Hz, low order"),
           ("hi05", "0.5-40 Hz, 4th order"), ("hi1_25", "1-25 Hz, 4th order")]
VERS = [("causal", "As recorded (causal)"), ("magnitude", "Magnitude only (zero phase)"),
        ("phase_nodelay", "Phase only, delay removed")]
PROFS = [("handheld_causal", "Handheld, causal"), ("handheld_zerophase", "Handheld, zero phase"),
         ("watch_causal", "Watch, causal"), ("watch_zerophase", "Watch, zero phase")]
LEVELS = [("ref12", "12 dB reference"), ("calrobust", "Calibrated (robust SNR)"), ("cal", "Calibrated (primary)"),
          ("distrtrunc", "AliveCor distribution, noisiest 10% omitted"), ("distr", "AliveCor distribution")]

plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.4), constrained_layout=True, sharex=True)


def dots(ax, rows, series, key, colours, title, letter):
    n = len(series); off = [(i - (n - 1) / 2) * (0.62 / max(n - 1, 1)) for i in range(n)]
    for j, ((sk, sl), col) in enumerate(zip(series, colours)):
        for i, (rk, _) in enumerate(rows):
            c = C[key(rk, sk)]; y = i + off[j]
            ax.errorbar(c["auc"], y, xerr=[[c["auc"] - c["auc_lo"]], [c["auc_hi"] - c["auc"]]], fmt="none", ecolor=col, elinewidth=1.2, capsize=2, capthick=1.2, zorder=2)
            ax.plot(c["auc"], y, "o", ms=4, color=col, zorder=3, label=sl if i == 0 else None)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows]); ax.invert_yaxis()
    for v, ls in ((REF12, ":"), (CLEAN, "--"), (AGESEX, "-.")):
        ax.axvline(v, color=MUTED, ls=ls, lw=0.9, zorder=1)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
    ax.set_title(title, loc="left", fontsize=8.5, color=INK)
    ax.text(-0.02, 1.02, letter, transform=ax.transAxes, ha="right", va="bottom", fontweight="bold", fontsize=10)
    ax.set_xlabel("Holdout AUC (ensemble, DeLong 95% CI)")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.16), fontsize=6.5, frameon=False, handlelength=1.2, ncol=1)


dots(axes[0], FILTERS, VERS, lambda r, s: f"filt_{r}_{s}", CAT, "Device filter, decomposed", "A")
dots(axes[1], PROFS, LEVELS, lambda r, s: f"prof_{r}_{s}", RAMP, "Device profile by noise level", "B")
axes[0].set_xlim(0.70, 0.87)
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=MUTED, ls=ls, lw=0.9) for ls in (":", "--", "-.")],
           [f"Clean 12-lead {REF12:.3f}", f"Clean Lead I {CLEAN:.3f}", f"Age and sex only {AGESEX:.3f}"],
           loc="outside upper center", ncol=3, fontsize=6.5, frameon=False)
fig.savefig(OUT / "stress_device.png", dpi=300, facecolor="white")
print("written", OUT / "stress_device.png")
