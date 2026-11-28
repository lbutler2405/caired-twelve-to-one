#!/usr/bin/env python3
"""
Figure script for the main-text stress-test figure. Panels show (a) axis deviation, (b) recorded noise by in-band SNR and
(c) other conditions. Ensemble AUC with DeLong 95% CI, with reference lines for the clean 12-lead and Lead I models and
age and sex alone. Legend below, centred. Source: runs/rebuild1/analyses/stress_test/results.json and runs/rebuild1/evaluation/results.json
(G_age.age_sex_model.auc). Saved aggregates only.
"""
import json, os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parents[2]))
OUT = Path(__file__).resolve().parent
FIGDIR = ROOT / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
R = json.loads((ROOT / "runs/rebuild1/analyses/stress_test/results.json").read_text())
C = R["conditions"]
AGESEX = json.loads((ROOT / "runs/rebuild1/evaluation/results.json").read_text())["G_age"]["age_sex_model"]["auc"]
REF12 = R["reference_12lead_clean_auc"]
assert R["n"] == 31777 and abs(AGESEX - 0.792) < 5e-4 and abs(REF12 - 0.8563) < 1e-3

COL = {"12lead": "#2a78d6", "lead1": "#eb6834", "agesex": "#6b6b6b", "pt": "#3a3a3a",
       "bw": "#1baf7a", "em": "#6250d6", "ma": "#e87ba4"}      # noise types also get distinct markers
MK = {"bw": "o", "em": "s", "ma": "^"}
NAME = {"bw": "Baseline wander", "em": "Electrode motion", "ma": "Muscle artefact"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8, "axes.edgecolor": "#555555",
                     "xtick.color": "#333333", "ytick.color": "#333333"})


def ci(k):
    v = C[k]
    return v["auc"], [[v["auc"] - v["auc_lo"]], [v["auc_hi"] - v["auc"]]]


def refs(ax):
    ax.axhline(REF12, color=COL["12lead"], lw=0.9, ls=(0, (5, 2, 1, 2)), zorder=1)
    ax.axhline(C["clean"]["auc"], color=COL["lead1"], lw=0.9, ls=(0, (1, 2)), zorder=1)
    ax.axhline(AGESEX, color=COL["agesex"], lw=1, ls=(0, (4, 3)), zorder=1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=3)


fig = plt.figure(figsize=(7.2, 6.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.0], hspace=0.42, wspace=0.12)
a = fig.add_subplot(gs[0, 0]); b = fig.add_subplot(gs[0, 1], sharey=a)
gs2 = gs[1, :].subgridspec(1, 2, width_ratios=[0.32, 1]); c = fig.add_subplot(gs2[0, 1])
plt.setp(b.get_yticklabels(), visible=False)

# (a) axis deviation
th = [-45, -30, -15, 0, 15, 30, 45, 60]
ks = [("clean" if t == 0 else f"axis_{t:+d}deg") for t in th]
y = [C[k]["auc"] for k in ks]
e = [[C[k]["auc"] - C[k]["auc_lo"] for k in ks], [C[k]["auc_hi"] - C[k]["auc"] for k in ks]]
a.errorbar(th, y, yerr=e, fmt="o-", ms=4.5, lw=1.2, color=COL["pt"], ecolor=COL["pt"], elinewidth=1.2, capsize=0, zorder=3)
a.set_xticks(th, ["−45", "−30", "−15", "0", "15", "30", "45", "60"])
a.set_xlabel("Axis deviation from Lead I (degrees)")
a.set_ylabel("AUC (95% CI)")
a.set_title("(a)", loc="left", fontsize=10, color="#222222")
refs(a)

# (b) recorded noise
snr = [24, 12, 6, 0, -6]
JIT = {"bw": -0.5, "em": 0.0, "ma": 0.5}
for nt in ("bw", "em", "ma"):
    ks = [f"{nt}_{s}dB" for s in snr]
    b.errorbar([x + JIT[nt] for x in snr], [C[k]["auc"] for k in ks],
               yerr=[[C[k]["auc"] - C[k]["auc_lo"] for k in ks], [C[k]["auc_hi"] - C[k]["auc"] for k in ks]],
               fmt=MK[nt] + "-", ms=4.5, lw=1.2, color=COL[nt], ecolor=COL[nt], elinewidth=1.2, capsize=0, zorder=3)
b.set_xticks(snr, ["24", "12", "6", "0", "−6"]); b.set_xlim(27, -9)
b.set_xlabel("In-band SNR (dB)")
b.set_title("(b)", loc="left", fontsize=10, color="#222222")
refs(b)

# (c) other conditions
oth = [("amp_x0.75", "Amplitude 75%", "pt"), ("amp_x0.5", "Amplitude 50%", "pt"),
       ("polarity_inverted", "Reversed polarity", "pt"),
       ("bw_fixed12dB", "Baseline wander, fixed level", "bw"), ("em_fixed12dB", "Electrode motion, fixed level", "em"),
       ("ma_fixed12dB", "Muscle artefact, fixed level", "ma"),
       ("mains_50Hz", "Mains 50 Hz", "pt"), ("mains_60Hz", "Mains 60 Hz", "pt"),
       ("devfilter_causal_0p5_40Hz", "Causal 4th-order 0.5–40 Hz", "pt"),
       ("devfilter_causal_1_25Hz", "Causal 4th-order 1–25 Hz", "pt"), ("combined_wearable", "Combined scenario", "pt")]
for i, (k, lab, col) in enumerate(oth):
    v, err = ci(k)
    c.errorbar(v, i, xerr=err, fmt=MK.get(col, "o"), ms=4.5, color=COL[col], ecolor=COL[col], elinewidth=1.2,
               capsize=0, zorder=3)
c.set_yticks(range(len(oth)), [o[1] for o in oth], fontsize=8); c.tick_params(axis="y", length=0)
c.set_ylim(len(oth) - 0.4, -0.6)
c.set_title("(c)", loc="left", fontsize=10, color="#222222")
c.axvline(REF12, color=COL["12lead"], lw=0.9, ls=(0, (5, 2, 1, 2)), zorder=1)
c.axvline(C["clean"]["auc"], color=COL["lead1"], lw=0.9, ls=(0, (1, 2)), zorder=1)
c.axvline(AGESEX, color=COL["agesex"], lw=1, ls=(0, (4, 3)), zorder=1)
for sp in ("top", "right"):
    c.spines[sp].set_visible(False)
c.grid(axis="x", color="#e6e6e6", lw=0.6); c.set_axisbelow(True)
c.set_xlim(0.56, 0.87); c.set_xlabel("AUC (95% CI)")
a.set_ylim(0.56, 0.87)

h = [Line2D([], [], color=COL["12lead"], lw=0.9, ls=(0, (5, 2, 1, 2)), label="Clean 12-lead"),
     Line2D([], [], color=COL["lead1"], lw=0.9, ls=(0, (1, 2)), label="Clean Lead I"),
     Line2D([], [], color=COL["agesex"], lw=1, ls=(0, (4, 3)), label="Age and sex alone")]
h += [Line2D([], [], color=COL[n], marker=MK[n], ms=4.5, lw=1.2, label=NAME[n]) for n in ("bw", "em", "ma")]
fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=False, fontsize=8,
           handlelength=2.6, columnspacing=1.6)
for ext, kw in (("png", {"dpi": 600}), ("pdf", {})):
    for d in (OUT, FIGDIR):
        fig.savefig(d / f"stress_test_v2.{ext}", bbox_inches="tight", **kw)
print("saved")
