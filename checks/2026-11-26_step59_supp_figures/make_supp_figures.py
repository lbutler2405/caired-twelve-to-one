#!/usr/bin/env python3
"""
v2-style redraws of two supplementary figures. Old PNGs are kept.
  stress_device_v2         : Supplementary Section S4 figure. (a) four device filters, causal / magnitude only / phase only
                             with bulk delay removed; (b) handheld and watch profiles at five noise levels.
                             Source: runs/rebuild1/analyses/stress_device/results.json (conditions).
  decision_curve_prespec_v2: pre-specified decision curve (each recalibrated ECG model alone vs age and sex).
                             Source: runs/rebuild1/evaluation/results.json, L_decision_curve.
Style as calibration_v2 / stress_test_v2: DejaVu Sans 9 pt, (a)/(b) titles, no boxes, legend below and centred,
600 dpi PNG + vector PDF. Plots saved aggregates only. Nothing is recomputed.
"""
import json, os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parents[2]))
OUT = Path(__file__).resolve().parent
FIGDIR = ROOT / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
EV = json.loads((ROOT / "runs/rebuild1/evaluation/results.json").read_text())
AGESEX = EV["G_age"]["age_sex_model"]["auc"]
COL = {"12lead": "#2a78d6", "lead1": "#eb6834", "agesex": "#6b6b6b", "pt": "#3a3a3a"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8, "axes.edgecolor": "#555555",
                     "xtick.color": "#333333", "ytick.color": "#333333"})


def save(fig, name):
    for ext, kw in (("png", {"dpi": 600}), ("pdf", {})):
        for d in (OUT, FIGDIR):
            fig.savefig(d / f"{name}.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)


def style(ax, grid="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color="#e6e6e6", lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=3)


def stress_device():
    R = json.loads((ROOT / "runs/rebuild1/analyses/stress_device/results.json").read_text())
    C = R["conditions"]
    assert R["n"] == 31777 and R["cases"] == 6907
    ref12 = EV["B_discrimination"]["12lead"]["auc"]
    ref1 = C["clean"]["auc"]
    assert abs(ref1 - 0.8234) < 1e-3 and abs(AGESEX - 0.792) < 5e-4 and abs(ref12 - 0.856) < 1e-3

    def refs(ax):
        ax.axvline(ref12, color=COL["12lead"], lw=0.9, ls=(0, (5, 2, 1, 2)), zorder=1)
        ax.axvline(ref1, color=COL["lead1"], lw=0.9, ls=(0, (1, 2)), zorder=1)
        ax.axvline(AGESEX, color=COL["agesex"], lw=1, ls=(0, (4, 3)), zorder=1)

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 4.6), sharex=True, gridspec_kw={"wspace": 0.6})
    # (a) filters decomposed
    filt = [("filt_lo005", "0.05-40 Hz,\nlow order"), ("filt_lo05", "0.5-40 Hz,\nlow order"),
            ("filt_hi05", "0.5-40 Hz,\nfourth order"), ("filt_hi1_25", "1-25 Hz,\nfourth order")]
    ver = [("causal", "Causal (real time)", "#3a3a3a", "o"), ("magnitude", "Magnitude only (zero phase)", "#1baf7a", "s"),
           ("phase_nodelay", "Phase only, delay removed", "#6250d6", "^")]
    for i, (fk, _) in enumerate(filt):
        for j, (vk, _, col, mk) in enumerate(ver):
            v = C[f"{fk}_{vk}"]; y = i + (j - 1) * 0.22
            a.errorbar(v["auc"], y, xerr=[[v["auc"] - v["auc_lo"]], [v["auc_hi"] - v["auc"]]], fmt=mk, ms=4.5,
                       color=col, ecolor=col, elinewidth=1.2, capsize=0, zorder=3)
    a.set_yticks(range(len(filt)), [f[1] for f in filt]); a.set_ylim(len(filt) - 0.5, -0.5)
    a.set_title("(a)", loc="left", fontsize=10, color="#222222"); a.set_xlabel("AUC (95% CI)")
    refs(a); style(a)
    a.legend([Line2D([], [], ls="", marker=m, color=c, ms=4.5) for _, _, c, m in ver], [v[1] for v in ver],
             loc="upper center", bbox_to_anchor=(0.35, -0.13), frameon=False, fontsize=8)
    # (b) device profiles by noise level (light to dark = less to more realistic noise)
    prof = [("prof_handheld_causal", "Handheld,\ncausal"), ("prof_handheld_zerophase", "Handheld,\nzero phase"),
            ("prof_watch_causal", "Watch,\ncausal"), ("prof_watch_zerophase", "Watch,\nzero phase")]
    lev = [("ref12", "12 dB reference, uncalibrated"), ("calrobust", "Calibrated, robust template SNR"),
           ("cal", "Calibrated to handheld recordings"), ("distrtrunc", "Handheld distribution, noisiest 10% omitted"),
           ("distr", "Handheld distribution")]
    ramp = ["#b9b2ee", "#9488e4", "#6250d6", "#4434a8", "#2a1f72"]
    mks = ["o", "s", "D", "v", "^"]
    for i, (pk, _) in enumerate(prof):
        for j, (lk, _) in enumerate(lev):
            v = C[f"{pk}_{lk}"]; y = i + (j - 2) * 0.16
            b.errorbar(v["auc"], y, xerr=[[v["auc"] - v["auc_lo"]], [v["auc_hi"] - v["auc"]]], fmt=mks[j], ms=4,
                       color=ramp[j], ecolor=ramp[j], elinewidth=1.2, capsize=0, zorder=3)
    b.set_yticks(range(len(prof)), [p[1] for p in prof]); b.set_ylim(len(prof) - 0.5, -0.5)
    b.set_title("(b)", loc="left", fontsize=10, color="#222222"); b.set_xlabel("AUC (95% CI)")
    refs(b); style(b)
    b.legend([Line2D([], [], ls="", marker=mks[j], color=ramp[j], ms=4) for j in range(5)], [l[1] for l in lev],
             loc="upper center", bbox_to_anchor=(0.4, -0.13), frameon=False, fontsize=8)
    a.set_xlim(0.70, 0.87); a.set_xticks(np.arange(0.70, 0.871, 0.05))
    fig.legend([Line2D([], [], color=COL["12lead"], lw=0.9, ls=(0, (5, 2, 1, 2))),
                Line2D([], [], color=COL["lead1"], lw=0.9, ls=(0, (1, 2))),
                Line2D([], [], color=COL["agesex"], lw=1, ls=(0, (4, 3)))],
               [f"Clean 12-lead ({ref12:.3f})", f"Clean Lead I ({ref1:.3f})", f"Age and sex alone ({AGESEX:.3f})"],
               loc="lower center", bbox_to_anchor=(0.5, -0.27), ncol=3, frameon=False, fontsize=8)
    save(fig, "stress_device_v2")


def decision_prespec():
    L = EV["L_decision_curve"]; t = np.array(L["thresholds"])
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.axhline(0, color="#333333", lw=0.8)
    ax.plot(t, L["treat_all"], color="#333333", lw=1, ls=(0, (1, 2)))
    ax.plot(t, L["age_sex"], color=COL["agesex"], lw=2)
    ax.plot(t, L["12lead"], color=COL["12lead"], lw=2)
    ax.plot(t, L["lead1"], color=COL["lead1"], lw=2)
    ax.set_xlim(0.05, 0.60); ax.set_ylim(-0.02, 0.20); ax.set_yticks(np.arange(0, 0.201, 0.05))
    ax.set_xlabel("Threshold probability"); ax.set_ylabel("Net benefit")
    style(ax, "y")
    h = [Line2D([], [], color=COL["12lead"], lw=2), Line2D([], [], color=COL["lead1"], lw=2),
         Line2D([], [], color=COL["agesex"], lw=2), Line2D([], [], color="#333333", lw=1, ls=(0, (1, 2))),
         Line2D([], [], color="#333333", lw=0.8)]
    ax.legend(h, ["12-lead model", "Lead I model", "Age and sex", "Treat all", "Treat none"], loc="upper center",
              bbox_to_anchor=(0.5, -0.17), ncol=5, frameon=False, fontsize=8)
    save(fig, "decision_curve_prespec_v2")


if __name__ == "__main__":
    stress_device(); decision_prespec(); print("saved to", FIGDIR)
