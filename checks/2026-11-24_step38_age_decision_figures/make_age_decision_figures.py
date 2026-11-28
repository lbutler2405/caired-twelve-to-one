#!/usr/bin/env python3
"""
Publication versions of two main-text figures, in the same style as calibration_v2.
  age_strata_v2      : ensemble AUC (DeLong 95% CI) of the 12-lead and Lead I models within age strata, with the AUC of
                       the age and sex model in the full holdout as a reference line. Source: frozen evaluation
                       runs/rebuild1/evaluation/results.json, section G (strata, age_sex_model).
  decision_curve_v2  : net benefit of age and sex with and without the ECG prediction, treat all and treat none.
                       Source: runs/rebuild1/analyses/posthoc_review/results.json, a_decision_curve_age_sex_ecg (primary
                       curves = averaged linear predictor; thin dashed = mean of fold-model net benefit, secondary).
Plots saved aggregates only. Nothing is recomputed. Old figures are kept.
"""
import json, os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parents[2]))
OUT = Path(__file__).resolve().parent
FIGDIR = ROOT / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
COL = {"12lead": "#2a78d6", "lead1": "#eb6834", "agesex": "#6b6b6b"}   # blue, orange, grey
NAME = {"12lead": "12-lead", "lead1": "Lead I"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8, "axes.edgecolor": "#555555",
                     "xtick.color": "#333333", "ytick.color": "#333333"})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=3)


def save(fig, name):
    for ext, kw in (("png", {"dpi": 600}), ("pdf", {})):
        for d in (OUT, FIGDIR):
            fig.savefig(d / f"{name}.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)


def age_figure():
    G = json.loads((ROOT / "runs/rebuild1/evaluation/results.json").read_text())["G_age"]
    S, ref = G["strata"], G["age_sex_model"]["auc"]
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    x = np.arange(len(S))
    for k, (w, dx) in enumerate((("12lead", -0.1), ("lead1", 0.1))):
        y = [s[f"{w}_auc"] for s in S]
        err = [[s[f"{w}_auc"] - s[f"{w}_lo"] for s in S], [s[f"{w}_hi"] - s[f"{w}_auc"] for s in S]]
        ax.errorbar(x + dx, y, yerr=err, fmt="o" if w == "12lead" else "s", ms=6, color=COL[w], ecolor=COL[w],
                    elinewidth=1.4, capsize=0, label=NAME[w], zorder=3)
    ax.axhline(ref, color=COL["agesex"], lw=1, ls=(0, (4, 3)), zorder=1, label="Age and sex, all ages")
    lab = [f"{s['age'].replace('-', '–').replace('75+', '≥75')} years\n{s['n']:,} patients\n{s['cases']:,} cases" for s in S]
    ax.set_xticks(x, lab); ax.set_xlim(-0.5, len(S) - 0.5)
    ax.set_ylabel("AUC (95% CI)"); ax.set_ylim(0.68, 0.90); ax.set_yticks(np.arange(0.70, 0.901, 0.05))
    style(ax)
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    save(fig, "age_strata_v2")


def decision_figure():
    A = json.loads((ROOT / "runs/rebuild1/analyses/posthoc_review/results.json").read_text())["a_decision_curve_age_sex_ecg"]
    t = np.array(A["thresholds"]); sec = A["secondary_perfold_mean_net_benefit"]
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.axhline(0, color="#333333", lw=0.8, label="Treat none")
    ax.plot(t, A["treat_all"], color="#333333", lw=1, ls=(0, (1, 2)), label="Treat all")
    ax.plot(t, A["age_sex"], color=COL["agesex"], lw=2, label="Age and sex")
    for w in ("12lead", "lead1"):
        ax.plot(t, A[f"age_sex_plus_{w}"], color=COL[w], lw=2, label=f"Age, sex and {NAME[w]} ECG")
        ax.plot(t, sec[f"age_sex_plus_{w}"], color=COL[w], lw=0.8, ls=(0, (4, 2)))
    ax.set_xlim(0.05, 0.60); ax.set_ylim(-0.02, 0.20); ax.set_yticks(np.arange(0, 0.201, 0.05))
    ax.set_xlabel("Threshold probability"); ax.set_ylabel("Net benefit")
    style(ax)
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    save(fig, "decision_curve_v2")


if __name__ == "__main__":
    age_figure(); decision_figure(); print("saved to", FIGDIR)
