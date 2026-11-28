#!/usr/bin/env python3
"""
Figure script for the main-text lead-subset figure. Horizontal forest plot of ensemble AUCs with DeLong 95% CIs, grouped as
primary models, single leads (in standard lead order) and multi-lead subsets, with vertical reference lines for the
primary 12-lead and Lead I AUCs and the age and sex model.
Sources (saved aggregates only, nothing recomputed): runs/leads1/evaluation/results.json (references, subsets) and
runs/rebuild1/evaluation/results.json G_age.age_sex_model.auc (age and sex, full holdout).
"""
import json, os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parents[2]))
OUT = Path(__file__).resolve().parent
FIGDIR = ROOT / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
COL = {"12lead": "#2a78d6", "lead1": "#eb6834", "agesex": "#6b6b6b", "other": "#3a3a3a"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8, "axes.edgecolor": "#555555",
                     "xtick.color": "#333333", "ytick.color": "#333333"})

R = json.loads((ROOT / "runs/leads1/evaluation/results.json").read_text())
AGESEX = json.loads((ROOT / "runs/rebuild1/evaluation/results.json").read_text())["G_age"]["age_sex_model"]["auc"]
assert R["n"] == 31777 and R["cases"] == 6907 and not R["subsets_not_run"]
assert abs(AGESEX - 0.792) < 0.0005

GROUPS = [("Primary models", [("ref_12lead", "12-lead"), ("ref_lead1", "Lead I")]),
          ("Single leads", [(f"single_{l}", l) for l in ("I", "II", "III", "aVR", "aVL", "aVF",
                                                         "V1", "V2", "V3", "V4", "V5", "V6")]),
          ("Multi-lead subsets", [("pair_I_II", "Leads I and II"), ("limb6", "Six limb leads"),
                                  ("precordial6", "Precordial leads V1–V6")])]


def get(k):
    return R["references"][k] if k.startswith("ref_") else R["subsets"][k]


rows, y, ticks, labels, headers = [], 0, [], [], []
for title, items in GROUPS:
    headers.append((y, title)); y += 1
    for k, lab in items:
        rows.append((y, k)); ticks.append(y); labels.append(lab); y += 1
    y += 0.4

fig, ax = plt.subplots(figsize=(6.0, 6.2))
ref12, ref1 = R["references"]["ref_12lead"]["auc"], R["references"]["ref_lead1"]["auc"]
ax.axvline(ref12, color=COL["12lead"], lw=0.9, ls=(0, (1, 2)), zorder=1)
ax.axvline(ref1, color=COL["lead1"], lw=0.9, ls=(0, (1, 2)), zorder=1)
ax.axvline(AGESEX, color=COL["agesex"], lw=1, ls=(0, (4, 3)), zorder=1)
for yy, k in rows:
    v = get(k)
    c = COL["12lead"] if k == "ref_12lead" else COL["lead1"] if k == "ref_lead1" else COL["other"]
    m = "s" if k == "ref_lead1" else "o"
    ax.errorbar(v["auc"], yy, xerr=[[v["auc"] - v["auc_lo"]], [v["auc_hi"] - v["auc"]]], fmt=m, ms=5.5, color=c,
                ecolor=c, elinewidth=1.4, capsize=0, zorder=3)
    ax.text(0.872, yy, f"{v['auc']:.3f}", va="center", ha="left", fontsize=8, color="#333333")
for yy, t in headers:
    ax.text(-0.025, yy, t, transform=ax.get_yaxis_transform(), va="center", ha="right", fontsize=8.5, style="italic", color="#222222")
ax.set_yticks(ticks, labels); ax.set_ylim(y - 0.6, -0.8)
ax.set_xlim(0.78, 0.87); ax.set_xticks([0.78, 0.80, 0.82, 0.84, 0.86])
ax.set_xlabel("AUC (95% CI)")
ax.text(0.872, -0.6, "AUC", va="center", ha="left", fontsize=8, color="#333333")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=3)
ax.tick_params(axis="y", length=0)
from matplotlib.lines import Line2D
h = [Line2D([], [], color=COL["12lead"], lw=0.9, ls=(0, (1, 2)), label="12-lead model"),
     Line2D([], [], color=COL["lead1"], lw=0.9, ls=(0, (1, 2)), label="Lead I model"),
     Line2D([], [], color=COL["agesex"], lw=1, ls=(0, (4, 3)), label="Age and sex")]
fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=8,
           handlelength=2.6)   # below, centred, as in the Grad-CAM and cross-condition v2 figures
for ext, kw in (("png", {"dpi": 600}), ("pdf", {})):
    for d in (OUT, FIGDIR):
        fig.savefig(d / f"lead_subsets_v2.{ext}", bbox_inches="tight", **kw)
print("saved; age+sex", round(AGESEX, 4))
