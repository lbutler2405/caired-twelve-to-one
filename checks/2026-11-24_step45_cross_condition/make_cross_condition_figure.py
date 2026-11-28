#!/usr/bin/env python3
"""
Figure script for the cross-condition figure.
Rows: CAD/CHD and acute MI in all holdout patients (reference block), then each other condition in patients without
CAD/CHD, ordered by the 12-lead minus Lead I difference (largest first).
(a) AUC of the CAD/CHD score with DeLong 95% CIs for both models, grey tick = AUC of age alone, dashed lines at each model's AUC for CAD/CHD.
(b) paired DeLong difference, 12-lead minus Lead I, with 95% CI, solid zero line, dashed line at the CAD/CHD difference.
Sources (aggregates only): evaluation results.json (B_discrimination, C_primary_comparison) and paper_parity
results.json (P3_cross_phenotype). Small groups (<200 patients with the condition) drawn with open markers.
"""
import json, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parents[2]))
OUT = Path(__file__).resolve().parent
FIGDIR = ROOT / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
COL = {"12lead": "#2a78d6", "lead1": "#eb6834"}
MARK = {"12lead": "o", "lead1": "s"}
NAME = {"12lead": "12-lead", "lead1": "Lead I"}
LABEL = {"hfref": "HFrEF", "heart_failure": "Heart failure", "atrial_fibrillation": "Atrial fibrillation",
         "hfpef": "HFpEF", "myocardial_infarction": "Acute MI", "hypertension": "Hypertension",
         "cardiac_arrest": "Cardiac arrest", "cardiomegaly": "Cardiomegaly", "diabetes": "Diabetes"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8, "axes.edgecolor": "#555555",
                     "xtick.color": "#333333", "ytick.color": "#333333"})

E = json.loads((ROOT / "runs/rebuild1/evaluation/results.json").read_text())
P3 = {(r["scope"], r["phenotype"]): r for r in json.loads((ROOT / "runs/rebuild1/analyses/paper_parity/results.json").read_text())["P3_cross_phenotype"]}
B, C = E["B_discrimination"], E["C_primary_comparison"]["delong"]
AGE = json.loads((ROOT / "checks/2026-11-25_step47_age_alone_cross_condition/results.json").read_text())  # age-alone AUC

rows = [dict(label=f"CAD/CHD ({E['holdout_cases']:,})", n=E["holdout_cases"], age=AGE["all:cad_chd"]["auc_age"],
             a12=(B["12lead"]["auc"], B["12lead"]["auc_lo"], B["12lead"]["auc_hi"]),
             a1=(B["lead1"]["auc"], B["lead1"]["auc_lo"], B["lead1"]["auc_hi"]), d=(C["diff"], C["diff_lo"], C["diff_hi"]))]
r = P3[("all", "myocardial_infarction")]
rows.append(dict(label=f"Acute MI ({r['positives']:,})", n=r["positives"], age=AGE["all:myocardial_infarction"]["auc_age"], a12=(r["12lead_auc"], r["12lead_auc_lo"], r["12lead_auc_hi"]),
                 a1=(r["lead1_auc"], r["lead1_auc_lo"], r["lead1_auc_hi"]), d=(r["delta_auc"], r["delta_lo"], r["delta_hi"])))
others = [P3[("excluding_cad", p)] for p in LABEL if p != "myocardial_infarction"]
others.sort(key=lambda r: -r["delta_auc"])
for r in others:
    rows.append(dict(label=f"{LABEL[r['phenotype']]} ({r['positives']:,})", n=r["positives"], age=AGE[f"excluding_cad:{r['phenotype']}"]["auc_age"],
                     a12=(r["12lead_auc"], r["12lead_auc_lo"], r["12lead_auc_hi"]),
                     a1=(r["lead1_auc"], r["lead1_auc_lo"], r["lead1_auc_hi"]), d=(r["delta_auc"], r["delta_lo"], r["delta_hi"])))

# y positions: reference block (2 rows), gap, then the conditions without CAD/CHD
y = [len(rows) + 0.6, len(rows) - 0.4] + list(np.arange(len(rows) - 2, 0, -1) - 0.4)
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.8, 4.4), sharey=True, gridspec_kw={"wspace": 0.08, "width_ratios": [1.3, 1]})
for w, dy in (("12lead", 0.15), ("lead1", -0.15)):
    ax.axvline(B[w]["auc"], color=COL[w], lw=0.8, ls=(0, (3, 3)), zorder=1, label=f"{NAME[w]}, AUC for CAD/CHD")
    for yi, rw in zip(y, rows):
        v = rw["a12"] if w == "12lead" else rw["a1"]
        small = rw["n"] < 200
        ax.errorbar(v[0], yi + dy, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt=MARK[w], ms=5, color=COL[w],
                    mfc="white" if small else COL[w], elinewidth=1.3, capsize=0, zorder=3,
                    label=NAME[w] if rw is rows[0] else None)
for yi, rw in zip(y, rows):
    ax.plot(rw["age"], yi, marker="|", ms=11, mew=2, color="#8c8c8c", ls="none", zorder=2,
            label="Age alone" if rw is rows[0] else None)
bx.axvline(0, color="#555555", lw=0.8)
bx.axvline(C["diff"], color="#555555", lw=0.8, ls=(0, (3, 3)), label="Difference for CAD/CHD")
for yi, rw in zip(y, rows):
    d = rw["d"]
    bx.errorbar(d[0], yi, xerr=[[d[0] - d[1]], [d[2] - d[0]]], fmt="D", ms=4.5, color="#333333",
                mfc="white" if rw["n"] < 200 else "#333333", elinewidth=1.3, capsize=0, zorder=3)
for a in (ax, bx):
    a.axhline(len(rows) - 1.1, color="#bbbbbb", lw=0.6)
    a.grid(axis="x", color="#e6e6e6", lw=0.6); a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.tick_params(length=3)
ax.set_yticks(y, [rw["label"] for rw in rows]); ax.set_ylim(0.1, len(rows) + 1.6)
ax.set_xlim(0.60, 0.90); ax.set_xlabel("AUC (95% CI)")
bx.set_xlim(-0.07, 0.07); bx.set_xticks([-0.06, -0.03, 0, 0.03, 0.06]); bx.set_xlabel("12-lead minus Lead I AUC (95% CI)")
ax.set_title("(a) Discrimination", loc="left", fontsize=10, color="#222222")
bx.set_title("(b) Difference between models", loc="left", fontsize=10, color="#222222")
ax.text(0.605, len(rows) + 1.0, "All holdout patients", fontsize=7.5, color="#555555", va="bottom")
ax.text(0.605, len(rows) - 1.35, "Patients without CAD/CHD", fontsize=7.5, color="#555555", va="top")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = bx.get_legend_handles_labels()
order = [l1.index(x) for x in ("12-lead", "Lead I", "Age alone", "12-lead, AUC for CAD/CHD", "Lead I, AUC for CAD/CHD")]
fig.legend([h1[i] for i in order] + h2, [l1[i] for i in order] + l2, loc="lower center", bbox_to_anchor=(0.5, -0.1),
           ncol=3, frameon=False, fontsize=8)
for ext, kw in (("png", {"dpi": 600}), ("pdf", {})):
    for d in (OUT, FIGDIR):
        fig.savefig(d / f"cross_condition_v2.{ext}", bbox_inches="tight", **kw)
print([(rw["label"], round(rw["d"][0], 3)) for rw in rows])
