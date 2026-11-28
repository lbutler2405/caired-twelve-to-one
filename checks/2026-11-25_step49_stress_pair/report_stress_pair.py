"""
report_stress_pair.py. Aggregate report of the six-lead-handheld stress test.
Reads runs/leads1/analyses/stress_pair/{build.json, results.json, summary.csv} (aggregates only), re-checks the
stop rules, prints the results table and draws gain_vs_lead1.{png,pdf} in this folder. No patient-level output.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "runs/leads1/analyses/stress_pair"
B = json.loads((OUT / "build.json").read_text())
R = json.loads((OUT / "results.json").read_text())
S = pd.read_csv(OUT / "summary.csv")

# ---- checks (stop rules fixed before the analysis was run) ----
assert B["n"] == R["n"] == 31777 and R["cases"] == 6907
assert B["clean_vs_cache_maxdiff"] < 1e-5, "clean input differs from the 12-lead cache"
lf = B["leadI_vs_frozen_maxdiff"]               # per condition with a frozen Lead I input (45 of 46)
assert len(lf) == 45 and max(lf.values()) == 0, "Lead I inputs differ from the frozen stress inputs"
B["leadI_vs_frozen_maxdiff"] = max(lf.values())
assert R["lead1_vs_frozen_max_absdiff"] < 1e-4, "Lead I AUCs do not reproduce the frozen stress results"
c = R["conditions"]["clean"]
assert round(c["pair"]["auc"], 3) == 0.846 and round(c["lead1"]["auc"], 3) == 0.823 and round(c["limb6"]["auc"], 3) == 0.847
print(f"checks passed: clean input = cache (max diff {B['clean_vs_cache_maxdiff']:.1e}); Lead I inputs = frozen "
      f"(max diff {B['leadI_vs_frozen_maxdiff']:.1e}); Lead I AUCs = frozen (max diff {R['lead1_vs_frozen_max_absdiff']:.1e})")
print(f"clean AUC: Lead I {c['lead1']['auc']:.3f}, Leads I+II {c['pair']['auc']:.3f}, six limb leads (calculated) {c['limb6']['auc']:.3f}")
print("MIMIC III vs II-I correlation quantiles:", B["mimic_III_vs_II_minus_I_corr_q"])

# ---- noise diagnostics ----
f = lambda q: f"{q[1]:.2f} ({q[0]:.2f} to {q[2]:.2f})"
nd = pd.DataFrame({k: {"SNR Lead I (dB)": f(v["snr_I_q"]), "SNR Lead II (dB)": f(v["snr_II_q"]),
                       "noise corr I/II": f(v["corr_q"]), "share II lower SNR": round(v["share_II_lower_snr"], 3)}
                   for k, v in B["noise_diagnostics"].items()}).T
with pd.option_context("display.width", 200, "display.max_rows", 60):
    print("\nnoise diagnostics (median, IQR over patients):\n", nd.to_string())

# ---- results table ----
T = S[["condition", "auc_lead1", "auc_pair", "auc_limb6", "gain_pair", "gain_lo", "gain_hi", "tier_pair", "gain_limb6", "tier_limb6"]]
with pd.option_context("display.width", 220, "display.max_rows", 100):
    print("\n", T.round(3).to_string(index=False))
print("\ntiers, Leads I+II:", S.tier_pair.value_counts().to_dict())
print("tiers, six limb leads:", S.tier_limb6.value_counts().to_dict())

# ---- figure: gain over Lead I per condition, both models ----
lim = {k: (v["gain_limb6"]["diff_lo"], v["gain_limb6"]["diff_hi"]) for k, v in R["conditions"].items()}
S["l6_lo"] = S.condition.map(lambda k: lim[k][0]); S["l6_hi"] = S.condition.map(lambda k: lim[k][1])
y = np.arange(len(S))[::-1]
fig, ax = plt.subplots(figsize=(7.5, 11))
ax.axvline(0, color="#888", lw=0.8); ax.axvline(S.gain_pair[0], color="#bbb", lw=0.8, ls="--")
ax.axvspan(-1, 0.015, color="#f2f2f2", zorder=0)
ax.errorbar(S.gain_pair, y + 0.17, xerr=[S.gain_pair - S.gain_lo, S.gain_hi - S.gain_pair], fmt="o", ms=4,
            color="#2a6fb0", lw=1.2, label="Leads I and II")
ax.errorbar(S.gain_limb6, y - 0.17, xerr=[S.gain_limb6 - S.l6_lo, S.l6_hi - S.gain_limb6], fmt="s", ms=4,
            color="#c4622d", lw=1.2, label="Six limb leads (four calculated)")
ax.set_yticks(y); ax.set_yticklabels(S.condition, fontsize=7)
ax.set_xlim(-0.06, 0.09); ax.set_ylim(-1, len(S))
ax.set_xlabel("Gain in AUC over Lead I, same degraded recordings\n(paired DeLong 95% CI; grey band: below 0.015; dashed: clean gain)", fontsize=9)
ax.legend(loc="lower right", fontsize=8, frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(HERE / f"gain_vs_lead1.{ext}", dpi=200)
print("\nfigure:", HERE / "gain_vs_lead1.png")
