#!/usr/bin/env python3
"""
Figure script for the SHAP figure for Supplementary Section S7. A two-panel figure.
(a) 12-lead and (b) Lead I LightGBM model of age, sex, race/ethnicity and the ECG prediction, in holdout patients with
at least one hospital admission (P4b).
Recomputes the SHAP values by re-running the frozen P4b code path of run_paper_analyses.py exactly (same data,
recalibration, folds, LightGBM settings and seed) and asserts that the holdout AUCs and SHAP shares reproduce
runs/rebuild1/analyses/paper_parity/results.json before drawing. Nothing is written except the figure and a
small aggregate check file. SHAP values are patient-level and are not saved.
"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "config"))
import evaluation as ev  # noqa: E402
import paper_analyses as pa  # noqa: E402
OUT = Path(__file__).resolve().parent
FIGDIR = ROOT / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
MODELS = ("12lead", "lead1")
REF = json.loads((ROOT / "runs/rebuild1/analyses/paper_parity/results.json").read_text())["P4b_incremental_lightgbm_admitted"]

# ---------------- same setup as run_paper_analyses.py (P4b)
run, data = ROOT / "runs/rebuild1", ROOT / "data"
P = {w: ev.load_fold_predictions(run, w) for w in MODELS}
lab = pd.read_csv(data / "metadata/cohort_rebuilt_labels.csv")
cs = pd.read_csv(data / "metadata/ecg_care_setting_rebuilt.csv")
H = P["12lead"][1][["subject_id", "study_id", "y_true"]].copy()
for w, c in (("12lead", "p12"), ("lead1", "p1")):
    H = H.merge(P[w][1][["subject_id", "p_ens"]].rename(columns={"p_ens": c}), on="subject_id", validate="1:1")
H = H.merge(lab.drop(columns=["study_id"]), on="subject_id", validate="1:1").merge(cs, on="subject_id", how="left", validate="1:1")
H = H.sort_values("subject_id").reset_index(drop=True)
rec_oof, rec_hold_folds = {}, {}
for w in MODELS:
    o, h = P[w]; hh = h.set_index("subject_id").loc[H.subject_id].reset_index()
    maps = ev.fit_platt_maps(o); rec_oof[w] = ev.platt_oof(o, maps); rec_hold_folds[w] = ev.platt_holdout_per_fold(hh, maps)
D = lab[lab.subject_id.isin(P["12lead"][0].subject_id)].sort_values("subject_id").reset_index(drop=True)
adm = pa.admitted_subjects(data / "raw/mimic-iv-3.1/hosp")
D["admitted"] = D.subject_id.isin(adm); H["admitted"] = H.subject_id.isin(adm)
race_levels = sorted(lab.race6.unique())
oof_rec = {w: P[w][0].assign(rec=rec_oof[w]).set_index("subject_id").loc[D.subject_id].rec.to_numpy() for w in MODELS}
dmask, hmask = D.admitted.to_numpy(), H.admitted.to_numpy()
Dd, Hh = D[dmask].reset_index(drop=True), H[hmask].reset_index(drop=True); yy = Hh.y_true.to_numpy().astype(int)
Xd, Xh = pa.demographic_matrix(Dd, race_levels), pa.demographic_matrix(Hh, race_levels)
tr = Dd.cv_fold.isin([0, 1, 2, 3]).to_numpy(); es = (Dd.cv_fold == 4).to_numpy()
assert len(Hh) == REF["n_holdout"] == 25654 and len(Dd) == REF["n_dev"] and int(yy.sum()) == REF["holdout_cases"]
assert not set(D.subject_id) & set(H.subject_id)

import shap
SV, chk = {}, {}
for w in MODELS:
    Xd2 = Xd.assign(ecg_logit=ev._logit(oof_rec[w][dmask]))
    aug = pa.fit_lgbm(Xd2[tr], Dd.cad_chd[tr], Xd2[es], Dd.cad_chd[es], seed=ev.SEED)
    folds_h = rec_hold_folds[w][:, hmask]
    p_aug = np.mean([aug.predict_proba(Xh.assign(ecg_logit=ev._logit(s)))[:, 1] for s in folds_h], axis=0)
    auc = ev.auc_block(yy, p_aug)["auc"]
    Xs = Xh.assign(ecg_logit=ev._logit(folds_h.mean(0)))
    sv = shap.TreeExplainer(aug).shap_values(Xs); sv = sv[1] if isinstance(sv, list) else sv
    mabs = np.abs(sv).mean(0); share = dict(zip(Xs.columns, 100 * mabs / mabs.sum()))
    assert abs(auc - REF[w]["augmented"]["auc"]) < 1e-9, (w, auc)
    for c, v in REF[w]["shap_share_pct"].items():
        assert abs(share[c] - v) < 1e-6, (w, c, share[c], v)
    for c, v in REF[w]["shap_mean_abs"].items():
        assert abs(dict(zip(Xs.columns, mabs))[c] - v) < 1e-9, (w, c)
    assert int(aug.best_iteration_) == REF[w]["augmented"]["best_iteration"]
    SV[w] = (Xs, sv); chk[w] = {"auc": auc, "shap_share_pct": share}
(OUT / "reproduction_check.json").write_text(json.dumps(chk, indent=2))
print("reproduced:", {w: (round(chk[w]["auc"], 4), round(chk[w]["shap_share_pct"]["ecg_logit"], 2)) for w in MODELS})

# ---------------- figure
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8, "axes.edgecolor": "#555555",
                     "xtick.color": "#333333", "ytick.color": "#333333"})
cmap = LinearSegmentedColormap.from_list("blue", ["#8db8ee", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
RACE = ["White", "African American", "Hispanic/Latino", "Asian", "Other", "Unspecified"]
FEAT = ["ecg_logit", "age", "male"] + [f"race_{r}" for r in RACE]
BINARY = ["male"] + [f"race_{r}" for r in RACE]
Xa = SV["12lead"][0]
LAB = {"ecg_logit": "ECG prediction (logit)", "age": "Age", "male": "Male sex",
       **{f"race_{r}": f"{r} ({int(Xa[f'race_{r}'].sum()):,})" for r in RACE}}
assert set(FEAT) == set(Xa.columns)
rng = np.random.default_rng(20261116)
allsv = np.concatenate([SV[w][1].ravel() for w in MODELS]); LO, HI = allsv.min(), allsv.max()
GRID = np.linspace(LO, HI, 241)


def density(x):
    """Smoothed histogram density of SHAP values (bins of (HI-LO)/240, Gaussian smoothing over +-2 bins), max 1."""
    h, _ = np.histogram(x, bins=GRID); k = np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2)
    h = np.convolve(h, k / k.sum(), mode="same"); h = h / max(h.max(), 1e-12)
    return h[np.clip(np.searchsorted(GRID, x) - 1, 0, len(h) - 1)]


def jitter_full(x, width=0.38):
    return rng.uniform(-1, 1, len(x)) * density(x) * width


def jitter_half(x, width=0.34):
    return rng.uniform(0.04, 1, len(x)) * density(x) * width


GAP = 0.7
ypos = {f: len(FEAT) - i - (GAP if i >= 3 else 0) for i, f in enumerate(FEAT)}
fig, axes = plt.subplots(1, 2, figsize=(7.8, 4.4), sharey=True, sharex=True, gridspec_kw={"wspace": 0.08})
for ax, w, title in zip(axes, MODELS, ("(a) 12-lead model", "(b) Lead I model")):
    Xs, sv = SV[w]
    for j, f in enumerate(Xs.columns):
        x = sv[:, j]; v = Xs[f].to_numpy(float)
        if f in BINARY:   # non-members light just below the row centre, members dark just above, members drawn last
            for val, sign, col in ((0.0, -1, 0.0), (1.0, 1, 1.0)):
                m = v == val
                if m.any():
                    ax.scatter(x[m], ypos[f] + sign * jitter_half(x[m]), c=np.full(m.sum(), col), cmap=cmap, vmin=0, vmax=1,
                               s=1.2, lw=0, rasterized=True, zorder=2)
        else:
            c = np.clip((v - np.percentile(v, 5)) / max(np.percentile(v, 95) - np.percentile(v, 5), 1e-9), 0, 1)
            o = rng.permutation(len(x))
            ax.scatter(x[o], ypos[f] + jitter_full(x)[o], c=c[o], cmap=cmap, vmin=0, vmax=1, s=1.2, lw=0, rasterized=True, zorder=2)
    ax.axvline(0, color="#555555", lw=0.8, zorder=1)
    ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    ax.axhline((ypos["male"] + ypos["race_White"]) / 2 - 0.05, color="#bbbbbb", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=3)
    ax.set_title(title, loc="left", fontsize=10, color="#222222")
axes[0].set_yticks([ypos[f] for f in FEAT], [LAB[f] for f in FEAT])
axes[0].text(LO + 0.02 * (HI - LO), (ypos["male"] + ypos["race_White"]) / 2 - 0.12, "Race/ethnicity (patients)", fontsize=7.5,
             color="#555555", va="top")
axes[0].set_ylim(ypos[FEAT[-1]] - 0.6, len(FEAT) + 0.6)
fig.supxlabel("SHAP value (log-odds)", y=0.0, fontsize=9)
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap), ax=axes, fraction=0.025, pad=0.02, ticks=[0, 1], shrink=0.6, anchor=(0, 0.85))
cb.ax.set_yticklabels(["Low", "High"], fontsize=9); cb.set_label("Feature value", fontsize=8.5); cb.outline.set_visible(False)
cb.ax.tick_params(length=0)
cb.ax.text(0.5, -0.12, "Male sex and\nrace/ethnicity\ndark = yes", transform=cb.ax.transAxes, ha="center", va="top", fontsize=7.5,
           color="#555555")
for ext, kw in (("png", {"dpi": 600}), ("pdf", {"dpi": 600})):
    for d in (OUT, FIGDIR):
        fig.savefig(d / f"shap_admitted_v2.{ext}", bbox_inches="tight", **kw)
print("saved")
