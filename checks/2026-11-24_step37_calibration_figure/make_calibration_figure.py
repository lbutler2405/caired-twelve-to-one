#!/usr/bin/env python3
"""
Figure script for the calibration figure.

For each model (12-lead, Lead I) and each version (before recalibration, and after logistic recalibration fitted on
that fold model's out-of-fold development predictions, as in the frozen evaluation):
  - a flexible calibration curve per fold model in the holdout cohort: logistic regression of the outcome on a
    cubic B-spline of logit(predicted probability) (6 knots at quantiles, linear extrapolation),
    evaluated on a probability grid. The curve shown is the mean of the five fold-model curves (probability scale);
  - a 95% band from a patient-level bootstrap of the holdout cohort (stratified by outcome, with models and maps fixed);
  - below each panel, a histogram of predicted probabilities after recalibration (all fold models pooled).
Legend values (calibration slope, calibration-in-the-large) are read from the frozen evaluation results.json.
Reads frozen prediction files only and writes aggregates (figure + curve CSV). Holdout is never used for fitting maps.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "config"))
import evaluation as ev  # noqa: E402

OUT = Path(__file__).resolve().parent
FIGDIR = ROOT / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
RUN = ROOT / "runs/rebuild1"
N_BOOT = int(os.environ.get("N_BOOT", 200))
SEED = 20261124
GRID = np.linspace(0.005, 0.995, 199)
EPS = 1e-6
COL = {"before": "#eb6834", "after": "#2a78d6"}      # orange and blue


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def curve(p, y, lo, hi):
    """Flexible calibration curve on GRID (NaN outside the 1st-99th percentile of p)."""
    x = logit(p).reshape(-1, 1)
    st = SplineTransformer(n_knots=6, degree=3, knots="quantile", extrapolation="linear").fit(x)
    m = LogisticRegression(C=1e6, max_iter=2000).fit(st.transform(x), y)
    g = m.predict_proba(st.transform(logit(GRID).reshape(-1, 1)))[:, 1]
    g[(GRID < lo) | (GRID > hi)] = np.nan
    return g


def mean_curve(P, y, idx, bounds):
    return np.mean([curve(P[f][idx], y[idx], *bounds[f]) for f in range(len(P))], axis=0)  # shown only where all five fold curves exist


def main():
    E = json.loads((RUN / "evaluation/results.json").read_text())["F_calibration"]
    rng = np.random.default_rng(SEED)
    rows, data = [], {}
    for w in ("12lead", "lead1"):
        oof, hold = ev.load_fold_predictions(RUN, w)
        y = hold.y_true.to_numpy().astype(int)
        raw = np.stack([hold[f"p{f}"].to_numpy() for f in range(5)])
        rec = ev.platt_holdout_per_fold(hold, ev.fit_platt_maps(oof))
        data[w] = {"y": y, "after_pred": rec.ravel()}
        cases, ctrls = np.where(y == 1)[0], np.where(y == 0)[0]
        boots = [np.concatenate([rng.choice(cases, len(cases)), rng.choice(ctrls, len(ctrls))]) for _ in range(N_BOOT)]
        for v, P in (("before", raw), ("after", rec)):
            bounds = [tuple(np.quantile(P[f], [0.01, 0.99])) for f in range(5)]
            full = np.arange(len(y))
            est = mean_curve(P, y, full, bounds)
            bs = np.array(Parallel(n_jobs=8)(delayed(mean_curve)(P, y, b, bounds) for b in boots))
            lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
            key = "uncalibrated" if v == "before" else "platt"
            s = E[w]["primary_per_fold_model"][key]["summary"]
            data[w][v] = dict(est=est, lo=lo, hi=hi, slope=s["cal_slope"]["mean"], citl=s["cal_intercept"]["mean"])
            for g, a, b, c in zip(GRID, est, lo, hi):
                rows.append({"model": w, "version": v, "predicted": g, "observed": a, "lo": b, "hi": c})
            print(w, v, "done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "calibration_curves.csv", index=False)
    plot(data)


def plot(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8,
                         "axes.edgecolor": "#555555", "xtick.color": "#333333", "ytick.color": "#333333"})
    fig = plt.figure(figsize=(7.2, 4.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[4, 1], hspace=0.08, wspace=0.28)
    names = {"12lead": "(a) 12-lead model", "lead1": "(b) Lead I model"}
    for j, w in enumerate(("12lead", "lead1")):
        ax = fig.add_subplot(gs[0, j]); axh = fig.add_subplot(gs[1, j], sharex=ax)
        ax.plot([0, 1], [0, 1], color="#555555", lw=0.8, zorder=1, label="Perfect calibration")
        for v, ls, lab in (("before", (0, (5, 2)), "Before recalibration"), ("after", "-", "After recalibration")):
            d = data[w][v]
            ax.fill_between(GRID, d["lo"], d["hi"], color=COL[v], alpha=0.25, lw=0, zorder=2)
            ax.plot(GRID, d["est"], color=COL[v], lw=2, ls=ls, zorder=3,
                    label=lab)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal", adjustable="box")
        ax.set_title(names[w], fontsize=10, loc="left", color="#222222")
        ax.set_ylabel("Observed proportion" if j == 0 else "")
        ax.tick_params(labelbottom=False, length=3)
        ax.grid(color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if j == 0:
            ax.legend(loc="lower right", frameon=False, fontsize=8, handlelength=2.6)
        p = data[w]["after_pred"]
        axh.hist(p, bins=np.linspace(0, 1, 101), color="#8c8c8c", lw=0)
        axh.set_yticks([]); axh.set_xlabel("Predicted probability")
        for s in ("top", "right", "left"):
            axh.spines[s].set_visible(False)
        axh.tick_params(length=3)
        # match histogram width to the square calibration axes
        fig.canvas.draw()
        pos, posh = ax.get_position(), axh.get_position()
        axh.set_position([pos.x0, posh.y0, pos.width, posh.height])
    for ext, kw in (("png", {"dpi": 600}), ("pdf", {})):
        for d in (OUT, FIGDIR):
            fig.savefig(d / f"calibration_v2.{ext}", bbox_inches="tight", **kw)
    print("saved", FIGDIR / "calibration_v2.png")


def replot():
    E = json.loads((RUN / "evaluation/results.json").read_text())["F_calibration"]
    c = pd.read_csv(OUT / "calibration_curves.csv"); data = {}
    for w in ("12lead", "lead1"):
        oof, hold = ev.load_fold_predictions(RUN, w)
        data[w] = {"after_pred": ev.platt_holdout_per_fold(hold, ev.fit_platt_maps(oof)).ravel()}
        for v in ("before", "after"):
            d = c[(c.model == w) & (c.version == v)]
            s = E[w]["primary_per_fold_model"]["uncalibrated" if v == "before" else "platt"]["summary"]
            data[w][v] = dict(est=d.observed.to_numpy(), lo=d.lo.to_numpy(), hi=d.hi.to_numpy(),
                              slope=s["cal_slope"]["mean"], citl=s["cal_intercept"]["mean"])
    plot(data)


if __name__ == "__main__":
    replot() if "--replot" in sys.argv else main()
