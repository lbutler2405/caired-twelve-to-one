"""Post hoc local recalibration of the ensemble by cross-fitting on the holdout.
Logistic recalibration (intercept + slope on logit of the ensemble probability) is fitted on one half of the holdout and
applied to the other half, then swapped (2-fold, stratified by outcome, seed 20261126). Repeated over 20 seeds for
stability. Mirrors what a new site would do with local labelled data. No map is fitted and evaluated on the same patients.
Aggregates only to results.json."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "config"))
import evaluation as ev
R = {}
F = json.loads((ROOT / "runs/rebuild1/evaluation/results.json").read_text())["F_calibration"]
for w in ("12lead", "lead1"):
    _, h = ev.load_fold_predictions(ROOT / "runs/rebuild1", w)
    y = h.y_true.to_numpy().astype(int); lp = ev._logit(h.p_ens.to_numpy())
    assert len(y) == 31777 and y.sum() == 6907
    def crossfit(seed):
        rng = np.random.default_rng(seed); half = np.zeros(len(y), bool)
        for c in (0, 1):
            idx = np.flatnonzero(y == c); rng.shuffle(idx); half[idx[: len(idx) // 2]] = True
        p = np.empty(len(y))
        for a in (half, ~half):
            b = ev.fit_logistic(lp[a], y[a]); p[~a] = ev._sigmoid(b[0] + b[1] * lp[~a])
        return ev.calibration_block(y, p)
    main = crossfit(20261126)
    reps = [crossfit(20261126 + k) for k in range(20)]
    R[w] = {"ensemble_uncalibrated": F[w]["secondary_ensemble"]["uncalibrated"],
            "ensemble_fold_maps_averaged": F[w]["secondary_ensemble"].get("platt"),
            "ensemble_local_crossfit": main,
            "crossfit_20_seeds": {k: [float(min(r[k] for r in reps)), float(max(r[k] for r in reps))]
                                  for k in ("cal_slope", "cal_intercept", "brier", "mean_pred")}}
out = Path(__file__).parent / "results.json"; out.write_text(json.dumps(R, indent=1))
for w in R:
    for k in ("ensemble_uncalibrated", "ensemble_fold_maps_averaged", "ensemble_local_crossfit"):
        v = R[w][k]; print(w, k, {m: round(v[m], 4) for m in ("cal_slope", "cal_intercept", "brier", "mean_pred")})
    print(w, "20 seeds", R[w]["crossfit_20_seeds"])
