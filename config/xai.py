"""
xai.py. Explainability tests that go beyond Grad-CAM. Post hoc (after the Grad-CAM results were
seen). Every choice is fixed here before any test is run. Runner: run_xai.py. Holdout = evaluation only.
Nothing here feeds back into any model, threshold or other analysis.

T1  Wave occlusion (perturbation test of which parts of the cycle the trained models rely on).
    Regions are the primary Grad-CAM regions ('fixed', R/QRS-anchored, runs/rebuild1/analyses/gradcam/beats.json,
    Lead I of the cached 250 Hz input) of the 31,357 holdout ECGs with >= 1 usable beat. In every usable beat the
    signal inside the region is replaced, in all input leads at the same samples, by a straight line joining the
    samples just before and just after the region (removes the wave, keeps the baseline, no step). Region sets:
    P, PR, QRS, ST, T, ST+T (repolarisation), P+PR (atrial/AV). Control for each set: the same windows shifted by
    +400 ms (100 samples; -400 ms if the shifted window would pass the analysed interior), i.e. the same amount of
    signal removed at a position not locked to that wave. Predictions: each of the 5 fold models of each model,
    ensemble = mean probability (as in the primary evaluation). Reported per set: ensemble AUC (DeLong CI),
    dAUC vs clean (paired DeLong), dAUC region vs its shifted control (paired DeLong), mean change in logit in
    cases and in controls, Spearman correlation with clean.
T2  Parameter-randomisation sanity check of Grad-CAM (Adebayo et al. 2018). Fold-0 model of each model, 2,000
    holdout ECGs with usable beats (seeded draw), Grad-CAM at 's3_b6_add' exactly as config/gradcam.py for:
    (a) trained model; (b) layers after s3_b6_add (stage 4, final BN/ReLU, dense) re-initialised (top cascade);
    (c) all weights re-initialised. Similarity to (a): per-ECG Spearman correlation of the interior profile, and the
    mean absolute difference in the five regional shares.
T3  Per-ECG focality (is 'diffuse' an averaging artefact?). From the saved ensemble Grad-CAM profiles (s3_b6_add)
    and the fixed regions: per ECG, the largest regional share and the normalised entropy of the five shares, with
    the regions at their true positions and shifted by +400 ms (as in the Grad-CAM shift control). CPU only.
T4  Relation of the predictions to standard ECG findings: MIMIC-IV-ECG machine measurements and statements of the
    index ECG only (machine_measurements.csv). Statement flags fixed in advance (STATEMENT_FLAGS) and intervals/axes
    (INTERVALS). (i) prevalence of each flag in holdout cases and controls and the mean ensemble prediction with and
    without it; (ii) a LightGBM model (fixed hyperparameters of the S7 analysis) of age, sex, flags and intervals,
    fitted on development patients, evaluated on the holdout (AUC), and the same model plus the logit of the ECG-AI
    out-of-fold prediction (development) / ensemble prediction (holdout); (iii) the share of variance of the ECG-AI
    logit explained by flags + intervals + age + sex (linear model fitted in development on OOF logits, R^2 in the
    holdout); (iv) ECG-AI AUC within holdout ECGs with no abnormal statement flag.
"""
from __future__ import annotations
import numpy as np

FS = 250
EDGE = int(0.3 * FS)
SHIFT = int(0.4 * FS)
REGION_SETS = {"P": (0, 1), "PR": (1, 2), "QRS": (2, 3), "ST": (3, 4), "T": (4, 5), "ST_T": (3, 5), "P_PR": (0, 2)}
N_RANDOMISATION = 2000
SEED = 20261126


QRS_PAD = 5                   # 20 ms: QRS widened on both sides (12-lead global QRS is wider than Lead I's).
                              # Neighbouring PR/ST windows shrink by the same amount, so sets never overlap.


def _bounds(b):
    """Beat boundaries with the QRS pad applied: (P start, P|PR, PR|QRS - pad, QRS|ST + pad, ST|T, T end)."""
    return (b[0], b[1], b[2] - QRS_PAD, b[3] + QRS_PAD, b[4], b[5])


def windows(beats, rs, control=None, n=2500):
    """Occlusion windows [a, e) for one recording and region set rs (indices into the padded 6 boundaries).
    control=None: the region itself.
    control='shift': the same windows shifted +400 ms (-400 ms if +400 would leave the analysed interior).
    control='tp':    windows of the same lengths placed in the TP interval of the same beat (from T end + 20 ms),
                     only where they fit before the next usable beat's P start - 20 ms. Beats where they do not fit
                     are skipped (coverage reported). A near-flat baseline replaced by a line: the null for the
                     occlusion procedure itself."""
    i0, i1 = REGION_SETS[rs]
    B = [_bounds(b) for b in beats]
    out = []
    for k, b in enumerate(B):
        a, e = b[i0], b[i1]
        if control == "shift":
            if e + SHIFT <= n - EDGE:
                a, e = a + SHIFT, e + SHIFT
            else:
                a, e = a - SHIFT, e - SHIFT
        elif control == "tp":
            L = e - a; a = b[5] + 5; e = a + L
            nxt = B[k + 1][0] - 5 if k + 1 < len(B) else n - EDGE
            if e > nxt:
                continue
        a, e = max(int(a), 1), min(int(e), n - 1)
        if e > a:
            out.append((a, e))
    return out


def occlude(x, wins, inplace=False):
    """x (n, C) float32 -> each window [a, e) replaced by the straight line from x[a-1] to x[e] (copy unless inplace)."""
    y = x if inplace else x.copy()
    for a, e in wins:
        k = np.arange(1, e - a + 1, dtype=np.float32)[:, None] / (e - a + 1)
        y[a:e] = y[a - 1] + (y[e] - y[a - 1]) * k
    return y


# ---------------------------------------------------------------- T4 definitions (machine statements of the index ECG)
# Substring rules on lower-cased statement text. A flag is set if any of the 18 report fields matches any 'include'
# substring and none of the 'exclude' substrings of that flag. Fixed before any T4 result was computed.
STATEMENT_FLAGS = {
    "infarct_pattern":   {"include": ["infarct", "q wave", "q waves"], "exclude": ["acute", "consider acute", "cannot rule out", "acute mi"]},
    "acute_st_statement": {"include": ["acute st elevation", "consider acute infarct", "acute mi", "st elevation, consider", "marked precordial st depression", "infarct, acute", "injury"], "exclude": []},
    "st_t_abnormality":  {"include": ["st-t", "t wave", "st depression", "st dep", "ischemi", "repolarization", "repol"], "exclude": ["early repol", "normal early"]},
    "lvh":               {"include": ["lvh", "left ventricular hypertrophy"], "exclude": []},
    "lbbb":              {"include": ["left bundle branch block"], "exclude": ["incomplete"]},
    "rbbb":              {"include": ["right bundle branch block", "rbbb"], "exclude": ["incomplete"]},
    "atrial_fibrillation_flutter": {"include": ["atrial fibrillation", "atrial flutter", "afib", "aflut"], "exclude": []},
    "left_atrial_abnormality": {"include": ["left atrial"], "exclude": []},
    "av_block_long_pr":  {"include": ["first degree a-v block", "1st degree a-v block", "prolonged pr"], "exclude": []},   # borderline included
    "left_axis_deviation": {"include": ["left axis deviation"], "exclude": []},
    "low_voltage":       {"include": ["low voltage", "low qrs volt"], "exclude": []},
    "paced":             {"include": ["pacemaker", "paced", "pacing"], "exclude": []},
    "poor_r_progression": {"include": ["poor r wave progression"], "exclude": ["probable normal variant"]},
}
NORMAL_STATEMENTS = ["normal ecg", "normal electrocardiogram"]          # 'normal_ecg' flag
ABNORMAL_FLAGS = [k for k in STATEMENT_FLAGS if k not in ("left_axis_deviation",)]   # subset label: "none of the pre-specified flags"
# normal_ecg includes "normal ecg except for rate" and "otherwise normal ecg" (machine wording), as stated in the text.
INTERVALS = ["rr_interval", "p_onset", "p_end", "qrs_onset", "qrs_end", "t_end", "p_axis", "qrs_axis", "t_axis"]
# Derived (ms): PR = qrs_onset - p_onset; QRS = qrs_end - qrs_onset; QT = t_end - qrs_onset; QTc = QT / sqrt(RR s);
# HR = 60000 / rr. Machine codes outside plausible ranges are set missing (LightGBM handles missing values):
PLAUSIBLE = {"rr_interval": (250, 2500), "pr": (60, 400), "qrs": (50, 250), "qt": (200, 700), "qtc": (300, 700),
             "p_axis": (-180, 180), "qrs_axis": (-180, 180), "t_axis": (-180, 180)}


def statement_flags(df):
    """df: rows of machine_measurements (report_0..17). Returns DataFrame of 0/1 flags + normal_ecg."""
    import pandas as pd
    rep = df[[f"report_{i}" for i in range(18)]].astype(str).apply(lambda c: c.str.lower())
    joined = rep.agg(" | ".join, axis=1)
    out = {}
    for k, r in STATEMENT_FLAGS.items():
        # evaluate per statement field so that an exclusion only removes the matching statement
        hit = np.zeros(len(df), bool)
        for c in rep.columns:
            s = rep[c]
            inc = np.zeros(len(df), bool)
            for t in r["include"]:
                inc |= s.str.contains(t, regex=False).to_numpy()
            for t in r["exclude"]:
                inc &= ~s.str.contains(t, regex=False).to_numpy()
            hit |= inc
        out[k] = hit.astype(int)
    # word-boundary match so that 'abnormal ecg' / 'otherwise normal ecg' are handled: 'abnormal' never counts as normal
    out["normal_ecg"] = joined.str.contains(r"(?<![a-z])normal (?:ecg|electrocardiogram)", regex=True).to_numpy().astype(int)
    return pd.DataFrame(out, index=df.index)


def interval_features(df):
    """Machine intervals (ms) and axes. Implausible values set missing before deriving QTc, and axes wrapped to [-180, 180)."""
    import pandas as pd
    f = pd.DataFrame(index=df.index)
    g = {c: pd.to_numeric(df[c], errors="coerce") for c in INTERVALS}
    rng = lambda s, lo, hi: s.where(s.between(lo, hi))
    f["rr"] = rng(g["rr_interval"], *PLAUSIBLE["rr_interval"])
    f["pr"] = rng(g["qrs_onset"] - g["p_onset"], *PLAUSIBLE["pr"])
    f["qrs"] = rng(g["qrs_end"] - g["qrs_onset"], *PLAUSIBLE["qrs"])
    f["qt"] = rng(g["t_end"] - g["qrs_onset"], *PLAUSIBLE["qt"])
    f["qtc"] = rng(f["qt"] / np.sqrt(f["rr"] / 1000.0), *PLAUSIBLE["qtc"])
    for a in ("p_axis", "qrs_axis", "t_axis"):
        s = g[a].where(g[a].abs() < 900)
        f[a] = ((s + 180) % 360) - 180
    return f
