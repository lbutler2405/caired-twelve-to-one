#!/usr/bin/env python3
"""
analyse_discordant.py. Which CAD/CHD cases does Lead I miss relative to 12 leads? (descriptive)
The analysis was fixed before it was run. It extends the P1 agreement analysis of run_paper_analyses.py with the
same classification (Platt-recalibrated fold models at their own fold-OOF Youden thresholds). Reads frozen prediction
files and metadata only. Writes runs/rebuild1/analyses/discordant/ (aggregates only) and refuses to overwrite.
  python analyse_discordant.py
"""
from __future__ import annotations
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parent)).resolve()
sys.path.insert(0, str(ROOT / "config"))
import evaluation as ev
import paper_analyses as pa

RUN = ROOT / "runs" / "rebuild1"
MODELS = ("12lead", "lead1")
GROUPS = ("both", "12lead_only", "lead1_only", "neither")
BINARY = ["myocardial_infarction", "heart_failure", "atrial_fibrillation", "diabetes", "hypertension"]


def classify(P, H):
    """per fold f: boolean positive calls of both fold-f models on holdout H (row order of H), as in P1."""
    calls, pre = [], {}
    for w in MODELS:
        o, h = P[w]; maps = ev.fit_platt_maps(o)
        pre[w] = (o, ev.platt_oof(o, maps), ev.platt_holdout_per_fold(h.set_index("subject_id").loc[H.subject_id].reset_index(), maps))
    for f in range(5):
        c = {}
        for w in MODELS:
            o, rec_oof, rec_h = pre[w]
            m = (o.fold == f).to_numpy()
            thr = ev.youden_threshold(o.y_true.to_numpy()[m], rec_oof[m])
            c[w] = rec_h[f] >= thr
        calls.append(c)
    return calls


SMALL = 10   # PhysioNet norm: no cell describing 1-9 patients is reported
# sparse levels merged before describing (small-cell check): age 18-39 as one band, pre-admission ECGs with
# ED, race "Unspecified" with "Other". Remaining small cells get complementary suppression within their category.
AGE_BANDS = [(18, 40), (40, 50), (50, 60), (60, 70), (70, 200)]
MERGE = {"setting": {"pre_admission": "ed_or_pre_admission", "ed": "ed_or_pre_admission"},
         "race6": {"Unspecified": "Other_or_Unspecified", "Other": "Other_or_Unspecified"}}


def describe(D, cats):
    """counts and percentages for one group in one fold. cats: fixed category levels from the full holdout."""
    n = len(D); d = {"n": n, "age_median": float(D.age_at_ecg.median()) if n else float("nan")}
    items = {"female": D.gender == "F"}
    for lo, hi in AGE_BANDS:
        items[f"age_{lo}_{hi - 1 if hi < 200 else 'plus'}"] = (D.age_at_ecg >= lo) & (D.age_at_ecg < hi)
    for c in BINARY + ["acute_mi_at_ecg"]:
        items[c] = D[c] == 1
    for s_ in cats["setting"]:
        items[f"setting_{s_}"] = D.setting == s_
    for r in cats["race6"]:
        items[f"race_{r}"] = D.race6 == r
    for k, m in items.items():
        d[f"{k}_count"] = int(m.sum()); d[f"{k}_pct"] = float(100 * m.mean()) if n else float("nan")
    return d


def summarise(per_fold):
    """mean and range across the five folds of each per-fold value. Any cell with 1-9 patients in any fold is
    suppressed (count and percentage), as are its group sizes if they are 1-9."""
    out = {}
    keys = [k for k in per_fold[0] if k.endswith("_pct") or k in ("age_median", "n")]
    small = lambda b: any(0 < f[f"{b}_count"] < SMALL for f in per_fold)
    extra = set()
    for prefix in ("age_", "setting_", "race_"):          # complementary suppression: never exactly one hidden level
        levels = [k[:-4] for k in keys if k.startswith(prefix) and k.endswith("_pct")]
        hidden = [b for b in levels if small(b)]
        if len(hidden) == 1:
            rest = sorted((b for b in levels if b not in hidden), key=lambda b: min(f[f"{b}_count"] for f in per_fold))
            if rest:
                extra.add(rest[0])
    for k in keys:
        base = k[:-4] if k.endswith("_pct") else None
        cnt = [f[f"{base}_count"] for f in per_fold] if base else ([f["n"] for f in per_fold] if k == "n" else None)
        if (cnt is not None and any(0 < c < SMALL for c in cnt)) or base in extra:
            out[k] = "suppressed (<10 patients in at least one fold)"; continue
        v = [f[k] for f in per_fold]
        out[k] = {"mean": float(np.mean(v)), "min": float(min(v)), "max": float(max(v))}
    return out


def main():
    out = RUN / "analyses" / "discordant"
    if out.exists():
        sys.exit(f"{out} exists - run once; move aside deliberately to re-run")
    data = ROOT / "data"
    P = {w: ev.load_fold_predictions(RUN, w) for w in MODELS}
    lab = pd.read_csv(data / "metadata/cohort_rebuilt_labels.csv")
    cs = pd.read_csv(data / "metadata/ecg_care_setting_rebuilt.csv")
    H = P["12lead"][1][["subject_id", "study_id", "y_true"]].copy()
    assert set(H.subject_id) == set(P["lead1"][1].subject_id)
    H = H.merge(lab.rename(columns={"study_id": "study_id_lab"}), on="subject_id", validate="1:1")
    assert (H.study_id == H.study_id_lab).all(), "holdout index ECG differs from the labels file"
    H = H.merge(cs, on="subject_id", how="left", validate="1:1").sort_values("subject_id").reset_index(drop=True)
    assert (H.y_true == H.cad_chd).all() and (H.split == "test").all()
    y = H.y_true.to_numpy() == 1
    calls = classify(P, H)
    ref = json.loads((RUN / "analyses/paper_parity/results.json").read_text())["P1_agreement"]["binary_per_fold_pair"]
    assert len(ref) == 5
    for f, c in enumerate(calls):        # the classification must reproduce the published P1 agreement exactly
        mine = pa.binary_agreement(c["12lead"], c["lead1"], H.y_true.to_numpy())
        for k in ("observed_agreement", "cohens_kappa", "positive_agreement", "negative_agreement"):
            if not np.isfinite(mine[k]) or not abs(mine[k] - ref[f][k]) <= 1e-9:
                sys.exit(f"fold {f}: {k} does not reproduce P1 - stop")
        for k in ("positive_12lead_only", "positive_lead1_only", "discordant_cases", "discordant_controls"):
            if mine[k] != ref[f][k]:
                sys.exit(f"fold {f}: {k} does not reproduce P1 - stop")
    assert H[BINARY + ["acute_mi_at_ecg"]].notna().all().all() and H.setting.notna().all() and H.race6.notna().all()
    for col, mp in MERGE.items():
        H[col] = H[col].replace(mp)
    cats = {"setting": sorted(H.setting.unique()), "race6": sorted(H.race6.unique())}

    R = {"n_holdout": int(len(H)), "cases": int(y.sum()),
         "note": ("descriptive; no p-values. Each group is described within each fold pair, then summarised as the mean "
                  "and range across the five fold pairs; cells with 1-9 patients in any fold are suppressed, with complementary suppression within a category. "
                  "Sparse levels merged first (age 18-39; ED with pre-admission; race Other with Unspecified). Age is the "
                  "mean of the per-fold medians."),
         "per_fold_counts": [], "cases_by_group": {}, "controls_flagged": {}}
    per = {g: [] for g in GROUPS}; fpd = {"12lead": [], "lead1": [], "both": []}
    for f, c in enumerate(calls):
        a, b = c["12lead"], c["lead1"]
        grp = {"both": a & b, "12lead_only": a & ~b, "lead1_only": ~a & b, "neither": ~a & ~b}
        row = {"fold": f, "sens_12lead": float(a[y].mean()), "sens_lead1": float(b[y].mean())}
        for g, m in grp.items():
            per[g].append(describe(H[m & y], cats)); row[g] = int((m & y).sum())
        R["per_fold_counts"].append(row)
        fpd["12lead"].append(describe(H[a & ~y], cats)); fpd["lead1"].append(describe(H[b & ~y], cats))
        fpd["both"].append(describe(H[a & b & ~y], cats))
    if any(0 < r[g] < SMALL for r in R["per_fold_counts"] for g in GROUPS):
        sys.exit("a group has 1-9 cases in a fold - suppression of group sizes needed; stop and review")
    for g in GROUPS:
        cnt = [r[g] for r in R["per_fold_counts"]]
        R["cases_by_group"][g] = {"pct_of_cases": {"mean": float(100 * np.mean(cnt) / y.sum()),
                                                   "min": float(100 * min(cnt) / y.sum()), "max": float(100 * max(cnt) / y.sum())},
                                  "description": summarise(per[g])}
    R["cases_all"] = summarise([describe(H[y], cats)])
    for k, v in fpd.items():
        R["controls_flagged"][k] = summarise(v)
    R["controls_all"] = summarise([describe(H[~y], cats)])

    tmp = out.with_name(out.name + ".partial")
    if tmp.exists():
        tmp.rename(out.with_name(out.name + f".crashed_{time.strftime('%Y%m%d-%H%M%S')}"))
    tmp.mkdir(parents=True)
    (tmp / "results.json").write_text(json.dumps(R, indent=2))
    flat = lambda v: v if isinstance(v, str) else round(v["mean"], 2)
    pd.DataFrame([{"group": g, **{k: flat(v) for k, v in R["cases_by_group"][g]["description"].items()}} for g in GROUPS]
                 ).to_csv(tmp / "cases_by_group_mean_over_folds.csv", index=False)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    files = ["analyse_discordant.py", "runs/rebuild1/analyses/paper_parity/results.json", "config/evaluation.py", "config/paper_analyses.py",
             "data/metadata/cohort_rebuilt_labels.csv",
             "data/metadata/ecg_care_setting_rebuilt.csv"]
    files += [f"runs/rebuild1/{w}/fold{f}_{t}" for w in MODELS for f in range(5) for t in ("val_predictions.csv", "holdout_predictions.csv", "complete.json")]
    (tmp / "provenance.json").write_text(json.dumps({"run_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                                     "sha256": {p: sha(ROOT / p) for p in files}}, indent=2))
    if out.exists():
        sys.exit(f"{out} appeared during the run - results left in {tmp}")
    tmp.rename(out)
    print("done; aggregates in", out)


if __name__ == "__main__":
    main()
