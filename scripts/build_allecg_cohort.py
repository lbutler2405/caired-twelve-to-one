#!/usr/bin/env python3
"""
S1 (secondary, pre-specified). Lists every adult ECG of development (trainval)
patients. Holdout patients are excluded by construction and the script stops if any appears.
Writes data/metadata/allecg_trainval_ecgs.csv (subject_id, study_id, ecg_time, age_at_ecg,
cv_fold, cad_chd, is_index). Read-only on everything else.
"""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "config"))
import cohort
D = ROOT / "data"
OUT = D / "metadata/allecg_trainval_ecgs.csv"
lab = pd.read_csv(D / "metadata/cohort_rebuilt_labels.csv", usecols=["subject_id", "study_id", "split", "cv_fold", "cad_chd"])
rl = pd.read_csv(D / "raw/mimic-iv-ecg-diagnostic-electrocardiogram/record_list.csv", usecols=["subject_id", "study_id", "ecg_time"], parse_dates=["ecg_time"])
pt = pd.read_csv(D / "raw/mimic-iv-3.1/hosp/patients.csv.gz", usecols=["subject_id", "anchor_age", "anchor_year"])
ecg = rl.merge(pt, on="subject_id", how="inner")
ecg["age_at_ecg"] = ecg.anchor_age + (ecg.ecg_time.dt.year - ecg.anchor_year)
dev = lab[lab.split == "trainval"]
out = cohort.all_adult_ecgs_for_subjects(ecg, dev.subject_id)
out = out.merge(dev[["subject_id", "cv_fold", "cad_chd"]], on="subject_id", validate="m:1")
out["is_index"] = out.study_id.isin(set(dev.study_id))
test_subjects = set(lab.loc[lab.split == "test", "subject_id"])
assert not set(out.subject_id) & test_subjects, "holdout patient in the all-ECG list - stop"
assert out.groupby("subject_id").is_index.sum().eq(1).all(), "each development patient must have exactly one index ECG in the list"
assert set(out.subject_id) == set(dev.subject_id)
out[["subject_id", "study_id", "ecg_time", "age_at_ecg", "cv_fold", "cad_chd", "is_index"]].to_csv(OUT, index=False)
n = out.groupby("subject_id").size()
print(f"development patients {out.subject_id.nunique():,}; ECGs {len(out):,} (index {int(out.is_index.sum()):,}, extra {int((~out.is_index).sum()):,})")
print(f"ECGs per patient: median {n.median():.0f}, mean {n.mean():.2f}, p99 {n.quantile(.99):.0f}, max {n.max()}")
print("written", OUT)
