#!/usr/bin/env python3
"""
S1 time-consistent training ECGs. From the full list of development patients' adult ECGs
(data/metadata/allecg_trainval_ecgs.csv, built by build_allecg_cohort.py), it keeps
  - every patient's index ECG (primary label, same patients as rebuild1);
  - controls (cad_chd == 0): all their other adult ECGs;
  - cases (cad_chd == 1): other ECGs only if ecg_time >= (start of the patient's first coronary-coded
    encounter - 24 h), where start = min(ED registration time, admission time) of an admission
    carrying an ICD-9 410-414 / ICD-10 I20-I25 code (config/phenotypes.py). Earlier ECGs of cases are
    excluded from training (not relabelled).
Writes data/metadata/allecg_trainval_ecgs_eligible.csv (same columns + first_coronary_start) and a
summary to checks/2026-11-18_step7_secondary_prespec/eligibility_summary.json. Read-only on inputs.
Refuses holdout patients and cases without a coronary-coded encounter.
"""
import json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "config"))
import phenotypes as ph
D = ROOT / "data"; HOSP = D / "raw/mimic-iv-3.1/hosp"
IN = D / "metadata/allecg_trainval_ecgs.csv"; OUT = D / "metadata/allecg_trainval_ecgs_eligible.csv"
TOL = pd.Timedelta(hours=24)

lst = pd.read_csv(IN, parse_dates=["ecg_time"])
sp = pd.read_csv(D / "splits/cad_chd_rebuilt/subject_split_assignments_cad_chd_rebuilt.csv")
assert not set(lst.subject_id) & set(sp.loc[sp.split == "test", "subject_id"]), "holdout patient in list"
cases = set(lst.loc[lst.cad_chd == 1, "subject_id"])

dx = pd.read_csv(HOSP / "diagnoses_icd.csv.gz", dtype={"icd_code": str}, usecols=["subject_id", "hadm_id", "icd_code", "icd_version"])
dx = ph.classify_codes(dx[dx.subject_id.isin(cases)])
cor = dx.loc[dx.cad_chd == 1, ["subject_id", "hadm_id"]].drop_duplicates()
adm = pd.read_csv(HOSP / "admissions.csv.gz", usecols=["hadm_id", "admittime", "edregtime"], parse_dates=["admittime", "edregtime"])
adm["start"] = adm[["admittime", "edregtime"]].min(axis=1)
cor = cor.merge(adm[["hadm_id", "start"]], on="hadm_id", how="left", validate="m:1")
if cor.start.isna().any():
    sys.exit(f"{int(cor.start.isna().sum())} coronary-coded encounters without a start time - stop")
first = cor.groupby("subject_id").start.min()
missing = cases - set(first.index)
if missing:
    sys.exit(f"{len(missing)} cases without any coronary-coded encounter - stop")

lst["first_coronary_start"] = lst.subject_id.map(first)
is_case = lst.cad_chd == 1
eligible = lst.is_index | ~is_case | (lst.ecg_time >= lst.first_coronary_start - TOL)
out = lst[eligible].reset_index(drop=True)
assert out.groupby("subject_id").is_index.sum().eq(1).all() and out.subject_id.nunique() == lst.subject_id.nunique()
out.to_csv(OUT, index=False)

extra = lst[~lst.is_index]
summ = {"patients": int(lst.subject_id.nunique()), "ecgs_full_list": int(len(lst)), "ecgs_eligible": int(len(out)),
        "extra_ecgs_controls": int((~extra.cad_chd.astype(bool)).sum()),
        "extra_ecgs_cases_total": int(extra.cad_chd.sum()),
        "extra_ecgs_cases_eligible": int((extra.cad_chd.astype(bool) & (extra.ecg_time >= extra.first_coronary_start - TOL)).sum()),
        "extra_ecgs_cases_excluded_before_first_coding": int((extra.cad_chd.astype(bool) & (extra.ecg_time < extra.first_coronary_start - TOL)).sum()),
        "cases_with_any_eligible_extra_ecg": int(out[~out.is_index & (out.cad_chd == 1)].subject_id.nunique()),
        "index_ecgs_of_cases_before_first_coding": int((lst.is_index & is_case & (lst.ecg_time < lst.first_coronary_start - TOL)).sum()),
        "rule": "index ECG always; controls all ECGs; cases ECGs from (first coronary-coded encounter start - 24 h)"}
(ROOT / "checks/2026-11-18_step7_secondary_prespec").mkdir(parents=True, exist_ok=True)
(ROOT / "checks/2026-11-18_step7_secondary_prespec/eligibility_summary.json").write_text(json.dumps(summ, indent=2))
print(json.dumps(summ, indent=2)); print("written", OUT)
