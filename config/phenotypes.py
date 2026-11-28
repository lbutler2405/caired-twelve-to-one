"""
phenotypes.py. Patient-level phenotype definitions from ICD codes.

Labels are defined in Python so that every rule can be read here. The primary outcome is
coronary artery / coronary heart disease (CAD/CHD), defined as the ischaemic heart disease
block and nothing else.

Design choices (see notebook 01 for the justification and references).
  * Codes are matched on the de-dotted form that MIMIC stores (e.g. "41401", "I2510").
  * Matching is by prefix on that de-dotted code, which is how ICD hierarchies work:
    "I25" matches I25, I25.1, I25.10, ... and "414" matches 414, 414.0, 414.01, ...
  * A patient is positive for a phenotype if any diagnosis in any of their encounters
    matches -- a true patient-level OR across the whole record.
  * Peripheral, cerebral and aortic atherosclerosis (I70, I67.2, 440.x, 437.0) are
    not coronary disease. They are excluded from CAD/CHD and kept as a separate flag
    for the coronary-only sensitivity analysis.

Main functions.
  classify_codes(df)   -> adds a boolean column per phenotype to a diagnoses table
  label_patients(df)   -> collapses to one row per subject_id (patient-level OR)
"""

from __future__ import annotations
import pandas as pd

# --------------------------------------------------------------------------------------
# Primary outcome: CAD / CHD  (ischaemic heart disease block, ICD-9 410-414 / ICD-10 I20-I25)
# --------------------------------------------------------------------------------------
# ICD-9-CM:
#   410  acute myocardial infarction
#   411  other acute and subacute ischaemic heart disease (incl. intermediate coronary syndrome)
#   412  old myocardial infarction
#   413  angina pectoris
#   414  other chronic ischaemic heart disease (incl. 414.0 coronary atherosclerosis)
# ICD-10-CM:
#   I20  angina pectoris
#   I21  acute myocardial infarction
#   I22  subsequent myocardial infarction
#   I23  complications following acute MI
#   I24  other acute ischaemic heart disease
#   I25  chronic ischaemic heart disease (incl. I25.10 ASHD, I25.2 old MI)
CAD_CHD = {
    9:  ("410", "411", "412", "413", "414"),
    10: ("I20", "I21", "I22", "I23", "I24", "I25"),
}

# --------------------------------------------------------------------------------------
# Non-coronary atherosclerosis. A separate flag, not part of the CAD/CHD range.
# These codes fall outside 410-414 / I20-I25, so they are never counted as CAD/CHD
# (no active subtraction is needed). In the original labels, 247 positives were flagged on
# these codes alone. Under this definition those patients are not CAD/CHD. The flag is kept
# for the coronary-only sensitivity analysis.
# --------------------------------------------------------------------------------------
NONCORONARY_ATHEROSCLEROSIS = {
    9:  ("4370", "440"),            # 437.0 cerebral atherosclerosis; 440.x aortic/renal/peripheral/generalised
    10: ("I672", "I70"),           # I67.2 cerebral atherosclerosis; I70.x aortic/peripheral/generalised
}

# --------------------------------------------------------------------------------------
# Secondary phenotypes, for the cross-condition and subgroup analyses.
# Carried over from the manuscript's Table 1 but applied patient-level here.
# --------------------------------------------------------------------------------------
MYOCARDIAL_INFARCTION = {9: ("410",), 10: ("I21", "I22")}             # acute MI (old MI stays within CAD/CHD)
HEART_FAILURE         = {9: ("428", "40201", "40211", "40291",
                             "40401", "40403", "40411", "40413",
                             "40491", "40493"),
                         10: ("I50", "I110", "I130", "I132")}
HFREF                 = {9: ("4282",), 10: ("I502",)}
HFPEF                 = {9: ("4283",), 10: ("I503",)}
ATRIAL_FIBRILLATION   = {9: ("42731", "42732"), 10: ("I48",)}   # incl. atrial flutter, to match I48
HYPERTENSION          = {9: ("401", "402", "403", "404", "405"),
                         10: ("I10", "I11", "I12", "I13", "I15", "I16")}
DIABETES              = {9: ("250",), 10: ("E08", "E09", "E10", "E11", "E13")}
CARDIAC_ARREST        = {9: ("4275",), 10: ("I46",)}
CARDIOMEGALY          = {9: ("4293",), 10: ("I517",)}
CARDIOMYOPATHY        = {9: ("425",), 10: ("I42",)}

PHENOTYPES = {
    "cad_chd": CAD_CHD,
    "noncoronary_atherosclerosis": NONCORONARY_ATHEROSCLEROSIS,
    "myocardial_infarction": MYOCARDIAL_INFARCTION,
    "heart_failure": HEART_FAILURE,
    "hfref": HFREF,
    "hfpef": HFPEF,
    "atrial_fibrillation": ATRIAL_FIBRILLATION,
    "hypertension": HYPERTENSION,
    "diabetes": DIABETES,
    "cardiac_arrest": CARDIAC_ARREST,
    "cardiomegaly": CARDIOMEGALY,
    "cardiomyopathy": CARDIOMYOPATHY,
}


def _norm(code: str) -> str:
    """De-dot and upper-case an ICD code so it matches the MIMIC stored form."""
    return str(code).strip().upper().replace(".", "")


def classify_codes(dx: pd.DataFrame,
                   code_col: str = "icd_code",
                   version_col: str = "icd_version") -> pd.DataFrame:
    """Add one boolean column per phenotype to a diagnoses table (row = one coded diagnosis)."""
    code = dx[code_col].map(_norm)
    ver = dx[version_col].astype(int)
    out = dx.copy()
    for name, spec in PHENOTYPES.items():
        hit9 = (ver == 9) & code.apply(lambda c: c.startswith(spec.get(9, ())))
        hit10 = (ver == 10) & code.apply(lambda c: c.startswith(spec.get(10, ())))
        out[name] = (hit9 | hit10).astype("int8")
    return out


def label_patients(dx: pd.DataFrame,
                   subject_col: str = "subject_id",
                   code_col: str = "icd_code",
                   version_col: str = "icd_version") -> pd.DataFrame:
    """Collapse a diagnoses table to one row per patient: 1 if any encounter matches."""
    classified = classify_codes(dx, code_col, version_col)
    return (classified.groupby(subject_col)[list(PHENOTYPES)]
            .max()
            .reset_index())
