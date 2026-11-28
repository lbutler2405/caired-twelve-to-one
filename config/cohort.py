"""
cohort.py. Cohort construction rules.

select_index_ecg(): the one rule for choosing each patient's index ECG.

Rule. Among a patient's adult ECGs, take the latest ecg_time. If several ECGs share that latest timestamp
(MIMIC-IV-ECG records time to the minute, and 416 cohort patients have such a tie), take the one with the highest
study_id. study_id carries no clinical or label information, so the choice is deterministic, reproducible and
independent of the outcome and of signal quality. A stable sort is used so the result never depends on pandas'
sorting algorithm. An unstable sort on ecg_time alone would break ties arbitrarily.
"""
from __future__ import annotations
import pandas as pd


def select_index_ecg(ecg: pd.DataFrame) -> pd.DataFrame:
    """One row per subject_id: latest ecg_time, ties broken by highest study_id."""
    need = {"subject_id", "study_id", "ecg_time"}
    missing = need - set(ecg.columns)
    if missing:
        raise ValueError(f"select_index_ecg needs columns {missing}")
    out = (ecg.sort_values(["subject_id", "ecg_time", "study_id"], kind="mergesort")
              .groupby("subject_id", as_index=False).tail(1)
              .reset_index(drop=True))
    assert out.subject_id.is_unique
    return out


def all_adult_ecgs_for_subjects(ecg: pd.DataFrame, subjects) -> pd.DataFrame:
    """Every adult ECG (age_at_ecg >= 18) of the given subjects, one row per ECG (S1).
    `ecg` needs subject_id, study_id, ecg_time, age_at_ecg."""
    out = ecg[ecg.subject_id.isin(set(subjects)) & (ecg.age_at_ecg >= 18)]
    out = out.sort_values(["subject_id", "ecg_time", "study_id"], kind="mergesort").reset_index(drop=True)
    assert out.study_id.is_unique
    return out
