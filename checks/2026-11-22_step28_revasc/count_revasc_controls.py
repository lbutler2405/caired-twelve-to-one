"""Descriptive count for the Limitations section. Counts QC-passing controls (no coded CAD/CHD) who carry a
coronary revascularisation status code or procedure code in any encounter. Aggregates only.
Status codes: ICD-9 V45.81 (CABG), V45.82 (PTCA); ICD-10 Z95.1 (CABG), Z95.5 (coronary stent), Z98.61 (angioplasty).
Procedures: ICD-9 00.66 (PTCA), 36.0x (coronary angioplasty/stent), 36.1x (CABG); ICD-10-PCS 0210-0213 (coronary
bypass), 0270-0273 (coronary dilation)."""
import pandas as pd
R = "data/raw/mimic-iv-3.1/hosp/"
lab = pd.read_csv("data/metadata/cohort_rebuilt_labels.csv", usecols=["subject_id", "split", "cad_chd"])
qc = pd.read_csv("runs/rebuild1/evaluation/holdout_predictions_ensemble.csv", usecols=["subject_id"])
dx = pd.read_csv(R + "diagnoses_icd.csv.gz", usecols=["subject_id", "icd_code", "icd_version"], dtype=str)
px = pd.read_csv(R + "procedures_icd.csv.gz", usecols=["subject_id", "icd_code", "icd_version"], dtype=str)
for d in (dx, px):
    d["c"] = d.icd_code.str.replace(".", "", regex=False).str.upper().str.strip(); d["subject_id"] = d.subject_id.astype(int)
st = dx[((dx.icd_version == "9") & dx.c.isin(["V4581", "V4582"])) |
        ((dx.icd_version == "10") & (dx.c.isin(["Z951", "Z955", "Z9861"])))].subject_id.unique()
pr = px[((px.icd_version == "9") & (px.c.eq("0066") | px.c.str.startswith("360") | px.c.str.startswith("361"))) |
        ((px.icd_version == "10") & px.c.str[:4].isin(["0210", "0211", "0212", "0213", "0270", "0271", "0272", "0273"]))].subject_id.unique()
ctrl_hold = set(qc.subject_id) & set(lab[lab.cad_chd == 0].subject_id)
ctrl_all = set(lab[lab.cad_chd == 0].subject_id)
for name, C in (("holdout controls (QC-passing)", ctrl_hold), ("all cohort controls", ctrl_all)):
    s, p = C & set(st), C & set(pr)
    print(f"{name}: n={len(C)}; status code {len(s)}; procedure code {len(p)}; either {len(s | p)} ({100*len(s|p)/len(C):.1f}%)")
