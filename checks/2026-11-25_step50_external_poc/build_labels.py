"""
build_labels.py. Stage 1 of the external proof of concept. Subject/record selection and outcome groups for PTB and
Chongqing, from header and CSV fields only (no model loaded, no prediction exists).
Patient-level tables go to runs/rebuild1/analyses/external_poc/ (local only). Aggregate counts and SHA256 hashes go to
this folder (labels_summary.json). Re-running must reproduce the same hashes.
"""
import hashlib, json, re
from datetime import datetime
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PTB = ROOT / "data/external/ptbdb/ptb-diagnostic-ecg-database-1.0.0"
CQ = ROOT / "data/external/chongqing"
OUT = ROOT / "runs/rebuild1/analyses/external_poc"; OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- PTB
OTHER_CARDIAC = re.compile(r"^(cardiomyopathy|bundle branch block|dysrhythmia|hypertrophy|valvular heart disease|myocarditis|"
                           r"heart failure.*|palpitation)$", re.I)
CORONARY_TEXT = re.compile(r"coronar|ptca|acvb|stent|angina|infarct", re.I)
NO_STENOSIS = re.compile(r"^(no stenoses?|n/a|unknown|)$", re.I)


def field(h, name):
    m = re.search(r"^# " + re.escape(name) + r":(.*)$", h, re.M)
    return m.group(1).strip() if m else ""


rows = []
for r in open(PTB / "RECORDS").read().split():
    h = (PTB / f"{r}.hea").read_text(errors="replace")
    d = field(h, "ECG date")
    try:
        dt = datetime.strptime(d, "%d/%m/%Y")
    except ValueError:
        dt = pd.NaT
    age = field(h, "age"); sex = field(h, "sex").lower()
    rows.append({"record": r, "subject": r.split("/")[0], "ecg_date": dt, "n_samples": int(h.split("\n")[0].split()[3]),
                 "age": float(age) if age.replace(".", "").isdigit() else float("nan"),
                 "male": 1.0 if sex == "male" else (0.0 if sex == "female" else float("nan")),
                 "reason": field(h, "Reason for admission"), "former": field(h, "Former infarction (localization)"),
                 "acute": field(h, "Acute infarction (localization)"), "vessels": field(h, "Number of coronary vessels involved"),
                 "additional": field(h, "Additional diagnoses"),
                 "sten": [field(h, f"Left coronary artery stenoses (RIVA)"), field(h, "Left coronary artery stenoses (RCX)"),
                          field(h, "Right coronary artery stenoses (RCA)")]})
P = pd.DataFrame(rows)
P["date_key"] = P.ecg_date.fillna(pd.Timestamp("2100-01-01"))
P = P.sort_values(["subject", "date_key", "record"]).groupby("subject", as_index=False).first()   # earliest record
reason = P.reason.str.strip()
mi = reason.str.lower().eq("myocardial infarction")
healthy = reason.str.lower().eq("healthy control")
other = reason.apply(lambda s: bool(OTHER_CARDIAC.match(s)))
former_ok = P.former.str.lower().isin(["no", "unknown"])
vessels_ok = ~P.vessels.str.strip().isin(["1", "2", "3"])
sten_ok = P.sten.apply(lambda v: all(NO_STENOSIS.match(x.strip()) for x in v))
text_ok = ~P.additional.apply(lambda s: bool(CORONARY_TEXT.search(s)))
comparator = other & former_ok & vessels_ok & sten_ok & text_ok
P["group"] = "excluded"
P.loc[mi, "group"] = "MI"; P.loc[healthy, "group"] = "healthy"; P.loc[comparator, "group"] = "other_cardiac_no_known_cad"
P.loc[other & ~comparator, "group"] = "other_cardiac_with_coronary"
P.loc[reason.str.lower().eq("n/a"), "group"] = "no_summary"
P["strict_zero_vessels"] = comparator & P.vessels.str.strip().eq("0")
P["mi_former_only"] = mi & P.acute.str.lower().isin(["no"])
ptb = P.drop(columns=["sten", "date_key"])
ptb.to_csv(OUT / "labels_ptb.csv", index=False)

# ---------------------------------------------------------------- Chongqing
C = pd.read_csv(CQ / "CSV/train.csv")
VES = ["LM", "PLAD", "MLAD", "DLAD", "DB", "PLCX", "MLCX", "DLCX", "OM", "PRCA", "MRCA", "DRCA"]
ACUTE = ["STEMI", "NSTEMI", "AMI", "OMI", "UA"]; STABLE = ["CTO", "PCI", "Prior_PCI"]
C["rec_num"] = C.ecg_row_record.str.replace(".dat", "", regex=False).astype(int)
C["any_acute"] = C[ACUTE].sum(1) > 0
C["any_stable"] = C[STABLE].sum(1) > 0
C["any_label"] = C.any_acute | C.any_stable
C["any_vessel"] = (C[VES] > 0).sum(1) > 0
g = C.groupby("Patient_id")
pt = pd.DataFrame({
    "any_acute": g.any_acute.max(), "any_stable": g.any_stable.max(), "any_label": g.any_label.max(),
    "any_vessel": g.any_vessel.max(), "any_stemi": g.STEMI.max() > 0,
    "ua_only": g.apply(lambda d: bool((d.UA > 0).any() and not (d[["STEMI", "NSTEMI", "AMI", "OMI"] + STABLE].sum(1) > 0).any())),
    "paced_any": g.Paced.max() > 0, "vfvt_any": g.VF_VT.max() > 0, "n_ecg": g.size()})
pt["control"] = ~pt.any_label & ~pt.any_vessel
pt["primary_case"] = pt.any_stable & ~pt.any_acute
pt["full_case"] = pt.any_label
pt["full_nostemi_case"] = pt.any_label & ~pt.any_stemi
pt["ua_only_case"] = pt.ua_only
earliest = C.sort_values(["Patient_id", "Time_Interval", "rec_num"], ascending=[True, False, True]).groupby("Patient_id").first()
closest = C.sort_values(["Patient_id", "Time_Interval", "rec_num"], ascending=[True, True, True]).groupby("Patient_id").first()
pt["ecg_earliest"] = earliest.ecg_row_record; pt["ecg_closest"] = closest.ecg_row_record
pt["age"] = earliest.age; pt["male"] = earliest.gender.astype(float)        # 1 = male (descriptor 40.3% female)
pt["paced_vfvt_selected"] = (earliest.Paced > 0) | (earliest.VF_VT > 0)
pt = pt.reset_index()
pt.to_csv(OUT / "labels_chongqing.csv", index=False)

# reconciliation at ECG level against descriptor Table 3 (whole dataset, 19,955 ECGs)
T3 = {"AMI": 15.51, "STEMI": 8.45, "NSTEMI": 7.13, "UA": 33.94, "CTO": 5.44, "PCI": 24.74, "Prior_PCI": 7.27, "ACS": 49.00}
ecg_pct = {k: 100 * C[k].gt(0).mean() for k in T3 if k != "ACS"}
ecg_pct["ACS"] = 100 * (C[["STEMI", "NSTEMI", "UA"]].sum(1) > 0).mean()
recon = {k: {"train_pct": round(ecg_pct[k], 2), "table3_pct": T3[k], "diff": round(ecg_pct[k] - T3[k], 2)} for k in T3}
recon_ok = all(abs(v["diff"]) <= 3 for v in recon.values())

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
S = {"built": datetime.now().isoformat(timespec="seconds"), "code_sha256": sha(__file__),
     "labels_ptb_sha256": sha(OUT / "labels_ptb.csv"), "labels_chongqing_sha256": sha(OUT / "labels_chongqing.csv"),
     "ptb": {"subjects": int(len(ptb)), "groups": ptb.group.value_counts().to_dict(),
             "strict_zero_vessels_in_comparator": int(ptb.strict_zero_vessels.sum()), "mi_former_only": int(ptb.mi_former_only.sum()),
             "comparator_by_reason": ptb[ptb.group == "other_cardiac_no_known_cad"].reason.value_counts().to_dict(),
             "median_age_by_group": ptb.groupby("group").age.median().round(1).to_dict(),
             "missing_age": int(ptb.age.isna().sum()), "missing_sex": int(ptb.male.isna().sum()),
             "records_shorter_than_11s": int((ptb.n_samples < 11000).sum())},
     "chongqing": {"ecgs": int(len(C)), "patients": int(len(pt)), "multi_ecg_patients": int((pt.n_ecg > 1).sum()),
                   "controls": int(pt.control.sum()), "primary_cases": int(pt.primary_case.sum()),
                   "full_cases": int(pt.full_case.sum()), "full_nostemi_cases": int(pt.full_nostemi_case.sum()),
                   "ua_only_cases": int(pt.ua_only_case.sum()), "neither_label_nor_control": int((~pt.any_label & ~pt.control).sum()),
                   "paced_or_vfvt_on_selected_ecg": int(pt.paced_vfvt_selected.sum()),
                   "male_share": round(float(pt.male.mean()), 3), "median_age": float(pt.age.median()),
                   "reconciliation_ecg_level": recon, "reconciliation_ok": recon_ok}}
(HERE / "labels_summary.json").write_text(json.dumps(S, indent=2, default=str))
print(json.dumps(S, indent=2, default=str))
assert recon_ok, "Chongqing labels not reconciled with descriptor Table 3 - stop (PTB as internal sanity check only)"
assert 0.55 <= S["chongqing"]["male_share"] <= 0.65, "Chongqing sex coding check failed - stop"
