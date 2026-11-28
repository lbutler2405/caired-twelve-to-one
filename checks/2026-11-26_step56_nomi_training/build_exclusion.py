"""Exclusion lists for the MI-free training runs. Development (trainval) patients only. The holdout is predicted in full.
  runs/nomi1/exclude_dev_any_mi.csv   development patients with any acute or previous MI code (config/posthoc.ANY_MI)
  runs/sizectl1/exclude_dev_random.csv the same number of development cases drawn at random regardless of MI status
                                       (seed 20261126), the size-matched control
Patient-level lists stay local. Aggregates go to exclusion_summary.json in this folder."""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "config"))
import posthoc as phc
c = pd.read_csv(ROOT / "data/metadata/cohort_rebuilt_labels.csv", usecols=["subject_id", "split", "cad_chd"])
sp = pd.read_csv(ROOT / "data/splits/cad_chd_rebuilt/subject_split_assignments_cad_chd_rebuilt.csv")
m = c.merge(sp[["subject_id", "split"]].rename(columns={"split": "split_file"}), on="subject_id", how="outer", indicator=True)
split_check = {"labels_only": int((m._merge == "left_only").sum()), "splits_only": int((m._merge == "right_only").sum()),
               "split_mismatch": int((m.split != m.split_file).sum())}
assert split_check == {"labels_only": 0, "splits_only": 0, "split_mismatch": 0}, split_check
f = phc.mi_flags(ROOT / "data/raw/mimic-iv-3.1/hosp", c.subject_id.tolist())
c = c.merge(f.reset_index(), on="subject_id")
assert not (c.any_mi & (c.cad_chd == 0)).any(), "MI code in a control - definition broken"
dev = c[c.split == "trainval"]
ex_mi = dev.loc[dev.any_mi, ["subject_id"]].sort_values("subject_id")
rng = np.random.default_rng(20261126)
dev_cases = dev[dev.cad_chd == 1].subject_id.sort_values().to_numpy()
ex_rand = pd.DataFrame({"subject_id": np.sort(rng.choice(dev_cases, size=len(ex_mi), replace=False))})
S = {"split_check": split_check, "cohort": len(c), "dev_patients": len(dev), "dev_cases": int(dev.cad_chd.sum())}
for name, df in (("nomi1/exclude_dev_any_mi.csv", ex_mi), ("sizectl1/exclude_dev_random.csv", ex_rand)):
    p = ROOT / "runs" / name; p.parent.mkdir(parents=True, exist_ok=True); df.to_csv(p, index=False)
    sel = dev[dev.subject_id.isin(set(df.subject_id))]
    S[name] = {"n": len(df), "all_cases": bool((sel.cad_chd == 1).all()), "with_any_mi": int(sel.any_mi.sum()),
               "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
S["holdout_any_mi_cases"] = int(c[(c.split == "test") & c.any_mi].shape[0])
(Path(__file__).parent / "exclusion_summary.json").write_text(json.dumps(S, indent=1))
print(json.dumps(S, indent=1))
