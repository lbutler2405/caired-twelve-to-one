"""Local check, which needs MIMIC on this machine. The dashboard path, from the raw WFDB files through
upload reading, preprocessing and the fold models, reproduces the stored holdout predictions.
Prints only the size of the largest difference. Nothing patient-level is written or shown."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dashboard"))
import os; os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from caired_dash import ecg_input as ei, model as md

raw = ROOT / "data/raw/mimic-iv-ecg-diagnostic-electrocardiogram"
raw = next(p for p in [raw, *raw.glob("*")] if (p / "record_list.csv").exists())
rl = pd.read_csv(raw / "record_list.csv", usecols=["subject_id", "study_id", "path"])
worst = {}
for w in ("12lead", "lead1"):
    h = [pd.read_csv(ROOT / f"runs/rebuild1/{w}/fold{f}_holdout_predictions.csv") for f in range(5)]
    if w == "12lead":
        pick = h[0].sample(n=25, random_state=7)[["subject_id", "study_id"]].merge(rl, on=["subject_id", "study_id"])
    diffs = []
    for _, row in pick.iterrows():
        base = raw / row.path
        files = {base.name + ext: (base.parent / (base.name + ext)).read_bytes() for ext in (".hea", ".dat")}
        ecg = ei.read_upload(files)
        st, _ = ei.windows(ecg)
        x12, l1, _ = ei.prepare(ecg, st)
        r = md.predict(w, x12 if w == "12lead" else l1, with_gradcam=(len(diffs) < 3))
        ref = [float(hf.loc[hf.study_id == row.study_id, "y_prob"].iloc[0]) for hf in h]
        diffs.append(np.max(np.abs(np.array(r["raw_per_fold"]) - ref)))
    worst[w] = (len(diffs), float(np.max(diffs)))
print({w: f"{n} ECGs, max |difference| in fold probabilities {d:.2e}" for w, (n, d) in worst.items()})
