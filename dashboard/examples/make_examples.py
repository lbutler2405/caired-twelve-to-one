"""Build the open example uploads: PTB Diagnostic ECG Database records (ODC-By 1.0), PhysioNet/CinC
Challenge 2017 recordings (ODC-By 1.0) and synthetic files made here. No MIMIC data."""
import shutil, sys
from pathlib import Path
import numpy as np, neurokit2 as nk, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
EX = Path(__file__).resolve().parent / "uploads"
EX.mkdir(exist_ok=True)
ptb = ROOT / "data/external/ptbdb/ptb-diagnostic-ecg-database-1.0.0"
for rec, name in (("patient105/s0303lre", "ptb_healthy_control"), ("patient001/s0014lre", "ptb_myocardial_infarction")):
    d = EX / name; d.mkdir(exist_ok=True)
    for ext in (".hea", ".dat"):
        shutil.copy(ptb / (rec + ext), d / (Path(rec).name + ext))
cinc = ROOT / "data/raw/cinc2017/training2017"
ref = pd.read_csv(cinc / "REFERENCE.csv", header=None, names=["rec", "label"])
for lab, name in (("N", "cinc2017_normal_rhythm.mat"), ("A", "cinc2017_atrial_fibrillation.mat")):
    rec = ref[ref.label == lab].rec.iloc[0]
    shutil.copy(cinc / f"{rec}.mat", EX / name)
# Synthetic Apple Watch style export (512 Hz, microvolts, 30 s) with made-up identifiers, to test anonymisation.
x = nk.ecg_simulate(duration=30, sampling_rate=512, heart_rate=68, noise=0.02, random_state=3) * 800
head = ["Name,Test Person", "Date of Birth,1961-03-14", "Recorded Date,2026-11-20 09:12:40 +0000",
        "Classification,Sinus Rhythm", "Symptoms,", "Software Version,2.0", "Device,Watch7,1",
        "Sample Rate,512 hertz", "", "Lead,Lead I", "Unit,µV", ""]
(EX / "synthetic_watch_export.csv").write_text("\n".join(head + [f"{v:.3f}" for v in x]) + "\n", encoding="utf-8")
(EX / "synthetic_watch_export_reversed.csv").write_text("\n".join(head + [f"{-v:.3f}" for v in x]) + "\n", encoding="utf-8")
print(sorted(p.name for p in EX.iterdir()))
