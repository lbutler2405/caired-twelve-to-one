#!/usr/bin/env python3
"""Reference in-band Lead I power for the stress test's fixed-absolute-noise conditions.
Median variance of the cached (0.5-40 Hz band-passed, 250 Hz, mV) Lead I input over a seeded random
sample of 5,000 QC-passing development patients. Neither the holdout nor the outcome labels are used.
Band-limited variance is preserved by resampling, so this equals the in-band variance at 500 Hz to
within resampling error (checked on 200 raw records below)."""
import sys, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "config"))
import ecg_dataset as ds, ecg_preprocess as ep
sp = pd.read_csv(ROOT / "data/splits/cad_chd_rebuilt/subject_split_assignments_cad_chd_rebuilt.csv")
qc = pd.read_csv(ROOT / "data/metadata/ecg_qc_manifest_rebuilt.csv", usecols=["subject_id", "study_id", "ok"])
dev = sp[sp.split == "trainval"][["subject_id"]].merge(qc[qc.ok], on="subject_id")
assert len(dev) == 127190, len(dev)
s = dev.sample(5000, random_state=20261118).sort_values("subject_id")
v = np.array([np.var(np.load(ds.cache_path(ROOT / "data" / ds.CACHE_SUBDIR, "lead1", sid))) for sid in s.study_id])
# check equivalence with in-band variance at 500 Hz on 200 raw records
import wfdb
rl = pd.read_csv(ROOT / "data/raw/mimic-iv-ecg-diagnostic-electrocardiogram/record_list.csv", usecols=["study_id", "path"]).set_index("study_id").path
rat = []
for sid, vc in zip(s.study_id[:200], v[:200]):
    r = wfdb.rdrecord(str(ROOT / "data/raw/mimic-iv-ecg-diagnostic-electrocardiogram" / rl[sid]))
    x = r.p_signal[:, list(r.sig_name).index("I")]
    rat.append(np.var(ep._bandpass(x[:, None], 500)[:, 0]) / vc)
out = {"n_sample": int(len(s)), "seed": 20261118, "median_inband_var_mv2": float(np.median(v)),
       "iqr": [float(np.percentile(v, 25)), float(np.percentile(v, 75))],
       "ratio_500Hz_vs_cache_median": float(np.median(rat)), "ratio_range": [float(min(rat)), float(max(rat))],
       "sample_sha256": hashlib.sha256(",".join(map(str, s.study_id)).encode()).hexdigest()}
print(json.dumps(out, indent=2))
