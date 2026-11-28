#!/usr/bin/env python3
"""
preprocess.py. Build the waveform cache + QC manifest (terminal / tmux).

Same code path as notebook 05 (both call config/ecg_preprocess.build_cache). This script
exists so the long run can go in tmux and survive a disconnect. It is resumable. Already-processed
recordings are read back from their QC sidecars, not recomputed.

  python preprocess.py                       # full cohort, cores-1 workers
  python preprocess.py --limit 300 --cache-dir /tmp/x --manifest /tmp/x/manifest.csv   # test

Writes  data/cache/preproc_250hz_bp0p5_40_mv/{12lead,lead1,qc}/  and
        data/metadata/ecg_qc_manifest_rebuilt.csv   (one row per cohort recording).
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path


def main():
    root = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parent)).resolve()
    data = Path(os.environ.get("CAIRED_DATA", root / "data")).resolve()
    sys.path.insert(0, str(root / "config"))
    import pandas as pd
    import ecg_preprocess as ep
    from ecg_dataset import CACHE_SUBDIR, MANIFEST_REL

    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--workers", type=int, default=int(os.environ.get("CAIRED_WORKERS", max(1, (os.cpu_count() or 2) - 1))))
    p.add_argument("--limit", type=int, default=None, help="process only a random subset (testing)")
    p.add_argument("--seed", type=int, default=0, help="seed for --limit subset")
    p.add_argument("--cache-dir", default=None, help=f"default {data / CACHE_SUBDIR}")
    p.add_argument("--manifest", default=None, help=f"default {data / MANIFEST_REL}")
    p.add_argument("--cohort-file", default=None,
                   help="CSV with subject_id, study_id to process instead of the index-ECG cohort (S1: "
                        "data/metadata/allecg_trainval_ecgs.csv). Must not contain holdout patients; needs --manifest.")
    a = p.parse_args()
    if a.cohort_file and a.manifest is None:
        p.error("--cohort-file needs an explicit --manifest so the index-ECG manifest is never overwritten")
    if a.limit and (a.cache_dir is None or a.manifest is None):
        p.error("--limit is for testing: give BOTH --cache-dir and --manifest explicitly, "
                "so a partial run can never overwrite the real cache manifest")
    a.cache_dir = a.cache_dir or str(data / CACHE_SUBDIR)
    a.manifest = a.manifest or str(data / MANIFEST_REL)

    raw_ecg = data / "raw/mimic-iv-ecg-diagnostic-electrocardiogram"
    if a.cohort_file:
        coh = pd.read_csv(a.cohort_file, usecols=["subject_id", "study_id"])
        lab = pd.read_csv(data / "metadata/cohort_rebuilt_labels.csv", usecols=["subject_id", "split"])
        bad = set(coh.subject_id) & set(lab.loc[lab.split == "test", "subject_id"])
        if bad:
            sys.exit(f"--cohort-file contains {len(bad)} holdout patients - refusing (holdout non-index ECGs are never used)")
        outside = set(coh.subject_id) - set(lab.loc[lab.split == "trainval", "subject_id"])
        if outside:
            sys.exit(f"--cohort-file contains {len(outside)} patients who are not development (trainval) patients - refusing")
        if Path(a.manifest).resolve() == (data / MANIFEST_REL).resolve():
            sys.exit("--cohort-file must not write to the index-ECG manifest - give a separate --manifest")
        assert coh.study_id.is_unique
    else:
        coh = pd.read_csv(data / "metadata/cohort_rebuilt_labels.csv", usecols=["subject_id", "study_id"])
    rl = pd.read_csv(raw_ecg / "record_list.csv", usecols=["subject_id", "study_id", "path"])
    coh = coh.merge(rl, on=["subject_id", "study_id"], how="left")
    if a.limit:
        coh = coh.sample(n=min(a.limit, len(coh)), random_state=a.seed).reset_index(drop=True)
    t0 = time.time()
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
    log(f"cohort rows {len(coh)} | cache {a.cache_dir} | manifest {a.manifest} | cap {ep.MAX_ABS_MV} mV")
    man = ep.build_cache(coh, raw_ecg, a.cache_dir, workers=a.workers, log=log)
    Path(a.manifest).parent.mkdir(parents=True, exist_ok=True)
    man.to_csv(a.manifest, index=False)
    log(f"done in {(time.time()-t0)/60:.1f} min -> {a.manifest}")
    print("status:", man.status.value_counts().to_dict())
    print("QC reason at current cap:", man.reason.value_counts().to_dict())
    print(f"pass: {int(man.ok.sum())}/{len(man)} ({100*man.ok.mean():.2f}%)")
    bad = man[~man.status.isin(["processed", "cached"])]
    if len(bad):
        print(f"ERROR: {len(bad)} recordings not processed (status {bad.status.value_counts().to_dict()}); "
              "re-run to retry - training will refuse this manifest.", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
