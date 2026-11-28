"""
ecg_preprocess.py. ECG waveform preprocessing and QC.

One function turns a MIMIC-IV-ECG record into the model
inputs. Every step is explicit, so nothing depends on a cache folder name.

The steps are listed below.
  1. Read the WFDB record (MIMIC-IV-ECG is 500 Hz, 12 leads, 10 s, millivolts, and the
     sampling rate is read from the header, not assumed).
  2. Reorder the leads by name to a canonical order, so Lead I is always channel 0.
     A record missing any of the 12 standard leads is rejected.
  3. Hard QC: reject non-finite values (judged on the raw signal, before filtering).
  4. Band-pass 0.5-40 Hz: 4th-order Butterworth in second-order sections, applied
     forwards and backwards (zero-phase sosfiltfilt), per lead, at the record's
     own sampling rate.
  5. QC on the filtered signal: flat leads (hard reject) and maximum |amplitude|
     (soft: compared with MAX_ABS_MV, see below). Judging amplitude after the 0.5 Hz
     high-pass means baseline wander is not mistaken for an out-of-range artefact.
  6. Resample to 250 Hz (polyphase, with its own anti-alias).
  7. No per-record normalisation by default (ZSCORE = False): the model input stays in mV, so
     ST deviation, Q-wave depth and inter-lead amplitude relationships are preserved.
     z-scoring remains available as an option, and the choice is recorded in the cache's params.json.

Caching and QC decisions.
  * Every recording that passes the hard checks (readable, 12 leads, finite, no flat
    lead) is cached, whatever its amplitude. Its QC metrics are written to a small JSON
    sidecar under <cache>/qc/.
  * The pass/fail decision is made by qc_decision() from those stored metrics and the
    current MAX_ABS_MV. Changing the cap therefore never needs re-processing, and a
    resumed run reports the real metrics for already-cached recordings (never NaN).
  * Training must select recordings through the QC manifest / qc_decision (see
    ecg_dataset.build_index), not through "whatever is in the cache".
  * The cache folder carries params.json (filter, rates, z-score). check_cache_params()
    refuses to add to or read from a cache built with different parameters, so cached
    arrays from two pipelines can never be mixed.

Returns the 12-lead array (2500 x 12, canonical lead order) and the Lead I array
(2500 x 1, = channel 0 of the same array), plus a QC record.
"""
from __future__ import annotations
import json
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly

FS_IN      = 500      # expected native sampling rate (Hz). The actual rate is read per record
FS_OUT     = 250      # target sampling rate (Hz)
SECONDS    = 10
BAND       = (0.5, 40.0)   # band-pass cut-offs (Hz)
FILT_ORDER = 4             # Butterworth design order. Orders 2-4 preserve ST level equally (tested).
                           # 4 gives stronger rejection of baseline
                           # wander (-49 dB at 0.25 Hz) and 60 Hz mains (-31 dB) with no measurable
                           # extra ringing. Zero-phase forward-backward application squares the
                           # magnitude response: effective -3 dB points ~0.56 Hz and ~36 Hz.
# Edge handling: sosfiltfilt's default pads only 27 samples by odd extension, which anchors on the
# edge sample (often 0.1-0.2 mV off the isoelectric line) and leaves transients of up to
# ~0.16-0.36 mV (p95) in the first/last 0.5 s - the size of ST criteria. even (mirror) padding
# of 2 s keeps the level continuous at the edge, and measured p95 error falls to ~0.04-0.06 mV in the
# first 0.5 s (p99 in the first 50 ms still ~0.17-0.19 mV, mostly a level offset, reported as a limitation).
PAD_SECONDS = 2.0
ZSCORE      = False   # per-record per-lead z-score; False = keep millivolts
PAD_TYPE   = 'even'
# QC thresholds (mV)
FLAT_STD_MV   = 1e-4   # a lead with std below this (after filtering) is flat / disconnected
MAX_ABS_MV    = 10.0   # filtered max |amplitude| above this = non-physiological
                       # (on inspection, all recordings >10 mV were gross artefact; 4-6 mV were genuine)
# MIMIC-IV-ECG native order (aVF comes before aVL). Kept as-is so channel indices are stable.
EXPECT_LEADS  = ['I','II','III','aVR','aVF','aVL','V1','V2','V3','V4','V5','V6']

QC_SCHEMA = 1   # bump if the sidecar fields change


def cache_params(zscore=ZSCORE) -> dict:
    """Everything that determines the cached arrays. Stored as <cache>/params.json."""
    return {"fs_out": FS_OUT, "seconds": SECONDS, "band": list(BAND), "filt_order": FILT_ORDER,
            "filter": "butter_sos+sosfiltfilt", "pad_seconds": PAD_SECONDS, "pad_type": PAD_TYPE, "resample": "resample_poly", "zscore": bool(zscore),
            "lead_order": EXPECT_LEADS, "flat_std_mv": FLAT_STD_MV, "qc_schema": QC_SCHEMA}


def cache_params_sha(zscore=ZSCORE) -> str:
    """Short hash of cache_params(), stored in every manifest row to tie manifest to cache."""
    import hashlib
    return hashlib.sha256(json.dumps(cache_params(zscore), sort_keys=True).encode()).hexdigest()[:16]


def check_cache_params(cache_dir, zscore=ZSCORE, create=False) -> dict:
    """Ensure cache_dir was built with the current parameters.

    If params.json is absent: write it when create=True, else raise. If present and it
    differs from the current parameters: raise (never mix pipelines in one folder).
    """
    from pathlib import Path
    cache = Path(cache_dir); f = cache / "params.json"
    want = cache_params(zscore)
    if f.exists():
        have = json.loads(f.read_text())
        if have != want:
            diff = {k: (have.get(k), want.get(k)) for k in set(have) | set(want) if have.get(k) != want.get(k)}
            raise RuntimeError(f"cache {cache} was built with different parameters {diff}; "
                               "use a new cache folder rather than mixing pipelines.")
        return have
    if not create:
        raise FileNotFoundError(f"{f} not found - cache not initialised (run notebook 05 / preprocess.py)")
    cache.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(want, indent=2))
    return want


def qc_decision(n_nonfinite, n_flat_leads, max_abs_mv, max_abs_cap=None):
    """Pass/fail from stored QC metrics. Pure function: the single place QC is decided."""
    cap = MAX_ABS_MV if max_abs_cap is None else max_abs_cap
    if n_nonfinite is not None and np.isfinite(n_nonfinite) and n_nonfinite > 0:
        return False, 'nonfinite'
    if n_flat_leads is not None and np.isfinite(n_flat_leads) and n_flat_leads > 0:
        return False, 'flat_lead'
    if max_abs_mv is None or not np.isfinite(max_abs_mv) or max_abs_mv > cap:
        return False, 'amplitude'
    return True, 'ok'


def _bandpass(x, fs, band=BAND, order=FILT_ORDER):
    # Second-order sections: the (b, a) form loses precision at a 0.5 Hz cut-off for order 4.
    sos = butter(order, [band[0]/(fs/2), band[1]/(fs/2)], btype='band', output='sos')
    padlen = min(int(round(PAD_SECONDS * fs)), x.shape[0] - 1)
    return sosfiltfilt(sos, x, axis=0, padtype=PAD_TYPE, padlen=padlen)


def _reorder(sig, lead_names):
    """Return sig with columns in EXPECT_LEADS order (assumes all present)."""
    idx = [lead_names.index(l) for l in EXPECT_LEADS]
    return sig[:, idx]


def qc_metrics_filtered(xf):
    """Flat-lead count and max |amplitude| on the band-passed (samples x 12) signal."""
    stds = np.nanstd(xf, axis=0)
    finite = xf[np.isfinite(xf)]
    return {'n_flat_leads': int((stds < FLAT_STD_MV).sum()),
            'max_abs_mv': float(np.max(np.abs(finite))) if finite.size else float('nan')}


def _finish(xf, fs_in, zscore=ZSCORE):
    """Resample a filtered signal to 250 Hz, fix length to 10 s, optionally z-score (default: mV)."""
    x = resample_poly(xf, FS_OUT, int(round(fs_in)), axis=0)
    n = FS_OUT * SECONDS
    x = x[:n] if x.shape[0] >= n else np.pad(x, ((0, n - x.shape[0]), (0, 0)))
    if zscore:
        mu = x.mean(0, keepdims=True); sd = x.std(0, keepdims=True)
        x = (x - mu) / np.where(sd < 1e-8, 1.0, sd)
    return x.astype(np.float32)


def preprocess_signal(sig12, fs_in, zscore=ZSCORE):
    """Convenience (no QC): band-pass -> resample to 250 Hz -> optional z-score.

    sig12 is raw (samples x 12) in canonical lead order, mV, sampled at fs_in Hz.
    """
    xf = _bandpass(np.asarray(sig12, dtype=np.float64), fs=fs_in)
    return _finish(xf, fs_in, zscore=zscore)


def preprocess_record(path, zscore=ZSCORE):
    """Full pipeline for one WFDB record path (without extension).

    Returns a dict with: ok/reason (decision at the current cap), cacheable (passed the
    hard checks, so arrays are produced), the QC metrics, and if cacheable x12 (2500x12)
    and lead1 (2500x1). Reading/parse failures are caught as ok=False.
    """
    import wfdb
    out = {'path': str(path), 'cacheable': False}
    try:
        rec = wfdb.rdrecord(str(path))
    except Exception as e:                      # corrupt / missing file
        out.update(ok=False, reason='read_error', error=str(e)[:200]); return out
    leads = list(rec.sig_name)
    out.update(lead_names=leads, fs=float(rec.fs))
    missing = [l for l in EXPECT_LEADS if l not in leads]
    if missing:
        out.update(ok=False, reason='lead_missing', missing=missing)
        return out
    n_expect = int(round(rec.fs * SECONDS))
    if rec.p_signal.shape[0] != n_expect:        # never pad/truncate silently
        out.update(ok=False, reason='wrong_length', n_samples=int(rec.p_signal.shape[0]))
        return out
    sig12 = _reorder(rec.p_signal, leads)        # canonical order; Lead I is column 0
    finite_raw = sig12[np.isfinite(sig12)]
    out['max_abs_raw'] = float(np.max(np.abs(finite_raw))) if finite_raw.size else float('nan')
    out['n_nonfinite'] = int((~np.isfinite(sig12)).sum())
    if out['n_nonfinite'] > 0:                   # hard reject, on the raw signal
        out.update(ok=False, reason='nonfinite')
        return out
    xf = _bandpass(sig12.astype(np.float64), fs=rec.fs)
    out.update(qc_metrics_filtered(xf))
    if out['n_flat_leads'] > 0:                  # hard reject
        out.update(ok=False, reason='flat_lead')
        return out
    ok, reason = qc_decision(0, 0, out['max_abs_mv'])
    out.update(ok=ok, reason=reason, cacheable=True)
    x12 = _finish(xf, rec.fs, zscore=zscore)
    out['x12'] = x12
    out['lead1'] = x12[:, [0]]
    return out


# ---------------------------------------------------------------- cache layout
def _paths(cache, study_id):
    shard = str(study_id)[:2]
    return (cache / "12lead" / shard / f"{study_id}.npy",
            cache / "lead1" / shard / f"{study_id}.npy",
            cache / "qc" / shard / f"{study_id}.json")


_METRIC_KEYS = ('n_nonfinite', 'n_flat_leads', 'max_abs_mv', 'max_abs_raw', 'fs')


def _array_ok(p, n_ch):
    """Cheap integrity check of a cached .npy: header readable, right shape, full size on disk."""
    try:
        a = np.load(p, mmap_mode='r')
        return a.shape == (FS_OUT * SECONDS, n_ch) and a.dtype == np.float32
    except Exception:
        return False


def process_one(task):
    """Picklable worker for parallel caching.

    task = (raw_ecg_dir, record_path, study_id, cache_dir, zscore).
    Returns a dict: study_id, status ('processed' | 'cached' | 'missing' | 'error'),
    hard_reason, cacheable, and the QC metrics. The pass/fail at a given cap is not
    decided here. Build the manifest with qc_decision() so the cap can change freely.
    Never raises, so one bad file cannot kill the pool. Limits BLAS threads per worker.
    """
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    from pathlib import Path
    raw_ecg_dir, record_path, study_id, cache_dir, zscore = task
    raw = Path(raw_ecg_dir); cache = Path(cache_dir)
    p12, p1, pq = _paths(cache, study_id)
    base = {'study_id': study_id, **{k: float('nan') for k in _METRIC_KEYS}}
    try:
        if pq.exists():                          # already processed: reuse stored metrics
            try:
                q = json.loads(pq.read_text())
                valid = q.get('qc_schema') == QC_SCHEMA and 'hard_reason' in q
            except Exception:                    # corrupt sidecar: redo the recording
                valid = False
            if valid and (not q.get('cacheable') or (_array_ok(p12, 12) and _array_ok(p1, 1))):
                return {**base, **{k: (float('nan') if q.get(k) is None else q[k]) for k in _METRIC_KEYS},
                        'status': 'cached', 'hard_reason': q['hard_reason'],
                        'cacheable': bool(q['cacheable'])}
            # stale/corrupt sidecar, or an array missing/truncated: redo from the raw file
        if not isinstance(record_path, str) or not (raw / (record_path + ".hea")).exists():
            return {**base, 'status': 'missing', 'hard_reason': 'missing', 'cacheable': False}
        r = preprocess_record(raw / record_path, zscore=zscore)
        if r['reason'] == 'read_error':          # don't persist: may be transient
            return {**base, 'status': 'error', 'hard_reason': 'read_error', 'cacheable': False}
        hard = 'ok' if r['cacheable'] else r['reason']
        if r['cacheable']:
            p12.parent.mkdir(parents=True, exist_ok=True); p1.parent.mkdir(parents=True, exist_ok=True)
            np.save(p12, r['x12']); np.save(p1, r['lead1'])
        metrics = {k: r.get(k, float('nan')) for k in _METRIC_KEYS}
        pq.parent.mkdir(parents=True, exist_ok=True)
        tmp = pq.with_suffix('.tmp')             # sidecar written last and atomically
        tmp.write_text(json.dumps({'study_id': int(study_id), 'hard_reason': hard,
                                   'cacheable': bool(r['cacheable']), 'qc_schema': QC_SCHEMA,
                                   **{k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                                      for k, v in metrics.items()}}))
        os.replace(tmp, pq)
        return {**base, **metrics, 'status': 'processed', 'hard_reason': hard,
                'cacheable': bool(r['cacheable'])}
    except Exception as e:
        return {**base, 'status': 'error', 'hard_reason': 'error:' + str(e)[:80], 'cacheable': False}


def apply_qc(manifest, max_abs_cap=None):
    """Add ok/reason columns to a manifest DataFrame from its stored metrics."""
    m = manifest.copy()
    dec = []
    for r in m.itertuples(index=False):
        if not isinstance(r.hard_reason, str):   # row with no processing record
            dec.append((False, 'no_qc_record'))
        elif r.hard_reason != 'ok':
            dec.append((False, r.hard_reason))
        else:
            dec.append(qc_decision(0, 0, r.max_abs_mv, max_abs_cap))
    m['ok'] = [d[0] for d in dec]; m['reason'] = [d[1] for d in dec]
    m['max_abs_cap_mv'] = MAX_ABS_MV if max_abs_cap is None else max_abs_cap
    return m


def build_cache(coh, raw_ecg_dir, cache_dir, workers=1, zscore=ZSCORE, progress_every=20000, log=print):
    """Preprocess every row of coh (needs subject_id, study_id, path) into cache_dir.

    Resumable. Returns the QC manifest (one row per cohort recording) with ok/reason at
    the current MAX_ABS_MV.
    """
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    check_cache_params(cache_dir, zscore=zscore, create=True)
    tasks = [(str(raw_ecg_dir), r.path, r.study_id, str(cache_dir), zscore)
             for r in coh.itertuples(index=False)]
    log(f'processing {len(tasks)} recordings with {workers} worker(s)...')
    def serial():
        out = []
        for i, t in enumerate(tasks):
            out.append(process_one(t))
            if (i + 1) % progress_every == 0:
                log(f'  {i+1}/{len(tasks)} done')
        return out

    if workers > 1:
        try:
            recs = []
            ctx = mp.get_context('fork')
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                for i, rec in enumerate(ex.map(process_one, tasks, chunksize=32)):
                    recs.append(rec)
                    if (i + 1) % progress_every == 0:
                        log(f'  {i+1}/{len(tasks)} done')
        except Exception as e:                   # resumable, so a serial pass just finishes the job
            log(f'parallel pool failed ({e!r}); continuing serially')
            recs = serial()
    else:
        recs = serial()
    man = pd.DataFrame(recs)
    for k in _METRIC_KEYS:
        man[k] = pd.to_numeric(man[k], errors='coerce')
    man = coh[['subject_id', 'study_id']].merge(man, on='study_id', how='left')
    man['cache_params_sha'] = cache_params_sha(zscore)   # ties the manifest to the cache it describes
    return apply_qc(man)
