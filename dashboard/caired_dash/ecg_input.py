"""Reading, anonymising and preparing an uploaded ECG.

Everything happens in memory. An upload is reduced to the signal, its sampling rate, the lead
names and, if given, age in whole years and sex. Every other field (name, date of birth,
recording date and time, device and free-text fields) is dropped as soon as the file is read,
and the list of what was dropped is kept only so the report can say so. WFDB files have to be
read from disk, so they go to a private temporary folder (in RAM where available) that is
deleted before the function returns.
"""
from __future__ import annotations

import io
import os
import re
import shutil
import tempfile
import unicodedata
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import pp            # the project's own preprocessing (same filter, QC and resampling as training)

LEADS = pp.EXPECT_LEADS                 # canonical order, Lead I is channel 0
FS = pp.FS_OUT                          # 250 Hz model input
N = pp.FS_OUT * pp.SECONDS              # 2,500 samples
MAX_BYTES = 25 * 1024 * 1024
MAX_FILES = 20
MAX_SECONDS = 600                       # recordings longer than 10 minutes are refused
FS_RANGE = (100, 2000)                  # accepted sampling rates (Hz)
TMP_DIR = os.environ.get("CAIRED_TMP") or ("/dev/shm" if os.path.isdir("/dev/shm") else None)
_ALIASES = {"i": "I", "ii": "II", "iii": "III", "avr": "aVR", "avl": "aVL", "avf": "aVF",
            **{f"v{k}": f"V{k}" for k in range(1, 7)}}


class InputError(ValueError):
    """A problem with the upload that the user can fix (shown as is)."""


@dataclass
class ECG:
    signal: np.ndarray                  # samples x leads, millivolts
    fs: float
    leads: list
    source: str                         # short description of the format
    device_like: bool                   # single-lead recording from a handheld or watch
    age: int | None = None
    sex: str | None = None              # "M" or "F"
    removed: list = field(default_factory=list)
    notes: list = field(default_factory=list)


def _lead_name(s):
    """Map common spellings (Lead_I, I (mV), DII, MLI, AVL, v1) to the standard lead names."""
    raw = str(s).strip().strip('"')
    k = re.sub(r"\(.*?\)|\[.*?\]", "", raw).lower()
    k = re.sub(r"^(lead|ecg|dl|d)(?=[ _-]*(i{1,3}|avr|avl|avf|v[1-6])$)", "", k.replace(" ", ""))
    k = re.sub(r"[\s_\-]", "", k)
    k = {"mli": "i", "mlii": "ii", "mliii": "iii"}.get(k, k)
    return _ALIASES.get(k, raw)


def _parse_age(v):
    try:
        a = int(round(float(str(v).strip())))
    except (ValueError, OverflowError):
        return None
    return a if 0 < a < 120 else None


def _parse_sex(v):
    s = str(v).strip().lower()
    if s in ("m", "male", "man"):
        return "M"
    if s in ("f", "female", "woman"):
        return "F"
    return None


def _check_fs(fs, where):
    if fs is None or not np.isfinite(fs) or not FS_RANGE[0] <= fs <= FS_RANGE[1]:
        raise InputError(f"The sampling rate {where} ({fs if fs is not None else 'missing'}) is outside "
                         f"{FS_RANGE[0]} to {FS_RANGE[1]} Hz.")
    return float(fs)


def _units_scale(units):
    """Scale to millivolts for a stated unit, or None when no unit is given."""
    if units in (None, ""):
        return None
    u = unicodedata.normalize("NFKC", str(units)).strip().lower().replace("μ", "u").replace("µ", "u")
    if u in ("mv", "millivolt", "millivolts"):
        return 1.0
    if u in ("uv", "microvolt", "microvolts"):
        return 1e-3
    if u in ("v", "volt", "volts"):
        return 1e3
    raise InputError(f"Unknown units '{units}'. Use millivolts or microvolts.")


# ------------------------------------------------------------------ formats
def _read_wfdb(files):
    """files: {name: bytes}. Returns ECG. Header comments are scanned for age and sex only."""
    import wfdb
    heas = [n for n in files if n.lower().endswith(".hea")]
    if len(heas) != 1:
        raise InputError("A WFDB upload needs exactly one .hea header and its signal file(s).")
    base = Path(heas[0]).stem
    tmp = tempfile.mkdtemp(prefix="caired_", dir=TMP_DIR)
    try:
        os.chmod(tmp, 0o700)
        for n, b in files.items():
            p = Path(Path(n).name)
            (Path(tmp) / (p.stem + p.suffix.lower())).write_bytes(b)
        hdr = wfdb.rdheader(str(Path(tmp) / base))
        # Read only the channels whose signal file was uploaded (PTB keeps its Frank leads in .xyz).
        chans = [i for i, f in enumerate(hdr.file_name) if (Path(tmp) / f).exists()]
        if not chans:
            raise InputError("The signal file named in the .hea header was not uploaded.")
        if hdr.sig_len and hdr.sig_len > MAX_SECONDS * hdr.fs:
            raise InputError(f"The recording is longer than {MAX_SECONDS // 60} minutes.")
        rec = wfdb.rdrecord(str(Path(tmp) / base), channels=chans)
    except InputError:
        raise
    except Exception as e:
        raise InputError(f"The WFDB record could not be read ({type(e).__name__}).") from None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    age = sex = None
    removed = []
    for c in rec.comments or []:
        hits = re.findall(r"<?\s*\b(age|sex|gender)\s*>?\s*[:=]\s*([A-Za-z0-9.]+)", c, re.I)
        for key, val in hits:
            if key.lower() == "age":
                age = _parse_age(val)
            else:
                sex = _parse_sex(val)
        if not hits or re.sub(r"<?\s*\b(age|sex|gender)\s*>?\s*[:=]\s*[A-Za-z0-9.]+", "", c, flags=re.I).strip(" ,;"):
            removed.append("header comments other than age and sex")
    if rec.base_date is not None or rec.base_time is not None:
        removed.append("recording date and time")
    sig = rec.p_signal
    if sig is None:
        raise InputError("The WFDB record has no physical signal.")
    scale = np.array([(_units_scale(u) if str(u).strip() else 1.0) for u in (rec.units or ["mV"] * sig.shape[1])])
    leads = [_lead_name(s) for s in rec.sig_name]
    fs = _check_fs(float(rec.fs), "in the header")
    return ECG(sig * scale, fs, leads, "WFDB record", len(leads) == 1, age, sex, sorted(set(removed)))


def _read_cinc_mat(b, fs=None):
    """PhysioNet/CinC Challenge 2017 handheld format: 'val' in units of 1/1000 mV at 300 Hz."""
    from scipy.io import loadmat
    try:
        val = np.asarray(loadmat(io.BytesIO(b))["val"], float)
    except Exception:
        raise InputError("The .mat file has no 'val' array (PhysioNet/CinC 2017 format expected).") from None
    if val.ndim != 2 or 1 not in val.shape:
        raise InputError("The .mat file should hold a single lead.")
    fs = _check_fs(fs or 300.0, "given")
    return ECG(val.reshape(-1, 1) / 1000.0, fs, ["I"], f"PhysioNet/CinC 2017 handheld (.mat, {fs:g} Hz)", True,
               notes=["Gain of 1,000 per mV assumed, as documented for the Challenge data."
                      + ("" if fs != 300 else " Sampling rate 300 Hz assumed.")])


def _decode(b):
    if b[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return b.decode("utf-16")
    return b.decode("utf-8-sig", errors="replace")


def _num(s):
    """Parse a number written with a decimal point or a decimal comma. None if not a number."""
    s = s.strip().strip('"').strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        try:
            return float(s.replace(",", "."))
        except ValueError:
            return None


def _apple_csv(text):
    """Apple Watch ECG export, recognised by its structure: key,value lines with a sample-rate line
    (any language, '<number> Hz/hertz'), then one numeric sample per line."""
    head = text[:8192].splitlines()
    meta, start, fs = {}, None, None
    for i, ln in enumerate(head[:40]):
        m = re.match(r'\s*"?([^",]+?)"?\s*,\s*(.*)$', ln)
        first = ln.strip().strip('"')
        if _num(first) is not None and "," not in first.replace('","', ""):
            start = i
            break
        if m and _num(m.group(1)) is None:
            key, val = m.group(1).strip(), m.group(2).strip().strip('"')
            meta[key.lower()] = val
            hz = re.match(r"([\d.,]+)\s*(hz|hertz)\b", val, re.I)
            if hz:
                fs = _num(hz.group(1))
    if start is None or fs is None:
        return None
    # Count lines from the start without building one string per line for the whole file.
    body = text.split("\n", start)[-1] if start else text
    vals = []
    for ln in io.StringIO(body):
        v = _num(ln.split(",")[0] if ln.count(",") == 1 and not ln.strip().startswith('"') else ln)
        if v is not None:
            vals.append(v)
        if len(vals) > MAX_SECONDS * fs:
            raise InputError(f"The recording is longer than {MAX_SECONDS // 60} minutes.")
    vals = np.asarray(vals, float)
    if vals.size == 0:
        raise InputError("No samples were found after the header of the watch export.")
    unit = next((v for k, v in meta.items() if v and re.search(r"[µμu]v|mv|volt", unicodedata.normalize("NFKC", v), re.I)), "µV")
    scale = _units_scale(re.search(r"[µμu]v|mv", unicodedata.normalize("NFKC", unit), re.I).group(0)
                         if re.search(r"[µμu]v|mv", unicodedata.normalize("NFKC", unit), re.I) else "uV")
    age = None
    dates = [v for v in meta.values() if re.match(r"\d{4}-\d{2}-\d{2}", v)]
    if len(dates) >= 2:
        import pandas as pd
        d0, d1 = pd.to_datetime(dates[0][:10], errors="coerce"), pd.to_datetime(dates[1][:10], errors="coerce")
        if not (pd.isna(d0) or pd.isna(d1)) and d1 > d0:
            age = int((d1 - d0).days // 365.25)
    notes = ["Age was worked out from the date of birth and recording date, then both were discarded."] if age else []
    removed = ["all header fields (name, dates of birth and recording, classification, symptoms, device, software)"]
    fs = _check_fs(fs, "in the export")
    return ECG(vals.reshape(-1, 1) * scale, fs, ["I"], f"Apple Watch export ({fs:g} Hz)", True, age, None, removed, notes)


def _read_csv(b, fs=None, units=None):
    import csv
    import pandas as pd
    text = _decode(b)
    apple = _apple_csv(text)
    if apple is not None:
        return apple
    head = [ln for ln in text[:8192].splitlines() if ln.strip()]
    if not head:
        raise InputError("The CSV file is empty.")
    try:
        sep = csv.Sniffer().sniff("\n".join(head[:5]), delimiters=",;\t ").delimiter
    except csv.Error:
        sep = ","
    decimal = "," if sep in (";", "\t") and re.search(r"\d,\d", "\n".join(head[1:5])) else "."
    first = [p.strip().strip('"') for p in head[0].split(sep) if p.strip()]
    has_header = any(_num(p) is None for p in first)
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, decimal=decimal, header=0 if has_header else None,
                         skip_blank_lines=True, nrows=int(MAX_SECONDS * FS_RANGE[1]) + 1, engine="c" if sep != " " else "python")
    except Exception as e:
        raise InputError(f"The CSV file could not be read ({type(e).__name__}).") from None
    df.columns = [str(c).strip() for c in df.columns]
    notes = []
    tcol = [c for c in df.columns if re.sub(r"\s*\(.*\)", "", c).strip().lower() in ("t", "time", "time_s", "time_ms", "seconds", "ms")]
    if tcol:
        t = pd.to_numeric(df[tcol[0]], errors="coerce").to_numpy(float)
        dt = np.nanmedian(np.diff(t))
        if fs is None and np.isfinite(dt) and dt > 0:
            fs = 1.0 / dt
            if fs < 1 or "ms" in tcol[0].lower():          # time column in milliseconds
                fs *= 1000.0
            notes.append(f"Sampling rate {fs:g} Hz worked out from the time column.")
        df = df.drop(columns=tcol)
    df = df.apply(pd.to_numeric, errors="coerce")
    if df.shape[1] == 0 or df.isna().all().all():
        raise InputError("No numeric ECG columns were found in the CSV file.")
    if fs is None:
        raise InputError("Please give the sampling rate for a CSV file (or include a time column).")
    fs = _check_fs(fs, "given")
    if has_header:
        leads = [_lead_name(c) for c in df.columns]
    elif df.shape[1] == 1:
        leads = ["I"]
        notes.append("A single column without a header was taken as Lead I.")
    else:
        raise InputError("A CSV file with more than one column needs lead names in its first row (I, II, ..., V6).")
    keep = [i for i, l in enumerate(leads) if l in LEADS]
    if not keep:
        raise InputError("No standard lead names were found in the CSV header (expected I, II, ..., V6).")
    sig = df.to_numpy(float)[:, keep]
    scale = _units_scale(units)
    if scale is None:
        med = np.nanmedian(np.abs(sig))
        scale = 1e-3 if med > 20 else 1.0
        notes.append(f"Units not given. {'Microvolts' if scale == 1e-3 else 'Millivolts'} were assumed from the size of the signal.")
    n_other = sum(l not in LEADS for l in leads)
    removed = [f"{n_other} column{'s' if n_other > 1 else ''} that were not leads"] if n_other else []
    return ECG(sig * scale, fs, [leads[i] for i in keep], "CSV", len(keep) == 1, removed=removed, notes=notes)


def read_upload(files, fs=None, units=None, age=None, sex=None):
    """files: {filename: bytes}. Returns an anonymised ECG."""
    if not files:
        raise InputError("No file was uploaded.")
    if len(files) > MAX_FILES or sum(len(b) for b in files.values()) > MAX_BYTES:
        raise InputError("The upload is larger than 25 MB or has too many files.")
    if fs is not None:
        fs = _check_fs(fs, "given")
    names = {n.lower(): n for n in files}
    if len(files) == 1 and next(iter(names)).endswith(".zip"):
        try:
            with zipfile.ZipFile(io.BytesIO(next(iter(files.values())))) as z:
                members = [m for m in z.infolist() if not m.is_dir() and not Path(m.filename).name.startswith(".")
                           and "__MACOSX" not in m.filename]
                if len(members) > MAX_FILES or sum(m.file_size for m in members) > MAX_BYTES:
                    raise InputError("The unpacked archive is larger than 25 MB or has too many files.")
                files = {}
                for m in members:
                    with z.open(m) as fh:
                        data = fh.read(MAX_BYTES + 1)          # never trust the declared size
                    if len(data) > MAX_BYTES:
                        raise InputError("The unpacked archive is larger than 25 MB.")
                    files[Path(m.filename).name] = data
        except InputError:
            raise
        except Exception:
            raise InputError("The zip file could not be opened.") from None
        names = {n.lower(): n for n in files}
    if any(n.endswith(".hea") for n in names):
        ecg = _read_wfdb(files)
    elif len(files) == 1 and next(iter(names)).endswith(".mat"):
        ecg = _read_cinc_mat(next(iter(files.values())), fs=fs)
    elif len(files) == 1 and next(iter(names)).endswith((".csv", ".txt")):
        ecg = _read_csv(next(iter(files.values())), fs=fs, units=units)
    else:
        raise InputError("Unsupported upload. Use a WFDB record (.hea + .dat, or both in a .zip), a CSV file, "
                         "an Apple Watch ECG export (.csv) or a PhysioNet/CinC 2017 file (.mat).")
    if ecg.signal.shape[0] > MAX_SECONDS * ecg.fs:
        raise InputError(f"The recording is longer than {MAX_SECONDS // 60} minutes.")
    a = _parse_age(age) if age not in (None, "") else None
    if age not in (None, "") and a is None:
        raise InputError(f"Age '{age}' was not understood. Give age in whole years.")
    s = _parse_sex(sex) if sex not in (None, "") else None
    if a is not None:
        ecg.age = a
    if s is not None:
        ecg.sex = s
    ecg.removed.append("file name")
    return ecg


# ------------------------------------------------------------------ preparation
def windows(ecg):
    """Start samples (native rate) of the analysed 10-s windows. The primary window starts at 2 s
    when the recording is at least 12 s long (as for the Challenge recordings in the paper).
    Up to five further non-overlapping windows, stepping from the primary one, show how much the
    result varies within the recording."""
    n10 = int(round(ecg.fs * pp.SECONDS))
    n = ecg.signal.shape[0]
    if n < n10:
        raise InputError(f"The recording is {n / ecg.fs:.1f} s long and at least 10 s are needed.")
    first = int(round(2 * ecg.fs)) if n >= n10 + int(round(2 * ecg.fs)) else 0
    extra = list(range(first + n10, n - n10 + 1, n10))[:5]
    return first, extra


def prepare(ecg, start):
    """One 10-s window -> model inputs as in training (0.5-40 Hz zero-phase band-pass at the
    native rate, QC on the filtered signal, resampling to 250 Hz, millivolts).
    Returns (x12 or None, lead1 or None, qc dict)."""
    n10 = int(round(ecg.fs * pp.SECONDS))
    seg = np.asarray(ecg.signal[start:start + n10], float)
    qc = {"n_nonfinite": int((~np.isfinite(seg)).sum())}
    if qc["n_nonfinite"]:
        raise InputError("The recording contains missing values in the analysed window.")
    have = {l: i for i, l in enumerate(ecg.leads)}
    if "I" not in have:
        raise InputError("Lead I is needed (both models use it). Leads found: " + ", ".join(ecg.leads))
    full = all(l in have for l in LEADS)
    cols = [have[l] for l in LEADS] if full else [have["I"]]
    xf = pp._bandpass(seg[:, cols], fs=ecg.fs)
    qc.update(pp.qc_metrics_filtered(xf))
    if qc["n_flat_leads"]:
        raise InputError("A lead is flat (disconnected electrode?). Please repeat the recording.")
    ok, reason = pp.qc_decision(0, 0, qc["max_abs_mv"])
    if not ok:
        raise InputError(f"The filtered signal exceeds {pp.MAX_ABS_MV:g} mV, which the training data treated "
                         "as artefact. Check the units and repeat the recording.")
    x = pp._finish(xf, ecg.fs)
    return (x if full else None), x[:, [0]], qc


def quality(lead1):
    """Beat-based checks on Lead I with the paper's own descriptors (config/stress_device.py). The
    250 Hz input is brought back to 500 Hz, R peaks are aligned by cross-correlation and the template
    SNR (median beat against the beat-to-beat residual) and the QRS amplitude are measured as in the
    calibration of the robustness analysis. Heart rate and RR regularity come from the same beats."""
    import warnings
    import stress_device as sd
    from scipy.signal import resample_poly
    x500 = resample_poly(lead1[:, 0].astype(float), 2, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = sd.beat_descriptors(x500, fs=500)
    if d is None:
        return {"beats": 0}
    amp, snr, nb, r, _ = d
    rr = np.diff(np.sort(r)) / 500
    a, w = int(0.25 * 500), int(0.06 * 500)
    tmpl = np.median(np.stack([x500[i - a:i + int(0.45 * 500)] for i in r]), 0)[a - w:a + w + 1]
    pos, neg = float(tmpl.max()), float(-tmpl.min())
    return {"beats": int(nb), "heart_rate": float(60 / np.median(rr)), "rr_cv": float(np.std(rr) / np.mean(rr)),
            "snr_db": float(snr), "qrs_pp_mv": float(amp), "qrs_pos_mv": pos, "qrs_neg_mv": neg,
            "negative_qrs": bool(neg > 1.5 * max(pos, 1e-6))}
