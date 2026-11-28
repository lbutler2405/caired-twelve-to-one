"""One upload -> results and flags for the report. Each flag says what was found, what the paper
showed about it and what to do."""
from __future__ import annotations

import secrets
import time

import numpy as np

from . import ecg_input as ei
from . import model as md

# Within-patient SD of the recalibrated logit between two recordings within 24 h (paper, S15).
RETEST_SD = {"12lead": 0.69, "lead1": 0.58}
RETEST_CHANGE = {"12lead": "12%", "lead1": "14%"}
NAME = {"12lead": "12-lead model", "lead1": "Lead I model"}
MIN_QRS_MV = 0.15                     # below this, a units or contact problem is likely


def analyse(files, fs=None, units=None, age=None, sex=None):
    ecg = ei.read_upload(files, fs=fs, units=units, age=age, sex=sex)
    if ecg.age is not None and ecg.age < 18:
        raise ei.InputError("The models were developed in adults (18 years and over) only.")
    first, extra = ei.windows(ecg)
    x12, l1, qc = ei.prepare(ecg, first)
    q = ei.quality(l1)
    notes = list(ecg.notes)
    if ecg.fs != 500:
        notes.append(f"Recorded at {ecg.fs:g} Hz and resampled to 250 Hz. The training ECGs were recorded at 500 Hz.")
    res = {"id": secrets.token_hex(4).upper(), "created": time.strftime("%d %B %Y, %H:%M"),
           "source": ecg.source, "leads": ecg.leads, "fs": ecg.fs, "duration": ecg.signal.shape[0] / ecg.fs,
           "window_start": first / ecg.fs, "age": ecg.age, "sex": ecg.sex, "removed": ecg.removed,
           "notes": notes, "quality": q, "qc": qc, "device_like": ecg.device_like,
           "lead1": l1[:, 0], "x12": x12, "results": {}}
    order = ["12lead", "lead1"] if x12 is not None else ["lead1"]
    for w in order:
        r = md.predict(w, x12 if w == "12lead" else l1, ecg.age, ecg.sex)
        r["regions"] = md.gradcam_regions(l1, r["gradcam"])
        res["results"][w] = r
    res["primary"] = order[0]
    # Further 10-s windows of a long recording show how much the result varies within it.
    others = []
    for s in extra:
        try:
            a12, a1, _ = ei.prepare(ecg, s)
        except ei.InputError:
            continue
        others.append(md.predict(order[0], a12 if order[0] == "12lead" else a1, with_gradcam=False)["probability"])
    res["other_windows"] = others
    res["flags"] = flags(res)
    return res


def flags(res):
    """(level, title, text) with level 'ok', 'caution' or 'repeat'. Pure function of res."""
    out = []
    q, w = res["quality"], res["primary"]
    r = res["results"][w]
    device = res["device_like"]
    if q.get("beats", 0) < 6:
        out.append(("repeat", "Beats not detected",
                    "Fewer than six beats could be detected in Lead I and the quality of the recording could not be "
                    "checked. Repeat the recording."))
    else:
        if q["qrs_pp_mv"] < MIN_QRS_MV:
            out.append(("repeat", "Very small signal",
                        f"The QRS complex in Lead I measures {q['qrs_pp_mv']:.2f} mV from peak to peak. This usually "
                        "means the units are wrong (volts or device counts rather than millivolts) or the electrodes "
                        "were not in contact. Check the units and repeat the recording."))
        if q["negative_qrs"]:
            why = ("This happens when the electrodes are touched with the wrong hands or a watch is worn on the other "
                   "wrist from the one set in its settings" if device else
                   "This happens when the arm electrodes are swapped")
            out.append(("repeat", "Lead I mostly negative",
                        f"The QRS complex in Lead I is mainly negative. {why}, and less often with right axis deviation "
                        "or dextrocardia. In the paper, reversing the polarity of Lead I lowered the AUC from 0.823 to "
                        "0.725. Check the electrodes and repeat before using the result."))
        snr = q["snr_db"]
        ref = ("The median was 17.0 dB in clean hospital ECGs and 5.7 dB in the handheld recordings of the "
               "PhysioNet/CinC 2017 Challenge.")
        if snr < 10:
            out.append(("caution", f"Noisy recording (template SNR {snr:.1f} dB)",
                        f"{ref} With noise matched to the handheld recordings, the Lead I model alone fell to an AUC of "
                        "0.752 to 0.781, below age and sex alone (0.792), although it still added to age and sex "
                        "(0.820 to 0.831). A recording at rest with steady contact would help."))
        else:
            out.append(("ok", f"Signal quality acceptable (template SNR {snr:.1f} dB)", ref))
        if q["rr_cv"] > 0.15:
            out.append(("caution", "Irregular rhythm",
                        "The RR intervals are irregular, as in atrial fibrillation or with frequent ectopic beats. In "
                        "the handheld recordings of the Challenge, 70% of those in atrial fibrillation were above the "
                        "threshold of the Lead I model, against 27% of hospital controls, and the score is not specific "
                        "to coronary disease in this setting."))
    if device:
        out.append(("caution", "Single-lead device recording",
                    "The models were trained on Lead I taken from hospital 12-lead ECGs. In real handheld recordings in "
                    "normal rhythm, 43% were above the threshold against 27% of hospital controls. A result above the "
                    "threshold from a device therefore overstates the risk. The filter and electrode position of the "
                    "device also differ from those of a hospital ECG."))
    d = abs(md._logit(r["probability"]) - md._logit(r["threshold"]))
    if d < RETEST_SD[w]:
        out.append(("caution", "Close to the threshold",
                    f"The result lies within the variation seen between two recordings of the same patient within a "
                    f"day, when {RETEST_CHANGE[w]} of patients changed class. A repeat recording would show whether "
                    "it stays on the same side."))
    if res["other_windows"]:
        allp = [r["probability"]] + res["other_windows"]
        if len({p >= r["threshold"] for p in allp}) > 1:
            out.append(("caution", "Result changes within the recording",
                        f"Other 10-s windows of this recording gave {min(allp):.0%} to {max(allp):.0%}, on both sides "
                        "of the threshold."))
    if res["age"] is None or res["sex"] is None:
        out.append(("caution", "Age or sex not given",
                    "Without age and sex the result cannot be compared with them. In the paper, age and sex alone gave "
                    "an AUC of 0.792, close to that of the Lead I model."))
    return out
