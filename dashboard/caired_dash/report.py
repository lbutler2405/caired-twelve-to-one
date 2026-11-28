"""PDF report (A4, matplotlib only). Text flows down the page and continues on a new page when it
reaches the footer. The report is laid out twice, the first time only to count the pages."""
from __future__ import annotations

import io
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import numpy as np                                    # noqa: E402

from .ecg_input import LEADS                          # noqa: E402
from .model import PARAMS                             # noqa: E402

A4 = (8.27, 11.69)
BOTTOM = A4[1] - 0.85                                 # content stops here, above the footer
INK, MUTED, RULE, GREY = "#1a1a1a", "#5f6368", "#d0d0d0", "#9aa0a6"
LEVEL = {"ok": ("#1e7d32", "OK"), "caution": ("#9a6700", "CAUTION"), "repeat": ("#b3261e", "REPEAT")}
ACCENT = "#1f4e79"
NAME = {"12lead": "12-lead model", "lead1": "Lead I model"}
REGION_NAME = {"P": "P wave", "PR": "PR segment", "QRS": "QRS complex", "ST": "ST segment", "T": "T wave"}
CAM = LinearSegmentedColormap.from_list("cam", ["#ffffff", "#f4a582", "#d6604d"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})

MAP_TEXT = ("Grad-CAM marks where the network found evidence that raised the score. Each position summarises several "
            "hundred milliseconds of signal. The map therefore shows the phase of the cardiac cycle rather than a single "
            "wave, and it does not show evidence against disease. In the paper, the maps changed when the networks were "
            "re-initialised and depend on what the networks learned. Removing each wave showed that both models relied "
            "mainly on the QRS complex and less on the T wave, the Lead I model more on the T wave and the P region. "
            "These features are shared by coronary and structural heart disease. The map does not localise coronary "
            "disease.")


def _wrap_width(inches, size):
    return max(20, int(inches * 72 / (0.55 * size)))   # DejaVu Sans averages about 0.55 em per character


class Doc:
    """Pages with a running y position. A new page starts automatically when content would run into
    the footer."""
    def __init__(self, pdf, res, total):
        self.pdf, self.res, self.total, self.n, self.fig = pdf, res, total, 0, None
        self.x0, self.x1 = 0.6, A4[0] - 0.6
        self.new_page()

    def _t(self, x, y, s, **kw):
        return self.fig.text(x / A4[0], 1 - y / A4[1], s, va="top", **kw)

    def new_page(self):
        if self.fig is not None:
            self._close()
        self.n += 1
        self.fig = plt.figure(figsize=A4)
        self.y = 0.55
        self._t(self.x0, self.y, "CAIRED ECG report", fontsize=15, weight="bold", color=ACCENT)
        tot = f" of {self.total}" if self.total else ""
        self._t(self.x1, self.y + 0.03, f"Report {self.res['id']}  ·  page {self.n}{tot}", fontsize=8, color=MUTED, ha="right")
        self.y += 0.32
        self._t(self.x0, self.y, "Research prototype for research use only. It is not a medical device and its results "
                "are not for clinical decisions.", fontsize=8, color="#b3261e", weight="bold")
        self.y += 0.22
        self.rule()

    def need(self, h):
        if self.y + h > BOTTOM:
            self.new_page()

    def rule(self, gap=0.12):
        ax = self.fig.add_axes([self.x0 / A4[0], 1 - self.y / A4[1], (self.x1 - self.x0) / A4[0], 0.0001])
        ax.axhline(0, color=RULE, lw=0.8); ax.axis("off")
        self.y += gap

    def heading(self, s, keep=0.6):
        self.need(0.33 + keep)                         # never leave a heading alone at the foot of a page
        self.y += 0.08
        self._t(self.x0, self.y, s, fontsize=11, weight="bold", color=ACCENT)
        self.y += 0.25

    def para(self, s, size=9, color=INK, indent=0.0, weight="normal", gap=0.08):
        lines = textwrap.wrap(s, width=_wrap_width(self.x1 - self.x0 - indent, size))
        lh = size * 1.35 / 72
        while lines:                                   # split a long paragraph across pages if needed
            room = max(1, int((BOTTOM - self.y) / lh))
            chunk, lines = lines[:room], lines[room:]
            self._t(self.x0 + indent, self.y, "\n".join(chunk), fontsize=size, color=color, weight=weight, linespacing=1.35)
            self.y += len(chunk) * lh + (gap if not lines else 0)
            if lines:
                self.new_page()

    def rows(self, pairs, col=2.0, size=9):
        width = _wrap_width(self.x1 - self.x0 - col, size)
        for k, v in pairs:
            lines = textwrap.wrap(str(v), width=width)
            h = max(1, len(lines)) * size * 1.3 / 72 + 0.05
            self.need(h)
            self._t(self.x0, self.y, k, fontsize=size, color=MUTED)
            self._t(self.x0 + col, self.y, "\n".join(lines), fontsize=size, color=INK, linespacing=1.3)
            self.y += h

    def axes(self, height, left=None, width=None):
        self.need(height)
        left = self.x0 if left is None else left
        width = (self.x1 - self.x0) if width is None else width
        ax = self.fig.add_axes([left / A4[0], 1 - (self.y + height) / A4[1], width / A4[0], height / A4[1]])
        self.y += height
        return ax

    def _close(self):
        self._t(self.x0, A4[1] - 0.5, "CAIRED. Deep learning detection of coded coronary artery disease from the 12-lead "
                "ECG and Lead I (MIMIC-IV).\nThe models and the evidence behind this report are described in the "
                "accompanying paper.", fontsize=7, color=MUTED, linespacing=1.4)
        self.pdf.savefig(self.fig); plt.close(self.fig)
        self.fig = None

    def finish(self):
        self._close()
        return self.n


def _pct(p):
    return f"{100 * p:.0f}%"


def _lc(s):
    """Lower-case the first word unless it is a lead name or an abbreviation."""
    return s if s.split()[0] in ("Lead", "QRS", "ECG") else s[0].lower() + s[1:]


def _ecg_axes(ax, sig, cam=None, label=None, ymin=-1.5, ymax=1.5):
    t = np.arange(len(sig)) / 250
    if cam is not None:
        ax.imshow(cam[None, :], aspect="auto", cmap=CAM, vmin=0, vmax=1, alpha=0.55,
                  extent=[0, 10, ymin, ymax], zorder=0, interpolation="bilinear")
    for xv in np.arange(0, 10.01, 0.2):
        major = round(xv * 5) % 5 == 0
        ax.axvline(xv, color="#c8c8c8" if major else "#e6e6e6", lw=0.5 if major else 0.3, zorder=1)
    for yv in np.arange(np.ceil(ymin * 2) / 2, ymax + 0.01, 0.5):
        ax.axhline(yv, color="#c8c8c8", lw=0.4, zorder=1)
    ax.plot(t, np.clip(sig, ymin, ymax), color=INK, lw=0.6, zorder=2)
    ax.set_xlim(0, 10); ax.set_ylim(ymin, ymax)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if label:
        ax.text(0.05, ymax - 0.1, label, fontsize=8, weight="bold", va="top", zorder=3)


def _result_block(doc, res, w, main, withheld):
    r = res["results"][w]
    op = PARAMS["models"][w]["ensemble_rule"]
    rep = PARAMS["models"][w]["reported"]
    above = r["positive"]
    col = GREY if withheld else ("#b3261e" if above else "#1e7d32")
    ax = doc.axes(1.05 if main else 0.95)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, fc="#f6f8fb", ec=RULE, lw=0.8))
    ax.add_patch(plt.Rectangle((0, 0), 0.012, 1, fc=col, ec="none"))
    ax.text(0.04, 0.84, NAME[w] + (" (main result)" if main else ""), fontsize=10, weight="bold", va="top")
    if withheld:
        ax.text(0.96, 0.84, "Not to be used until repeated", fontsize=8, weight="bold", color="#b3261e", va="top", ha="right")
    ax.text(0.04, 0.48, _pct(r["probability"]), fontsize=24 if main else 19, weight="bold", color=col, va="center")
    ax.text(0.22, 0.56, "estimated probability of coded coronary artery disease", fontsize=9, va="center",
            color=GREY if withheld else INK)
    side = "Above" if above else "Below"
    ax.text(0.22, 0.40, f"{side} the threshold of {_pct(r['threshold'])}.", fontsize=8, color=MUTED, va="center")
    ax.text(0.22, 0.27, f"The five fold models gave {_pct(min(r['rec_per_fold']))} to {_pct(max(r['rec_per_fold']))}, "
            f"{r['fold_positive']} of 5 above their own threshold.", fontsize=8, color=MUTED, va="center")
    ax.text(0.04, 0.08, f"In 31,777 holdout patients, AUC {rep['auc']:.3f}, and with this threshold rule sensitivity "
            f"{_pct(op['sensitivity'])} and specificity {_pct(op['specificity'])}.", fontsize=8, color=MUTED)
    doc.y += 0.15


def section_summary(doc, res):
    doc.heading("Recording")
    sex = {"M": "male", "F": "female"}.get(res["sex"], "sex not given")
    age = f"{res['age']} years" if res["age"] is not None else "age not given"
    doc.rows([("Age and sex", f"{age}, {sex}"),
              ("Input", f"{res['source']}, {len(res['leads'])} lead{'s' if len(res['leads']) > 1 else ''}, "
                        f"{res['duration']:.1f} s at {res['fs']:g} Hz"),
              ("Analysed", f"10 s from {res['window_start']:.0f} s, filtered at 0.5 to 40 Hz and resampled to 250 Hz "
                           "as in training"),
              ("Report created", res["created"])])
    w = res["primary"]
    r = res["results"][w]
    repeat = [f for f in res["flags"] if f[0] == "repeat"]
    doc.heading("Result", keep=2.2)
    _result_block(doc, res, w, True, bool(repeat))
    if w == "12lead":
        _result_block(doc, res, "lead1", False, bool(repeat))
    if "age_sex_probability" in r:
        doc.para(f"For comparison, age and sex alone give {_pct(r['age_sex_probability'])}, and age, sex and the ECG "
                 f"together give {_pct(r['combined_probability'])} ({NAME[w]}). In the paper, adding the ECG to age and "
                 "sex raised the AUC from 0.792 to 0.865 for the 12-lead and to 0.848 for the Lead I model.")
    rep = PARAMS["reported"]
    op = PARAMS["models"][w]["ensemble_rule"]
    doc.heading("Reading this result")
    if repeat:
        doc.para("The recording needs repeating before the result can be read (" +
                 ", ".join(_lc(f[1]) for f in repeat) + ", see Recording checks).", weight="bold")
    doc.para(f"The models were trained on hospital ECGs of {rep['n_dev']:,} adults at one centre in the United States "
             f"(MIMIC-IV), of whom {100 * rep['dev_prevalence']:.1f}% had coronary disease coded in their records. The "
             "probability is calibrated to that population and overstates the risk where coronary disease is less "
             f"common. At an assumed prevalence of 5%, about {_pct(op['ppv_5pct'])} of results above the threshold would "
             f"be true and {_pct(op['npv_5pct'])} of results below it.")
    doc.para("The score also rose with heart failure and other structural heart disease. In the paper, a high result "
             "therefore pointed to heart disease in general and warranted cardiac assessment rather than a coronary "
             "diagnosis. A low result does not exclude coronary disease.")
    cautions = [f for f in res["flags"] if f[0] == "caution"]
    if cautions:
        doc.para("Points to note (see Recording checks) are " + ", ".join(_lc(f[1]) for f in cautions) + ".", color=MUTED)


def section_ecg(doc, res):
    w = res["primary"]
    r = res["results"][w]
    doc.new_page()
    doc.heading(f"Analysed ECG with the Grad-CAM map of the {NAME[w]}")
    doc.para("Shading marks the parts of the recording that most raised the score (Grad-CAM, mean of the five fold "
             "models). It is scaled to its maximum within this recording and appears even when the result is low. "
             "Grid lines every 0.2 s and 0.5 mV.", color=MUTED, size=8)
    if w == "12lead":
        x = res["x12"]
        for i, name in enumerate(LEADS):
            ax = doc.axes(0.68)
            _ecg_axes(ax, x[:, i], r["gradcam"], name, -1.6, 1.6)
    else:
        ax = doc.axes(2.2)
        _ecg_axes(ax, res["lead1"], r["gradcam"], "I", -2.0, 2.0)
        doc.y += 0.2


def _regions_chart(doc, res):
    rows = [(w, res["results"][w]["regions"]) for w in res["results"] if res["results"][w]["regions"]]
    if not rows:
        doc.para("The waves of Lead I could not be delineated in this recording and no summary by wave is given.")
        return
    ax = doc.axes(1.8, width=4.2)
    regs = ["P", "PR", "QRS", "ST", "T"]
    width = 0.8 / len(rows)
    for k, (w, reg) in enumerate(rows):
        ax.bar(np.arange(5) + (k - (len(rows) - 1) / 2) * width, [reg["means"][g] for g in regs], width * 0.92,
               color=["#1f4e79", "#c55a11"][k], label=f"{NAME[w]} ({reg['n_beats']} beats)")
    ax.set_xticks(range(5), [REGION_NAME[g] for g in regs], fontsize=7)
    ax.set_ylabel("mean Grad-CAM (0 to 1)", fontsize=7); ax.tick_params(labelsize=7)
    ax.set_ylim(0, 1); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    doc.y += 0.3


def section_lead1(doc, res):
    if res["primary"] == "12lead":                     # a Lead I-only report already shows the trace
        doc.new_page()
        doc.heading("Lead I with the Grad-CAM map of the Lead I model")
        ax = doc.axes(1.9)
        _ecg_axes(ax, res["lead1"], res["results"]["lead1"]["gradcam"], "I", -1.8, 1.8)
        doc.y += 0.2
    doc.heading("Grad-CAM by wave", keep=2.1)
    _regions_chart(doc, res)
    doc.heading("How to read the map")
    doc.para(MAP_TEXT)


def section_quality(doc, res):
    doc.new_page()
    doc.heading("Recording checks")
    q = res["quality"]
    if q.get("beats", 0) >= 6:
        doc.rows([("Heart rate", f"{q['heart_rate']:.0f} per minute ({q['beats']} beats in the window)"),
                  ("Lead I QRS", f"{q['qrs_pp_mv']:.2f} mV from peak to peak, "
                                 f"{'mainly negative' if q['negative_qrs'] else 'mainly positive'}"),
                  ("Template SNR", f"{q['snr_db']:.1f} dB (median beat against the beat-to-beat residual, measured as "
                                   "in the paper)")])
    for lvl, title, text in res["flags"]:
        c, tag = LEVEL[lvl]
        doc.need(0.5)
        doc._t(doc.x0, doc.y, tag, fontsize=7, weight="bold", color=c)
        doc._t(doc.x0 + 0.75, doc.y, title, fontsize=9, weight="bold")
        doc.y += 0.19
        doc.para(text, indent=0.75, size=8.5)
    if res["other_windows"]:
        doc.para(f"Other 10-s windows of this recording ({NAME[res['primary']]}) gave " +
                 ", ".join(_pct(p) for p in res["other_windows"]) + ".", size=8.5, color=MUTED)
    for s in res["notes"]:
        doc.para(s, size=8.5, color=MUTED)
    doc.heading("Anonymisation")
    doc.para("Only the signal, its sampling rate, the lead names, age in whole years and sex were kept. Removed on "
             "upload were " + ", ".join(dict.fromkeys(res["removed"])) + ". The upload was processed in memory, any "
             "temporary file was deleted at once and nothing was stored.", size=8.5)
    doc.heading("About the models")
    rep = PARAMS["reported"]
    doc.para("Two deep residual networks of identical design, one using all 12 leads and one Lead I alone, each an "
             f"ensemble of five models from cross-validation, were trained on the most recent ECG of {rep['n_dev']:,} "
             "development patients and tested in 31,777 holdout patients (6,907 with coded coronary artery disease or "
             "coronary heart disease, ICD-9 410-414 or ICD-10 I20-I25, including previous myocardial infarction). Each "
             "fold model's probability is recalibrated, the five are averaged and the average is compared with the mean "
             "of the five development Youden thresholds.", size=8.5)
    doc.heading("Limitations")
    doc.para("The study was retrospective and from a single centre. The outcome is coded disease, not disease shown on "
             "angiography, and in patients who had coronary angiography the models did not separate those with and "
             "without coded disease better than age and sex. Lead I was taken from hospital ECGs rather than recorded by "
             "a device, and the models have not been validated prospectively or on consumer devices. A single result "
             "near the threshold needs repeating.", size=8.5)


def _render(res, total):
    buf = io.BytesIO()
    meta = {"Title": f"CAIRED ECG report {res['id']}", "Author": "CAIRED research prototype",
            "Subject": "Research use only", "Creator": "CAIRED", "Producer": "CAIRED", "CreationDate": None}
    with PdfPages(buf, metadata=meta) as pdf:
        doc = Doc(pdf, res, total)
        section_summary(doc, res)
        section_ecg(doc, res)
        section_lead1(doc, res)
        section_quality(doc, res)
        n = doc.finish()
    return buf.getvalue(), n


def build_pdf(res):
    _, n = _render(res, None)                          # the first pass only counts the pages
    pdf, _ = _render(res, n)
    return pdf
