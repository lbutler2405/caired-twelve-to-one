"""
qc_plots.py. Visual checks of preprocessing (saved under checks/).

plot_before_after(): for a few recordings, raw 500 Hz signal vs the cached 250 Hz model
input, for Lead I and one precordial lead, read back from the cache (so the figure checks
what training will actually load, not a fresh recomputation).
plot_qc_summary(): QC outcome counts and the filtered amplitude distribution from a manifest.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np


def plot_before_after(study_ids, raw_ecg_dir, cache_dir, record_paths, out_png, seconds=3.0,
                      leads=("I", "V2"), title=""):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import wfdb
    import ecg_preprocess as ep
    raw_ecg_dir, cache_dir = Path(raw_ecg_dir), Path(cache_dir)
    n = len(study_ids)
    fig, axes = plt.subplots(n, 2, figsize=(13, 2.1 * n), squeeze=False, constrained_layout=True)
    for i, sid in enumerate(study_ids):
        rec = wfdb.rdrecord(str(raw_ecg_dir / record_paths[sid]))
        x12 = np.load(cache_dir / "12lead" / str(sid)[:2] / f"{sid}.npy")
        x1 = np.load(cache_dir / "lead1" / str(sid)[:2] / f"{sid}.npy")
        for j, lead in enumerate(leads):
            ax = axes[i, j]
            raw = rec.p_signal[:, rec.sig_name.index(lead)]
            nr = int(seconds * rec.fs); npr = int(seconds * ep.FS_OUT)
            ax.plot(np.arange(nr) / rec.fs, raw[:nr], lw=0.6, color="0.55", label="raw (mV)")
            ax2 = ax.twinx()
            proc = x12[:, ep.EXPECT_LEADS.index(lead)]
            ax2.plot(np.arange(npr) / ep.FS_OUT, proc[:npr], lw=0.8, color="C1", label="cached input (mV)")
            if lead == "I":
                same = np.array_equal(x1[:, 0], x12[:, 0])
                ax2.text(0.99, 0.95, f"lead1 file == 12-lead ch0: {same}", transform=ax.transAxes,
                         ha="right", va="top", fontsize=7, color="C2" if same else "C3")
            ax.set_ylabel("mV", fontsize=7); ax2.set_ylabel("mV (input)", fontsize=7, color="C1")
            ax.set_title(f"study {sid} - lead {lead}", fontsize=8)
            ax.tick_params(labelsize=7); ax2.tick_params(labelsize=7)
            if i == 0 and j == 0:
                h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
                ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower left")
    for ax in axes[-1]:
        ax.set_xlabel("seconds")
    if title:
        fig.suptitle(title, fontsize=10)
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110); plt.close(fig)
    return out_png


def plot_qc_summary(manifest, out_png, title=""):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import ecg_preprocess as ep
    m = manifest
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6), constrained_layout=True)
    vc = m.reason.value_counts()
    ax[0].barh(vc.index[::-1], vc.values[::-1], color=["C2" if r == "ok" else "C3" for r in vc.index[::-1]])
    for k, v in zip(vc.index[::-1], vc.values[::-1]):
        ax[0].text(v, k, f" {v:,} ({100*v/len(m):.2f}%)", va="center", fontsize=8)
    ax[0].set_title(f"QC outcome at cap {ep.MAX_ABS_MV:g} mV (n={len(m):,})", fontsize=9)
    hard = m[m.hard_reason == "ok"]
    amp, ampr = hard.max_abs_mv.to_numpy(), hard.max_abs_raw.to_numpy()
    for a_, lab, k in ((amp, "filtered", 1), (ampr, "raw", 2)):
        ax[k].hist(np.clip(a_, 0, 15), bins=80, color="C0"); ax[k].set_yscale("log")
        ax[k].axvline(ep.MAX_ABS_MV, color="C3", ls="--", label=f"cap {ep.MAX_ABS_MV:g} mV")
        ax[k].set_title(f"max |amplitude|, {lab} signal (hard-pass n={len(a_):,}; clipped at 15)", fontsize=9)
        ax[k].set_xlabel("mV"); ax[k].legend(fontsize=8)
    if title:
        fig.suptitle(title, fontsize=10)
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110); plt.close(fig)
    return out_png
