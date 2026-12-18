# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Figure of the content of the files (Data Records).

Reads the dataset; it does not depend on any step of the technical validation.

Panels
    a  Top, the recordings of a session, one file each, with the number of files of each recording in the
       dataset. Below, the content of one file (sub-R17, first active trial) along its duration: the
       streams of the ``acquisition`` group, coloured by device (LiveAmp blue, SyncStation with the four
       Muovi probes orange, Shimmer3 GSR+ green), the two marker streams as one tick per event, the
       ``epochs`` table, the ``invalid_times`` table (hatched), and the ``synchronization`` module and the
       ``general`` group in text. A black frame marks the window of panel b.
    b  Six seconds of the same file on the common clock: EEG at Cz, ESG at electrode 12 of the cervical and
       lumbar grids (monopolar), HD-EMG of the vastus lateralis and the gastrocnemius lateralis (single
       differential) and PPG, with dashed lines at the heartbeats detected on the lumbar grid.

Filters, for display only: EEG 1-40 Hz, ESG high-pass 20 Hz, HD-EMG 20-450 Hz (fourth-order Butterworth,
zero phase, on a stretch 5 s longer at each side); the PPG is shown without its mean.

Outputs (``results/data_records/``)
    figure_file.pdf  vector version, for the manuscript.
    figure_file.png  300 dpi.

Usage, from the root of the repository::

    python -m data_records.figure_file [--data DIR] [--out DIR]
"""
from __future__ import annotations

import argparse
import collections
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
import numpy as np
from scipy import signal

from multimodal_cycling import dataset, emg, heartbeat, synchronised

RECORDING = "sub-R17_task-active_run-1"
START_B, SECONDS_B = 240.9, 6.0          # fourth block with attention on the pedalling
MARGIN = 5.0                             # extra seconds filtered at each side of panel b

INK, MUTED, FAINT, PANEL = "#1f1f1e", "#6b6a64", "#c9c8c1", "#f3f2ee"
LIVEAMP, MUOVI, SHIMMER, SYNCMINI = "#0072b2", "#d55e00", "#009e73", "#4d4c47"   # Okabe-Ito, one colour per device
S_LIGHT, S_DARK = "#e4e3dc", "#4d4c47"                   # session row in greys; the file opened below, dark
COND_ON, COND_OFF, CUE, REST = "#4d4c47", "#e4e3dc", "#1f1f1e", "#e4e3dc"   # as in the figure of the session

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 6,
    "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "svg.fonttype": "none"})


def butter(x, fs, band, kind):
    """Fourth-order Butterworth filter, forward and backward."""
    sos = signal.butter(4, band, btype=kind, fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def read(root=None):
    """Everything the figure needs from the file of panel b and the list of recordings."""
    path = next(dataset.data_root(root).glob(f"sub-*/{RECORDING}.nwb"))
    with h5py.File(path, "r") as f:
        acq = f["acquisition"]
        ts = {k: acq[k]["timestamps"][:] for k in acq if "timestamps" in acq[k]}
        nch = {k: acq[k]["data"].shape[1] for k in acq if "data" in acq[k]}
        it = f["intervals/invalid_times"]
        invalid = [(it["stream"][i].decode(), it["channels"][i].decode(), it["start_time"][i], it["stop_time"][i])
                   for i in range(it["start_time"].shape[0])]
        epochs = dataset.read_epochs(f)
        dev = {d: synchronised.read_device(f, d) for d in ("LiveAmp", "M1", "M2", "M3", "M4", "Shimmer")}
    recs = dataset.recordings(root)
    count = collections.Counter((r.task, r.run) for r in recs)
    return dict(ts=ts, nch=nch, invalid=invalid, epochs=epochs, dev=dev, count=count, n=len(recs),
                participants=len({r.participant for r in recs}))


def block(ax, x0, x1, y0, y1, color, text="", tcolor=INK, size=6, ec="white"):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=color, ec=ec, lw=0.4))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=size, color=tcolor,
                linespacing=0.95)


def session(ax, d):
    """Session row: one block per file, with the number of files of that recording in the dataset."""
    ax.set_xlim(-0.3, 55.0)
    ax.set_ylim(0, 1.75)
    ax.set_axis_off()
    rows = [("Sync 1", ("sync", 1)), ("Sync 2", ("sync", 2)), ("Reference", ("reference", None)),
            ("Passive 1", ("passive", 1))] + [(f"Active {i}", ("active", i)) for i in range(1, 5)] \
        + [("Passive 2", ("passive", 2))]
    x, pos = 0.0, {}
    for name, key in rows:
        w = 3.6 if name.startswith("Sync") else (3.8 if name == "Reference" else 5.95)
        if name == "Reference":
            x += 4.6                                    # gap of the instrumentation, as in the figure of the session
        dark = name == "Active 1"
        block(ax, x, x + w, 0.55, 1.15, S_DARK if dark else S_LIGHT, name, "white" if dark else INK)
        ax.text(x + w / 2, 0.45, f"{d['count'].get(key, 0)} files", ha="center", va="top", fontsize=5.5, color=MUTED)
        pos[name] = (x, x + w)
        x += w + 0.35
    ax.text(1.0, 1.32, f"{d['participants']} participants · {d['n']} files, one per recording:  "
            "sub-<code>_task-<type>[_run-<index>].nwb", ha="left", va="bottom", fontsize=6.5, color=INK)
    return pos["Active 1"]


def file_content(ax, d):
    """The file opened: one row per stream over the duration of the recording."""
    t0 = min(v[0] for v in d["ts"].values())
    end = max(v[-1] for v in d["ts"].values()) - t0
    XL = -205                                            # column of labels, left of time 0
    ax.set_xlim(XL - 2, end + 4)
    ax.set_axis_off()
    k = {n: next(s for s in d["ts"] if s.startswith(p)) for n, p in
         (("lam", "LiveAmp LiveAmp32 100709-0810-Markers"), ("ss", "SyncStation"), ("sh", "Shimmer"),
          ("sm", "SyncMini"))}
    k["la"] = next(s for s in d["ts"] if s.startswith("LiveAmp") and not s.endswith("Markers"))

    rows = []                                            # (y, group, name, detail, drawing)
    y = 0.0
    H = 0.62

    def bar(s, color):
        def draw(yy):
            a, b = d["ts"][s][0] - t0, d["ts"][s][-1] - t0
            block(ax, a, b, yy - H / 2, yy + H / 2, color, ec="none")
            for st, _, i0, i1 in d["invalid"]:
                if st == s:
                    ax.add_patch(Rectangle((i0 - t0, yy - H / 2), i1 - i0, H, fc="white", ec=INK, lw=0.4,
                                           hatch="//////", zorder=3))
        return draw

    def ticks(s, color):
        def draw(yy):
            for t in d["ts"][s] - t0:
                ax.plot([t, t], [yy - H / 2, yy + H / 2], color=color, lw=0.35)
        return draw

    def epochs(yy):
        for c, a, b in d["epochs"]:
            col = {"100": COND_ON, "101": COND_OFF, "002": CUE}.get(c, REST)
            block(ax, a - t0, b - t0, yy - H / 2, yy + H / 2, col, ec="white")

    def invalid(yy):
        for _, ch, a, b in d["invalid"]:
            ax.add_patch(Rectangle((a - t0, yy - H / 2), b - a, H, fc="white", ec=INK, lw=0.4, hatch="//////"))
            ax.text(a - t0 - 3, yy, f"{ch.split('_')[0]}, {b - a:.0f} s", fontsize=5.5, color=MUTED, va="center",
                    ha="right")

    nla, nss, nsh = d["nch"][k["la"]], d["nch"][k["ss"]], d["nch"][k["sh"]]
    acq = [
        ("LiveAmp", f"EEG, EOG, trigger, counter · {nla} ch · 250 Hz", bar(k["la"], LIVEAMP)),
        ("SyncStation (Muovi M1–M4)", f"4 probes × 38 + 3 · {nss} ch · 2 kHz", bar(k["ss"], MUOVI)),
        ("Shimmer3 GSR+", f"EDA, PPG, acceleration, counters · {nsh} ch · 256 Hz", bar(k["sh"], SHIMMER)),
        ("LiveAmp markers", "event codes", ticks(k["lam"], LIVEAMP)),
        ("SyncMini markers", "one per synchronisation pulse", ticks(k["sm"], SYNCMINI)),
    ]
    for i, (n, det, draw) in enumerate(acq):
        rows.append((y, "acquisition" if i == 0 else "", n, det, draw))
        y -= 1.0
    y -= 0.15
    ax.text(XL + 60, y + 0.3, "every stream: data (samples × channels), timestamps, and a channel table"
            " (label, unit, type, muscle, status)", fontsize=5.5, color=MUTED, va="center")
    y -= 0.55
    rows.append((y, "intervals", "epochs", "event code of each segment", epochs))
    y -= 1.0
    rows.append((y, "", "invalid_times", "segments marked as unusable, per stream and channel", invalid))
    y -= 1.6
    rows.append((y, "processing", "synchronization", "every device on one common clock; Muovi samples placed by "
                 "their counters (lost = NaN); alignment fit per device", None))
    y -= 1.0
    rows.append((y, "general", "session and subject", "session ID; subject ID and species only", None))
    ylo = y - 0.6

    for yy, group, n, det, draw in rows:
        if group:
            ax.text(XL, yy, group, fontsize=6, fontweight="bold", va="center", family="monospace", color=INK)
            if yy != rows[0][0]:
                ax.plot([XL, end + 2], [yy + 0.6, yy + 0.6], color=FAINT, lw=0.5)
        ax.text(XL + 60, yy + 0.13, n, fontsize=6, va="bottom", color=INK)
        ax.text(XL + 60, yy + 0.08, det, fontsize=5.2, va="top", color=MUTED)
        if draw:
            draw(yy)
    ax.set_ylim(ylo - 0.35, 0.9)
    # time axis below the epochs
    ya = rows[6][0] - 0.5
    for t in range(0, int(end) + 1, 60):
        ax.plot([t, t], [ya, ya - 0.12], color=MUTED, lw=0.5)
        ax.text(t, ya - 0.18, str(t), fontsize=5.5, color=MUTED, ha="center", va="top")
    ax.plot([0, end], [ya, ya], color=MUTED, lw=0.5)
    ax.text(end, ya - 0.18, "  s", fontsize=5.5, color=MUTED, ha="left", va="top")
    # window of panel b
    a = START_B - t0
    ax.add_patch(Rectangle((a, rows[5][0] - H / 2 - 0.05), SECONDS_B, rows[0][0] - rows[5][0] + H + 0.1, fc="none",
                           ec=INK, lw=0.6, zorder=4))
    return (a, a + SECONDS_B), ya, (XL - 2, end + 4)


def traces(ax, d):
    """Panel b: six seconds of every signal on the common clock."""
    t0, t1 = START_B, START_B + SECONDS_B
    dev = d["dev"]

    def stretch(st, x, filt=None):
        m = (st.time >= t0 - MARGIN) & (st.time <= t1 + MARGIN)
        t, y = st.time[m], np.asarray(x, float)[m]
        ok = np.isfinite(y)
        if not ok.all():                                 # lost samples, only to let the filter run
            y = np.interp(t, t[ok], y[ok])
        if filt:
            y = filt(y)
        v = (t >= t0) & (t <= t1)
        return t[v] - t0, y[v]

    la, sh = dev["LiveAmp"], dev["Shimmer"]
    series = [("EEG", "LiveAmp, Cz", LIVEAMP, 20,
               stretch(la, la.channel("Cz"), lambda y: butter(y, 250, [1, 40], "band")))]
    for probe, region in (("M1", "cervical"), ("M2", "lumbar")):
        st = dev[probe]
        series.append((f"ESG {region}", f"{probe}, electrode 12, monopolar", MUOVI, 100 if probe == "M1" else 200,
                       stretch(st, st.channel(f"{probe}_BIO_12"), lambda y: butter(y, 2000, 20, "high"))))
    a_, b_ = emg.sd_pairs()[9]
    for probe, muscle in (("M3", "vastus lateralis"), ("M4", "gastrocnemius lat.")):
        st = dev[probe]
        sd = st.channel(f"{probe}_BIO_{a_ + 1:02d}") - st.channel(f"{probe}_BIO_{b_ + 1:02d}")
        series.append((f"HD-EMG {muscle}", f"{probe}, single differential", MUOVI, 100 if probe == "M3" else 20,
                       stretch(st, sd, lambda y: butter(y, 2000, [20, 450], "band"))))
    tp, ppg = stretch(sh, sh.channel("PPG_Optical"))
    series.append(("PPG", "Shimmer, finger", SHIMMER, 500, (tp, ppg - ppg.mean())))

    # heartbeats on the lumbar grid
    m2 = dev["M2"]
    sel = (m2.time >= t0 - MARGIN) & (m2.time <= t1 + MARGIN)
    grid = np.nan_to_num(np.column_stack([m2.channel(f"M2_BIO_{k:02d}") for k in range(1, 33)])[sel])
    r = heartbeat.r_peaks(heartbeat.virtual_ecg(grid, 2000.0), 2000.0)
    t_r = m2.time[sel][r]
    t_r = t_r[(t_r >= t0) & (t_r <= t1)] - t0

    step = 1.0
    ax.set_xlim(-2.35, SECONDS_B + 0.75)
    ax.set_ylim(-len(series) * step + 0.1, 0.75)
    ax.set_axis_off()
    for i, (name, det, color, scale, (t, y)) in enumerate(series):
        yy = -i * step
        ax.plot(t, yy + y / scale * 0.42, color=color, lw=0.45)
        ax.text(-2.3, yy + 0.08, name, fontsize=6, color=INK, va="bottom")
        ax.text(-2.3, yy + 0.04, det, fontsize=5.2, color=MUTED, va="top")
        ax.plot([SECONDS_B + 0.12] * 2, [yy - 0.21, yy + 0.21], color=INK, lw=0.7)   # scale bar: 'scale' units
        unit = "mV" if name == "PPG" else "µV"
        ax.text(SECONDS_B + 0.2, yy, f"{scale:g} {unit}", fontsize=5.5, color=MUTED, va="center")
    for t in t_r:
        ax.plot([t, t], [-2 * step + 0.45, -(len(series) - 1) * step - 0.45], color=MUTED, lw=0.4,
                ls=(0, (2, 2)), zorder=0)
    yb = -len(series) * step + 0.45
    ax.plot([0, 1], [yb, yb], color=INK, lw=0.8)
    ax.text(0.5, yb - 0.05, "1 s", fontsize=5.5, color=MUTED, ha="center", va="top")
    return t_r


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=Path("results/data_records"), help="output folder")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    d = read(args.data)
    W = 7.09
    HA1, HA2, HB, G = 0.62, 2.55, 2.3, 0.22
    H = HA1 + G + HA2 + G + HB
    fig = plt.figure(figsize=(W, H), dpi=300)

    def axes(y, height):
        return fig.add_axes((0, y / H, 1, height / H))

    ax1 = axes(HB + G + HA2 + G, HA1)
    act = session(ax1, d)
    ax1.text(-0.3, 1.75, "a", fontsize=9, fontweight="bold", va="top", ha="left")
    ax2 = axes(HB + G, HA2)
    window, ya, xl2 = file_content(ax2, d)
    ax2.add_patch(Rectangle((xl2[0], ax2.get_ylim()[0] + 0.05), xl2[1] - xl2[0],
                            ax2.get_ylim()[1] - ax2.get_ylim()[0] - 0.45, fc="none", ec=FAINT, lw=0.8))
    ax3 = axes(0, HB)
    t_r = traces(ax3, d)
    ax3.text(-2.35, 0.75, "b", fontsize=9, fontweight="bold", va="top", ha="left")
    ax3.text(-2.3 + 0.3, 0.75, "sub-R17, active trial 1: 6 s of a block with attention on the pedalling, common clock",
             fontsize=6, color=INK, va="top")

    # wedges: Active 1 -> the file; window -> panel b (figure coordinates)
    def fig_xy(ax, x, y):
        return fig.transFigure.inverted().transform(ax.transData.transform((x, y)))
    for (axa, xa, xb, ya_), (axb, xc, xd, yb_) in (
            ((ax1, act[0], act[1], 0.55), (ax2, xl2[0], xl2[1], ax2.get_ylim()[1] - 0.4)),
            ((ax2, window[0], window[1], ya), (ax3, 0, SECONDS_B, 0.45))):
        p = [fig_xy(axa, xa, ya_), fig_xy(axa, xb, ya_), fig_xy(axb, xd, yb_), fig_xy(axb, xc, yb_)]
        fig.patches.append(Polygon(p, closed=True, fc=PANEL, ec="none", transform=fig.transFigure, zorder=-1))

    for ext in ("pdf", "png"):
        fig.savefig(args.out / f"figure_file.{ext}", dpi=300)
    print(f"written to {args.out}: figure_file.pdf, figure_file.png ({len(t_r)} heartbeats in panel b, "
          f"{len(d['invalid'])} invalid interval(s))")


if __name__ == "__main__":
    main()
