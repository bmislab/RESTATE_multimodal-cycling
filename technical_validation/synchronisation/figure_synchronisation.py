# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Figure of the technical validation of the synchronisation.

Draws the figure from the tables written by steps T2 to T6; it does not read the recordings.
Run those steps first.

Panels
    a  LiveAmp to SyncStation: error of the line fitted to the first 60% of the shared pulses of a
       recording when it predicts the remaining 40% (block test), by participant, against the error
       that the 4 ms sampling period of the LiveAmp produces on its own (4/sqrt(12) ms).
    b  The same test for the line of each MUOVI probe, by probe, against the error of sampling both
       devices at 2000 Hz (0.5 * sqrt(2/12) ms). Pairs aligned with the SyncMini train in a second colour.
    c  Setup offset of the LSL time stamps of each device: time stamp of a SyncMini pulse in the data of
       the device minus time stamp of its marker, median of each recording (Shimmer: the flash in the
       PPG, usable synchronisation recordings only).
    d  Latency of the beat-locked EEG average relative to the heartbeat detected on the lumbar grid,
       by participant. Open circles: recordings whose largest peak lies on the other side of the beat
       from the participant's median latency (a change of the dominant peak; see step T6).

Outputs (``results/synchronisation/``)
    figure_synchronisation.pdf  vector version, for the manuscript.
    figure_synchronisation.png  300 dpi.

Usage, from the root of the repository::

    python -m technical_validation.synchronisation.figure_synchronisation [--out DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results" / "synchronisation"
BROKEN = "sub-R02_task-sync_run-1"          # LSL time stamps invalid after a data loss (left out of panel c)

MM = 1 / 25.4
WIDTH_MM, HEIGHT_MM = 180, 125              # double-column width of the journal

INK, MUTED, FAINT = "#1f1f1e", "#6b6a64", "#c9c8c1"
MAIN, SECOND = "#2a78d6", "#eb6834"         # same pair as the EEG figure
FLOOR = MUTED
PROBES = {"M1": "Cervical", "M2": "Lumbar", "M3": "Vastus\nlateralis", "M4": "Gastrocnemius\nlateralis"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
    "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "svg.fonttype": "none"})


def panel_label(ax, letter: str) -> None:
    ax.text(-0.02, 1.02, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def strip(ax, x: float, values, rng, colour: str = MAIN, width: float = 0.3, median: bool = True, **marker) -> None:
    """One column of jittered points, with the median as a horizontal tick."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    style = dict(s=7, color=colour, lw=0, alpha=0.8, zorder=2) | marker
    ax.scatter(x + rng.uniform(-width, width, len(values)), values, **style)
    if median and len(values):
        ax.plot([x - width - 0.06, x + width + 0.06], [np.median(values)] * 2, color=INK, lw=1.2, zorder=3)


def floor_line(ax, value: float, text: str) -> None:
    """Error expected from the sampling period alone, as a dashed line named in the legend."""
    ax.axhline(value, color=FLOOR, lw=0.8, ls=(0, (3, 2)), zorder=1, label=text)


def draw(out: Path) -> plt.Figure:
    def read(name: str) -> pd.DataFrame:
        path = out / name
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run steps T2 to T6 first.")
        return pd.read_csv(path)

    liveamp = read("liveamp_syncstation.csv").dropna(subset=["block_rms_ms"])
    probes = read("probe_alignment.csv").dropna(subset=["block_rms_ms"])
    stamps = read("lsl_time_stamps.csv")
    stamps = stamps[stamps.recording != BROKEN]
    shimmer = read("shimmer_offset.csv")
    shimmer = shimmer[shimmer.usable]
    beats = read("heartbeat_latency.csv")
    beats = beats[beats.usable]
    participants = sorted(beats.participant.unique())
    rng = np.random.default_rng(0)

    figure = plt.figure(figsize=(WIDTH_MM * MM, HEIGHT_MM * MM))
    grid = figure.add_gridspec(2, 2, wspace=0.28, hspace=0.5, left=0.075, right=0.985, top=0.94, bottom=0.11)
    a, b, c, d = (figure.add_subplot(grid[i, j]) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)))

    # a. LiveAmp to SyncStation.
    for k, participant in enumerate(participants):
        strip(a, k, liveamp[liveamp.participant == participant].block_rms_ms, rng)
    floor_line(a, 4 / np.sqrt(12), f"expected from 4 ms sampling alone ({4 / np.sqrt(12):.2f} ms)")
    a.legend(frameon=False, loc="upper right")
    a.set_xticks(range(len(participants)), participants)
    a.set_ylim(0, 2.7)
    a.set_ylabel("Held-out error (ms RMS)")
    a.set_title(f"LiveAmp to SyncStation (n = {len(liveamp)} recordings)", loc="left", color=INK)

    # b. MUOVI probes to SyncStation.
    for k, probe in enumerate(PROBES):
        group = probes[probes.probe == probe]
        strip(b, k, group[group.aligned_with == "syncstation"].block_rms_ms, rng)
        strip(b, k, group[group.aligned_with == "syncmini"].block_rms_ms, rng, colour=SECOND, median=False, s=9)
    floor_line(b, 0.5 * np.sqrt(2 / 12), f"expected from 2000 Hz sampling alone ({0.5 * np.sqrt(2 / 12):.2f} ms)")
    b.set_yscale("log")
    b.set_ylim(0.1, 6)
    b.set_yticks([0.1, 0.2, 0.5, 1, 2, 5], ["0.1", "0.2", "0.5", "1", "2", "5"])
    b.minorticks_off()
    b.set_xticks(range(len(PROBES)), list(PROBES.values()))
    b.set_ylabel("Held-out error (ms RMS)")
    b.set_title(f"MUOVI probes to SyncStation (n = {len(probes)} recording–probe pairs)", loc="left", color=INK)
    b.scatter([], [], s=9, color=MAIN, lw=0, label="aligned with the SyncStation train")
    b.scatter([], [], s=9, color=SECOND, lw=0, label="aligned with the SyncMini train")
    b.legend(frameon=False, loc="upper left")

    # c. Setup offset of the LSL time stamps.
    columns = [("LiveAmp", stamps.liveamp_setup_offset_ms), ("SyncStation", stamps.syncstation_setup_offset_ms),
               ("Shimmer", shimmer.smooth_offset_median_ms)]       # the offset used by the synchronised streams (T5)
    for k, (_, values) in enumerate(columns):
        strip(c, k, values, rng)
    c.set_xticks(range(len(columns)), [f"{name}\n(n = {int(values.notna().sum())})" for name, values in columns])
    c.set_ylim(0, 145)
    c.set_ylabel("Delay of the time stamps\nafter the marker (ms)")
    c.set_title("Setup offset of the LSL time stamps", loc="left", color=INK)

    # d. Heartbeat in the EEG.
    for k, participant in enumerate(participants):
        group = beats[beats.participant == participant]
        late = group.latency_ms.median() >= 0
        swapped = (group.latency_ms >= 0) != late
        strip(d, k, group.latency_ms[~swapped], rng, width=0.25)
        strip(d, k, group.latency_ms[swapped], rng, width=0.0, median=False, facecolor="white", edgecolor=MAIN,
              lw=0.8, s=12, color=None)
    d.axhline(0, color=FAINT, lw=0.6, zorder=0)
    d.set_xticks(range(len(participants)), participants)
    d.set_ylim(-20, 20)
    d.set_ylabel("Latency of the beat-locked\nEEG average (ms)")
    d.set_title(f"Heartbeat in the EEG (n = {len(beats)} recordings)", loc="left", color=INK)
    d.scatter([], [], s=12, facecolor="white", edgecolor=MAIN, lw=0.8, label="largest peak on the other side")
    d.legend(frameon=False, loc="lower left", handletextpad=0.1)

    for letter, ax in zip("abcd", (a, b, c, d)):
        panel_label(ax, letter)
    return figure


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder of the tables and the figure")
    args = parser.parse_args(argv)
    figure = draw(args.out)
    figure.savefig(args.out / "figure_synchronisation.pdf")
    figure.savefig(args.out / "figure_synchronisation.png", dpi=300)
    print(f"written {args.out / 'figure_synchronisation.pdf'} and .png")


if __name__ == "__main__":
    main()
