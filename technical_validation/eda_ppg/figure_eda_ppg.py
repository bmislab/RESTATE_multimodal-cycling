# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Figure of the technical validation of the electrodermal activity (EDA) and of the photoplethysmogram (PPG).

Draws the figure from the tables written by steps D0 to D3; it does not read the recordings.
Run those steps first.

Panels
    a  Skin conductance of one participant during the six brief voluntary contractions of the
       reference block (shaded), raw (faint) and low-pass filtered at 1 Hz, with the response measured
       after each contraction (step D3; participant chosen by rule, see D3).
    b  Response of the skin conductance to each contraction by its order in the block, one line per
       participant and the median across participants, with the criterion of 0.05 µS; on the left, the
       same measure at three times of the eyes-open rest without any event (step D1).
    c  Five seconds of the PPG of the trial with the most clipping among those whose windows all met
       the quality rules, with the top of the range of the sensor and the pulses found (step D3).
    d  Heart rate of the PPG minus that of the lumbar grid in windows of 10 s, against the heart rate
       of the lumbar grid, with the band of agreement of 3 beats per minute; windows that met the
       quality rules of Orphanidou et al. (2015) and windows marked by them (steps D0 and D2).

Outputs (``results/eda_ppg/``)
    figure_eda_ppg.pdf  vector version, for the manuscript.
    figure_eda_ppg.png  300 dpi.

Usage, from the root of the repository::

    python -m technical_validation.eda_ppg.figure_eda_ppg [--out DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from technical_validation.eda_ppg import d0_shimmer_quality as d0
from technical_validation.eda_ppg import d1_eda_ppg as d1

MM = 1 / 25.4
WIDTH_MM, HEIGHT_MM = 180, 115              # double-column width of the journal, as the other figures

INK, MUTED, FAINT = "#1f1f1e", "#6b6a64", "#c9c8c1"
RAW, SHADE = "#a3a29b", "#dce9f8"           # panel a: raw conductance (grey) over the light blue shading of the contractions
MAIN, MARKED = "#2a78d6", "#eb6834"         # same pair as the other figures of the technical validation
AGREEMENT_BPM = 3.0
D_LIMIT_BPM = 25.0                          # differences beyond are drawn at the edge of panel d

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
    "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "svg.fonttype": "none"})


def panel_label(ax, letter: str) -> None:
    ax.text(-0.02, 1.02, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def eda_example(ax, eda: pd.DataFrame, events: pd.DataFrame, name: str) -> None:
    """Panel a: conductance during the contractions of the reference block."""
    for r in events.itertuples():
        ax.axvspan(r.start_s, r.stop_s, color=SHADE, lw=0, zorder=0)
    ax.plot(eda.time_s, eda.eda_us, color=RAW, lw=0.5, zorder=1, label="Raw")
    ax.plot(eda.time_s, eda.eda_filtered_us, color=INK, lw=0.9, zorder=2, label="Low-pass 1 Hz")
    top = float(eda.eda_us.max())
    span = top - float(eda.eda_us.min())
    for r in events.itertuples():
        ax.text((r.start_s + r.stop_s) / 2, top + 0.06 * span, f"{r.response_us:.3f}", ha="center", va="bottom",
                fontsize=6, color=MAIN if r.response_us >= d1.SCR_MIN_US else MUTED)
    ax.text(0.5, top + 0.06 * span, "Response\n(µS)", ha="left", va="bottom", fontsize=6, color=INK, linespacing=1.0)
    ax.set_ylim(None, top + 0.2 * span)
    ax.set_xlim(0, float(eda.time_s.max()))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Skin conductance (µS)")
    ax.set_title(f"Skin conductance during six brief contractions, {name}", loc="left", color=INK)
    ax.legend(frameon=False, loc="lower right", handlelength=1.2)


def responses(ax, table: pd.DataFrame) -> None:
    """Panel b: response to each contraction by order, and the rest controls."""
    contractions = table[table.event.str.startswith("contraction")]
    controls = table[table.event == "rest control"]
    for _, g in contractions.groupby("participant"):
        g = g.sort_values("order")
        ax.plot(g.order, g.response_us, color=FAINT, lw=0.7, marker="o", ms=1.8, zorder=1)
    median = contractions.groupby("order").response_us.median()
    ax.plot(median.index, median.values, color=MAIN, lw=1.4, marker="o", ms=3, zorder=3,
            label=f"Median ({contractions.participant.nunique()} participants)")
    rng = np.random.default_rng(0)                  # fixed horizontal spread of the rest points
    ax.scatter(np.full(len(controls), 0.0) + rng.uniform(-0.15, 0.15, len(controls)), controls.response_us,
               s=5, color=MUTED, lw=0, zorder=2)
    ax.axhline(d1.SCR_MIN_US, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.text(6.3, d1.SCR_MIN_US, f"{d1.SCR_MIN_US:g} µS", ha="left", va="center", fontsize=6, color=MUTED)
    ax.axhline(0, color=FAINT, lw=0.5, zorder=0)
    ax.set_xticks(range(0, 7), ["Rest"] + [str(k) for k in range(1, 7)])
    ax.set_xlim(-0.5, 6.2)
    ax.set_xlabel("Contraction (order in the block)")
    ax.set_ylabel("Response (µS)")
    first = contractions[contractions.order == 1].response_us
    ax.set_title(f"SCR to the first contraction in {int((first >= d1.SCR_MIN_US).sum())} of {len(first)}", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper right")


def ppg_example(ax, ppg: pd.DataFrame, pulses: pd.DataFrame, name: str) -> None:
    """Panel c: clipped PPG and the pulses found in it."""
    ceiling = d0.PPG_CEILING_MV + 0.1          # 2795.6 mV, the first value counted as the top of the range
    ax.axhline(ceiling, color=MARKED, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.text(float(ppg.time_s.max()), ceiling, "top of the range", ha="right", va="bottom", fontsize=6, color=MARKED)
    ax.plot(ppg.time_s, ppg.ppg_mv, color=INK, lw=0.8, zorder=2)
    t = pulses.time_s.to_numpy()
    ax.scatter(t, np.interp(t, ppg.time_s, ppg.ppg_mv), s=10, color=MAIN, lw=0, zorder=3)
    low = float(ppg.ppg_mv.min())
    ax.set_ylim(low - 0.05 * (ceiling - low), ceiling + 0.18 * (ceiling - low))
    ax.set_xlim(0, float(ppg.time_s.max()))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("PPG (mV)")
    ax.set_title(f"Clipped PPG and the pulses found in it, {name}", loc="left", color=INK)


def heart_rate_windows(ax, windows: pd.DataFrame) -> None:
    """Panel d: heart rate of the PPG minus that of the lumbar grid, per window of 10 s."""
    w = windows[windows.reference.astype(bool)].copy()
    w["difference"] = w.heart_rate_ppg_bpm - w.heart_rate_spine_bpm
    shown = w.difference.clip(-D_LIMIT_BPM, D_LIMIT_BPM)
    ax.axhspan(-AGREEMENT_BPM, AGREEMENT_BPM, color=FAINT, alpha=0.5, lw=0, zorder=0)
    ax.axhline(0, color=MUTED, lw=0.5, ls=(0, (2, 2)), zorder=1)
    for passed, colour, z, text in ((True, MAIN, 2, "Met the rules"), (False, MARKED, 3, "Marked")):
        g = w.ok.astype(bool) == passed
        agree = int((w.difference[g].abs() <= AGREEMENT_BPM).sum())
        ax.scatter(w.heart_rate_spine_bpm[g], shown[g], s=3 if passed else 6, color=colour, lw=0, alpha=0.6 if passed else 0.9,
                   zorder=z, label=f"{text}: {agree} of {int(g.sum())} within ±{AGREEMENT_BPM:.0f}")
    off = int((w.difference.abs() > D_LIMIT_BPM).sum())
    ax.set_ylim(-D_LIMIT_BPM - 2, D_LIMIT_BPM + 9)
    ax.set_xlabel("Heart rate, lumbar grid (beats/min)")
    ax.set_ylabel("PPG minus lumbar grid (beats/min)")
    total = int((w.difference.abs() <= AGREEMENT_BPM).sum())
    ax.set_title(f"Heart rate in 10 s windows: {total} of {len(w)} within ±{AGREEMENT_BPM:.0f}", loc="left", color=INK)
    ax.legend(frameon=False, loc="lower right", markerscale=2, handletextpad=0.2)
    if off:
        ax.text(0.01, 0.99, f"{off} beyond ±{D_LIMIT_BPM:.0f}, drawn at the edge", transform=ax.transAxes,
                ha="left", va="top", fontsize=6, color=MUTED)


def recording_title(name: str) -> str:
    return name.replace("_task-", ", ").replace("_run-", " ")


def draw(out: Path) -> plt.Figure:
    def read(name: str) -> pd.DataFrame:
        path = out / name
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run steps D0 to D3 first.")
        return pd.read_csv(path)

    summary = (out / "example_summary.txt").read_text(encoding="utf-8").splitlines()
    eda_name = recording_title(summary[0].split(";")[0].split(": ")[1])
    ppg_name = recording_title(summary[1].split(";")[0].split(": ")[1])

    figure = plt.figure(figsize=(WIDTH_MM * MM, HEIGHT_MM * MM))
    grid = figure.add_gridspec(2, 2, width_ratios=(1.55, 1.0), wspace=0.28, hspace=0.6,
                               left=0.075, right=0.97, top=0.94, bottom=0.1)
    axes = {"a": figure.add_subplot(grid[0, 0]), "b": figure.add_subplot(grid[0, 1]),
            "c": figure.add_subplot(grid[1, 0]), "d": figure.add_subplot(grid[1, 1])}
    eda_example(axes["a"], read("example_eda.csv"), read("example_eda_events.csv"), eda_name)
    responses(axes["b"], read("eda_responses.csv"))
    ppg_example(axes["c"], read("example_ppg.csv"), read("example_ppg_pulses.csv"), ppg_name)
    heart_rate_windows(axes["d"], read("ppg_against_esg.csv"))
    for letter, ax in axes.items():
        panel_label(ax, letter)
    return figure


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=d0.DEFAULT_OUT, help="folder of the tables and the figure")
    args = parser.parse_args(argv)
    figure = draw(args.out)
    figure.savefig(args.out / "figure_eda_ppg.pdf")
    figure.savefig(args.out / "figure_eda_ppg.png", dpi=300)
    print(f"written {args.out / 'figure_eda_ppg.pdf'} and .png")


if __name__ == "__main__":
    main()
