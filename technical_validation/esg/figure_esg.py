# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Figure of the technical validation of the electrospinography (ESG).

Draws the figure from the tables written by steps S1, S2 and S3; it does not read the recordings.
Run those steps first.

Panels
    a  Five seconds of one electrode of the lumbar grid before and after the removal of the heartbeat
       (ATS), with the beats found on the grid, and the PPG of the hand over the same five seconds with
       its pulses, on the common clock (step S3).
    b  Heart rate of each spinal grid minus that of the PPG, against the heart rate of the PPG, one point
       per recording and grid, with the band of agreement of 3 beats per minute; the pairs outside it are
       labelled by participant (step S1).
    c  Beat-locked average of the lumbar grid of the same recording as panel a, before and after the
       ATS: the electrode of panel a and, faint, the other electrodes (step S3).
    d  Kurtosis ratio KR2 before and after the ATS, one line per recording and grid, with the median
       (step S2).
    e  Coherence between the cervical and the lumbar grid before and after the ATS, median across
       recordings with the interquartile range, from 20 Hz (the high-pass of the chain) to 450 Hz; the
       bins within 2 Hz of a multiple of 50 Hz are left out (step S2).

Outputs (``results/esg/``)
    figure_esg.pdf  vector version, for the manuscript.
    figure_esg.png  300 dpi.

Usage, from the root of the repository::

    python -m technical_validation.esg.figure_esg [--out DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from technical_validation.esg import s1_heartbeat, s2_ats

MM = 1 / 25.4
WIDTH_MM, HEIGHT_MM = 180, 125              # double-column width of the journal, as the synchronisation figure

INK, MUTED, FAINT = "#1f1f1e", "#6b6a64", "#c9c8c1"
AFTER, BEFORE = "#2a78d6", "#eb6834"        # same pair as the figures of the EEG and of the synchronisation
GRID_NAMES = {"M1": "Cervical", "M2": "Lumbar"}
KR2_CEILING = 50.0                          # values above are drawn at the top of panel d (a grid that came loose)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
    "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "svg.fonttype": "none"})


def panel_label(ax, letter: str) -> None:
    ax.text(-0.02, 1.02, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def recording_title(name: str) -> str:
    return name.replace("_task-", ", ").replace("_run-", " ")


def example_traces(ax, example: pd.DataFrame, ppg: pd.DataFrame, events: pd.DataFrame) -> None:
    """Panel a: one lumbar electrode before and after the ATS, and the PPG, with beats and pulses."""
    spacing = 1.15 * float((example.before_uv - example.before_uv.median()).abs().max()) * 2
    rows = (("before_uv", "Before ATS", BEFORE), ("after_uv", "After ATS", AFTER))
    for i, (column, name, colour) in enumerate(rows):
        offset = -i * spacing
        ax.plot(example.time_s, example[column] - example[column].median() + offset, color=colour, lw=0.5)
        ax.text(-0.08, offset, name, ha="right", va="center", fontsize=6, color=INK)
    beats = events[events.kind == "grid beat"].time_s
    top = 0.5 * spacing
    ax.scatter(beats, np.full(len(beats), top), marker="v", s=9, color=INK, lw=0, clip_on=False, zorder=3)
    ax.text(-0.08, top, "Grid beats", ha="right", va="center", fontsize=6, color=INK)

    trace = ppg.ppg.to_numpy()
    scaled = (trace - np.median(trace)) / (np.ptp(trace) or 1.0) * 0.8 * spacing
    offset = -2 * spacing
    ax.plot(ppg.time_s, scaled + offset, color=INK, lw=0.7)
    pulses = events[events.kind == "PPG pulse"].time_s.to_numpy()
    ax.scatter(pulses, np.interp(pulses, ppg.time_s, scaled) + offset, s=8, color=INK, lw=0, zorder=3)
    ax.text(-0.08, offset, "PPG (hand)", ha="right", va="center", fontsize=6, color=INK)

    bar = 10 ** np.floor(np.log10(spacing / 2))           # a round scale bar, about half a row
    if spacing / bar > 4:
        bar *= 2
    ax.plot([5.12, 5.12], [-spacing - bar / 2, -spacing + bar / 2], color=INK, lw=1.0, clip_on=False)
    ax.text(5.2, -spacing, f"{bar:g} µV", va="center", ha="left", fontsize=6, color=INK)
    ax.plot([4.0, 5.0], [offset - 0.62 * spacing] * 2, color=INK, lw=1.0, clip_on=False)
    ax.text(4.5, offset - 0.68 * spacing, "1 s", va="top", ha="center", fontsize=6, color=INK)
    ax.set_xlim(0, 5)
    ax.set_ylim(offset - 0.75 * spacing, top + 0.1 * spacing)
    ax.axis("off")
    electrode = example.electrode.iloc[0].split("_")[-1].lstrip("0")
    ax.set_title(f"Lumbar grid, electrode {electrode}, {recording_title(example.recording.iloc[0])}", loc="left", color=INK)


def heart_rates(ax, table: pd.DataFrame) -> None:
    """Panel b: heart rate of each grid minus that of the PPG, against the heart rate of the PPG.

    The band marks the agreement of 3 beats per minute; the pairs outside it are labelled by participant."""
    both = table.dropna(subset=["heart_rate_esg_bpm", "heart_rate_ppg_bpm"]).copy()
    both["difference"] = both.heart_rate_esg_bpm - both.heart_rate_ppg_bpm
    limit = s1_heartbeat.AGREEMENT_BPM
    agree = both.difference.abs() <= limit
    low = 5 * np.floor(both.heart_rate_ppg_bpm.min() / 5) - 2
    high = 5 * np.ceil(both.heart_rate_ppg_bpm.max() / 5) + 2
    ax.axhspan(-limit, limit, color=FAINT, alpha=0.5, lw=0, zorder=0)
    ax.axhline(0, color=MUTED, lw=0.5, ls=(0, (2, 2)), zorder=1)
    for grid, style in (("M1", dict(facecolor="white", edgecolor=AFTER, lw=0.7, s=14)),
                        ("M2", dict(facecolor=AFTER, edgecolor="none", s=8))):
        g = both[both.grid == grid]
        ax.scatter(g.heart_rate_ppg_bpm, g.difference, zorder=2 if grid == "M1" else 3,
                   label=f"{GRID_NAMES[grid]} grid (n = {len(g)})", **style)
    outside = both[~agree]
    for participant, g in outside.groupby("participant"):
        grids = ", ".join(sorted({GRID_NAMES[v].lower() for v in g.grid}))
        text = f"sub-{participant}, {grids} ({len(g)})"
        if g.difference.mean() < 0:            # below the band: label to the left of the lowest point
            row = g.loc[g.difference.idxmin()]
            ax.annotate(text, (row.heart_rate_ppg_bpm, row.difference), xytext=(-7, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=6, color=INK)
        else:                                  # above the band: label to the right of the highest point
            row = g.loc[g.difference.idxmax()]
            ax.annotate(text, (row.heart_rate_ppg_bpm, row.difference), xytext=(6, 3), textcoords="offset points",
                        ha="left", va="bottom", fontsize=6, color=INK)
    ax.text(high, limit, f"±{limit:.0f}", ha="right", va="bottom", fontsize=6, color=MUTED)
    ax.set_xlim(low, high)
    ax.set_ylim(min(-limit * 2, both.difference.min() - 7), max(limit * 2, both.difference.max() + 5))
    ax.set_xlabel("Heart rate, PPG (beats/min)")
    ax.set_ylabel("Grid minus PPG (beats/min)")
    ax.set_title(f"Heart rate: {int(agree.sum())} of {len(both)} within ±{limit:.0f} beats/min", loc="left", color=INK)
    ax.legend(frameon=False, loc="center left", handletextpad=0.2)


def averages(ax, average: pd.DataFrame) -> None:
    """Panel c: beat-locked average of the lumbar grid, before and after the ATS."""
    shown = average.electrode.iloc[0]
    for label, a in average.groupby("average_electrode"):
        if label == shown:
            continue
        ax.plot(a.lag_ms, a.before_uv, color=BEFORE, lw=0.3, alpha=0.25)
        ax.plot(a.lag_ms, a.after_uv, color=AFTER, lw=0.3, alpha=0.25)
    a = average[average.average_electrode == shown]
    ax.plot(a.lag_ms, a.before_uv, color=BEFORE, lw=1.2, label=f"Before ATS ({np.ptp(a.before_uv):.0f} µV)")
    ax.plot(a.lag_ms, a.after_uv, color=AFTER, lw=1.2, label=f"After ATS ({np.ptp(a.after_uv):.0f} µV)")
    ax.axvline(0, color=MUTED, lw=0.5, ls=(0, (2, 2)), zorder=0)
    reach = float(np.abs(a.before_uv).max())
    ax.set_ylim(-1.15 * reach, 1.75 * reach)               # room for the legend above the beat
    ax.set_xlim(a.lag_ms.min(), a.lag_ms.max())
    ax.set_xlabel("Time from beat (ms)")
    ax.set_ylabel("Amplitude (µV)")
    ax.set_title("Beat-locked average, same recording", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.0), handlelength=1.2)


def kurtosis(ax, table: pd.DataFrame) -> None:
    """Panel d: KR2 before and after the ATS, one line per recording, two groups (cervical, lumbar)."""
    done = table.dropna(subset=["kr2_before", "kr2_after"])
    off_scale = 0
    for i, grid in enumerate(("M1", "M2")):
        g = done[done.grid == grid]
        x = np.array([3 * i, 3 * i + 1])
        values = g[["kr2_before", "kr2_after"]].to_numpy()
        high = values.max(axis=1) > KR2_CEILING
        off_scale += int(high.sum())
        for row in np.clip(values[~high], None, KR2_CEILING):
            ax.plot(x, row, color=FAINT, lw=0.5, marker="o", ms=2.0, mfc=MUTED, mec="none", zorder=1)
        for j in range(2):
            ax.plot([x[j] - 0.25, x[j] + 0.25], [np.median(values[:, j])] * 2, color=INK, lw=1.6, zorder=2)
        ax.text(3 * i + 0.5, -0.14, f"{GRID_NAMES[grid]} (n = {len(g)})", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=6, color=INK)
    ax.set_yscale("log")
    ax.set_xticks([0, 1, 3, 4], ["Before", "After", "Before", "After"])
    ax.set_xlim(-0.6, 4.6)
    ax.set_ylabel("KR2 (median over electrodes)")
    title = "Cardiac contamination (KR2)"
    ax.set_title(title, loc="left", color=INK)
    if off_scale:
        ax.text(0.0, -0.24, f"{off_scale} lumbar recording off scale (grid loose)", transform=ax.transAxes,
                ha="left", va="top", fontsize=6, color=MUTED)


def coherence(ax, spectra: pd.DataFrame) -> None:
    """Panel e: cervical-lumbar coherence before and after the ATS, median and interquartile range."""
    f_all = np.sort(spectra.frequency_hz.unique())
    keep = (f_all >= 20) & (f_all <= 450) & (np.abs(((f_all + 25) % 50) - 25) > 2)
    n = spectra.recording.nunique()
    for column, colour, name in (("coherence_filtered", BEFORE, "Before ATS"), ("coherence_ats", AFTER, "After ATS")):
        wide = spectra.pivot(index="frequency_hz", columns="recording", values=column).reindex(f_all)
        q = wide.quantile([0.25, 0.5, 0.75], axis=1).T
        q[~keep] = np.nan
        ax.fill_between(f_all, q[0.25], q[0.75], color=colour, alpha=0.2, lw=0)
        ax.plot(f_all, q[0.5], color=colour, lw=1.2, label=name)
    ax.axvspan(*s2_ats.BANDS_HZ["20-45"], color=FAINT, alpha=0.35, lw=0, zorder=0)
    ax.text(30, 0.97, "20–45 Hz", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6, color=MUTED)
    ax.set_xscale("log")
    ax.set_xlim(20, 450)
    ax.set_xticks([20, 50, 100, 200, 400], ["20", "50", "100", "200", "400"])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Coherence, cervical to lumbar")
    ax.set_title(f"Cervical–lumbar coherence (n = {n})", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.9))


def draw(out: Path) -> plt.Figure:
    def read(name: str) -> pd.DataFrame:
        path = out / name
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run steps S1, S2 and S3 first.")
        return pd.read_csv(path)

    heartbeat, ats, spectra = read("heartbeat.csv"), read("ats.csv"), read("ats_coherence.csv")
    example, ppg, events, average = (read("esg_example.csv"), read("esg_example_ppg.csv"),
                                     read("esg_example_events.csv"), read("esg_example_average.csv"))

    figure = plt.figure(figsize=(WIDTH_MM * MM, HEIGHT_MM * MM))
    grid = figure.add_gridspec(2, 3, width_ratios=(1.0, 0.8, 1.2), wspace=0.62, hspace=0.55,
                               left=0.11, right=0.98, top=0.94, bottom=0.11)
    axes = {"a": figure.add_subplot(grid[0, 0:2]), "b": figure.add_subplot(grid[0, 2]),
            "c": figure.add_subplot(grid[1, 0]), "d": figure.add_subplot(grid[1, 1]), "e": figure.add_subplot(grid[1, 2])}

    example_traces(axes["a"], example, ppg, events)
    heart_rates(axes["b"], heartbeat)
    averages(axes["c"], average)
    kurtosis(axes["d"], ats)
    coherence(axes["e"], spectra)
    for letter, ax in axes.items():
        panel_label(ax, letter)
    return figure


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=s2_ats.DEFAULT_OUT, help="folder of the tables and the figure")
    args = parser.parse_args(argv)
    figure = draw(args.out)
    figure.savefig(args.out / "figure_esg.pdf")
    figure.savefig(args.out / "figure_esg.png", dpi=300)
    print(f"written {args.out / 'figure_esg.pdf'} and .png")


if __name__ == "__main__":
    main()
