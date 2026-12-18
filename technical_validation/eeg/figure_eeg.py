# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Figure of the technical validation of the EEG and EOG channels.

Draws the figure from the tables written by steps E3, E4 and E6; it does not read the recordings.
Run those steps first.

Panels
    a  Mean power spectrum of the posterior positions (P3, Pz, POz, P4) with eyes open and eyes
       closed: one thin line per participant and the median across participants.
    b  Change of alpha power (8 to 12 Hz) with eyes closed, median across participants, on the scalp.
    c  Change of alpha power at the posterior and at the frontal positions, one line per participant.
    d  Ten seconds of the blink epoch of the participant with the median response of the vertical
       EOG: vertical EOG, AF3, AF4 and Pz, on the same scale.
    e  Change of power at 1 to 5 Hz from rest to blinking, median across participants, on the scalp.
    f  The same change in the vertical EOG, at AF3 and AF4, and over all good scalp channels, one line
       per participant.
    g  Posterior spectrum of the pedalling blocks of the active trial with the median alpha peak, with the
       parameterisation of step E6: full fit and aperiodic component.
    h  Height of the alpha peak above the aperiodic component in every trial, against the highest peak
       found in the 200 noise series of the same trial.

Outputs (``results/eeg/``)
    figure_eeg.pdf  vector version, for the manuscript.
    figure_eeg.png  300 dpi.

Usage, from the root of the repository::

    python -m technical_validation.eeg.figure_eeg [--out DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from multimodal_cycling import eeg
from technical_validation.eeg import shared

MM = 1 / 25.4
WIDTH_MM, HEIGHT_MM = 180, 170            # double-column width of the journal

INK, MUTED, FAINT = "#1f1f1e", "#6b6a64", "#c9c8c1"
EYES_OPEN, EYES_CLOSED = "#2a78d6", "#eb6834"
MAGNITUDE = LinearSegmentedColormap.from_list(  # one hue, light to dark
    "magnitude", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
    "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "svg.fonttype": "none"})


def panel_label(ax, letter: str) -> None:
    ax.text(-0.02, 1.02, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def spectra(ax, table: pd.DataFrame) -> None:
    """Panel a: posterior spectra, eyes open and eyes closed."""
    keep = table.frequency_hz >= 1.0
    table = table[keep]
    for column, colour, name in (("eyes_open_uv2_per_hz", EYES_OPEN, "Eyes open"),
                                 ("eyes_closed_uv2_per_hz", EYES_CLOSED, "Eyes closed")):
        wide = table.pivot(index="frequency_hz", columns="participant", values=column)
        ax.plot(wide.index, wide.values, color=colour, lw=0.4, alpha=0.35)
        ax.plot(wide.index, wide.median(axis=1), color=colour, lw=1.6, label=name)
    ax.axvspan(8, 12, color=FAINT, alpha=0.35, lw=0, zorder=0)
    ax.text(10, 0.97, "8–12 Hz", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6, color=MUTED)
    ax.set_yscale("log")
    ax.set_xlim(1, 40)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power (µV²/Hz)")
    ax.set_title("Posterior positions (P3, Pz, POz, P4)", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.88))


def scalp_positions(labels: list[str]) -> np.ndarray:
    """Flat positions of 10-10 electrodes, as in the usual drawing of a cap.

    The template positions of the 10-05 system are projected around Cz (azimuthal equidistant
    projection on a sphere fitted to them) and scaled so that Fpz, Oz, T7 and T8 fall on a circle of
    radius 1, the outline of the head.
    """
    import mne
    from scipy.optimize import least_squares

    pos = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    fitted = np.array([pos[c] for c in ("Fpz", "Oz", "T7", "T8", "Cz", "Fz", "Pz", "C3", "C4")])
    centre = least_squares(lambda q: np.linalg.norm(fitted - q[:3], axis=1) - q[3], x0=[0, 0, 0, 0.09]).x[:3]
    up = np.asarray(pos["Cz"]) - centre
    up /= np.linalg.norm(up)
    front = np.asarray(pos["Fpz"]) - centre
    front -= front.dot(up) * up
    front /= np.linalg.norm(front)
    right = np.cross(front, up)

    def project(label: str) -> tuple[float, float]:
        v = np.asarray(pos[label]) - centre
        v /= np.linalg.norm(v)
        angle = np.arccos(np.clip(v.dot(up), -1, 1))
        azimuth = np.arctan2(v.dot(front), v.dot(right))
        return angle * np.cos(azimuth), angle * np.sin(azimuth)

    scale_x = 2 / (project("T8")[0] - project("T7")[0])
    scale_front, scale_back = 1 / project("Fpz")[1], -1 / project("Oz")[1]
    flat = np.array([project(label) for label in labels])
    flat[:, 0] *= scale_x
    flat[:, 1] *= np.where(flat[:, 1] > 0, scale_front, scale_back)
    return flat


def scalp_map(ax, table: pd.DataFrame, title: str, highlight: tuple[str, ...]):
    """Panels b and e: median across participants of a change in dB, one disc per electrode.

    The values are not interpolated: the montage has no occipital or temporal electrodes, and an
    interpolated map would either show the polygon of the electrodes or invent values outside it.
    """
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.patches import Circle, Ellipse

    median = table.groupby("channel").change_db.median()
    labels = list(median.index)
    xy = scalp_positions(labels)
    outline = dict(fill=False, color=MUTED, lw=0.8)
    ax.add_patch(Circle((0, 0), 1, **outline))
    ax.plot([-0.09, 0, 0.09], [0.995, 1.1, 0.995], color=MUTED, lw=0.8)          # nose
    for side in (-1, 1):
        ax.add_patch(Ellipse((side * 1.035, 0), 0.07, 0.28, **outline))           # ears
    norm = Normalize(float(np.floor(median.min())), float(np.ceil(median.max())))
    edge = [INK if label in highlight else "white" for label in labels]
    width = [1.0 if label in highlight else 0.4 for label in labels]
    ax.scatter(xy[:, 0], xy[:, 1], c=median.values, cmap=MAGNITUDE, norm=norm, s=30,
               edgecolors=edge, linewidths=width, zorder=3)
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.1, 1.15)
    ax.set_aspect("equal", adjustable="datalim")   # keep the full height of the cell, so the title lines up
    ax.axis("off")
    ax.set_title(title, loc="left", color=INK)
    bar = ax.figure.colorbar(ScalarMappable(norm, MAGNITUDE), ax=ax, shrink=0.7, pad=0.02, aspect=15)
    bar.set_label("Change (dB), median", fontsize=6)
    bar.ax.tick_params(labelsize=6, width=0.6)
    bar.outline.set_linewidth(0.4)


def paired(ax, table: pd.DataFrame, columns: dict[str, str], ylabel: str, title: str) -> None:
    """Panels c and f: one line per participant across conditions, with the median as a tick."""
    x = np.arange(len(columns))
    values = table[list(columns)].to_numpy()
    for row in values:
        ax.plot(x, row, color=FAINT, lw=0.6, marker="o", ms=2.5, mfc=MUTED, mec="none", zorder=1)
    for i, column in enumerate(columns):
        ax.plot([i - 0.22, i + 0.22], [np.median(values[:, i])] * 2, color=INK, lw=1.6, zorder=2)
    ax.axhline(0, color=MUTED, lw=0.5, ls=(0, (2, 2)), zorder=0)
    ax.set_xticks(x, list(columns.values()))
    ax.set_xlim(-0.5, len(columns) - 0.5)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", color=INK)


def blink_traces(ax, example: pd.DataFrame) -> None:
    """Panel d: blink epoch of one participant, the four signals on the same scale."""
    rows = (("vertical_eog_uv", "vEOG"), ("AF3_uv", "AF3"), ("AF4_uv", "AF4"), ("Pz_uv", "Pz"))
    spacing = 250.0
    top = float((example.vertical_eog_uv - example.vertical_eog_uv.median()).max())
    for i, (column, name) in enumerate(rows):
        offset = -i * spacing
        signal = example[column] - example[column].median()
        ax.plot(example.time_s, signal + offset, color=INK, lw=0.5)
        ax.text(-0.3, offset, name, ha="right", va="center", fontsize=6, color=INK)
    ax.plot([10.2, 10.2], [-3 * spacing - 50, -3 * spacing + 50], color=INK, lw=1.0, clip_on=False)
    ax.text(10.35, -3 * spacing, "100 µV", va="center", ha="left", fontsize=6, color=INK)
    ax.plot([8.0, 10.0], [-3 * spacing - 120] * 2, color=INK, lw=1.0, clip_on=False)
    ax.text(9.0, -3 * spacing - 135, "2 s", va="top", ha="center", fontsize=6, color=INK)
    ax.set_xlim(0, 10)
    ax.set_ylim(-3 * spacing - 170, top + 20)
    ax.axis("off")
    ax.set_title(f"Blink block, sub-{example.participant.iloc[0]}", loc="left", color=INK)


def trial_spectrum(ax, example: pd.DataFrame, table: pd.DataFrame) -> None:
    """Panel g: spectrum of one trial with its parameterisation, in µV²/Hz on a log axis as in panel a.

    The height of the peak is a ratio and is given in dB.
    """
    f = example.frequency_hz
    ax.plot(f, 10 ** example.log10_power, color=INK, lw=1.0, label="Spectrum")
    ax.plot(f, 10 ** example.log10_model, color=EYES_CLOSED, lw=1.0, ls=(0, (4, 2)), label="Model fit")
    ax.plot(f, 10 ** example.log10_aperiodic, color=MUTED, lw=1.0, ls=(0, (1, 1.5)), label="Aperiodic (1/f)")
    row = table.loc[table.recording == example.recording.iloc[0]].iloc[0]
    i = int(np.argmin(np.abs(f - row.peak_hz)))
    top, bottom = 10 ** example.log10_model.iloc[i], 10 ** example.log10_aperiodic.iloc[i]
    ax.annotate("", xy=(f.iloc[i], top), xytext=(f.iloc[i], bottom),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=0.7, shrinkA=0, shrinkB=0))
    ax.text(f.iloc[i], bottom / 10 ** 0.25, f"{row.peak_height_db:.1f} dB", fontsize=6, va="top", ha="center", color=INK,
            bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none"))
    ax.set_yscale("log")
    ax.set_xlim(2, 40)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power (µV²/Hz)")
    name = example.recording.iloc[0].replace("_task-", ", ").replace("_run-", " ")
    ax.set_title(f"Pedalling, {name}", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper right")


def trial_peaks(ax, table: pd.DataFrame) -> None:
    """Panel h: alpha peak of every trial against the highest peak of its noise series."""
    trials = table[table.task != "reference"].copy()
    trials["height"] = trials.peak_height_db.where(trials.alpha_peak, 0.0)
    trials = trials.sort_values("height").reset_index(drop=True)
    x = np.arange(len(trials))
    ax.scatter(x, trials.noise_highest_db, marker="_", s=8, color=MUTED, lw=1.0, label="Highest peak in noise", zorder=2)
    present = trials.above_noise.to_numpy()
    ax.scatter(x[present], trials.height[present], s=10, color=INK, lw=0, label="Alpha peak, above noise", zorder=3)
    ax.scatter(x[~present], trials.height[~present], s=12, facecolor="white", edgecolor=INK, lw=0.8,
               label="Alpha peak, not above noise (0 = none)", zorder=3)
    ax.set_xlim(-1, len(trials))
    ax.set_xticks([])
    ax.set_xlabel(f"Trials, ordered by peak height (n = {len(trials)})")
    ax.set_ylabel("Height above 1/f (dB)")
    ax.set_title(f"Alpha peak while pedalling: {int(present.sum())} of {len(trials)} trials above noise",
                 loc="left", color=INK)
    ax.legend(frameon=False, loc="upper left")


def draw(out: Path) -> plt.Figure:
    def read(name: str) -> pd.DataFrame:
        path = out / name
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run steps E1, E3 and E4 first.")
        return pd.read_csv(path)

    alpha, alpha_channels, alpha_spectra = read("alpha_reactivity.csv"), read("alpha_channels.csv"), read("alpha_spectra.csv")
    blinks, blink_channels, blink_example = read("blink_response.csv"), read("blink_channels.csv"), read("blink_example.csv")
    peaks, peak_example = read("alpha_peak.csv"), read("alpha_peak_example.csv")

    figure = plt.figure(figsize=(WIDTH_MM * MM, HEIGHT_MM * MM))
    grid = figure.add_gridspec(3, 3, width_ratios=(1.25, 1.0, 0.7), wspace=0.45, hspace=0.6,
                               left=0.07, right=0.98, top=0.95, bottom=0.05)
    axes = {letter: figure.add_subplot(grid[i, j]) for letter, (i, j) in
            zip("abcdef", [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)])}
    axes["g"] = figure.add_subplot(grid[2, 0])
    axes["h"] = figure.add_subplot(grid[2, 1:])

    spectra(axes["a"], alpha_spectra)
    scalp_map(axes["b"], alpha_channels, "Alpha, eyes closed vs open", eeg.POSTERIOR)
    paired(axes["c"], alpha, {"posterior_change_db": "Posterior", "frontal_change_db": "Frontal"},
           "Alpha change (dB)", "Alpha by region")
    blink_traces(axes["d"], blink_example)
    scalp_map(axes["e"], blink_channels, "1–5 Hz, blinking vs rest", eeg.FRONTAL)
    paired(axes["f"], blinks, {"vertical_eog_change_db": "vEOG", "frontal_change_db": "AF3/AF4",
                               "scalp_median_change_db": "Scalp"}, "Change at 1–5 Hz (dB)", "Blinks by signal")
    trial_spectrum(axes["g"], peak_example, peaks)
    trial_peaks(axes["h"], peaks)
    for letter, ax in axes.items():
        panel_label(ax, letter)
    return figure


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=shared.DEFAULT_OUT, help="folder of the tables and the figure")
    args = parser.parse_args(argv)
    figure = draw(args.out)
    figure.savefig(args.out / "figure_eeg.pdf")
    figure.savefig(args.out / "figure_eeg.png", dpi=300)
    print(f"written {args.out / 'figure_eeg.pdf'} and .png")


if __name__ == "__main__":
    main()
