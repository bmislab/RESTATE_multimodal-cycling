# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Figure of the technical validation of the leg HD-EMG.

Draws the figure from the tables written by steps N1, N2, A1 and A2; it does not read the recordings.
Run those steps first.

Panels
    a  Spectrum at rest (eyes open, reference block) of the grid over the vastus lateralis and of the grid
       over the gastrocnemius lateralis, monopolar and single differential: median across sessions of the
       median over the channels, with the interquartile range across sessions (step N2). The power-line
       peak of each derivation, as measured by step N1, is written next to it.
    b  Activation of each grid by the contractions of the quadriceps (x) and by those of the gastrocnemius (y),
       in dB over rest, one point per participant and grid. The grid over the vastus lateralis should fall
       below the diagonal (more with the quadriceps) and the grid over the gastrocnemius lateralis above it;
       the points on the other side are labelled (step A1).
    c  Change of level of each grid, in dB, one point per participant: passive trials over rest (does the
       movement of the legs alone add signal?) and active over passive trials (does the signal grow with
       effort?), with the medians and the band of 3 dB (step A1).
    d  Envelope of each grid over the revolution of the pedals in the session closest to the median of
       all sessions (modulation of both grids and delay between them), each trial a line, active and
       passive, in microvolts with a scale for each grid. The start of a revolution is a crossing of the
       angle of the thigh probe, not a fixed crank angle, and can differ between trials, so each trial is
       rotated to put the peak of the vastus at 90 degrees (step A2).
    e  Delay of the peak of the gastrocnemius after that of the vastus, one row per participant: each
       active trial (small points) and the circular mean of the participant (large point); the dashed line
       is the circular mean across participants. The participant of panel d is in bold (step A2).

Outputs (``results/emg/``)
    figure_hdemg.pdf  vector version, for the manuscript.
    figure_hdemg.png  300 dpi.

Usage, from the root of the repository::

    python -m technical_validation.emg.figure_hdemg [--out DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from technical_validation.emg import n1_rest_noise

MM = 1 / 25.4
WIDTH_MM, HEIGHT_MM = 180, 125              # double-column width of the journal, as the other figures

INK, MUTED, FAINT = "#1f1f1e", "#6b6a64", "#c9c8c1"
BLUE, ORANGE = "#2a78d6", "#eb6834"         # same pair as the figures of the EEG, ESG and synchronisation
MUSCLES = {"M3": "Vastus lateralis", "M4": "Gastrocnemius lateralis"}
SHORT = {"M3": "Vastus", "M4": "Gastrocnemius"}
OWN = {"M3": "quadriceps", "M4": "gastrocnemius"}
OTHER = {"M3": "gastrocnemius", "M4": "quadriceps"}
STYLE = {"M3": dict(facecolor=BLUE, edgecolor="none", s=12),
         "M4": dict(facecolor="white", edgecolor=BLUE, lw=0.8, s=14)}
BAND_DB = 3.0
PEAK_BIN = 9                                # panel d: each trial is rotated so that the peak of the vastus is at 90 degrees

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
    "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "svg.fonttype": "none"})


def panel_label(ax, letter: str, x: float = -0.02) -> None:
    ax.text(x, 1.02, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def circular_mean(degrees) -> tuple[float, float]:
    z = np.exp(1j * np.deg2rad(np.asarray(degrees, float))).mean()
    return float(np.rad2deg(np.angle(z)) % 360), float(abs(z))


def spectra(ax, table: pd.DataFrame, noise: pd.DataFrame, probe: str, first: bool) -> None:
    """Panel a: rest spectrum of one grid, monopolar and single differential."""
    g = table[(table.probe == probe) & (table.frequency_hz >= 10) & (table.frequency_hz <= 460)]
    n = noise[(noise.probe == probe)].dropna(subset=["line_mono_db"])
    for derivation, colour, name, column in (("monopolar", ORANGE, "Monopolar", "line_mono_db"),
                                             ("single differential", BLUE, "Single differential", "line_sd_db")):
        wide = g[g.derivation == derivation].pivot(index="frequency_hz", columns="recording", values="psd_uv2_hz")
        q = wide.quantile([0.25, 0.5, 0.75], axis=1).T
        ax.fill_between(q.index, q[0.25], q[0.75], color=colour, alpha=0.2, lw=0)
        ax.plot(q.index, q[0.5], color=colour, lw=0.9, label=f"{name}, 50 Hz {n[column].median():+.1f} dB")
    ax.set_yscale("log")
    ax.set_xlim(0, 460)
    ax.set_xticks([0, 50, 150, 250, 350, 450])
    ax.set_xlabel("Frequency (Hz)")
    if first:
        ax.set_ylabel("Power at rest (µV²/Hz)")
    ax.set_title(f"{MUSCLES[probe]} (n = {wide.shape[1]})", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper right", handlelength=1.2)


def activation(ax, act: pd.DataFrame) -> None:
    """Panel b: activation by the contractions of the quadriceps against those of the gastrocnemius, one
    point per participant and grid. The grid over each muscle should fall on the side of its own muscle."""
    values = act.dropna(subset=["quadriceps", "gastrocnemius"])
    reach = np.ceil(max(values.quadriceps.max(), values.gastrocnemius.max()) / 5) * 5 + 1
    low = min(-2.0, values[["quadriceps", "gastrocnemius"]].min().min() - 1)
    ax.plot([low, reach], [low, reach], color=MUTED, lw=0.5, ls=(0, (2, 2)), zorder=0)
    for probe, side in (("M3", "below"), ("M4", "above")):
        g = values[values.probe == probe]
        right_side = g[OWN[probe]] > g[OTHER[probe]]
        ax.scatter(g.quadriceps, g.gastrocnemius, zorder=2,
                   label=f"{SHORT[probe]} grid, {int(right_side.sum())} of {len(g)}", **STYLE[probe])
        for _, r in g[~right_side].iterrows():
            ax.annotate(f"sub-{r.participant}", (r.quadriceps, r.gastrocnemius), xytext=(3, 3),
                        textcoords="offset points", ha="left", va="bottom", fontsize=6, color=INK)
    ax.text(low + 6.5, reach - 0.6, "more with gastrocnemius", ha="left", va="top", fontsize=6, color=MUTED)
    ax.text(reach - 0.6, low + 0.4, "more with quadriceps", ha="right", va="bottom", fontsize=6, color=MUTED)
    ax.set_xlim(low, reach)
    ax.set_ylim(low, reach)
    ax.set_aspect("equal")
    ax.set_xlabel("Quadriceps contractions (dB)")
    ax.set_ylabel("Gastrocnemius contractions (dB)")
    ax.set_title("Voluntary contractions", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), handletextpad=0.2, borderaxespad=0.0, ncol=1)


def level_changes(ax, table: pd.DataFrame, act: pd.DataFrame) -> None:
    """Panel c: passive over rest and active over passive, in dB, one point per participant and grid."""
    trials = table[table.epoch == "trial"].dropna(subset=["rms_uv"])
    rest = act.set_index(["participant", "probe"]).rest_uv
    rows = []
    for i, (name, upper, lower) in enumerate((("Passive over rest", "passive", "rest"),
                                              ("Active over passive", "active", "passive"))):
        for j, probe in enumerate(("M3", "M4")):
            per = trials[trials.probe == probe].groupby(["participant", "task"]).rms_uv.median().unstack()
            per["rest"] = [rest.get((p, probe), np.nan) for p in per.index]
            db = (20 * np.log10(per[upper] / per[lower])).dropna()
            y = 3 * i + j
            jitter = (np.arange(len(db)) % 3 - 1) * 0.12
            ax.scatter(db, y + jitter, zorder=2, **STYLE[probe])
            ax.plot([db.median()] * 2, [y - 0.35, y + 0.35], color=INK, lw=1.6, zorder=3)
            ax.text(1.01, y, f"{db.median():+.1f} dB", transform=ax.get_yaxis_transform(), ha="left", va="center",
                    fontsize=6, color=INK, clip_on=False)
            for p, v in db[db > 15].items():
                ax.annotate(f"sub-{p}", (v, y), xytext=(-3, 4), textcoords="offset points",
                            ha="right", va="bottom", fontsize=6, color=INK)
            rows.append((y, f"{SHORT[probe]}"))
        ax.text(3.6, 3 * i - 0.55, name, ha="left", va="center", fontsize=6, color=MUTED)
    ax.axvspan(-BAND_DB, BAND_DB, color=FAINT, alpha=0.5, lw=0, zorder=0)
    ax.axvline(0, color=MUTED, lw=0.5, ls=(0, (2, 2)), zorder=1)
    ax.set_yticks([y for y, _ in rows], [t for _, t in rows])
    ax.set_ylim(4.6, -0.9)
    ax.set_xlim(-5, 24)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Change of level (dB)")
    ax.set_title(f"Trials: grey band ±{BAND_DB:.0f} dB", loc="left", color=INK)


def example_session(cycle: pd.DataFrame) -> str:
    """The participant whose active trials are closest to the median of all participants: modulation of
    both grids and delay of the gastrocnemius (sum of ranks of the absolute differences)."""
    a = cycle[cycle.task == "active"].dropna(subset=["delay_gl_after_vl_deg"])
    per = a.groupby("participant").agg(m3=("M3_modulation", "median"), m4=("M4_modulation", "median"),
                                       d=("delay_gl_after_vl_deg", lambda x: circular_mean(x)[0]))
    centre, _ = circular_mean(per.d)
    score = ((per.m3 - per.m3.median()).abs().rank() + (per.m4 - per.m4.median()).abs().rank()
             + ((per.d - centre + 180) % 360 - 180).abs().rank())
    return str(score.idxmin())


def revolution(axes, profiles: pd.DataFrame, participant: str) -> None:
    """Panel d: envelope over the revolution, every trial of one session, a scale for each grid."""
    p = profiles[profiles.participant == participant]
    shift = {}
    for recording, t in p[p.probe == "M3"].groupby("recording"):
        peak = int(t.sort_values("bin").envelope_uv.to_numpy().argmax())
        shift[recording] = PEAK_BIN - peak
    for ax, probe in zip(axes, ("M3", "M4")):
        q = p[p.probe == probe]
        n_active = 0
        for (recording, task), t in q.groupby(["recording", "task"]):
            t = t.sort_values("bin")
            y = np.roll(t.envelope_uv.to_numpy(), shift[recording])
            x = np.r_[0, t.phase_deg.to_numpy(), 360]
            y = np.r_[(y[0] + y[-1]) / 2, y, (y[0] + y[-1]) / 2]      # closes the revolution at 0 and 360 degrees
            if task == "active":
                n_active += 1
                ax.plot(x, y, color=BLUE, lw=0.9, label="Active" if n_active == 1 else None)
            else:
                ax.plot(x, y, color=MUTED, lw=0.8, ls=(0, (3, 1.5)),
                        label="Passive" if not ax.get_legend_handles_labels()[1].count("Passive") else None)
        ax.set_ylim(0, None)
        ax.set_xlim(0, 360)
        ax.set_xticks([0, 90, 180, 270, 360])
        ax.set_ylabel("µV")
        ax.text(0.02, 0.97, SHORT[probe], transform=ax.transAxes, ha="left", va="top", fontsize=6, color=INK)
    axes[0].tick_params(labelbottom=False)
    axes[0].legend(frameon=False, loc="upper right", handlelength=1.6, borderaxespad=0.1)
    axes[1].set_xlabel("Revolution (degrees; vastus peak at 90°)")
    axes[0].set_title(f"One session (sub-{participant})", loc="left", color=INK)


def delays(ax, cycle: pd.DataFrame, example: str) -> None:
    """Panel e: delay of the peak of the gastrocnemius after that of the vastus, one row per participant:
    each active trial (small) and the circular mean of the participant (large)."""
    a = cycle[cycle.task == "active"].dropna(subset=["delay_gl_after_vl_deg"])
    means = a.groupby("participant").delay_gl_after_vl_deg.apply(lambda x: circular_mean(x)[0]).sort_values()
    centre, length = circular_mean(means)
    for row, (participant, mean) in enumerate(means.items()):
        trials = a[a.participant == participant].delay_gl_after_vl_deg.to_numpy()
        near = mean + (trials - mean + 180) % 360 - 180          # each trial on the side of the mean
        ax.scatter(near, np.full(len(near), row), s=6, color=MUTED, edgecolor="none", zorder=2)
        ax.scatter([mean], [row], s=16, color=BLUE, edgecolor="none", zorder=3)
    ax.axvline(centre, color=INK, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.text(centre, len(means) - 0.2, f"{centre:.0f}°", ha="center", va="bottom", fontsize=6, color=INK)
    ax.set_yticks(range(len(means)), [f"sub-{p}" for p in means.index])
    for label in ax.get_yticklabels():
        if label.get_text() == f"sub-{example}":
            label.set_color(INK)
            label.set_fontweight("bold")
    ax.set_ylim(-0.7, len(means) + 0.4)
    ax.set_xlim(0, 360)
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.tick_params(axis="y", length=0, labelsize=5.5)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Gastrocnemius after vastus (degrees)")
    ax.set_title("Delay between the peaks", loc="left", color=INK)


def draw(out: Path) -> plt.Figure:
    def read(name: str) -> pd.DataFrame:
        path = out / name
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run steps N1, N2, A1 and A2 first.")
        return pd.read_csv(path)

    noise, spectrum = read("rest_noise.csv"), read("rest_spectra.csv")
    activation_table, act = read("activation.csv"), read("activation_participants.csv")
    cycle, profiles = read("pedal_cycle.csv"), read("pedal_cycle_profiles.csv")

    figure = plt.figure(figsize=(WIDTH_MM * MM, HEIGHT_MM * MM))
    grid = figure.add_gridspec(2, 3, width_ratios=(1.0, 1.0, 0.85), wspace=0.42, hspace=0.62,
                               left=0.1, right=0.975, top=0.94, bottom=0.1)
    a1, a2 = figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1])
    b = figure.add_subplot(grid[0, 2])
    c = figure.add_subplot(grid[1, 0])
    middle = grid[1, 1].subgridspec(2, 1, hspace=0.15)
    d1 = figure.add_subplot(middle[0])
    d2 = figure.add_subplot(middle[1], sharex=d1)
    e = figure.add_subplot(grid[1, 2])

    spectra(a1, spectrum, noise, "M3", first=True)
    spectra(a2, spectrum, noise, "M4", first=False)
    a2.sharey(a1)
    activation(b, act)
    level_changes(c, activation_table, act)
    example = example_session(cycle)
    revolution((d1, d2), profiles, example)
    delays(e, cycle, example)
    for letter, ax in (("a", a1), ("b", b), ("c", c), ("d", d1)):
        panel_label(ax, letter)
    panel_label(e, "e", x=-0.18)
    return figure


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=n1_rest_noise.DEFAULT_OUT, help="folder of the tables and the figure")
    args = parser.parse_args(argv)
    figure = draw(args.out)
    figure.savefig(args.out / "figure_hdemg.pdf")
    figure.savefig(args.out / "figure_hdemg.png", dpi=300)
    print(f"written {args.out / 'figure_hdemg.pdf'} and .png")


if __name__ == "__main__":
    main()
