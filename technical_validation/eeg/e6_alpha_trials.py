# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""E6 - Is the alpha rhythm still present in the EEG while the participant pedals?

Step E3 shows the alpha rhythm at rest, in the reference block. This step asks whether it can still
be told apart from the background during the trials, where pedalling adds movement artefacts. A
spectral peak is a property of rhythmic brain activity: broadband noise and the aperiodic (1/f)
component of the EEG have none.

For every recording, the scalp channels are high-pass filtered at 1 Hz and re-referenced to the
average of the good channels (step E1). The power spectrum of each epoch, without its first 2 s and
its last second, is estimated with Welch's method in 4 s segments and averaged over the posterior
positions (P3, Pz, POz and P4) and over the epochs of the recording. The epochs are those of
pedalling in the trials (100 and 101) and, for comparison, rest with the eyes open (201) and with the
eyes closed (202) in the reference block. The spectrum is then parameterised between 2 and 40 Hz
with the method of Donoghue et al. (Nat. Neurosci. 23, 1655-1665, 2020) with its default settings
(``multimodal_cycling.eeg.alpha_peak``), and the largest peak with its centre between 8 and 12 Hz is
kept.

With its default settings the method also finds small peaks in spectra without any rhythm. Each
peak is therefore compared with those found in noise that has no rhythm: 200 series of Gaussian noise
with the 1/f exponent fitted to the same recording, cut into epochs of the same lengths and analysed
in the same way (filter, Welch, parameterisation). The alpha rhythm counts as present when the peak
of the recording is higher than the highest peak of its 200 noise series. Each noise series is a
single channel, which keeps more variance than the average of four channels and so makes the
comparison stricter.

This step feeds the sentence on the alpha rhythm during the trials of "Technical Validation,
Electroencephalography".

Outputs (``results/eeg/``)
    alpha_peak.csv          one row per recording and condition.
    alpha_peak_summary.txt  counts by condition.
    alpha_peak_example.csv  spectrum, full fit and aperiodic component of the active trial with the median
                            peak height, for the figure.

Usage, from the root of the repository::

    python -m technical_validation.eeg.e6_alpha_trials [--data DIR] [--out DIR] [--jobs N] [--example-only]

``--example-only`` reads ``alpha_peak.csv`` from a previous run and writes only the example.
"""
from __future__ import annotations

import argparse
import zlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from multimodal_cycling import dataset, eeg
from technical_validation.eeg import shared

HIGH_PASS_HZ = 1.0
SEGMENT_S = 4.0                  # 0.25 Hz resolution, as the default peak width of the parameterisation needs
NOISE_SERIES = 200
RANDOM_SEED = 20261116
CONDITIONS = {"reference": {"eyes open": (shared.EYES_OPEN,), "eyes closed": (shared.EYES_CLOSED,)},
              "passive": {"pedalling": shared.PEDALLING}, "active": {"pedalling": shared.PEDALLING}}


def mean_spectrum(epochs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Spectrum averaged over the columns of each epoch and over the epochs."""
    spectra = []
    for x in epochs:
        frequencies, spectrum = eeg.power_spectrum(x, segment_s=SEGMENT_S)
        spectra.append(spectrum.mean(axis=1))
    return frequencies, np.mean(spectra, axis=0)


def noise_peaks(lengths: list[int], exponent: float, rng: np.random.Generator) -> np.ndarray:
    """Height (dB) of the largest 8-12 Hz peak in each of the noise series; 0 where none is found."""
    heights = np.zeros(NOISE_SERIES)
    for i in range(NOISE_SERIES):
        epochs = []
        for n in lengths:
            pad = int(3 * eeg.RATE_HZ)                            # the 3 s left out of each epoch are filtered too
            noise = eeg.high_pass(eeg.aperiodic_noise(n + pad, exponent, rng)[:, None], HIGH_PASS_HZ)
            epochs.append(noise[2 * int(eeg.RATE_HZ):2 * int(eeg.RATE_HZ) + n])
        result = eeg.alpha_peak(*mean_spectrum(epochs))
        heights[i] = result["peak_height_db"] if result["alpha_peak"] else 0.0
    return heights


def measure(recording: dataset.Recording, bad: dict[str, set[str]]) -> list[dict]:
    """One row per condition of a recording."""
    x = shared.read(recording, bad)
    y = eeg.average_reference(eeg.high_pass(x.eeg, HIGH_PASS_HZ), x.good)
    posterior = x.index(eeg.POSTERIOR)
    rng = np.random.default_rng([RANDOM_SEED, zlib.crc32(recording.name.encode())])   # same series on every run
    rows = []
    for condition, codes in CONDITIONS[recording.task].items():
        spans = [(start, stop) for code, start, stop in x.epochs if code in codes]
        if recording.task == "reference":
            spans = spans[:1]                                     # the reference block has one epoch of each
        epochs = [y[eeg.epoch_samples(x.timestamps, start, stop)][:, posterior] for start, stop in spans]
        result = eeg.alpha_peak(*mean_spectrum(epochs))
        null = noise_peaks([len(e) for e in epochs], result["aperiodic_exponent"], rng)
        height = result["peak_height_db"] if result["alpha_peak"] else 0.0
        row = dict(participant=recording.participant, task=recording.task, run=recording.run,
                   recording=recording.name, condition=condition, epochs=len(spans))
        row.update(result)
        row.update(noise_highest_db=float(null.max()), noise_95th_db=float(np.percentile(null, 95)),
                   above_noise=bool(height > null.max()))
        rows.append(row)
    return rows


def example(recording: dataset.Recording, bad: dict[str, set[str]]) -> pd.DataFrame:
    """Posterior spectrum of the pedalling blocks of one trial, with its parameterisation (log10 power)."""
    x = shared.read(recording, bad)
    y = eeg.average_reference(eeg.high_pass(x.eeg, HIGH_PASS_HZ), x.good)
    posterior = x.index(eeg.POSTERIOR)
    epochs = [y[eeg.epoch_samples(x.timestamps, start, stop)][:, posterior]
              for code, start, stop in x.epochs if code in shared.PEDALLING]
    model = eeg.spectral_model(*mean_spectrum(epochs))
    return pd.DataFrame(dict(participant=recording.participant, recording=recording.name, frequency_hz=model.freqs,
                             log10_power=model.power_spectrum, log10_model=model.fooofed_spectrum_,
                             log10_aperiodic=eeg.aperiodic_fit(model)))


def summarise(table: pd.DataFrame) -> str:
    lines = [f"Alpha peak (centre 8-12 Hz) above the aperiodic component, posterior positions; "
             f"present = higher than the highest of {NOISE_SERIES} noise series"]
    groups = (("rest, eyes open", (table.task == "reference") & (table.condition == "eyes open")),
              ("rest, eyes closed", (table.task == "reference") & (table.condition == "eyes closed")),
              ("passive trials", table.task == "passive"), ("active trials", table.task == "active"),
              ("all trials", table.task != "reference"))
    for name, mask in groups:
        group = table[mask]
        present = group[group.above_noise]
        lines.append(f"  {name}: present in {len(present)} of {len(group)}; height of those present median "
                     f"{present.peak_height_db.median():.1f} dB (range {present.peak_height_db.min():.1f} to "
                     f"{present.peak_height_db.max():.1f}); centre {present.peak_hz.min():.1f} to {present.peak_hz.max():.1f} Hz; "
                     f"highest noise peak median {group.noise_highest_db.median():.2f} dB (max {group.noise_highest_db.max():.2f}); "
                     f"fit R2 min {group.fit_r_squared.min():.3f}")
    trials = table[table.task != "reference"]
    lines += ["", "Trials without the alpha rhythm: " + (", ".join(
                  f"{r.recording} ({r.peak_height_db:.1f} dB vs {r.noise_highest_db:.2f})" if r.alpha_peak else f"{r.recording} (no peak)"
                  for r in trials[~trials.above_noise].itertuples()) or "none"),
              "Trials with the alpha rhythm, by participant: " + ", ".join(
                  f"{p} {int(g.above_noise.sum())}/{len(g)}" for p, g in trials.groupby("participant"))]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=shared.DEFAULT_OUT, help="folder for the tables")
    parser.add_argument("--jobs", type=int, default=4, help="recordings processed in parallel")
    parser.add_argument("--example-only", action="store_true", help="write only the example, from alpha_peak.csv")
    args = parser.parse_args(argv)

    bad = shared.load_bad_channels(args.out)
    recordings = dataset.recordings(args.data, tasks=("reference", "passive", "active"))
    if args.example_only:
        table = pd.read_csv(args.out / "alpha_peak.csv")
    else:
        with ProcessPoolExecutor(args.jobs) as pool:
            table = pd.DataFrame([row for rows in pool.map(partial(measure, bad=bad), recordings) for row in rows])
        table.round(4).to_csv(args.out / "alpha_peak.csv", index=False)
        summary = summarise(table)
        (args.out / "alpha_peak_summary.txt").write_text(summary + "\n", encoding="utf-8")
        print(summary)

    # Example for the figure: the active trial in the middle of the ranking of the peak height.
    trials = table[table.task == "active"].assign(height=lambda t: t.peak_height_db.fillna(0.0)).sort_values("height")
    middle = trials.iloc[len(trials) // 2].recording
    example(next(r for r in recordings if r.name == middle), bad).to_csv(
        args.out / "alpha_peak_example.csv", index=False, float_format="%.6g")
    print(f"example: {middle}")


if __name__ == "__main__":
    main()
