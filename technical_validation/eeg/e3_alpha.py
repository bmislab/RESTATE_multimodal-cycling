# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""E3 - Does the EEG show the alpha rhythm when the eyes close?

The increase of the alpha rhythm over posterior regions when the eyes are closed is the classic
sign that scalp electrodes record brain activity. The reference block of every session has 30 s of
rest with the eyes open (epoch 201) followed by 30 s with the eyes closed (epoch 202).

The scalp channels are band-pass filtered between 1 and 40 Hz and re-referenced to the average of
the good channels (step E1). For each epoch, without its first 2 s and its last second, the power
spectrum is estimated with Welch's method in 2 s segments. The change of alpha power (8 to 12 Hz)
from eyes open to eyes closed is given in decibels for every channel, for the posterior positions of
the montage (P3, Pz, POz and P4; it has no occipital electrodes) and for the frontal ones (AF3 and
AF4). The posterior and frontal changes are also given with the recorded reference (left earlobe),
without re-referencing, because the average of 28 channels with no occipital or temporal sites is not
a neutral reference.

This step feeds the sentence on the alpha rhythm of "Technical Validation, Electroencephalography",
the column "Alpha" of its table and panels a and b of its figure.

Outputs (``results/eeg/``)
    alpha_reactivity.csv  one row per participant.
    alpha_channels.csv    change of alpha power of every good channel.
    alpha_spectra.csv     mean spectrum of the posterior positions, eyes open and eyes closed.

Usage, from the root of the repository::

    python -m technical_validation.eeg.e3_alpha [--data DIR] [--out DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from multimodal_cycling import dataset, eeg
from technical_validation.eeg import shared

BAND_PASS_HZ = (1.0, 40.0)
ALPHA_HZ = (8.0, 12.0)
PEAK_SEARCH_HZ = (7.0, 13.0)
SPECTRUM_UP_TO_HZ = 40.0


def measure(recording: dataset.Recording, bad: dict[str, set[str]]) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Change of alpha power with eyes closed in one reference block."""
    x = shared.read(recording, bad)
    y = eeg.average_reference(eeg.band_pass(x.eeg, *BAND_PASS_HZ), x.good)
    frequencies, eyes_open = eeg.power_spectrum(y[eeg.epoch_samples(x.timestamps, *eeg.first_epoch(x.epochs, shared.EYES_OPEN))])
    _, eyes_closed = eeg.power_spectrum(y[eeg.epoch_samples(x.timestamps, *eeg.first_epoch(x.epochs, shared.EYES_CLOSED))])

    alpha_open = eeg.band_power(frequencies, eyes_open, *ALPHA_HZ)
    alpha_closed = eeg.band_power(frequencies, eyes_closed, *ALPHA_HZ)
    change = eeg.change_db(alpha_closed, alpha_open)
    posterior, frontal = x.index(eeg.POSTERIOR), x.index(eeg.FRONTAL)
    good = np.flatnonzero(x.good)
    largest = good[np.argmax(change[good])]
    search = (frequencies >= PEAK_SEARCH_HZ[0]) & (frequencies <= PEAK_SEARCH_HZ[1])
    posterior_closed = eyes_closed[:, posterior].mean(axis=1)

    # The same changes with the recorded reference (left earlobe), to see whether they depend on the
    # average reference, which is not neutral with 28 channels and no occipital or temporal sites.
    z = eeg.band_pass(x.eeg, *BAND_PASS_HZ)
    _, open_ear = eeg.power_spectrum(z[eeg.epoch_samples(x.timestamps, *eeg.first_epoch(x.epochs, shared.EYES_OPEN))])
    _, closed_ear = eeg.power_spectrum(z[eeg.epoch_samples(x.timestamps, *eeg.first_epoch(x.epochs, shared.EYES_CLOSED))])
    alpha_open_ear = eeg.band_power(frequencies, open_ear, *ALPHA_HZ)
    alpha_closed_ear = eeg.band_power(frequencies, closed_ear, *ALPHA_HZ)

    row = dict(participant=recording.participant, recording=recording.name, good_channels=len(good),
               posterior_change_db=float(eeg.change_db(alpha_closed[posterior].mean(), alpha_open[posterior].mean())),
               frontal_change_db=float(eeg.change_db(alpha_closed[frontal].mean(), alpha_open[frontal].mean())),
               peak_hz=float(frequencies[search][np.argmax(posterior_closed[search])]),
               channels_increasing=int(np.sum(change[good] > 0)),
               largest_increase_channel=x.labels[largest], largest_increase_db=float(change[largest]),
               largest_increase_is_posterior=x.labels[largest] in eeg.POSTERIOR,
               posterior_change_ear_db=float(eeg.change_db(alpha_closed_ear[posterior].mean(), alpha_open_ear[posterior].mean())),
               frontal_change_ear_db=float(eeg.change_db(alpha_closed_ear[frontal].mean(), alpha_open_ear[frontal].mean())))
    per_channel = pd.DataFrame(dict(participant=recording.participant, channel=[x.labels[i] for i in good],
                                    change_db=change[good]))
    keep = frequencies <= SPECTRUM_UP_TO_HZ
    spectra = pd.DataFrame(dict(participant=recording.participant, frequency_hz=frequencies[keep],
                                eyes_open_uv2_per_hz=eyes_open[keep][:, posterior].mean(axis=1),
                                eyes_closed_uv2_per_hz=posterior_closed[keep]))
    return row, per_channel, spectra


def summarise(table: pd.DataFrame) -> str:
    lines = [f"{len(table)} participants, eyes closed against eyes open, alpha power ({ALPHA_HZ[0]:.0f}-{ALPHA_HZ[1]:.0f} Hz)",
             f"posterior change: median {table.posterior_change_db.median():+.1f} dB "
             f"(range {table.posterior_change_db.min():+.1f} to {table.posterior_change_db.max():+.1f}); "
             f"positive in {int((table.posterior_change_db > 0).sum())} of {len(table)}",
             f"frontal change: median {table.frontal_change_db.median():+.1f} dB",
             f"posterior change larger than frontal change in "
             f"{int((table.posterior_change_db > table.frontal_change_db).sum())} of {len(table)}",
             f"largest increase at a posterior position in {int(table.largest_increase_is_posterior.sum())} of {len(table)}",
             f"alpha peak with eyes closed: {table.peak_hz.min():.1f} to {table.peak_hz.max():.1f} Hz",
             f"with the recorded reference (left earlobe): posterior change median {table.posterior_change_ear_db.median():+.1f} dB, "
             f"positive in {int((table.posterior_change_ear_db > 0).sum())} of {len(table)}; posterior larger than frontal in "
             f"{int((table.posterior_change_ear_db > table.frontal_change_ear_db).sum())} of {len(table)}", "",
             table.drop(columns="recording").round(1).to_string(index=False)]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=shared.DEFAULT_OUT, help="folder for the tables")
    args = parser.parse_args(argv)

    bad = shared.load_bad_channels(args.out)
    results = [measure(recording, bad) for recording in dataset.recordings(args.data, tasks=("reference",))]
    table = pd.DataFrame([r[0] for r in results])

    table.round(4).to_csv(args.out / "alpha_reactivity.csv", index=False)
    pd.concat([r[1] for r in results], ignore_index=True).round(4).to_csv(args.out / "alpha_channels.csv", index=False)
    pd.concat([r[2] for r in results], ignore_index=True).to_csv(args.out / "alpha_spectra.csv", index=False, float_format="%.6g")
    summary = summarise(table)
    (args.out / "alpha_reactivity_summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
