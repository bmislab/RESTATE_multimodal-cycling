# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""E4 - Do the EOG and the frontal EEG channels record the blinks?

In the reference block, the participant blinks repeatedly for 30 s (epoch 203). A blink is a large,
slow potential of ocular origin: it must appear in the vertical EOG, and in the EEG it must be
largest at the electrodes closest to the eyes, which in this montage are AF3 and AF4.

The scalp channels are high-pass filtered at 0.5 Hz, the line noise is removed with notch filters
and they are re-referenced to the average of the good channels (step E1). The vertical EOG is the
difference between the electrodes above and below the right eye, with the same high-pass filter.
Power spectra are estimated with Welch's method in 2 s segments, in the blink epoch and in the rest
with the eyes open (epoch 201), both without their first 2 s and their last second. The change of
power between 1 and 5 Hz from rest to blinking is given in decibels.

This step feeds the sentence on blinks of "Technical Validation, Electroencephalography", the column
"Blinks" of its table and panels c and d of its figure.

Outputs (``results/eeg/``)
    blink_response.csv  one row per participant.
    blink_channels.csv  change of power of every good channel.
    blink_example.csv   10 s of the blink epoch of the participant with the median change of the
                        vertical EOG: vertical EOG, AF3, AF4 and Pz.

Usage, from the root of the repository::

    python -m technical_validation.eeg.e4_blinks [--data DIR] [--out DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from multimodal_cycling import dataset, eeg
from technical_validation.eeg import shared

HIGH_PASS_HZ = 0.5
BLINK_BAND_HZ = (1.0, 5.0)
EXAMPLE_SECONDS = 10.0
EXAMPLE_CHANNELS = ("AF3", "AF4", "Pz")


def prepare(recording: dataset.Recording, bad: dict[str, set[str]]) -> tuple[shared.LiveAmpRecording, np.ndarray, np.ndarray]:
    """Read a reference block and return it with its filtered scalp channels and vertical EOG."""
    x = shared.read(recording, bad)
    scalp = eeg.average_reference(eeg.remove_line_noise(eeg.high_pass(x.eeg, HIGH_PASS_HZ)), x.good)
    vertical_eog = eeg.high_pass(x.eog["EOG_VU"] - x.eog["EOG_VD"], HIGH_PASS_HZ)
    return x, scalp, vertical_eog


def measure(recording: dataset.Recording, bad: dict[str, set[str]]) -> tuple[dict, pd.DataFrame]:
    """Change of low-frequency power from rest to blinking in one reference block."""
    x, scalp, vertical_eog = prepare(recording, bad)
    rest = eeg.epoch_samples(x.timestamps, *eeg.first_epoch(x.epochs, shared.EYES_OPEN))
    blinks = eeg.epoch_samples(x.timestamps, *eeg.first_epoch(x.epochs, shared.BLINKS))

    frequencies, scalp_rest = eeg.power_spectrum(scalp[rest])
    _, scalp_blinks = eeg.power_spectrum(scalp[blinks])
    change = eeg.change_db(eeg.band_power(frequencies, scalp_blinks, *BLINK_BAND_HZ),
                           eeg.band_power(frequencies, scalp_rest, *BLINK_BAND_HZ))
    _, eog_rest = eeg.power_spectrum(vertical_eog[rest])
    _, eog_blinks = eeg.power_spectrum(vertical_eog[blinks])
    eog_change = eeg.change_db(eeg.band_power(frequencies, eog_blinks, *BLINK_BAND_HZ),
                               eeg.band_power(frequencies, eog_rest, *BLINK_BAND_HZ))

    good = np.flatnonzero(x.good)
    largest = good[np.argmax(change[good])]
    row = dict(participant=recording.participant, recording=recording.name, good_channels=len(good),
               vertical_eog_change_db=float(eog_change), frontal_change_db=float(np.mean(change[x.index(eeg.FRONTAL)])),
               scalp_median_change_db=float(np.median(change[good])), largest_increase_channel=x.labels[largest],
               largest_increase_db=float(change[largest]), largest_increase_is_frontal=x.labels[largest] in eeg.FRONTAL)
    per_channel = pd.DataFrame(dict(participant=recording.participant, channel=[x.labels[i] for i in good],
                                    change_db=change[good]))
    return row, per_channel


def example(recording: dataset.Recording, bad: dict[str, set[str]]) -> pd.DataFrame:
    """First 10 s of the blink epoch (after the 2 s left out) of one participant."""
    x, scalp, vertical_eog = prepare(recording, bad)
    blinks = eeg.epoch_samples(x.timestamps, *eeg.first_epoch(x.epochs, shared.BLINKS))
    samples = slice(blinks.start, blinks.start + int(EXAMPLE_SECONDS * eeg.RATE_HZ))
    columns = dict(participant=recording.participant, time_s=np.arange(samples.stop - samples.start) / eeg.RATE_HZ,
                   vertical_eog_uv=vertical_eog[samples])
    columns.update({f"{channel}_uv": scalp[samples, x.labels.index(channel)] for channel in EXAMPLE_CHANNELS})
    return pd.DataFrame(columns)


def summarise(table: pd.DataFrame) -> str:
    lines = [f"{len(table)} participants, blinking against rest, power at {BLINK_BAND_HZ[0]:.0f}-{BLINK_BAND_HZ[1]:.0f} Hz",
             f"vertical EOG: median {table.vertical_eog_change_db.median():+.1f} dB "
             f"(range {table.vertical_eog_change_db.min():+.1f} to {table.vertical_eog_change_db.max():+.1f})",
             f"AF3 and AF4: median {table.frontal_change_db.median():+.1f} dB; "
             f"all good scalp channels: median {table.scalp_median_change_db.median():+.1f} dB",
             f"largest increase of the scalp at AF3 or AF4 in {int(table.largest_increase_is_frontal.sum())} of {len(table)}", "",
             table.drop(columns="recording").round(1).to_string(index=False)]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=shared.DEFAULT_OUT, help="folder for the tables")
    args = parser.parse_args(argv)

    bad = shared.load_bad_channels(args.out)
    recordings = dataset.recordings(args.data, tasks=("reference",))
    results = [measure(recording, bad) for recording in recordings]
    table = pd.DataFrame([row for row, _ in results])

    # Example for the figure: the participant in the middle of the ranking of the vertical EOG.
    middle = table.sort_values("vertical_eog_change_db").iloc[len(table) // 2].recording
    chosen = next(recording for recording in recordings if recording.name == middle)

    table.round(4).to_csv(args.out / "blink_response.csv", index=False)
    pd.concat([channels for _, channels in results], ignore_index=True).round(4).to_csv(args.out / "blink_channels.csv", index=False)
    example(chosen, bad).round(3).to_csv(args.out / "blink_example.csv", index=False)
    summary = summarise(table)
    (args.out / "blink_response_summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
