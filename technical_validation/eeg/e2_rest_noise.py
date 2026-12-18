# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""E2 - How noisy is the EEG at rest?

For each participant, the 30 s of rest with the eyes open of the reference block (epoch 201) are
taken, without their first 2 s and their last second. The scalp channels are high-pass filtered at
1 Hz, re-referenced to the average of the good channels (step E1), and their power spectrum is
estimated with Welch's method in 2 s segments.

The signal-to-noise ratio of each channel is the ratio of the power between 1 and 60 Hz to the power
above 60 Hz, as Ishmakhametov et al. (Sci. Data 13, 1158, 2026) define it for the EEG. They take
10 dB as the threshold of acceptable quality for mobile recordings. At 250 Hz, the band above 60 Hz
ends at the Nyquist frequency, 125 Hz.

The figure is not used in the paper. The LiveAmp applies a third-order sinc low-pass filter with a
-3 dB frequency of 65 Hz at 250 Hz, so the band taken as noise is attenuated by the amplifier itself
(about -7 dB at 100 Hz and -12 dB at 125 Hz) and the ratio is larger than the noise of the electrodes
alone would give. It is kept to compare the recordings with datasets that report the same measure.

Outputs (``results/eeg/``)
    rest_noise.csv           one row per participant.
    rest_noise_channels.csv  one row per participant and good channel.

Usage, from the root of the repository::

    python -m technical_validation.eeg.e2_rest_noise [--data DIR] [--out DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from multimodal_cycling import dataset, eeg
from technical_validation.eeg import shared

HIGH_PASS_HZ = 1.0
THRESHOLD_DB = 10.0              # "field" threshold of Ishmakhametov et al.


def measure(recording: dataset.Recording, bad: dict[str, set[str]]) -> tuple[dict, pd.DataFrame]:
    """Signal-to-noise ratio of the good channels of one reference block."""
    x = shared.read(recording, bad)
    start, stop = eeg.first_epoch(x.epochs, shared.EYES_OPEN)
    rest = eeg.high_pass(x.eeg, HIGH_PASS_HZ)[eeg.epoch_samples(x.timestamps, start, stop)][:, x.good]
    rest = rest - rest.mean(axis=1, keepdims=True)
    frequencies, spectrum = eeg.power_spectrum(rest)
    snr = eeg.signal_to_noise_db(frequencies, spectrum)
    channels = [label for label, good in zip(x.labels, x.good) if good]
    row = dict(participant=recording.participant, recording=recording.name, good_channels=len(channels),
               seconds=len(rest) / eeg.RATE_HZ, snr_median_db=float(np.median(snr)), snr_min_db=float(snr.min()),
               snr_max_db=float(snr.max()), channels_at_threshold=int(np.sum(snr >= THRESHOLD_DB)))
    per_channel = pd.DataFrame(dict(participant=recording.participant, channel=channels, snr_db=snr))
    return row, per_channel


def summarise(table: pd.DataFrame, per_channel: pd.DataFrame) -> str:
    lines = [f"{len(table)} participants, eyes-open rest of the reference block",
             f"median over channels, by participant: median {table.snr_median_db.median():.1f} dB "
             f"(range {table.snr_median_db.min():.1f} to {table.snr_median_db.max():.1f})",
             f"participants with a median of at least {THRESHOLD_DB:.0f} dB: "
             f"{int((table.snr_median_db >= THRESHOLD_DB).sum())} of {len(table)}",
             f"channels at or above {THRESHOLD_DB:.0f} dB: {int((per_channel.snr_db >= THRESHOLD_DB).sum())} of "
             f"{len(per_channel)} ({100 * (per_channel.snr_db >= THRESHOLD_DB).mean():.1f} %)", "",
             table.drop(columns="recording").round(1).to_string(index=False)]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=shared.DEFAULT_OUT, help="folder for the tables")
    args = parser.parse_args(argv)

    bad = shared.load_bad_channels(args.out)
    results = [measure(recording, bad) for recording in dataset.recordings(args.data, tasks=("reference",))]
    table = pd.DataFrame([row for row, _ in results])
    per_channel = pd.concat([channels for _, channels in results], ignore_index=True)

    table.round(4).to_csv(args.out / "rest_noise.csv", index=False)
    per_channel.round(4).to_csv(args.out / "rest_noise_channels.csv", index=False)
    summary = summarise(table, per_channel)
    (args.out / "rest_noise_summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
