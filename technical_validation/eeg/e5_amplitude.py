# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""E5 - How often does the EEG exceed 100 microvolts, at rest and while pedalling?

A peak-to-peak amplitude above 100 microvolts in any electrode is the criterion with which
Perez-Blanco et al. (Sci. Data 13, 931, 2026) discard noisy EEG epochs. Here it is used only to
describe the recordings: the same criterion is applied, in the same way, to the rest with the eyes
open of the reference block (epoch 201) and to the pedalling blocks of every trial (epochs 100 and
101), so that the two can be compared. Nothing is removed from the dataset.

The scalp channels are band-pass filtered between 1 and 40 Hz and re-referenced to the average of
the good channels of the recording (step E1). Each epoch, without its first 2 s and its last second,
is cut into consecutive windows of 1 s, and a window counts when the peak-to-peak amplitude of any
good channel exceeds 100 microvolts.

This step feeds the sentence on movement artefacts of the Usage Notes.

Outputs (``results/eeg/``)
    amplitude_criterion.csv  one row per recording.

Usage, from the root of the repository::

    python -m technical_validation.eeg.e5_amplitude [--data DIR] [--out DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from multimodal_cycling import dataset, eeg
from technical_validation.eeg import shared

BAND_PASS_HZ = (1.0, 40.0)
THRESHOLD_UV = 100.0
WINDOW_S = 1.0


def measure(recording: dataset.Recording, bad: dict[str, set[str]]) -> dict:
    """Share of 1 s windows above the threshold in the rest epoch or in the pedalling epochs."""
    x = shared.read(recording, bad)
    y = eeg.average_reference(eeg.band_pass(x.eeg, *BAND_PASS_HZ), x.good)[:, x.good]
    codes = (shared.EYES_OPEN,) if recording.task == "reference" else shared.PEDALLING
    if recording.task == "reference":
        spans = [eeg.first_epoch(x.epochs, shared.EYES_OPEN)]
    else:
        spans = [(start, stop) for code, start, stop in x.epochs if code in codes]
    above = np.concatenate([eeg.windows_above(y[eeg.epoch_samples(x.timestamps, start, stop)], THRESHOLD_UV, WINDOW_S)
                            for start, stop in spans])
    return dict(participant=recording.participant, task=recording.task, run=recording.run, recording=recording.name,
                condition="rest" if recording.task == "reference" else "pedalling", epochs=len(spans),
                windows=int(above.size), windows_above=int(above.sum()), percent_above=100.0 * float(above.mean()))


def summarise(table: pd.DataFrame) -> str:
    lines = [f"1 s windows with any good channel above {THRESHOLD_UV:.0f} uV peak to peak, by recording"]
    for name, group in (("rest, eyes open (reference block)", table[table.task == "reference"]),
                        ("passive trials", table[table.task == "passive"]),
                        ("active trials", table[table.task == "active"]),
                        ("all trials", table[table.task != "reference"])):
        lines.append(f"  {name}: {len(group)} recordings, median {group.percent_above.median():.1f} % "
                     f"(range {group.percent_above.min():.1f} to {group.percent_above.max():.1f}); "
                     f"all windows together {100 * group.windows_above.sum() / group.windows.sum():.1f} %")
    by_participant = table[table.task != "reference"].groupby("participant").percent_above.median()
    lines += ["", "Median over the trials of each participant (%):",
              "  " + ", ".join(f"{p} {v:.1f}" for p, v in by_participant.items())]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=shared.DEFAULT_OUT, help="folder for the tables")
    args = parser.parse_args(argv)

    bad = shared.load_bad_channels(args.out)
    recordings = dataset.recordings(args.data, tasks=("reference", "passive", "active"))
    table = pd.DataFrame([measure(recording, bad) for recording in recordings])

    table.round(3).to_csv(args.out / "amplitude_criterion.csv", index=False)
    summary = summarise(table)
    (args.out / "amplitude_criterion_summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
