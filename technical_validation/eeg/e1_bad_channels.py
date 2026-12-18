# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""E1 - Which scalp channels are bad in each recording?

Every recording made with the cap (reference block and trials; the synchronisation recordings have
no participant) is passed through the PREP pipeline with its default parameters
(``multimodal_cycling.eeg.detect_bad_channels``). The channels reported are those that PREP flags in
the recorded signals, before it re-references them. PREP combines several criteria: flat or missing
signal, amplitude far from that of the other channels (deviation), high-frequency noise, low
correlation with the other channels, both of the last two (``SNR``), dropouts and poor prediction
from the other channels (RANSAC).

The table of this step is the list of bad channels that the other steps leave out of the average
reference. It feeds the first sentence of "Technical Validation, Electroencephalography" and the
column "Bad channels" of its table.

Outputs (``results/eeg/``)
    bad_channels.csv          one row per recording and scalp channel, with one column per criterion.
    bad_channels_summary.txt  counts by recording, by channel and by criterion.

Usage, from the root of the repository::

    python -m technical_validation.eeg.e1_bad_channels [--data DIR] [--out DIR] [--jobs N]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import pandas as pd

from multimodal_cycling import dataset, eeg

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results" / "eeg"
TASKS_WITH_CAP = ("reference", "passive", "active")


def detect(recording: dataset.Recording) -> list[dict]:
    """Rows of one recording: one per scalp channel."""
    with h5py.File(recording.path, "r") as nwb:
        signals, labels, _, _ = eeg.read_liveamp(nwb)
    found = eeg.detect_bad_channels(signals, labels)
    rows = []
    for label in labels:
        row = dict(participant=recording.participant, task=recording.task, run=recording.run,
                   recording=recording.name, channel=label, bad=int(label in found["all"]))
        row.update({criterion: int(label in found[criterion]) for criterion in eeg.PREP_CRITERIA})
        rows.append(row)
    return rows


def summarise(table: pd.DataFrame) -> str:
    """Text summary of the table, for the console."""
    per_recording = table.groupby("recording").bad.sum()
    per_channel = table.groupby("channel").bad.sum().sort_values(ascending=False)
    per_criterion = table[list(eeg.PREP_CRITERIA)].sum()
    per_participant = table.groupby("participant").agg(recordings=("recording", "nunique"), bad=("bad", "sum"))
    lines = [f"{table.recording.nunique()} recordings, {table.channel.nunique()} scalp channels: "
             f"{int(table.bad.sum())} of {len(table)} channel-recordings flagged ({100 * table.bad.mean():.1f} %)",
             f"recordings without a bad channel: {int((per_recording == 0).sum())}; "
             f"most bad channels in one recording: {int(per_recording.max())}", "",
             "Recordings in which each channel is flagged:",
             "  " + ", ".join(f"{channel} {count}" for channel, count in per_channel[per_channel > 0].items()), "",
             "Channel-recordings flagged by each criterion (a channel can meet several):",
             "  " + ", ".join(f"{criterion} {int(count)}" for criterion, count in per_criterion.items()), "",
             "By participant:", per_participant.to_string()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the tables")
    parser.add_argument("--jobs", type=int, default=4, help="recordings processed in parallel")
    args = parser.parse_args(argv)

    recordings = dataset.recordings(args.data, tasks=TASKS_WITH_CAP)
    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for recording, result in zip(recordings, pool.map(detect, recordings)):
            rows += result
            print(f"{recording.name}: {', '.join(r['channel'] for r in result if r['bad']) or '-'}", flush=True)
    table = pd.DataFrame(rows)

    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "bad_channels.csv", index=False)
    summary = summarise(table)
    (args.out / "bad_channels_summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
