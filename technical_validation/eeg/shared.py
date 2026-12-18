# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""What the steps of the EEG validation have in common: where the tables go and how a recording is read."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from multimodal_cycling import dataset, eeg

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results" / "eeg"

# Epoch codes of the protocol used in the validation.
EYES_OPEN, EYES_CLOSED, BLINKS = "201", "202", "203"      # reference block, 30 s each
PEDALLING = ("100", "101")                                # trials, 30 s blocks of the two instructions


@dataclass
class LiveAmpRecording:
    """Scalp and EOG signals of one recording, with its epochs and its good channels."""

    eeg: np.ndarray                  # samples x channels, microvolts, as recorded
    labels: list[str]
    eog: dict[str, np.ndarray]
    timestamps: np.ndarray
    epochs: list[tuple[str, float, float]]
    good: np.ndarray                 # boolean, one per scalp channel: not flagged by PREP

    def index(self, channels: tuple[str, ...]) -> list[int]:
        """Columns of the given channels, leaving out those that are bad in this recording."""
        return [self.labels.index(c) for c in channels if self.good[self.labels.index(c)]]


def load_bad_channels(out: Path) -> dict[str, set[str]]:
    """Read the table of step E1. Returns ``{recording name: bad channels}``."""
    path = out / "bad_channels.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run technical_validation.eeg.e1_bad_channels first.")
    table = pd.read_csv(path)
    bad = {name: set() for name in table.recording.unique()}
    for name, channel in table.loc[table.bad == 1, ["recording", "channel"]].itertuples(index=False):
        bad[name].add(channel)
    return bad


def read(recording: dataset.Recording, bad: dict[str, set[str]]) -> LiveAmpRecording:
    """Read the LiveAmp signals and the epochs of a recording, and mark its good channels."""
    with h5py.File(recording.path, "r") as nwb:
        signals, labels, eog, timestamps = eeg.read_liveamp(nwb)
        epochs = dataset.read_epochs(nwb)
    good = np.array([label not in bad[recording.name] for label in labels])
    return LiveAmpRecording(signals, labels, eog, timestamps, epochs, good)
