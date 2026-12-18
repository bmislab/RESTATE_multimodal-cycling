# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Locate the recordings of the dataset and read their streams.

Every function opens the files read-only. Nothing in this package writes to the dataset.

Layout of the dataset::

    <data root>/sub-<participant>/sub-<participant>_task-<task>[_run-<index>].nwb

with the tasks ``sync`` (synchronisation recordings), ``reference`` (reference block), ``passive``
and ``active`` (trials). Each file is a Neurodata Without Borders (NWB) file in which every device
is one stream under ``acquisition/``: a ``data`` matrix (samples x channels), the Lab Streaming
Layer time stamp of every sample (``timestamps``) and a channel table (``<stream>_channels``).

The data root is taken, in this order, from the ``root`` argument of the functions, from the
environment variable ``MULTIMODAL_CYCLING_DATA``, or from a folder named ``multimodal_cycling_data`` next
to this repository.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

DATA_ENV_VAR = "MULTIMODAL_CYCLING_DATA"
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "multimodal_cycling_data"

# Stream names, as written by the acquisition software.
LIVEAMP = "LiveAmp LiveAmp32 100709-0810"      # EEG and EOG amplifier, 250 Hz
SYNCSTATION = "SyncStation-OTB-MUOVI"          # base station of the four MUOVI probes, 2000 Hz
SHIMMER = "Shimmer3-GSRplus"                   # EDA and PPG unit, 256 Hz
SYNCMINI = "SyncMini-OTB-Trigger"              # one marker per pulse of the trigger generator

LIVEAMP_RATE_HZ = 250.0
SYNCSTATION_RATE_HZ = 2000.0
SHIMMER_RATE_HZ = 256.0

# The SyncStation stream holds one block of 38 consecutive columns per probe:
# 32 biosignal channels, 4 quaternion components, the trigger word and the sample counter.
PROBES = ("M1", "M2", "M3", "M4")
PROBE_BLOCK_COLUMNS = 38

# Channels of the SyncStation itself: auxiliary input, trigger word and sample counter.
SYNCSTATION_OWN_CHANNELS = ("AUX", "SS_ACC1_TRIG_TRCODE_BUF", "SS_ACC2_COUNTER")

# Recordings of one session, in the order in which they were acquired.
_SESSION_ORDER = {("sync", 1): 0, ("sync", 2): 1, ("reference", None): 2, ("passive", 1): 3,
                  ("active", 1): 4, ("active", 2): 5, ("active", 3): 6, ("active", 4): 7, ("passive", 2): 8}
_FILE_PATTERN = re.compile(r"sub-(?P<participant>[A-Za-z0-9]+)_task-(?P<task>[a-z]+)(?:_run-(?P<run>\d+))?\.nwb")


@dataclass(frozen=True)
class Recording:
    """One NWB file of the dataset."""

    path: Path
    participant: str
    task: str
    run: int | None

    @property
    def name(self) -> str:
        """File name without extension, e.g. ``sub-R11_task-active_run-2``."""
        return self.path.stem

    @property
    def session_order(self) -> int:
        """Position of the recording within its session (0 = first)."""
        return _SESSION_ORDER.get((self.task, self.run), len(_SESSION_ORDER))


def data_root(root: str | os.PathLike | None = None) -> Path:
    """Return the folder that holds the ``sub-*`` folders, or raise if it does not exist."""
    path = Path(root or os.environ.get(DATA_ENV_VAR) or DEFAULT_DATA_DIR)
    if not path.is_dir():
        raise FileNotFoundError(
            f"dataset folder not found: {path}. Pass its location or set the environment variable {DATA_ENV_VAR}.")
    return path


def recordings(root: str | os.PathLike | None = None, tasks: tuple[str, ...] | None = None) -> list[Recording]:
    """List the recordings of the dataset, by participant and then in acquisition order.

    Parameters
    ----------
    root : location of the dataset (see the module documentation).
    tasks : keep only these tasks, e.g. ``("passive", "active")``. ``None`` keeps all of them.
    """
    found = []
    for path in data_root(root).glob("sub-*/sub-*_task-*.nwb"):
        match = _FILE_PATTERN.fullmatch(path.name)
        if match is None or (tasks is not None and match["task"] not in tasks):
            continue
        run = int(match["run"]) if match["run"] else None
        found.append(Recording(path, match["participant"], match["task"], run))
    return sorted(found, key=lambda r: (r.participant, r.session_order, r.name))


def channel_labels(nwb: h5py.File, stream: str) -> list[str]:
    """Return the channel labels of a stream, in column order."""
    labels = nwb[f"acquisition/{stream}_channels"]["label"][()]
    return [x.decode() if isinstance(x, bytes) else str(x) for x in labels]


def eeg_labels(nwb: h5py.File) -> list[str]:
    """Labels of the scalp channels of the LiveAmp (the electrooculography channels are left out)."""
    table = nwb[f"acquisition/{LIVEAMP}_channels"]
    types = [x.decode() if isinstance(x, bytes) else str(x) for x in table["ch_type"][()]]
    return [label for label, kind in zip(channel_labels(nwb, LIVEAMP), types) if kind == "EEG" and not label.startswith("EOG")]


def probe_in_test_mode(nwb: h5py.File, probe: str) -> bool:
    """Whether a probe was sending the test ramps of the manufacturer instead of biosignals.

    This is the case in the synchronisation recordings, which have no participant, and in the reference
    block of sub-R02; it is stated in the attributes of the SyncStation stream.
    """
    mode = nwb[f"acquisition/{SYNCSTATION}"].attrs.get(f"lsl_acq.probe_modes.{probe}.acquisition_mode", "")
    return "test" in str(mode).lower()


def read_timestamps(nwb: h5py.File, stream: str) -> np.ndarray:
    """Return the Lab Streaming Layer time stamp (s) of every sample of a stream."""
    return nwb[f"acquisition/{stream}/timestamps"][()]


def read_channels(nwb: h5py.File, stream: str, labels: list[str] | tuple[str, ...]) -> dict[str, np.ndarray]:
    """Read some channels of a stream. Returns ``{label: samples}``.

    Meant for the small streams (LiveAmp, Shimmer, SyncMini). For the SyncStation, which is two
    orders of magnitude larger, use :func:`read_syncstation`.
    """
    names = channel_labels(nwb, stream)
    data = nwb[f"acquisition/{stream}/data"][()]
    return {label: data[:, names.index(label)] for label in labels}


def read_epochs(nwb: h5py.File) -> list[tuple[str, float, float]]:
    """Return the epochs of a recording as ``(code, start, stop)``, in acquisition order.

    ``start`` and ``stop`` are on the Lab Streaming Layer clock (s), like the time stamps of the
    streams. The codes are those of the protocol: 201 eyes open, 202 eyes closed, 203 blinks and so
    on in the reference block; 100 and 101 in the trials.
    """
    table = nwb["intervals/epochs"]
    codes = [x.decode() if isinstance(x, bytes) else str(x) for x in table["tags"][()]]
    return list(zip(codes, table["start_time"][()].astype(float), table["stop_time"][()].astype(float)))


def read_syncstation(nwb: h5py.File, channels: tuple[str, ...] = (), probes: tuple[str, ...] = (),
                     chunk_rows: int = 65536) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    """Read channels of the SyncStation stream and find the rows in which each device has a sample.

    A row of the stream is not one instant. It holds one sample of each probe and one sample of the
    channels of the SyncStation itself (``SYNCSTATION_OWN_CHANNELS``), each on the clock of its
    device, and any of them can be missing:

    * when the sample of a probe has not yet arrived by radio, the SyncStation fills the 38 columns
      of that probe with zeros and delivers the sample in a later row;
    * in a few runs of rows (18 rows, three times in the dataset) the SyncStation leaves its own
      channels at zero, and its samples continue in the row after the run.

    A row therefore holds a sample of a device only if the columns of that device are not all
    zeros. Signals of a device, its counter and its pulses have to be read on its own rows. (A real
    sample of the SyncStation in which its three channels are all zero would be taken as missing;
    its counter passes through zero every 32.8 s, but it does not happen in the dataset, and such a
    sample carries no pulse.)

    The file is read once, in chunks of rows, because the matrix is stored compressed by rows.

    Returns
    -------
    columns : ``{label: values}`` for the requested channels (``float32``, as stored), all rows.
    has_sample : ``{probe: boolean array}``, true in the rows that hold a sample of that probe.
        Probes that are not in the file are left out.
    has_own_sample : boolean array, true in the rows that hold a sample of the SyncStation itself.
    """
    names = channel_labels(nwb, SYNCSTATION)
    data = nwb[f"acquisition/{SYNCSTATION}/data"]
    n_rows = data.shape[0]
    column_index = {label: names.index(label) for label in channels}
    block_start = {probe: names.index(f"{probe}_BIO_01") for probe in probes if f"{probe}_BIO_01" in names}
    own_columns = [names.index(label) for label in SYNCSTATION_OWN_CHANNELS]

    columns = {label: np.empty(n_rows, np.float32) for label in channels}
    has_sample = {probe: np.zeros(n_rows, bool) for probe in block_start}
    has_own_sample = np.zeros(n_rows, bool)
    for start in range(0, n_rows, chunk_rows):
        chunk = data[start:start + chunk_rows]
        rows = slice(start, start + len(chunk))
        for label, column in column_index.items():
            columns[label][rows] = chunk[:, column]
        for probe, first in block_start.items():
            has_sample[probe][rows] = np.any(chunk[:, first:first + PROBE_BLOCK_COLUMNS] != 0, axis=1)
        has_own_sample[rows] = np.any(chunk[:, own_columns] != 0, axis=1)
    return columns, has_sample, has_own_sample
