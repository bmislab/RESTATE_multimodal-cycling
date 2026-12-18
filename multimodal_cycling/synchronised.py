# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Read the synchronised streams of a recording.

Every file holds the raw streams in ``acquisition/`` and, in the processing module
``synchronization``, one series per device on a common clock (see ``common_clock``):

* ``LiveAmp_synchronized`` and ``Shimmer_synchronized``: the raw samples (linked, not copied) with the
  time of each sample on the common clock;
* ``M1_synchronized`` to ``M4_synchronized``: the 38 columns of each MUOVI probe in the order of its
  sample counter, with lost samples as NaN;
* ``SyncStation_synchronized``: the channels of the SyncStation itself (TTL of the SyncMini, trigger
  word and counter);
* ``alignment``: how each device was put on the common clock, or why it could not be.

The common clock is in seconds of the session, the clock of the epochs in ``intervals/epochs``, so an
epoch is cut from any device with its start and stop times. Each device keeps its own sampling rate:
nothing is resampled.

This module is the reader of the synchronised streams mentioned in "Code Availability".

Example::

    import h5py
    from multimodal_cycling import dataset, synchronised

    streams = synchronised.read("sub-R12/sub-R12_task-active_run-1.nwb")
    with h5py.File("sub-R12/sub-R12_task-active_run-1.nwb", "r") as nwb:
        code, start, stop = dataset.read_epochs(nwb)[3]
    eeg = streams["LiveAmp"].between(start, stop)        # samples of that epoch, with their time
    vastus = streams["M3"].between(start, stop)
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import h5py
import numpy as np

from . import dataset

MODULE = "processing/synchronization"
DEVICES = ("LiveAmp",) + dataset.PROBES + ("Shimmer", "SyncStation")
_RAW_STREAM = {"LiveAmp": dataset.LIVEAMP, "Shimmer": dataset.SHIMMER}


@dataclass(frozen=True)
class Stream:
    """The samples of one device on the common clock.

    time    seconds of the session, one value per sample.
    data    samples x channels, in the units of ``units``.
    labels  name of each channel.
    units   unit of each channel.
    """

    device: str
    time: np.ndarray
    data: np.ndarray
    labels: list[str]
    units: list[str]

    def between(self, start: float, stop: float) -> "Stream":
        """The samples with ``start <= time < stop``.

        Selected by value, not by position: the time of the SyncStation goes back in a few isolated rows
        (corrupt values of its counter), so it is not strictly increasing.
        """
        keep = (self.time >= start) & (self.time < stop)
        return Stream(self.device, self.time[keep], self.data[keep], self.labels, self.units)

    def channel(self, label: str) -> np.ndarray:
        """The samples of one channel."""
        return self.data[:, self.labels.index(label)]


def _strings(values) -> list[str]:
    return [v.decode() if isinstance(v, bytes) else str(v) for v in values]


def _time(series: h5py.Group, n_samples: int) -> np.ndarray:
    if "timestamps" in series:
        return series["timestamps"][()]
    start = series["starting_time"]
    return float(start[()]) + np.arange(n_samples) / float(start.attrs["rate"])


def available(nwb: h5py.File) -> list[str]:
    """Devices of an open file that have a synchronised series."""
    module = nwb.get(MODULE)
    return [d for d in DEVICES if module is not None and f"{d}_synchronized" in module]


def alignment(nwb: h5py.File) -> dict[str, dict]:
    """How each device was put on the common clock: ``{device: {method, pulses, fit_rms_ms, slope, intercept}}``.

    A device that could not be aligned has a ``method`` starting with ``"not aligned:"``, followed by
    the reason, and no synchronised series.
    """
    table = nwb[f"{MODULE}/alignment"]
    devices = _strings(table["device"][()])
    columns = {name: table[name][()] for name in ("method", "pulses", "fit_rms_ms", "slope", "intercept")}
    columns["method"] = _strings(columns["method"])
    return {device: {name: values[i] for name, values in columns.items()} for i, device in enumerate(devices)}


def read_device(nwb: h5py.File, device: str) -> Stream:
    """Read the synchronised series of one device from an open file."""
    series = nwb[f"{MODULE}/{device}_synchronized"]
    data = series["data"][()]
    if data.ndim == 1:
        data = data[:, None]
    if device in _RAW_STREAM:
        table = nwb[f"acquisition/{_RAW_STREAM[device]}_channels"]
        labels, units = _strings(table["label"][()]), _strings(table["unit"][()])
    else:
        table = nwb[f"acquisition/{dataset.SYNCSTATION}_channels"]
        all_labels, all_units = _strings(table["label"][()]), _strings(table["unit"][()])
        if device == "SyncStation":
            columns = [all_labels.index(label) for label in dataset.SYNCSTATION_OWN_CHANNELS]
        else:
            first = all_labels.index(f"{device}_BIO_01")
            columns = list(range(first, first + dataset.PROBE_BLOCK_COLUMNS))
        labels, units = [all_labels[c] for c in columns], [all_units[c] for c in columns]
    return Stream(device, _time(series, len(data)), data, labels, units)


def read(path: str | os.PathLike, devices: tuple[str, ...] | None = None) -> dict[str, Stream]:
    """Read the synchronised series of a recording.

    Parameters
    ----------
    path : the NWB file.
    devices : which devices to read (default: all that have a synchronised series). A probe series
        takes about 110 MB per six minutes of recording.

    Returns ``{device: Stream}``. Devices that could not be aligned are left out; ``alignment`` says why.
    """
    with h5py.File(path, "r") as nwb:
        names = available(nwb) if devices is None else [d for d in devices if d in available(nwb)]
        return {device: read_device(nwb, device) for device in names}
