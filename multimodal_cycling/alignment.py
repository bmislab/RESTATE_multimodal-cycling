# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Alignment of two devices from the pulses that both recorded.

Two devices that sample the same physical pulse give, for every pulse, one point ``(x, y)``: the
time of the pulse on the clock of the first device and on the clock of the second. If both clocks
run at a constant rate the points lie on a line,

    y = slope * x + intercept,

whose intercept holds the difference between the starts of the two devices (and any constant
delay) and whose slope holds the ratio of their rates. The line converts any sample of one device
to the clock of the other.

The quality of the alignment is not judged from the residuals of the fit, which use the same
pulses twice, but from pulses that were left out of the fit (:func:`held_out_errors`).
"""
from __future__ import annotations

from dataclasses import dataclass

import h5py
import numpy as np

from . import counters, dataset, pulses

PAIRING_TOLERANCE_S = 1.0     # pulses are at least 3 s apart, so a coarse time within 1 s identifies a pulse
MIN_PULSES = 5                # fewest shared pulses with which an alignment is attempted


@dataclass(frozen=True)
class Line:
    """The line ``y = slope * x + intercept`` between two clocks."""

    slope: float
    intercept: float

    def __call__(self, x: np.ndarray | float) -> np.ndarray | float:
        return self.slope * np.asarray(x, float) + self.intercept


def fit_line(x: np.ndarray, y: np.ndarray) -> Line:
    """Fit a line with the Theil-Sen estimator.

    The slope is the median of the slopes between all pairs of points, and the intercept the
    median of ``y - slope * x``. The estimator has no parameters and a few discordant points do
    not move it. That matters here because an occasional pulse is malformed and one device detects
    its edge several milliseconds away from the other; such pulses must count as errors, not shape
    the line.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 2:
        raise ValueError("at least two points are needed to fit a line")
    first, second = np.triu_indices(x.size, k=1)
    run = x[second] - x[first]
    slope = float(np.median((y[second] - y[first])[run != 0] / run[run != 0]))
    return Line(slope, float(np.median(y - slope * x)))


def held_out_errors(x: np.ndarray, y: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Fit the line on the points selected by ``train`` and return its error at the other points.

    Returns ``y - line(x)`` for the points where ``train`` is false, in the units of ``y``.
    """
    train = np.asarray(train, bool)
    line = fit_line(x[train], y[train])
    return y[~train] - line(x[~train])


def first_block(n: int, fraction: float) -> np.ndarray:
    """Boolean mask of ``n`` points that selects the first ``fraction`` of them."""
    return np.arange(n) < int(round(fraction * n))


def alternate(n: int) -> np.ndarray:
    """Boolean mask of ``n`` points that selects every other one, starting with the first."""
    return np.arange(n) % 2 == 0


def pair_by_time(times_a: np.ndarray, times_b: np.ndarray, tolerance: float = PAIRING_TOLERANCE_S) -> np.ndarray:
    """Pair the events of two lists that are the same event seen on two coarse clocks.

    The clocks may differ by a constant offset. The offset is estimated as the median difference
    between each event of ``a`` and its nearest event of ``b``, removed, and each event of ``a`` is
    then paired with its nearest event of ``b`` if they are within ``tolerance``.

    Returns an ``(n, 2)`` integer array of ``(index in a, index in b)``; each event is used once.
    """
    times_a, times_b = np.asarray(times_a, float), np.asarray(times_b, float)
    if times_a.size == 0 or times_b.size == 0:
        return np.zeros((0, 2), np.int64)
    difference = times_b[None, :] - times_a[:, None]
    nearest = np.abs(difference).argmin(axis=1)
    offset = np.median(difference[np.arange(times_a.size), nearest])
    nearest = np.abs(difference - offset).argmin(axis=1)
    error = np.abs(difference[np.arange(times_a.size), nearest] - offset)

    pairs, used = [], set()
    for index_a in np.argsort(error):                      # closest pairs first, so each event of b is used once
        index_b = int(nearest[index_a])
        if error[index_a] <= tolerance and index_b not in used:
            pairs.append((int(index_a), index_b))
            used.add(index_b)
    return np.array(sorted(pairs), np.int64).reshape(-1, 2)


@dataclass(frozen=True)
class SharedPulses:
    """The SyncMini pulses that the LiveAmp and the SyncStation both recorded, one element per pulse.

    liveamp_count        value of the LiveAmp sample counter at the rising edge.
    syncstation_time_s   time of the rising edge on the SyncStation counter (count / 2000 Hz).
    liveamp_lsl_s        Lab Streaming Layer time stamp of that LiveAmp sample.
    syncstation_lsl_s    Lab Streaming Layer time stamp of that SyncStation sample.
    liveamp_width        duration of the pulse in the LiveAmp, in samples (nominally 5, i.e. 20 ms).
    syncstation_width_ms duration of the pulse in the SyncStation.
    """

    liveamp_count: np.ndarray
    syncstation_time_s: np.ndarray
    liveamp_lsl_s: np.ndarray
    syncstation_lsl_s: np.ndarray
    liveamp_width: np.ndarray
    syncstation_width_ms: np.ndarray

    def __len__(self) -> int:
        return len(self.liveamp_count)


def _widths(onsets: np.ndarray, offsets: np.ndarray, position: np.ndarray) -> np.ndarray:
    """Distance, along ``position``, from each onset to the first offset after it (NaN if none)."""
    following = np.searchsorted(offsets, onsets, side="right")
    width = np.full(onsets.size, np.nan)
    found = following < offsets.size
    width[found] = position[offsets[following[found]]] - position[onsets[found]]
    return width


def liveamp_syncstation_pulses(nwb: h5py.File) -> SharedPulses:
    """Find the SyncMini pulses in the LiveAmp and in the SyncStation and pair them.

    Each device gives the pulse on its own sample counter, so the pair does not depend on the time
    stamps of the computer. The time stamps are used only to tell the pulses apart.
    """
    liveamp = dataset.read_channels(nwb, dataset.LIVEAMP, ("Trigger", "SampleCounter"))
    liveamp_lsl = dataset.read_timestamps(nwb, dataset.LIVEAMP)
    count = liveamp["SampleCounter"].astype(np.float64)
    liveamp_on = pulses.liveamp_pulse_onsets(liveamp["Trigger"])
    liveamp_off = np.flatnonzero(liveamp["Trigger"] == pulses.LIVEAMP_PULSE_OFFSET)

    columns, _, has_own_sample = dataset.read_syncstation(nwb, ("AUX", "SS_ACC2_COUNTER"))
    own = np.flatnonzero(has_own_sample)                 # rows that hold a sample of the SyncStation itself
    aux = columns["AUX"][own]
    syncstation_lsl = dataset.read_timestamps(nwb, dataset.SYNCSTATION)[own]
    time_s = counters.unwrap_counter(columns["SS_ACC2_COUNTER"][own]) / dataset.SYNCSTATION_RATE_HZ
    syncstation_on = pulses.ttl_onsets(aux)
    syncstation_off = pulses.ttl_offsets(aux)

    pairs = pair_by_time(syncstation_lsl[syncstation_on], liveamp_lsl[liveamp_on])
    in_syncstation, in_liveamp = syncstation_on[pairs[:, 0]], liveamp_on[pairs[:, 1]]
    return SharedPulses(
        liveamp_count=count[in_liveamp],
        syncstation_time_s=time_s[in_syncstation],
        liveamp_lsl_s=liveamp_lsl[in_liveamp],
        syncstation_lsl_s=syncstation_lsl[in_syncstation],
        liveamp_width=_widths(in_liveamp, liveamp_off, count),
        syncstation_width_ms=_widths(in_syncstation, syncstation_off, time_s) * 1000.0,
    )
