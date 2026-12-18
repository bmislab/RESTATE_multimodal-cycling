# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Hardware sample counters.

The SyncStation and every MUOVI probe number their samples with a 16-bit counter that advances by
one per sample and wraps around every 65,536 samples (32.8 s at 2000 Hz). Lab Streaming Layer time
stamps tell when a sample reached the computer; the counter tells which sample it is. Unwrapping
the counter gives a continuous sample index on the clock of the device, in which a lost sample
shows as a step larger than one.

A row of the SyncStation stream is not a tick of any of these clocks. Between consecutive rows the
counter of the SyncStation advances by more than one some tens of times per recording, because
samples of the SyncStation itself are missing from the stream, and a few runs of rows hold no
sample of it at all (see ``dataset.read_syncstation``). The counter, not the row number, is the
time of the SyncStation.
"""
from __future__ import annotations

import numpy as np


class CounterError(ValueError):
    """A sample counter that does not advance as a counter should."""


def unwrap_counter(counter: np.ndarray, bits: int = 16) -> np.ndarray:
    """Unwrap a wrapping hardware counter into a continuous count that starts at zero.

    Each step is read as the shortest signed distance between consecutive values, so a
    wrap-around counts as +1 and an isolated corrupt value cancels out: the sequence
    ``43, 44, 43, 44, 45`` (seen occasionally in the SyncStation counter) returns to the right
    count after the glitch. For the same reason, a gap of more than half the period (32,768 samples,
    16.4 s at 2000 Hz) cannot be told from a step backwards; no device has such a gap in the dataset.

    Parameters
    ----------
    counter : values as stored in the file. Counters stored as signed integers (or as floats that
        hold them) are accepted: only the lowest ``bits`` bits are used.
    bits : width of the counter.

    Returns
    -------
    ``int64`` array of the same length. A step of ``k`` between two consecutive elements means that
    ``k - 1`` samples are missing between them.
    """
    modulus = 1 << bits
    values = np.asarray(counter).astype(np.int64) & (modulus - 1)
    if values.size == 0:
        return values
    steps = np.diff(values)
    steps = np.where(steps < -modulus // 2, steps + modulus, np.where(steps > modulus // 2, steps - modulus, steps))
    return np.concatenate(([0], np.cumsum(steps)))


def unwrap_counter_by_row(counter: np.ndarray, has_sample: np.ndarray, bits: int = 16) -> np.ndarray:
    """Unwrapped counter of a device for every row of a stream in which some rows lack its sample.

    In the SyncStation stream a row holds a sample of a device or zeros (see
    ``dataset.read_syncstation``), and the zeros are not counter values. The counter is unwrapped
    over the rows that hold a sample; the other rows take the value interpolated, by row number,
    between the nearest rows with a sample, and those before the first or after the last sample
    take the value of that sample.

    The interpolated values only place a row approximately, e.g. to say when a sample of another
    device arrived. Nothing is measured on them.

    Parameters
    ----------
    counter : counter column, for all rows.
    has_sample : boolean array, true in the rows that hold a sample of the device.

    Returns
    -------
    ``float64`` array, one value per row; integer-valued, and zero at the first, in the rows with a
    sample.

    Raises
    ------
    CounterError
        If no row holds a sample.
    """
    rows = np.flatnonzero(has_sample)
    if rows.size == 0:
        raise CounterError("no row holds a sample of the device")
    return np.interp(np.arange(len(has_sample)), rows, unwrap_counter(np.asarray(counter)[rows], bits))


def on_sample_grid(samples: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Put the received samples of a probe at their position, leaving the lost samples at zero.

    Parameters
    ----------
    samples : received samples, one row per sample (samples x channels), in the order received.
    positions : position of each of them (``sample_positions``).

    Returns
    -------
    grid : array with one row per sample that the probe acquired between the first and the last
        received one; rows of lost samples are zero.
    received : boolean array, true in the rows of ``grid`` that hold a received sample.
    """
    grid = np.zeros((int(positions[-1]) + 1,) + samples.shape[1:], samples.dtype)
    received = np.zeros(len(grid), bool)
    grid[positions] = samples
    received[positions] = True
    return grid, received


def sample_positions(counter: np.ndarray, bits: int = 16) -> np.ndarray:
    """Position of each received sample of a probe, counted from its first received sample.

    ``counter`` holds the counter values of the samples of one probe in the order in which they
    were received (rows without a sample removed). Position ``n`` is the ``n``-th sample that the
    probe acquired after the first one received; positions that no element takes are lost samples.

    Raises
    ------
    CounterError
        If the counter repeats a value or goes backwards. A probe never does this in the dataset,
        so such a step is not interpreted.
    """
    positions = unwrap_counter(counter, bits)
    steps = np.diff(positions)
    if np.any(steps < 1):
        first = int(np.flatnonzero(steps < 1)[0])
        raise CounterError(f"counter step {int(steps[first])} after received sample {first}")
    return positions
