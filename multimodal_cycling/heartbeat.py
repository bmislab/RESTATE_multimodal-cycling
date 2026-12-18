# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""The heartbeat as an event shared by the signals of two devices.

Trigger pulses show that two devices agree on the time of a pulse, not that their analogue signals
are aligned. The electrical field of the heart reaches all the electrodes on the body at the same
instant, so a beat detected in the signals of one device can be looked for in the signals of
another.

The beats are detected on the electrode grid over the spine, where the heartbeat is the largest
component of the signal, and the signals of the other device are averaged around them.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

QRS_BAND_HZ = (10.0, 40.0)      # band in which the beats are detected and the averages are made
FILTER_ORDER = 4                # Butterworth, applied forwards and backwards (zero phase)
FLAT_RMS = 1e-3                 # a channel below this level (in the units of the signal, µV) is taken as flat
NOISY_RMS_RATIO = 3.0           # a channel above this many times the median level of the grid is left out


def band_pass(traces: np.ndarray, rate: float, band: tuple[float, float] = QRS_BAND_HZ) -> np.ndarray:
    """Zero-phase Butterworth band-pass filter along the first axis."""
    sos = signal.butter(FILTER_ORDER, band, btype="band", fs=rate, output="sos")
    return signal.sosfiltfilt(sos, traces, axis=0)


def virtual_ecg(grid: np.ndarray, rate: float) -> np.ndarray:
    """One trace that holds the heartbeat seen by an electrode grid.

    The channels are band-pass filtered (``QRS_BAND_HZ``) and projected on their first principal
    component, which the heartbeat dominates because it is common to all the electrodes. Channels
    that are flat or more than ``NOISY_RMS_RATIO`` times the median level are left out. The sign
    is chosen so that the largest deflections are positive.

    Parameters
    ----------
    grid : samples x channels, with the lost samples at zero (``counters.on_sample_grid``).
    rate : sampling rate, in Hz.
    """
    level = grid.std(axis=0)
    good = (level >= FLAT_RMS) & (level <= NOISY_RMS_RATIO * np.median(level[level >= FLAT_RMS]))
    filtered = band_pass(grid[:, good].astype(np.float64), rate)
    subset = filtered[::20]                               # enough samples to estimate the component
    _, _, components = np.linalg.svd(subset - subset.mean(axis=0), full_matrices=False)
    trace = filtered @ components[0]
    centred = trace - trace.mean()
    return trace if np.mean(centred ** 3) >= 0 else -trace


def r_peaks(ecg: np.ndarray, rate: float) -> np.ndarray:
    """Indices of the R peaks of an electrocardiogram, with the detector of NeuroKit2."""
    import neurokit2

    _, found = neurokit2.ecg_peaks(ecg, sampling_rate=int(round(rate)))
    return np.asarray(found["ECG_R_Peaks"], dtype=np.int64)


def beat_locked_average(times: np.ndarray, traces: np.ndarray, beats: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """Average of each channel around the beats.

    Parameters
    ----------
    times : time of each sample of ``traces``, increasing.
    traces : samples x channels.
    beats : time of each beat, on the clock of ``times``.
    lags : times, relative to a beat, at which the average is evaluated.

    Returns
    -------
    lags x channels. The traces are interpolated linearly at ``beats + lags``.
    """
    at = (beats[:, None] + lags[None, :]).ravel()
    return np.column_stack([np.interp(at, times, traces[:, channel]).reshape(len(beats), len(lags)).mean(axis=0)
                            for channel in range(traces.shape[1])])


def global_field_power(average: np.ndarray) -> np.ndarray:
    """Standard deviation across channels at each time of an average (lags x channels)."""
    return average.std(axis=1)
