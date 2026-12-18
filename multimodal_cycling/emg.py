# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""High-density EMG of the leg probes: reading a probe, single differential and band-pass filter.

The MUOVI probes record 32 monopolar channels from an 8 x 4 electrode grid (10 mm between
electrodes) at 2000 Hz, in microvolts. The grid is numbered by columns (column 1 = BIO_01 to
BIO_08, ...), with the columns along the muscle fibres. In this dataset the leg probes
are M3 (vastus lateralis) and M4 (gastrocnemius lateralis); the attribute
``lsl_acq.probe_muscle_map`` of the SyncStation stream says which muscle each probe is on.

Standard chain, without values of our own:

* single differential (SD) between adjacent electrodes along each column, computed from the
  monopolar signals: 7 x 4 = 28 channels (Merletti and Muceli 2019). The differential is the
  standard way to remove power-line interference (De Luca 2002);
* mean removed and band-pass Butterworth filter with -3 dB at 20 and 450 Hz and 12 dB/octave
  (order 2), in one pass: the response recommended by De Luca et al. 2010.

Lost samples (located with the counter of the probe) are not given a value: they are NaN, set to
zero only to run the filter, and back to NaN after it. Because the filter runs in one pass, a gap
only affects the samples after it; those within ``MARGIN_S`` after each gap and at the start of the
signal are marked as not reliable (measured on artificial gaps: below 0.01% error from 100 ms on).
"""
from __future__ import annotations

from dataclasses import dataclass

import h5py
import numpy as np
from scipy import signal

from multimodal_cycling import counters, dataset

RATE_HZ = dataset.SYNCSTATION_RATE_HZ
LEG_PROBES = ("M3", "M4")
N_ROWS, N_COLUMNS = 8, 4
BAND_HZ = (20.0, 450.0)          # De Luca et al. 2010
BAND_ORDER = 2                   # 12 dB/octave
MARGIN_S = 0.100                 # not reliable after a gap and at the start (one-pass filter)
FLAT_UV = 1e-3                   # RMS below this: the electrode gave a constant value (no signal)

_BAND = signal.butter(BAND_ORDER, BAND_HZ, btype="band", fs=RATE_HZ, output="sos")


def bio_labels(probe: str) -> tuple[str, ...]:
    return tuple(f"{probe}_BIO_{k:02d}" for k in range(1, N_ROWS * N_COLUMNS + 1))


def sd_pairs() -> list[tuple[int, int]]:
    """Electrode indices (0-31) of each single differential channel, (upper, lower), column by column."""
    return [(N_ROWS * c + j + 1, N_ROWS * c + j) for c in range(N_COLUMNS) for j in range(N_ROWS - 1)]


def sd_labels() -> list[str]:
    return [f"BIO_{a + 1:02d}-BIO_{b + 1:02d}" for a, b in sd_pairs()]


def single_differential(monopolar: np.ndarray) -> np.ndarray:
    """samples x 32 monopolar -> samples x 28 single differential (NaN propagates)."""
    upper, lower = np.array(sd_pairs()).T
    return monopolar[:, upper] - monopolar[:, lower]


def band_pass(x: np.ndarray) -> np.ndarray:
    """samples x channels with NaN at lost samples: mean removed, filtered in one pass, NaN kept."""
    present = ~np.isnan(x)
    x = np.where(present, x - np.nanmean(x, axis=0), 0.0)
    return np.where(present, signal.sosfilt(_BAND, x, axis=0), np.nan)


def segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """Runs of True in ``mask`` as (start, stop), stop excluded."""
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def reliable(present: np.ndarray) -> np.ndarray:
    """Samples with data, outside the margin at the start and after each gap."""
    margin = int(round(MARGIN_S * RATE_HZ))
    ok = present.copy()
    ok[:margin] = False
    for _, stop in segments(~present):
        ok[stop:stop + margin] = False
    return ok


@dataclass
class ProbeSignal:
    """The monopolar samples of one probe, each at its position given by the counter of the probe."""

    probe: str
    muscle: str
    monopolar: np.ndarray        # samples x 32, microvolts, NaN at lost samples
    received: np.ndarray         # boolean, one per sample
    start_lsl_s: float           # LSL time of sample 0: lower bound of its arrival time

    def index(self, time_lsl_s: float) -> int:
        """Sample of the probe at an LSL time (good to the arrival delay, tens of milliseconds)."""
        return int(round((time_lsl_s - self.start_lsl_s) * RATE_HZ))


def read_probe(nwb: h5py.File, probe: str) -> ProbeSignal | None:
    """Read the 32 monopolar channels of a probe and place each sample by the counter of the probe.

    Returns None if the probe is not in the file, has no samples or sends the test ramps of the
    manufacturer instead of biosignals.
    """
    if dataset.probe_in_test_mode(nwb, probe):
        return None
    labels = bio_labels(probe)
    columns, has_sample, _ = dataset.read_syncstation(nwb, labels + (f"{probe}_ACC2_COUNTER",), (probe,))
    if probe not in has_sample or not has_sample[probe].any():
        return None
    rows = np.flatnonzero(has_sample[probe])
    positions = counters.sample_positions(columns[f"{probe}_ACC2_COUNTER"][rows])
    grid, received = counters.on_sample_grid(
        np.column_stack([columns[label][rows] for label in labels]).astype(np.float64), positions)
    grid[~received] = np.nan
    timestamps = dataset.read_timestamps(nwb, dataset.SYNCSTATION)[rows]
    muscle = str(nwb[f"acquisition/{dataset.SYNCSTATION}"].attrs.get(f"lsl_acq.probe_muscle_map.{probe}", ""))
    return ProbeSignal(probe=probe, muscle=muscle, monopolar=grid, received=received,
                       start_lsl_s=float(np.min(timestamps - positions / RATE_HZ)))
