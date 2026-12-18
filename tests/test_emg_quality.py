# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Tests of ``multimodal_cycling.emg_quality`` on a synthetic electrode grid.

Run with ``python -m tests.test_emg_quality`` from the root of the repository, or with pytest.
"""
import numpy as np

from multimodal_cycling import emg, emg_quality as Q

FS = Q.RATE_HZ
SECONDS = 20


def grid(seed: int = 0) -> np.ndarray:
    """32 electrodes sharing a common activity plus a small independent part, in microvolts, on the
    grid of the converter (multiples of the resolution), like the files."""
    rng = np.random.default_rng(seed)
    n = SECONDS * FS
    common = 40 * rng.standard_normal(n)
    x = common[:, None] + 10 * rng.standard_normal((n, 32))
    return np.round(x / Q.UV_PER_COUNT) * Q.UV_PER_COUNT


def probe(x: np.ndarray) -> emg.ProbeSignal:
    return emg.ProbeSignal(probe="M3", muscle="test", monopolar=x, received=~np.isnan(x[:, 0]), start_lsl_s=0.0)


def test_clean_grid_has_no_marks():
    q = Q.assess(probe(grid()))
    assert (q.channels.status == "good").all()
    assert not q.saturated.any() and not q.flat.any() and q.intervals.empty


def test_saturation_marks_its_second_only():
    x = grid()
    x[5 * FS + 100, 3] = Q.ADC_MAX * Q.UV_PER_COUNT          # one sample at the top code, in second 5
    x[9 * FS + 7, 3] = Q.ADC_MIN * Q.UV_PER_COUNT            # one at the bottom code, in second 9
    q = Q.assess(probe(x))
    assert np.flatnonzero(q.saturated[:, 3]).tolist() == [5, 9]
    assert q.saturated[:, np.arange(32) != 3].sum() == 0
    assert set(q.intervals.reason) == {"saturated"} and len(q.intervals) == 2
    assert q.channels.status[3] == "marked" and "saturated in 2 s" in q.channels.status_description[3]


def test_flat_run_is_one_interval():
    x = grid()
    x[4 * FS:12 * FS, 10] = 8.87                             # constant from second 4 to 11
    q = Q.assess(probe(x))
    assert np.flatnonzero(q.flat[:, 10]).tolist() == list(range(4, 12))
    row = q.intervals.iloc[0]
    assert (row.start_sample, row.stop_sample, row.reason, row.channels) == (4 * FS, 12 * FS, "flat", "M3_BIO_11")


def test_electrodes_flat_together_share_one_row():
    x = grid()
    x[15 * FS:, :] = 0.0                                     # the whole probe stuck from second 15
    q = Q.assess(probe(x))
    assert len(q.intervals) == 1 and q.intervals.channels[0].count(",") == 31


def test_constant_electrode_has_no_signal():
    x = grid()
    x[:, 20] = 0.0
    q = Q.assess(probe(x))
    assert q.channels.status[20] == "no_signal"
    assert q.intervals.empty                                 # described by the channel table, not repeated


def test_larger_electrode_is_atypical():
    x = grid()
    x[:, 7] *= 2                                             # twice the amplitude of the rest of the grid
    q = Q.assess(probe(x))
    assert q.channels.status[7] == "marked" and q.channels.z[7] > 3
    assert (q.channels.status[np.arange(32) != 7] == "good").all()


def test_lost_samples_are_not_marks():
    x = grid()
    x[3 * FS:6 * FS, :] = np.nan                             # three seconds lost
    q = Q.assess(probe(x))
    assert not q.flat.any() and not q.saturated.any()


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
    print(f"{len(tests)} tests passed")
