# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Tests of ``multimodal_cycling.alignment`` on synthetic pulses.

Run with ``python -m tests.test_alignment`` from the root of the repository, or with pytest.
"""
import numpy as np

from multimodal_cycling import alignment


def synthetic_pulses(n: int = 92, seed: int = 0) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Pulses seen by a 250 Hz device (x, in samples) and a 2000 Hz device (y, in seconds).

    The slow device started 3.21 s after the fast one and runs 12 ppm fast. Each device reports the
    first sample after the edge, which is what quantises the pulse time.
    """
    rng = np.random.default_rng(seed)
    true_time = np.cumsum(rng.uniform(3.0, 5.0, n))                      # s, on the clock of the fast device
    slope, intercept = 1 / (250.0 * (1 + 12e-6)), 3.21
    x = np.ceil((true_time - intercept) / slope)                         # sample counter of the slow device
    y = np.ceil(true_time * 2000.0) / 2000.0
    return x, y, slope, intercept


def test_fit_line_recovers_rate_and_start():
    x, y, slope, intercept = synthetic_pulses()
    line = alignment.fit_line(x, y)
    assert abs(line.slope / slope - 1) < 5e-6                            # within 5 ppm
    assert abs(line.intercept - intercept) < 0.004                       # within one sample of the slow device


def test_fit_line_ignores_discordant_pulses():
    x, y, _, _ = synthetic_pulses()
    clean = alignment.fit_line(x, y)
    y_bad = y.copy()
    y_bad[[10, 40, 70]] -= 0.012                                         # three malformed pulses, 12 ms early
    robust = alignment.fit_line(x, y_bad)
    assert abs(robust(x) - clean(x)).max() < 0.0003                      # the line moves less than 0.3 ms
    least_squares = np.polyval(np.polyfit(x, y_bad, 1), x)
    assert abs(least_squares - clean(x)).max() > abs(robust(x) - clean(x)).max()


def test_held_out_error_is_at_the_quantisation_floor():
    x, y, _, _ = synthetic_pulses()
    errors_ms = alignment.held_out_errors(x, y, alignment.first_block(len(x), 0.6)) * 1000
    assert len(errors_ms) == 37
    floor_ms = 4 / np.sqrt(12)                                           # uniform error of a 4 ms sampling period
    assert 0.6 * floor_ms < errors_ms.std() < 1.6 * floor_ms
    assert np.abs(errors_ms).max() < 5.0


def test_masks():
    assert alignment.first_block(10, 0.6).sum() == 6 and alignment.first_block(10, 0.6)[:6].all()
    assert np.array_equal(alignment.alternate(5), [True, False, True, False, True])


def test_pair_by_time_with_offset_and_missing_events():
    a = np.cumsum(np.full(20, 4.0))
    b = np.delete(a, [3, 11]) - 0.21 + np.linspace(-0.05, 0.05, 18)      # offset, jitter, two events missing in b
    pairs = alignment.pair_by_time(a, b)
    assert len(pairs) == 18
    assert 3 not in pairs[:, 0] and 11 not in pairs[:, 0]
    assert np.array_equal(pairs[:, 1], np.arange(18))


def test_pair_by_time_empty():
    assert alignment.pair_by_time(np.array([]), np.array([1.0])).shape == (0, 2)


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
    print(f"{len(tests)} tests passed")
