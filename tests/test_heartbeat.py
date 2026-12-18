# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Tests of ``multimodal_cycling.heartbeat`` on synthetic signals.

Run with ``python -m tests.test_heartbeat`` from the root of the repository, or with pytest.
"""
import numpy as np

from multimodal_cycling import counters, heartbeat

RATE = 2000.0


def synthetic_grid(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Sixty seconds of an eight-channel grid with a heartbeat common to all channels, and the beat samples."""
    rng = np.random.default_rng(seed)
    n = int(60 * RATE)
    beats = np.cumsum(rng.uniform(0.75, 0.95, 70) * RATE).astype(int)
    beats = beats[beats < n - 1000]
    sample = np.arange(n)
    beat = np.zeros(n)
    for at in beats:
        beat += np.exp(-0.5 * ((sample - at) / (0.008 * RATE)) ** 2)        # a 16 ms wide deflection
    gains = np.array([300, 280, 260, 240, 220, 200, 180, 160.0])
    grid = beat[:, None] * gains[None, :] + rng.normal(0, 8.0, (n, 8))
    grid[:, 5] = 0.0                                                        # a flat channel
    grid[:, 6] += rng.normal(0, 400.0, n)                                   # a noisy channel
    return grid, beats


def test_beats_are_found_on_the_grid():
    grid, beats = synthetic_grid()
    found = heartbeat.r_peaks(heartbeat.virtual_ecg(grid, RATE), RATE)
    nearest = np.abs(found[:, None] - beats[None, :]).min(axis=0)
    assert len(found) == len(beats)
    assert nearest.max() <= 4                                               # within 2 ms


def test_lost_samples_keep_the_beats_in_place():
    grid, beats = synthetic_grid()
    positions = np.delete(np.arange(len(grid)), np.arange(50_000, 52_502))  # one buffer lost
    placed, received = counters.on_sample_grid(grid[positions], positions)
    assert placed.shape == grid.shape and received.sum() == len(positions) and not placed[50_000:52_502].any()
    found = heartbeat.r_peaks(heartbeat.virtual_ecg(placed, RATE), RATE)
    found = found[received[found]]
    kept = beats[(beats < 49_000) | (beats > 53_500)]
    assert np.abs(found[:, None] - kept[None, :]).min(axis=0).max() <= 4


def test_latency_of_an_average_on_another_clock():
    rng = np.random.default_rng(1)
    beats_s = np.cumsum(rng.uniform(0.75, 0.95, 300))                       # beats, in s
    slope, start = 1 / (250.0 * (1 + 12e-6)), 3.21                          # the other device: own start and rate
    count = np.arange(int((beats_s[-1] + 2 - start) / slope))               # its sample counter
    time = count * slope + start
    gains = np.array([1.0, -0.6, 0.3, 0.8, -1.0, 0.2])
    traces = rng.normal(0, 2.0, (len(count), 6))
    for at in beats_s:
        traces += 5.0 * np.exp(-0.5 * ((time - at - 0.012) / 0.010) ** 2)[:, None] * gains[None, :]   # 12 ms after the beat
    lags = np.arange(-0.150, 0.1505, 0.001)
    beats_count = (beats_s - start) / slope                                 # the beats on the counter of that device
    average = heartbeat.beat_locked_average(count / 250.0, traces, beats_count / 250.0, lags)
    power = heartbeat.global_field_power(average)
    assert abs(lags[power.argmax()] * 1000 - 12) <= 2
    wrong = heartbeat.beat_locked_average(count / 250.0, traces, (beats_s - start) * 250.0 / 250.0, lags)   # rate ignored
    assert heartbeat.global_field_power(wrong).max() < power.max()


def test_the_two_main_peaks_are_found_when_the_early_one_is_larger():
    from technical_validation.synchronisation.t6_heartbeat import LAGS_S, main_peaks
    lag_ms = LAGS_S * 1000.0
    power = (1.0 * np.exp(-0.5 * ((lag_ms + 15) / 5) ** 2) + 0.7 * np.exp(-0.5 * ((lag_ms - 7) / 5) ** 2)
             + 0.2 * np.exp(-0.5 * ((lag_ms - 47) / 8) ** 2))              # peaks at -15, +7 and +47 ms
    found = main_peaks(power)
    assert found["early_peak_ms"] == -15 and abs(found["early_peak_relative"] - 1.0) < 1e-9
    assert found["late_peak_ms"] == 7 and 0.6 < found["late_peak_relative"] < 0.8


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
    print(f"{len(tests)} tests passed")
