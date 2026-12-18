# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Tests of ``multimodal_cycling.ats`` on a synthetic spinal grid with a heartbeat.

Run with ``python -m tests.test_ats`` from the root of the repository, or with pytest.
"""
import numpy as np

from multimodal_cycling import ats

FS = 2000.0
SECONDS = 30


def beat_train(n: int, period_s: float = 0.85) -> np.ndarray:
    return np.arange(int(0.5 * FS), n - int(0.5 * FS), int(period_s * FS))


def qrs(n: int, beats: np.ndarray) -> np.ndarray:
    """A QRS-like wave (two Gaussians, 30 ms wide) at each beat."""
    t = np.arange(-int(0.1 * FS), int(0.1 * FS)) / FS
    shape = np.exp(-(t / 0.008) ** 2) - 0.4 * np.exp(-((t - 0.02) / 0.012) ** 2)
    x = np.zeros(n)
    for b in beats:
        x[b - len(t) // 2:b + len(t) // 2] += shape
    return x


def grid(seed: int = 1):
    """8 channels: a heartbeat common to all (different gain and sign per channel) plus white noise."""
    rng = np.random.default_rng(seed)
    n = int(SECONDS * FS)
    beats = beat_train(n)
    heart = qrs(n, beats)
    gains = np.array([150, 120, -100, 90, -140, 110, 130, -80.0])
    noise = 5 * rng.standard_normal((n, len(gains)))
    return heart[:, None] * gains + noise, beats, noise


def test_grid_beats_are_found():
    x, beats, _ = grid()
    combed = np.column_stack([ats.comb_filter(x[:, k], FS) for k in range(x.shape[1])])
    found = ats.grid_beats(combed, FS)
    assert len(found) == len(beats)
    assert np.max(np.abs(found - beats)) < 0.02 * FS                 # within 20 ms


def test_polarity_follows_the_sign_of_each_channel():
    x, beats, _ = grid()
    assert ats.polarity(x[:, 0], beats, FS) == 1 and ats.polarity(x[:, 2], beats, FS) == -1


def test_heartbeat_is_removed():
    x, beats, _ = grid()
    out = ats.remove_heartbeat(x, FS)
    half = int(0.03 * FS)
    around = np.concatenate([np.arange(b - half, b + half) for b in beats[2:-2]])
    for k in range(x.shape[1]):
        before = np.sqrt(np.mean(ats.tapered_high_pass(ats.comb_filter(x[:, k], FS), FS)[around] ** 2))
        after = np.sqrt(np.mean(out[around, k] ** 2))
        assert after < 0.2 * before, (k, before, after)              # more than 14 dB less heartbeat


def test_parallel_gives_the_same_result():
    x, _, _ = grid()
    assert np.array_equal(ats.remove_heartbeat(x[:, :4], FS), ats.remove_heartbeat(x[:, :4], FS, jobs=2))


def test_flat_channel_stays_zero():
    x, _, _ = grid()
    x[:, 3] = 0.0
    assert not ats.remove_heartbeat(x, FS)[:, 3].any()


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
    print(f"{len(tests)} tests passed")
