# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Tests of ``multimodal_cycling.pulses`` on synthetic signals.

Run with ``python -m tests.test_pulses`` from the root of the repository, or with pytest.
"""
import numpy as np

from multimodal_cycling import pulses


def test_ttl_onsets():
    level = np.full(1000, 0.006)
    for start in (100, 400, 900):
        level[start:start + 40] = 5.0
    assert np.array_equal(pulses.ttl_onsets(level), [100, 400, 900])
    assert pulses.ttl_onsets(np.full(1000, 0.006)).size == 0


def test_liveamp_pulse_onsets():
    trigger = np.full(500, -1.0)
    trigger[[50, 300]] = 255                               # rising edges
    trigger[[55, 305]] = 127                               # falling edges, 20 ms later
    assert np.array_equal(pulses.liveamp_pulse_onsets(trigger), [50, 300])


def trigger_word(n: int, pulses_at: dict[int, int], code_delay: int = 16, code_length: int = 20) -> np.ndarray:
    """Trigger word of a probe: the bit rises at each pulse and its code follows ``code_delay`` samples later."""
    word = np.zeros(n, np.int64)
    for start, code in pulses_at.items():
        word[start:start + code_delay + code_length] |= 1 << 15
        word[start + code_delay:start + code_delay + code_length] |= code << 8
    word |= 37                                             # buffer level in the low byte
    return (((word + 32768) % 65536) - 32768).astype(np.float32)   # stored as signed 16-bit in a float


def test_trigger_word_bit_and_code():
    word = trigger_word(2000, {100: 66, 900: 67, 1500: 127})
    trigger_bit, code = pulses.split_trigger_word(word)
    assert np.array_equal(pulses.bit_onsets(trigger_bit), [100, 900, 1500])
    index, value = pulses.code_onsets(code)
    assert np.array_equal(index, [116, 916, 1516]) and np.array_equal(value, [66, 67, 127])


def test_match_by_code_separates_two_trains():
    rate = 2000.0
    emitted_times = np.arange(20) * 4.05 * rate            # the train of the emitter, codes 120, 121, ... wrapping
    emitted_codes = (np.arange(20) + 119) % 127 + 1
    delay = 1.0127 * rate                                  # the receiver is 1012.7 ms late, drifting -25 ppm
    received_times = emitted_times + delay - 25e-6 * emitted_times
    other_times = np.arange(22) * 3.9 * rate + 700         # a second train with codes in the same range
    other_codes = (np.arange(22) + 115) % 127 + 1
    times = np.concatenate((received_times, other_times))
    codes = np.concatenate((emitted_codes, other_codes))
    order = np.argsort(times)

    pairs = pulses.match_by_code(times[order], codes[order], emitted_times, emitted_codes, 3 * rate, 0.020 * rate)
    assert len(pairs) == 20
    assert np.array_equal(np.sort(pairs[:, 1]), np.arange(20))
    measured = times[order][pairs[:, 0]] - emitted_times[pairs[:, 1]]
    assert np.allclose(measured, delay - 25e-6 * emitted_times[pairs[:, 1]])


def test_match_by_code_without_candidates():
    pairs = pulses.match_by_code(np.array([10.0]), np.array([5]), np.array([10.0]), np.array([6]), 3.0, 0.02)
    assert pairs.shape == (0, 2)


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
    print(f"{len(tests)} tests passed")
