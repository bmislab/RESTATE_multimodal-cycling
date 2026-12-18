# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Tests of ``multimodal_cycling.counters`` on synthetic counters.

Run with ``python -m tests.test_counters`` from the root of the repository, or with pytest.
"""
import numpy as np

from multimodal_cycling.counters import CounterError, sample_positions, unwrap_counter, unwrap_counter_by_row


def as_stored(count: np.ndarray) -> np.ndarray:
    """A counter as the files store it: a signed 16-bit integer held in a float32."""
    return (((count + 32768) % 65536) - 32768).astype(np.float32)


def test_unwrap_follows_wrap_around():
    count = np.arange(65530, 65545)
    assert np.array_equal(unwrap_counter(as_stored(count)), count - count[0])


def test_unwrap_keeps_gaps():
    count = np.array([10, 11, 12, 20, 21])                 # seven samples missing after 12
    assert np.array_equal(unwrap_counter(as_stored(count)), [0, 1, 2, 10, 11])


def test_unwrap_recovers_after_isolated_glitch():
    count = np.array([43, 44, 43, 44, 45])                 # as seen in the SyncStation counter
    assert np.array_equal(unwrap_counter(as_stored(count)), [0, 1, 0, 1, 2])


def test_unwrap_empty():
    assert unwrap_counter(np.array([], np.float32)).size == 0


def test_unwrap_by_row_skips_rows_without_a_sample():
    count = np.arange(40000, 40015)
    stream = np.concatenate(([0, 0], as_stored(count[:6]), np.zeros(18), as_stored(count[6:]), [0]))
    has_sample = np.ones(stream.size, bool)
    has_sample[[0, 1, -1]] = False                         # before the first sample and after the last
    has_sample[8:26] = False                               # a run of 18 rows within the recording
    by_row = unwrap_counter_by_row(stream, has_sample)
    assert np.array_equal(by_row[has_sample], count - count[0])
    assert np.all((by_row[8:26] > 5) & (by_row[8:26] < 6)) and np.all(np.diff(by_row[7:27]) > 0)
    assert by_row[0] == by_row[1] == 0 and by_row[-1] == count[-1] - count[0]
    as_values = unwrap_counter(stream)                     # what the zeros give if read as counter values
    assert abs(as_values[8] - as_values[7]) > 20000 and as_values[26] - as_values[7] == 1


def test_unwrap_by_row_needs_a_sample():
    try:
        unwrap_counter_by_row(np.zeros(5), np.zeros(5, bool))
    except CounterError:
        return
    raise AssertionError("no error for a stream without samples")


def test_positions_of_a_probe_with_lost_samples_across_wrap_around():
    count = np.concatenate((np.arange(65000, 65536), np.arange(65536 + 2502, 65536 + 3000)))   # one buffer lost
    positions = sample_positions(as_stored(count))
    assert positions[0] == 0 and positions[-1] == count[-1] - count[0]
    assert np.diff(positions).max() == 2503


def test_positions_reject_repeated_or_backward_counter():
    for count in ([5, 6, 6, 7], [5, 6, 4, 7]):
        try:
            sample_positions(as_stored(np.array(count)))
        except CounterError:
            continue
        raise AssertionError(f"no error for {count}")


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
    print(f"{len(tests)} tests passed")
