# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Tests of ``multimodal_cycling.probes`` on a synthetic recording.

A probe that started 612 ms before the row in which its first sample arrived, and whose clock runs
25 ppm slow, receives two trains. The tests check that each pulse is assigned to its train and that
the line recovers the start and the rate of the probe.

Run with ``python -m tests.test_probes`` from the root of the repository, or with pytest.
"""
import numpy as np

from multimodal_cycling import alignment, probes

RATE = 2000.0
N_ROWS = 400_000                       # 200 s of SyncStation samples
ARRIVAL_ROW = 3000                     # row in which the first sample of the probe arrived
START_TIME = ARRIVAL_ROW - 0.612 * RATE   # SyncStation sample at which that sample was really acquired
SLOPE = 1 + 25e-6                      # SyncStation samples per probe sample


def as_stored(value: np.ndarray) -> np.ndarray:
    """A 16-bit word as the files store it: a signed integer held in a float32."""
    return (((value.astype(np.int64) + 32768) % 65536) - 32768).astype(np.float32)


def synthetic_recording(lost: slice | None = None, uncounted: int = 0, uncounted_from: int | None = None):
    """Columns of a recording with one probe and the two trains. Returns what ``probe_pulses`` needs.

    ``uncounted`` samples pass without being counted from probe sample ``uncounted_from`` (default: the
    end of the ``lost`` gap)."""
    time = np.arange(N_ROWS)                                   # SyncStation counter, unwrapped, no lost rows
    train_a = probes.Train("syncstation", np.arange(20) * 8100.0 + 5000, (np.arange(20) + 119) % 127 + 1)
    train_b = probes.Train("syncmini", np.arange(22) * 7800.0 + 6100, (np.arange(22) + 50) % 127 + 1)

    n_samples = N_ROWS - ARRIVAL_ROW
    position = np.arange(n_samples)
    word = np.zeros(n_samples, np.int64)
    for train in (train_a, train_b):
        for pulse_time, code in zip(train.time, train.code):
            start = int(np.ceil((pulse_time - START_TIME) / SLOPE))     # first probe sample after the pulse
            word[start:start + 40] |= 1 << 15                           # trigger bit
            word[start + 16:start + 40] |= int(code) << 8               # its code, 8 ms later
    keep = np.ones(n_samples, bool)
    if lost is not None:
        keep[lost] = False                                              # samples that never arrived
    if uncounted_from is not None:
        keep[uncounted_from - uncounted:uncounted_from] = False         # dropped without the counter jumping
    rows = ARRIVAL_ROW + np.arange(keep.sum())                          # received samples fill consecutive rows
    stream_word, stream_counter = np.zeros(N_ROWS, np.float32), np.zeros(N_ROWS, np.float32)
    stream_word[rows] = as_stored(word[keep])
    start_uncounted = uncounted_from if uncounted_from is not None else (lost.stop if lost is not None else 0)
    counted = position - uncounted * (position >= start_uncounted)                  # time the counter missed
    stream_counter[rows] = as_stored(counted[keep] + 60000)             # the counter wraps during the recording
    return stream_word, stream_counter, rows, time, train_a, train_b


def test_each_pulse_goes_to_its_train():
    word, counter, rows, time, train_a, train_b = synthetic_recording()
    found = probes.probe_pulses(word, counter, rows, time)
    assert len(found) == 42 and found.codes_without_bit == 0
    assert found.arrival_time == ARRIVAL_ROW
    assert len(probes.shared_pulses(found, train_a)) == 20
    assert len(probes.shared_pulses(found, train_b)) == 22


def test_line_recovers_start_and_rate_and_the_other_train_agrees():
    word, counter, rows, time, train_a, train_b = synthetic_recording()
    found = probes.probe_pulses(word, counter, rows, time)
    pairs = probes.shared_pulses(found, train_a)
    line = alignment.fit_line(found.position[pairs[:, 0]], train_a.time[pairs[:, 1]])
    assert abs((found.arrival_time - line(0.0)) / RATE - 0.612) < 0.0005          # start within one sample
    assert abs((line.slope - SLOPE) * 1e6) < 5.0                                  # rate within 5 ppm (20 pulses in 160 s)
    other = probes.shared_pulses(found, train_b)
    difference = line(found.position[other[:, 0]]) - train_b.time[other[:, 1]]
    assert np.abs(difference).max() <= 1.5                                        # the independent train agrees


def test_lost_samples_do_not_move_the_pulses():
    word, counter, rows, time, train_a, _ = synthetic_recording(lost=slice(101_000, 103_502))   # 2502 samples, no pulse in them
    found = probes.probe_pulses(word, counter, rows, time)
    pairs = probes.shared_pulses(found, train_a)
    assert len(pairs) == 20
    line = alignment.fit_line(found.position[pairs[:, 0]], train_a.time[pairs[:, 1]])
    residual = train_a.time[pairs[:, 1]] - line(found.position[pairs[:, 0]])
    assert np.abs(residual).max() <= 1.5
    line, used, _ = probes.fit_probe_line(found, {"syncstation": train_a, "syncmini": probes.Train("syncmini", np.zeros(0), np.zeros(0, int))})
    assert used == "syncstation" and line.steps == ()                            # no step where there is none


def test_a_step_at_a_gap_is_found_and_corrected():
    # 12 samples pass in the gap that the counter does not count: the pulses after it come 6 ms late
    word, counter, rows, time, train_a, train_b = synthetic_recording(lost=slice(101_000, 103_502), uncounted=12)
    found = probes.probe_pulses(word, counter, rows, time)
    pairs = probes.shared_pulses(found, train_a)
    plain = alignment.fit_line(found.position[pairs[:, 0]], train_a.time[pairs[:, 1]])
    assert np.abs(train_a.time[pairs[:, 1]] - plain(found.position[pairs[:, 0]])).max() > 4    # uncorrected: off by several samples
    line, used, all_pairs = probes.fit_probe_line(found, {"syncstation": train_a, "syncmini": train_b})
    assert [(s.samples, s.lost) for s in line.steps] == [(12, 2490)]          # the counter counts 2490 of the 2502 lost
    step = line.steps[0]
    assert step.first < 103_502 - 12 <= step.last                                # the gap lies between the bracketing pulses
    assert step.position == (step.first + step.last) // 2                        # and the step is placed midway
    for train, shared in ((train_a, all_pairs["syncstation"]), (train_b, probes.shared_pulses(found, train_b))):
        assert np.abs(train.time[shared[:, 1]] - line(found.position[shared[:, 0]])).max() <= 1.5   # both trains agree again
    assert abs((found.arrival_time - line(0.0)) / RATE - 0.612) < 0.0005


def test_a_step_after_the_gap_is_placed_by_the_other_train():
    # as in one pair of the dataset: the time is lost after the gap, where the counter does not jump;
    # a pulse of the other train that arrives between the gap and that point still agrees with the plain line
    true_from = 107_100                                                         # between a SyncMini pulse (~105 700) and a SyncStation one (~108 500)
    word, counter, rows, time, train_a, train_b = synthetic_recording(lost=slice(101_000, 103_502), uncounted=12,
                                                                      uncounted_from=true_from)
    found = probes.probe_pulses(word, counter, rows, time)
    line, used, all_pairs = probes.fit_probe_line(found, {"syncstation": train_a, "syncmini": train_b})
    assert used == "syncstation" and len(line.steps) == 1 and line.steps[0].samples == 12
    step = line.steps[0]
    assert step.first < true_from <= step.last                                   # bracketed by the pulses around the true point
    assert step.first > 103_502 - 12                                             # not at the gap: a later pulse still agreed
    for train, shared in ((train_a, all_pairs["syncstation"]), (train_b, probes.shared_pulses(found, train_b))):
        assert np.abs(train.time[shared[:, 1]] - line(found.position[shared[:, 0]])).max() <= 1.5   # both trains agree


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
    print(f"{len(tests)} tests passed")
