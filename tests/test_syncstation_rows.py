# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Tests of the rows of the SyncStation stream that hold no sample of the SyncStation itself.

A synthetic recording is written to a file in memory, with the layout of the dataset, and read
with the library. In four runs of 18 rows the SyncStation leaves its own channels at zero, as it
occasionally does in the dataset: one run falls within a TTL pulse, one within a pulse code of the
SyncStation train, one on the row in which the first sample of a probe arrives, and in one the
probes have no sample either. The tests check that the pulses are found once, at their time.

Run with ``python -m tests.test_syncstation_rows`` from the root of the repository, or with pytest.
"""
import h5py
import numpy as np

from multimodal_cycling import alignment, dataset, probes

N = 90_000                                      # samples of the SyncStation (45 s)
PULSE = 40                                      # duration of a pulse, in samples (20 ms)
TTL_AT = 3100 + 7800 * np.arange(11)            # SyncMini train, in SyncStation samples
TTL_CODE = (np.arange(11) + 50) % 127 + 1
TRAIN_AT = 5000 + 8100 * np.arange(11)          # SyncStation train
TRAIN_CODE = (np.arange(11) + 119) % 127 + 1    # the codes wrap from 127 to 1
ARRIVAL = {"M1": 400, "M2": 500, "M3": 600, "M4": 700}   # SyncStation sample at which each probe started
FILL = 18                                       # rows of a run without a sample of the SyncStation
FILL_BEFORE = (395, int(TTL_AT[1]) + 20, int(TRAIN_AT[2]) + 10)   # first probe row, within a TTL, within a code
EMPTY_AT = 60_000                               # run in which the probes have no sample either
T0 = 1000.0                                     # Lab Streaming Layer time of the first row (s)


def as_stored(value: np.ndarray) -> np.ndarray:
    """A 16-bit word as the files store it: a signed integer held in a float32."""
    return (((value.astype(np.int64) + 32768) % 65536) - 32768).astype(np.float32)


def write_stream(nwb: h5py.File, name: str, labels: list[str], data: np.ndarray, stamps: np.ndarray) -> None:
    nwb[f"acquisition/{name}/data"] = data
    nwb[f"acquisition/{name}/timestamps"] = stamps
    nwb[f"acquisition/{name}_channels/label"] = np.array(labels, dtype=h5py.string_dtype())


def synthetic_file() -> h5py.File:
    """A recording with the four devices, held in memory."""
    sample = np.arange(N)

    # SyncStation: auxiliary input, trigger word (a buffer level of 20 in the low byte) and counter.
    own = np.zeros((N, 3), np.float32)
    word = np.full(N, 20, np.int64)
    for start in TTL_AT:
        own[start:start + PULSE, 0] = 5.0
    for start, code in zip(TRAIN_AT, TRAIN_CODE):
        word[start:start + PULSE] |= (1 << 15) | (int(code) << 8)
    own[:, 1], own[:, 2] = as_stored(word), as_stored(sample + 60_000)       # the counter wraps during the recording

    # Probes: each starts at its own sample, on the clock of the SyncStation, and receives both trains.
    labels, blocks = [], []
    for probe in dataset.PROBES:
        labels += [f"{probe}_BIO_{k:02d}" for k in range(1, 33)] + [f"{probe}_IMU_{k}" for k in range(1, 5)]
        labels += [f"{probe}_ACC1_TRIG_TRCODE_BUF", f"{probe}_ACC2_COUNTER"]
        n_samples = N - ARRIVAL[probe]
        probe_word = np.zeros(n_samples, np.int64)
        for start, code in zip(np.concatenate((TTL_AT, TRAIN_AT)) - ARRIVAL[probe], np.concatenate((TTL_CODE, TRAIN_CODE))):
            probe_word[start:start + PULSE] |= 1 << 15                       # trigger bit
            probe_word[start + 16:start + PULSE] |= int(code) << 8           # its code, 8 ms later
        block = np.zeros((N, dataset.PROBE_BLOCK_COLUMNS), np.float32)
        block[ARRIVAL[probe]:, 0] = 1.0                                      # a biosignal channel
        block[ARRIVAL[probe]:, 36] = as_stored(probe_word)
        block[ARRIVAL[probe]:, 37] = as_stored(np.arange(n_samples) + 30_000)
        blocks.append(block)
    labels += ["AUX", "SS_ACC1_TRIG_TRCODE_BUF", "SS_ACC2_COUNTER"]

    # Rows without a sample of the SyncStation. In the first run the probes have no sample either; in the
    # others the probes keep filling the rows and the samples of the SyncStation come 18 rows later.
    stream = np.insert(np.hstack(blocks + [own]), [EMPTY_AT] * FILL, 0.0, axis=0)
    own_delayed = stream[:, -3:]
    for before in sorted(FILL_BEFORE, reverse=True):
        own_delayed = np.insert(own_delayed, [before] * FILL, 0.0, axis=0)
    stream = np.vstack((stream, np.zeros((len(own_delayed) - len(stream), stream.shape[1]), np.float32)))
    stream[:, -3:] = own_delayed

    # LiveAmp: one sample every eight of the SyncStation; a pulse is reported on the first sample after each edge.
    trigger = np.full(N // 8, -1.0, np.float32)
    trigger[-(-TTL_AT // 8)] = 255
    trigger[-(-(TTL_AT + PULSE) // 8)] = 127
    liveamp = np.column_stack((trigger, np.arange(N // 8) + 1000)).astype(np.float32)

    nwb = h5py.File("synthetic_recording.nwb", "w", driver="core", backing_store=False)
    write_stream(nwb, dataset.SYNCSTATION, labels, stream, T0 + np.arange(len(stream)) / 2000.0)
    write_stream(nwb, dataset.LIVEAMP, ["Trigger", "SampleCounter"], liveamp, T0 + np.arange(N // 8) / 250.0)
    write_stream(nwb, dataset.SYNCMINI, ["Code"], TTL_CODE.reshape(-1, 1).astype(np.int32), T0 + TTL_AT / 2000.0 + 0.002)
    return nwb


def test_rows_without_a_sample_of_the_syncstation_are_found():
    with synthetic_file() as nwb:
        _, has_sample, has_own_sample = dataset.read_syncstation(nwb, probes=dataset.PROBES)
    assert has_own_sample.sum() == N and (~has_own_sample).sum() == 4 * FILL
    assert not has_own_sample[395:395 + FILL].any() and has_own_sample[394] and has_own_sample[395 + FILL]
    assert all(has_sample[probe].sum() == N - ARRIVAL[probe] for probe in dataset.PROBES)
    assert has_sample["M1"][400] and not has_own_sample[400]         # the first sample of M1 arrives in such a row


def test_ttl_pulses_keep_their_time_and_width():
    with synthetic_file() as nwb:
        shared = alignment.liveamp_syncstation_pulses(nwb)
    assert len(shared) == len(TTL_AT)
    assert np.allclose(shared.syncstation_time_s * 2000.0, TTL_AT, atol=1e-6)    # the counter starts at the first sample
    assert np.allclose(shared.syncstation_width_ms, PULSE / 2.0, atol=1e-6)      # the pulse cut by the run is one pulse
    assert np.array_equal(shared.liveamp_count, -(-TTL_AT // 8) + 1000)


def test_both_trains_and_the_probes_keep_their_pulses():
    with synthetic_file() as nwb:
        found = probes.read_pulses(nwb)
    assert found.ttl_pulses == len(TTL_AT)
    assert np.array_equal(found.syncmini.time, TTL_AT) and np.array_equal(found.syncmini.code, TTL_CODE)
    assert np.array_equal(found.syncstation.time, TRAIN_AT) and np.array_equal(found.syncstation.code, TRAIN_CODE)
    assert not found.errors
    for probe in dataset.PROBES:
        received = found.probes[probe]
        assert abs(received.arrival_time - ARRIVAL[probe]) <= FILL               # a coarse time, but not a wrong one
        for train in (found.syncstation, found.syncmini):
            pairs = probes.shared_pulses(received, train)
            assert len(pairs) == 11
            line = alignment.fit_line(received.position[pairs[:, 0]], train.time[pairs[:, 1]])
            assert abs(line.slope - 1) < 1e-9 and abs(line.intercept - ARRIVAL[probe]) < 1e-6


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
    print(f"{len(tests)} tests passed")
