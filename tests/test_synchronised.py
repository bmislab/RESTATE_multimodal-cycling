# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Tests of the reader of the synchronised streams.

A synthetic recording with the layout of the published files is written to a file in memory: a
LiveAmp series with a start time and a rate, linked to the raw stream; a Shimmer series with one
time stamp per sample, also linked; probe M1 in the order of its counter, with a lost sample; probe
M3 not aligned (no series, and the reason in the alignment table). The tests check times, channels,
the cut of an epoch and the alignment table.

Run with ``python -m tests.test_synchronised`` from the root of the repository, or with pytest.
"""
import h5py
import numpy as np

from multimodal_cycling import dataset, synchronised

LIVEAMP_START, LIVEAMP_RATE = 12.5, 249.99
PROBE_START, PROBE_RATE = 11.25, 1999.92


def synthetic_file() -> h5py.File:
    nwb = h5py.File("synthetic.nwb", "w", driver="core", backing_store=False)
    text = h5py.string_dtype()

    nwb[f"acquisition/{dataset.LIVEAMP}/data"] = np.arange(2000, dtype=np.float32).reshape(1000, 2)
    nwb[f"acquisition/{dataset.LIVEAMP}_channels/label"] = np.array(["Cz", "Trigger"], dtype=text)
    nwb[f"acquisition/{dataset.LIVEAMP}_channels/unit"] = np.array(["uV", "n/a"], dtype=text)
    nwb[f"acquisition/{dataset.SHIMMER}/data"] = np.ones((512, 1), np.float32)
    nwb[f"acquisition/{dataset.SHIMMER}_channels/label"] = np.array(["PPG_Optical"], dtype=text)
    nwb[f"acquisition/{dataset.SHIMMER}_channels/unit"] = np.array(["mV"], dtype=text)
    ss_labels = [f"M1_BIO_{i:02d}" for i in range(1, 33)] + [f"M1_IMU_{i}" for i in range(1, 5)] + \
        ["M1_ACC1_TRIG_TRCODE_BUF", "M1_ACC2_COUNTER"] + list(dataset.SYNCSTATION_OWN_CHANNELS)
    nwb[f"acquisition/{dataset.SYNCSTATION}_channels/label"] = np.array(ss_labels, dtype=text)
    nwb[f"acquisition/{dataset.SYNCSTATION}_channels/unit"] = np.array(["uV"] * 32 + ["n/a"] * 9, dtype=text)

    module = nwb.create_group(synchronised.MODULE)
    liveamp = module.create_group("LiveAmp_synchronized")
    liveamp["data"] = h5py.SoftLink(f"/acquisition/{dataset.LIVEAMP}/data")
    liveamp["starting_time"] = LIVEAMP_START
    liveamp["starting_time"].attrs["rate"] = LIVEAMP_RATE
    shimmer = module.create_group("Shimmer_synchronized")
    shimmer["data"] = h5py.SoftLink(f"/acquisition/{dataset.SHIMMER}/data")
    shimmer["timestamps"] = 10.0 + np.arange(512) / 256.0
    probe = np.arange(4000 * 38, dtype=np.float32).reshape(4000, 38)
    probe[7] = np.nan                                       # a lost sample
    module["M1_synchronized/data"] = probe
    module["M1_synchronized/starting_time"] = PROBE_START
    module["M1_synchronized/starting_time"].attrs["rate"] = PROBE_RATE
    module["SyncStation_synchronized/data"] = np.zeros((10, 3), np.float32)
    module["SyncStation_synchronized/timestamps"] = np.arange(10) / 2000.0

    devices = ["SyncStation", "LiveAmp", "M1", "M3", "Shimmer"]
    module["alignment/device"] = np.array(devices, dtype=text)
    module["alignment/method"] = np.array(["counter", "line", "line", "not aligned: fewer than 5 pulses", "offset"], dtype=text)
    module["alignment/pulses"] = np.array([60, 61, 59, 0, 0])
    module["alignment/fit_rms_ms"] = np.array([0.2, 1.2, 0.2, np.nan, np.nan])
    module["alignment/slope"] = np.ones(5)
    module["alignment/intercept"] = np.zeros(5)
    return nwb


def test_available_leaves_out_devices_not_aligned():
    with synthetic_file() as nwb:
        assert synchronised.available(nwb) == ["LiveAmp", "M1", "Shimmer", "SyncStation"]


def test_time_from_start_and_rate():
    with synthetic_file() as nwb:
        stream = synchronised.read_device(nwb, "LiveAmp")
    assert stream.time.size == 1000
    assert np.isclose(stream.time[0], LIVEAMP_START)
    assert np.allclose(np.diff(stream.time), 1.0 / LIVEAMP_RATE)


def test_linked_data_and_channels():
    with synthetic_file() as nwb:
        stream = synchronised.read_device(nwb, "LiveAmp")
        raw = nwb[f"acquisition/{dataset.LIVEAMP}/data"][()]
    assert np.array_equal(stream.data, raw)
    assert stream.labels == ["Cz", "Trigger"] and stream.units == ["uV", "n/a"]
    assert np.array_equal(stream.channel("Trigger"), raw[:, 1])


def test_time_stamps_per_sample():
    with synthetic_file() as nwb:
        stream = synchronised.read_device(nwb, "Shimmer")
    assert np.allclose(stream.time, 10.0 + np.arange(512) / 256.0)


def test_probe_columns_and_lost_samples():
    with synthetic_file() as nwb:
        stream = synchronised.read_device(nwb, "M1")
        own = synchronised.read_device(nwb, "SyncStation")
    assert stream.labels[0] == "M1_BIO_01" and stream.labels[-1] == "M1_ACC2_COUNTER" and len(stream.labels) == 38
    assert stream.units[0] == "uV"
    assert np.isnan(stream.data[7]).all() and not np.isnan(stream.data[8]).any()
    assert own.labels == list(dataset.SYNCSTATION_OWN_CHANNELS)


def test_epoch_cut_on_the_common_clock():
    with synthetic_file() as nwb:
        liveamp = synchronised.read_device(nwb, "LiveAmp")
        probe = synchronised.read_device(nwb, "M1")
    start, stop = 12.6, 12.9
    for stream in (liveamp, probe):
        cut = stream.between(start, stop)
        assert cut.time[0] >= start and cut.time[-1] < stop
        assert cut.data.shape[0] == cut.time.size
    assert abs(liveamp.between(start, stop).time.size - 0.3 * LIVEAMP_RATE) <= 1
    assert abs(probe.between(start, stop).time.size - 0.3 * PROBE_RATE) <= 1


def test_alignment_table():
    with synthetic_file() as nwb:
        table = synchronised.alignment(nwb)
    assert table["M3"]["method"].startswith("not aligned:")
    assert table["LiveAmp"]["pulses"] == 61


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"{name}: ok")
