# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Time of every sample of every device on one common clock.

The devices of a recording run on four kinds of clocks (see ``alignment``, ``probes`` and the
synchronisation steps T2 to T5). This module puts all of them on one clock, the *common clock*:

* the reference is the sample counter of the SyncStation, to which the LiveAmp is tied by the TTL
  of the SyncMini (line of T3) and every MUOVI probe by its trigger pulses (line of T4);
* the SyncStation clock is then expressed in seconds of the session, the Lab Streaming Layer
  clock in which the epochs of the protocol are given, with a line fitted to the markers that the
  SyncMini sends to the computer for the same pulses (T2). The common clock therefore keeps the
  epochs valid, while the intervals between devices come from the hardware counters;
* the Shimmer receives no pulse. Its time stamps are smoothed with a line on its tick counter and
  moved back by the offset measured, for the same participant, in the synchronisation recordings
  (T5). Its precision is that of the offset, which cannot be checked outside those recordings.

Every conversion is a line, so the time of a probe, whose samples are put in the order of its
counter, is fully given by a start time and a rate. The LiveAmp, the Shimmer and the SyncStation
itself are given one time per sample.

Nothing here changes a sample: the module returns times, the order of the probe samples and the
parameters of each line.

This module computed the synchronised streams of the published files. It feeds the last paragraph of
"Methods, Synchronisation and recording" and the paragraph on the synchronised streams of "Data
Records, File content".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import h5py
import numpy as np

from . import alignment, counters, dataset, probes, pulses

SHIMMER_TICKS_PER_S = 32768.0
SHIMMER_LINE_STEP = 64            # one sample in 64 (0.25 s) is enough for the line of the Shimmer time stamps


@dataclass(frozen=True)
class DeviceTime:
    """How one device was put on the common clock.

    method     what the time is based on, in words.
    pulses     pulses used for the line (0 when no line on pulses was fitted).
    fit_rms_ms residual of that line at those pulses.
    slope, intercept  the line from the clock of the device to the common clock, in the units of
               the device clock (LiveAmp samples, probe samples, SyncStation seconds, Shimmer
               seconds) to seconds.
    """

    method: str
    pulses: int = 0
    fit_rms_ms: float = float("nan")
    slope: float = float("nan")
    intercept: float = float("nan")


@dataclass
class CommonClock:
    """Times of one recording on the common clock.

    marker_line          SyncStation seconds -> seconds of the session (``None`` if not possible).
    syncstation_rows     rows of the SyncStation stream that hold a sample of the SyncStation itself.
    syncstation_time     common time of each of those rows.
    liveamp_time         common time of each LiveAmp sample, or ``None``.
    probe_rows           per probe, for each sample in the order of its counter, the row of the
                         SyncStation stream that holds it (-1 if the sample was lost).
    probe_start, probe_rate  per probe, common time of its first sample and samples per second of
                         the common clock. A probe that could not be aligned is left out.
    shimmer_time         common time of each Shimmer sample, or ``None``.
    devices              per device, how its time was obtained (also for those left out, with why).
    """

    marker_line: alignment.Line | None = None
    syncstation_rows: np.ndarray | None = None
    syncstation_time: np.ndarray | None = None
    liveamp_time: np.ndarray | None = None
    probe_rows: dict[str, np.ndarray] = field(default_factory=dict)
    probe_start: dict[str, float] = field(default_factory=dict)
    probe_rate: dict[str, float] = field(default_factory=dict)
    shimmer_time: np.ndarray | None = None
    devices: dict[str, DeviceTime] = field(default_factory=dict)


def _rms_ms(residual_s: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(residual_s)))) * 1000.0


def _none_aligned(clock: CommonClock, reason: str) -> CommonClock:
    """Record that no device of the recording could be put on the common clock, and why."""
    for device in ("SyncStation", "LiveAmp") + dataset.PROBES + ("Shimmer",):
        clock.devices[device] = DeviceTime(f"not aligned: {reason}")
    return clock


def probe_order(counter: np.ndarray, present: np.ndarray, line: probes.ProbeLine | None = None) -> np.ndarray:
    """Row of the stream that holds each sample of a probe, in the order of its counter (-1 if lost).

    Position 0 is the first sample received (``counters.sample_positions``). With the line of the
    probe, the samples that passed at a counter step and that the counter did not count
    (``probes.CounterStep``) are inserted as lost, so that the order is again a line in time.
    """
    rows = np.flatnonzero(present)
    positions = counters.sample_positions(counter[rows])
    if line is not None:
        positions = line.corrected(positions)
    order = np.full(int(positions[-1]) + 1, -1, np.int64)
    order[positions] = rows
    return order


def _steps_text(line: probes.ProbeLine) -> str:
    def one(step: probes.CounterStep) -> str:
        if step.first is None:
            return (f"; {step.samples} samples not counted by the counter added after the gap at probe sample "
                    f"{step.position} ({step.lost} samples lost there)")
        return (f"; {step.samples} samples not counted by the counter added at probe sample {step.position}, midway "
                f"between the pulses at probe samples {step.first} and {step.last} that bracket the step "
                f"(samples between them may be off by up to {step.samples} samples; {step.lost} samples lost there)")
    return "".join(one(step) for step in line.steps)


def compute(nwb: h5py.File, shimmer_offset_s: float | None) -> CommonClock:
    """Put every device of an open NWB file on the common clock.

    Parameters
    ----------
    nwb : the recording.
    shimmer_offset_s : offset of the Shimmer time stamps for this participant, measured in the
        synchronisation recordings (T5, time stamp of the flash on the line of the tick counter
        minus time stamp of the marker). ``None`` if it could not be measured: the Shimmer is then
        left out.
    """
    clock = CommonClock()
    if nwb[f"acquisition/{dataset.SYNCSTATION}/data"].shape[0] == 0:
        return _none_aligned(clock, "the SyncStation stream is empty")

    # SyncStation: its counter on its own rows, and the line from it to the markers of the SyncMini.
    channels = ("AUX", "SS_ACC1_TRIG_TRCODE_BUF", "SS_ACC2_COUNTER") + tuple(
        f"{probe}_{name}" for probe in dataset.PROBES for name in ("ACC1_TRIG_TRCODE_BUF", "ACC2_COUNTER"))
    columns, has_sample, has_own_sample = dataset.read_syncstation(nwb, channels, dataset.PROBES)
    own = np.flatnonzero(has_own_sample)
    syncstation_s = counters.unwrap_counter(columns["SS_ACC2_COUNTER"][own]) / dataset.SYNCSTATION_RATE_HZ
    syncstation_lsl = dataset.read_timestamps(nwb, dataset.SYNCSTATION)[own]
    marker_lsl = dataset.read_timestamps(nwb, dataset.SYNCMINI)
    onsets = pulses.ttl_onsets(columns["AUX"][own])
    pairs = alignment.pair_by_time(marker_lsl, syncstation_lsl[onsets])
    if len(pairs) < alignment.MIN_PULSES:
        return _none_aligned(clock, f"only {len(pairs)} SyncMini markers paired with the TTL on the SyncStation, "
                                    "so the SyncStation clock cannot be placed in session time")
    x, y = syncstation_s[onsets[pairs[:, 1]]], marker_lsl[pairs[:, 0]]
    marker_line = alignment.fit_line(x, y)
    clock.marker_line = marker_line
    clock.syncstation_rows = own
    clock.syncstation_time = marker_line(syncstation_s)
    clock.devices["SyncStation"] = DeviceTime("SyncStation counter, placed in session time with the SyncMini markers",
                                              len(pairs), _rms_ms(y - marker_line(x)), marker_line.slope,
                                              marker_line.intercept)

    # LiveAmp: line from its counter to SyncStation seconds on the shared TTL pulses (T3).
    shared = alignment.liveamp_syncstation_pulses(nwb)
    if len(shared) >= alignment.MIN_PULSES:
        line = alignment.fit_line(shared.liveamp_count, shared.syncstation_time_s)
        count = dataset.read_channels(nwb, dataset.LIVEAMP, ("SampleCounter",))["SampleCounter"].astype(np.float64)
        clock.liveamp_time = marker_line(line(count))
        residual = shared.syncstation_time_s - line(shared.liveamp_count)
        clock.devices["LiveAmp"] = DeviceTime("LiveAmp counter, line to the SyncStation on the SyncMini TTL",
                                              len(shared), _rms_ms(residual), marker_line.slope * line.slope,
                                              marker_line.slope * line.intercept + marker_line.intercept)
    else:
        clock.devices["LiveAmp"] = DeviceTime(f"not aligned: {len(shared)} SyncMini pulses shared with the SyncStation")

    # Probes: line from the sample position of each probe to SyncStation samples (T4).
    time = counters.unwrap_counter_by_row(columns["SS_ACC2_COUNTER"], has_own_sample)
    marker_code = nwb[f"acquisition/{dataset.SYNCMINI}/data"][()].ravel()
    trains = {"syncstation": probes.syncstation_train(columns["SS_ACC1_TRIG_TRCODE_BUF"][own], time[own]),
              "syncmini": probes.syncmini_train(columns["AUX"][own], time[own], syncstation_lsl, marker_lsl, marker_code)}
    for probe, present in has_sample.items():
        if not present.any():
            clock.devices[probe] = DeviceTime("not aligned: no sample of the probe")
            continue
        rows = np.flatnonzero(present)
        counter = columns[f"{probe}_ACC2_COUNTER"]
        try:
            found = probes.probe_pulses(columns[f"{probe}_ACC1_TRIG_TRCODE_BUF"], counter, rows, time)
        except counters.CounterError as error:
            clock.devices[probe] = DeviceTime(f"not aligned: {error}")
            continue
        line, train, shared_pairs = probes.fit_probe_line(found, trains)
        if line is None:
            clock.devices[probe] = DeviceTime("not aligned: fewer than "
                                              f"{alignment.MIN_PULSES} pulses of either train")
            continue
        used = shared_pairs[train]
        residual_s = (trains[train].time[used[:, 1]] - line(found.position[used[:, 0]])) / dataset.SYNCSTATION_RATE_HZ
        slope = marker_line.slope * line.slope / dataset.SYNCSTATION_RATE_HZ
        intercept = marker_line.slope * line.intercept / dataset.SYNCSTATION_RATE_HZ + marker_line.intercept
        clock.probe_rows[probe] = probe_order(counter, present, line)
        clock.probe_start[probe] = intercept
        clock.probe_rate[probe] = 1.0 / slope
        clock.devices[probe] = DeviceTime(f"probe counter, line to the SyncStation on the {train} train" + _steps_text(line),
                                          len(used), _rms_ms(residual_s), slope, intercept)

    # Shimmer: time stamps smoothed on the tick counter, minus the offset of the participant (T5).
    if shimmer_offset_s is None:
        clock.devices["Shimmer"] = DeviceTime("not aligned: no usable offset in the synchronisation recordings")
    else:
        ticks = dataset.read_channels(nwb, dataset.SHIMMER, ("Tick_Counter",))["Tick_Counter"].astype(np.float64)
        tick_s = ticks / SHIMMER_TICKS_PER_S
        stamps = dataset.read_timestamps(nwb, dataset.SHIMMER)
        line = alignment.fit_line(tick_s[::SHIMMER_LINE_STEP], stamps[::SHIMMER_LINE_STEP])
        clock.shimmer_time = line(tick_s) - shimmer_offset_s
        clock.devices["Shimmer"] = DeviceTime("Shimmer time stamps on a line of its tick counter, minus the offset "
                                              "measured in the synchronisation recordings of the participant",
                                              0, float("nan"), line.slope, line.intercept - shimmer_offset_s)
    return clock
