# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""T2 - How good are the Lab Streaming Layer time stamps?

Every sample in the files carries a Lab Streaming Layer (LSL) time stamp on the clock of the
computer, and the epochs of the protocol are given on that clock. This script measures, in every
recording, what those time stamps are worth, using the hardware of each device as the reference:

1. jitter of each stream: a device samples at a constant rate, so its time stamps should lie on a
   line against its own sample counter. The distance of the time stamps from that line (fitted over
   the whole recording) is the jitter that the path to the computer adds. It is summarised by its
   root mean square, its range and the 99th percentile of its absolute value, together with the
   time at which the largest distance occurs. Measured for the LiveAmp
   (``SampleCounter``), the SyncStation (``SS_ACC2_COUNTER``) and the Shimmer (``Tick_Counter``).
   For the SyncStation it is measured on the rows that hold a sample of the SyncStation itself,
   and the table also tells how many rows do not and how many samples its counter counts that are
   not in the stream;
2. SyncMini markers: the SyncMini reports each pulse to the computer as a marker and delivers the
   same pulse by cable to the SyncStation. A line from SyncStation time to the time stamp of the
   marker, and its residual, tell how well the markers tie the clock of the computer to the
   hardware clock.

3. setup offset of the LiveAmp and of the SyncStation: time stamp of each pulse in the data of the
   device minus time stamp of the marker of the same pulse, i.e. the delay of the data path of the
   device relative to the marker, which Lab Streaming Layer cannot know. That of the Shimmer is in
   ``t5_shimmer``.

The difference between the time stamps of the LiveAmp and of the SyncStation at their shared pulses,
which shows the error of an alignment made with time stamps alone, is in the tables of
``t3_liveamp_syncstation``.

Outputs (``results/synchronisation/``)
    lsl_time_stamps.csv          one row per recording.
    lsl_time_stamps_summary.txt  the summary printed at the end.

Usage, from the root of the repository::

    python -m technical_validation.synchronisation.t2_lsl_time_stamps [--data DIR] [--out DIR] [--jobs N]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from multimodal_cycling import alignment, counters, dataset, pulses

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results" / "synchronisation"

LINE_POINTS = 1500                # samples, evenly spaced, on which the line of a stream is fitted
SHIMMER_TICKS_PER_S = 32768.0


def distance_from_line(count: np.ndarray, stamps: np.ndarray) -> np.ndarray:
    """Distance (ms) of every time stamp of a stream from a line fitted on its sample counter."""
    step = max(1, len(count) // LINE_POINTS)
    line = alignment.fit_line(count[::step], stamps[::step])
    return (stamps - line(count)) * 1000.0


def stamp_jitter(count: np.ndarray, stamps: np.ndarray, device: str) -> dict:
    """Summary of ``distance_from_line`` for one stream, as columns of the table.

    Root mean square, range (largest minus smallest) and 99th percentile of the absolute distance,
    in ms, and the time since the first sample at which the largest absolute distance occurs, in s.
    """
    distance_ms = distance_from_line(count, stamps)
    largest = int(np.argmax(np.abs(distance_ms)))
    return {f"{device}_jitter_rms_ms": float(np.sqrt(np.mean(distance_ms ** 2))),
            f"{device}_jitter_range_ms": float(np.ptp(distance_ms)),
            f"{device}_jitter_p99_ms": float(np.percentile(np.abs(distance_ms), 99)),
            f"{device}_jitter_largest_at_s": float(stamps[largest] - stamps[0])}


def setup_offset(pulse_stamps: np.ndarray, marker_stamps: np.ndarray, device: str) -> dict:
    """Setup offset of a device: time stamp of each pulse in its data minus time stamp of the marker of that pulse.

    The same pulse reaches the computer as a marker and the device as an input, so the difference
    between the two time stamps is the delay of the data path of the device relative to that of the
    marker. Returns the median and the standard deviation over the pulses of the recording, in ms,
    and the number of pulses, as columns of the table (empty if fewer than ``alignment.MIN_PULSES``).
    """
    pairs = alignment.pair_by_time(marker_stamps, pulse_stamps)
    if len(pairs) < alignment.MIN_PULSES:
        return {}
    offset_ms = (pulse_stamps[pairs[:, 1]] - marker_stamps[pairs[:, 0]]) * 1000.0
    return {f"{device}_setup_offset_ms": float(np.median(offset_ms)), f"{device}_setup_offset_sd_ms": float(np.std(offset_ms)),
            f"{device}_setup_offset_pulses": int(len(offset_ms))}


def measure(recording: dataset.Recording) -> dict:
    """Measure the time stamps of one recording."""
    row = dict(participant=recording.participant, task=recording.task, run=recording.run, recording=recording.name)
    with h5py.File(recording.path, "r") as nwb:
        liveamp = dataset.read_channels(nwb, dataset.LIVEAMP, ("SampleCounter", "Trigger"))
        liveamp_lsl = dataset.read_timestamps(nwb, dataset.LIVEAMP)
        row.update(stamp_jitter(liveamp["SampleCounter"].astype(np.float64), liveamp_lsl, "liveamp"))

        shimmer_ticks = dataset.read_channels(nwb, dataset.SHIMMER, ("Tick_Counter",))["Tick_Counter"].astype(np.float64)
        row.update(stamp_jitter(shimmer_ticks / SHIMMER_TICKS_PER_S, dataset.read_timestamps(nwb, dataset.SHIMMER), "shimmer"))

        marker_lsl = dataset.read_timestamps(nwb, dataset.SYNCMINI)
        row["markers"] = int(marker_lsl.size)
        row.update(setup_offset(liveamp_lsl[pulses.liveamp_pulse_onsets(liveamp["Trigger"])], marker_lsl, "liveamp"))
        if nwb[f"acquisition/{dataset.SYNCSTATION}/data"].shape[0] == 0:
            return row
        columns, _, has_own_sample = dataset.read_syncstation(nwb, ("AUX", "SS_ACC2_COUNTER"))
        own = np.flatnonzero(has_own_sample)            # rows that hold a sample of the SyncStation itself
        syncstation_lsl = dataset.read_timestamps(nwb, dataset.SYNCSTATION)[own]

    syncstation_count = counters.unwrap_counter(columns["SS_ACC2_COUNTER"][own])
    row["syncstation_rows_without_sample"] = int(has_own_sample.size - own.size)
    row["syncstation_missing_samples"] = int(syncstation_count[-1] + 1 - own.size)      # counted but not in the stream
    syncstation_s = syncstation_count / dataset.SYNCSTATION_RATE_HZ
    row.update(stamp_jitter(syncstation_s, syncstation_lsl, "syncstation"))

    onsets = pulses.ttl_onsets(columns["AUX"][own])
    row.update(setup_offset(syncstation_lsl[onsets], marker_lsl, "syncstation"))
    pairs = alignment.pair_by_time(marker_lsl, syncstation_lsl[onsets])
    row["marker_pulses"] = int(len(pairs))
    if len(pairs) >= alignment.MIN_PULSES:
        x, y = syncstation_s[onsets[pairs[:, 1]]], marker_lsl[pairs[:, 0]]
        residual_ms = (y - alignment.fit_line(x, y)(x)) * 1000.0
        row.update(marker_residual_rms_ms=float(np.sqrt(np.mean(residual_ms ** 2))),
                   marker_residual_max_ms=float(np.abs(residual_ms).max()))
    return row


def summarise(table: pd.DataFrame) -> str:
    """Text summary of the table, for the console."""
    spread = lambda column, digits=2: (f"{table[column].median():.{digits}f} "                 # noqa: E731
                                       f"({table[column].min():.{digits}f} to {table[column].max():.{digits}f})")
    lines = [f"{len(table)} recordings", "", "Time stamps against the sample counter of the device, median (range):"]
    for device in ("liveamp", "syncstation", "shimmer"):
        lines.append(f"  {device:12s} RMS {spread(device + '_jitter_rms_ms')} ms, range {spread(device + '_jitter_range_ms', 1)} ms, "
                     f"99th percentile of the absolute distance {spread(device + '_jitter_p99_ms')} ms")
    lines += ["", "Recordings in which the largest distance is within the first second of the stream:"]
    for device in ("liveamp", "syncstation", "shimmer"):
        at = table[device + "_jitter_largest_at_s"].dropna()
        lines.append(f"  {device:12s} {int((at < 1.0).sum())} of {len(at)}")
    without = table[table.syncstation_rows_without_sample > 0]
    lines += ["", "Rows of the SyncStation stream and samples of the SyncStation itself:",
              f"  samples that its counter counts and the stream does not hold, per recording: "
              f"{spread('syncstation_missing_samples', 0)}",
              "  recordings with rows without a sample of the SyncStation: "
              + (", ".join(f"{r.recording} ({r.syncstation_rows_without_sample:.0f} rows)" for r in without.itertuples()) or "none")]
    with_markers = table[table.marker_residual_rms_ms.notna()]
    lines += ["", f"SyncMini markers against the TTL on the SyncStation clock ({len(with_markers)} recordings):",
              f"  residual RMS {spread('marker_residual_rms_ms')} ms, largest {table.marker_residual_max_ms.max():.2f} ms", "",
              "Recordings with the largest jitter:"]
    for device in ("liveamp", "syncstation", "shimmer"):
        worst = table.nlargest(3, device + "_jitter_range_ms")
        lines.append(f"  {device:12s} " + ", ".join(f"{r.recording} ({getattr(r, device + '_jitter_range_ms'):.0f} ms)"
                                                   for r in worst.itertuples()))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the tables")
    parser.add_argument("--jobs", type=int, default=3, help="recordings processed in parallel")
    args = parser.parse_args(argv)

    with ProcessPoolExecutor(args.jobs) as pool:
        table = pd.DataFrame(list(pool.map(measure, dataset.recordings(args.data))))
    table["run"] = table["run"].astype("Int64")         # the reference block has no run index

    args.out.mkdir(parents=True, exist_ok=True)
    table.round(6).to_csv(args.out / "lsl_time_stamps.csv", index=False)
    pd.set_option("display.width", 200)
    text = summarise(table)
    (args.out / "lsl_time_stamps_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
