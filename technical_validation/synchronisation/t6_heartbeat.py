# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""T6 - Does the alignment of the pulses hold for the signals?

Trigger pulses show that two devices agree on the time of a pulse. They do not show that the
analogue signals of the devices are aligned. The heartbeat gives an event that is in the signals
themselves: the electrical field of the heart reaches the scalp and the back at the same instant.

In every recording with a participant (reference block and trials):

1. the beats are detected on an electrode grid over the spine (``heartbeat.virtual_ecg`` and
   ``heartbeat.r_peaks``), on the sample counter of its probe. The lumbar grid (M2) is used, and
   the cervical one (M1) when the lumbar probe has no data or cannot be aligned;
2. each beat is carried to SyncStation time with the line of the probe (``probes.fit_probe_line``)
   and from there to the LiveAmp sample counter with the line between the LiveAmp and the
   SyncStation (``alignment.fit_line`` on their shared pulses);
3. the EEG (10-40 Hz, common average reference) is averaged around the beats, from 150 ms before to
   150 ms after;
4. the time of the peak of the global field power of that average, relative to the beat, is the
   latency of the recording. It is also computed with the first and the second half of the beats;
5. the two main peaks of the global field power are located: the highest local maximum before the
   beat (early peak) and the highest one at or after it (late peak), with their height relative to
   the largest one. When the largest peak of a recording falls on the other side from the usual one
   of the participant, the summary shows whether the usual peak is still there.

The global field power of the average has several peaks and the largest one depends on the participant, so the latency is not
the delay between the two signal paths. What it tests is stability: the lines of every recording
are fitted anew, with starts of the probe and of the LiveAmp that differ between recordings by
hundreds of milliseconds, and the latency of a participant should nevertheless be the same in all
of them.

A latency is usable when the average holds at least 50 beats and the peak of the global field power
is at least three times its median between 150 and 80 ms before the beat.

Outputs (``results/synchronisation/``)
    heartbeat_latency.csv  one row per recording, with the latency and the two main peaks.
    heartbeat_average.csv  global field power of the average of each recording, one row per lag.
    heartbeat_latency_summary.txt  the summary printed at the end.

Usage, from the root of the repository::

    python -m technical_validation.synchronisation.t6_heartbeat [--data DIR] [--out DIR] [--jobs N]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from multimodal_cycling import alignment, counters, dataset, heartbeat, probes

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results" / "synchronisation"

TASKS = ("reference", "passive", "active")      # recordings with a participant
SPINE_PROBES = ("M2", "M1")                     # lumbar grid first, cervical grid otherwise
LAGS_S = np.arange(-0.150, 0.1505, 0.001)       # times around the beat at which the EEG is averaged
BASELINE_S = (-0.150, -0.080)
MIN_PEAK_TO_BASELINE = 3.0
MIN_BEATS = 50
EDGE_SAMPLES = 50                               # LiveAmp samples left out at each end of the recording


def latency(times: np.ndarray, eeg: np.ndarray, beats: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Latency (ms) and contrast of the peak of the global field power of the beat-locked EEG average."""
    power = heartbeat.global_field_power(heartbeat.beat_locked_average(times, eeg, beats, LAGS_S))
    baseline = (LAGS_S >= BASELINE_S[0]) & (LAGS_S <= BASELINE_S[1])
    return float(np.round(LAGS_S[power.argmax()] * 1000.0)), float(power.max() / np.median(power[baseline])), power


def main_peaks(power: np.ndarray) -> dict[str, float]:
    """Lag (ms) and relative height of the highest local maximum before the beat and at or after it."""
    inner = np.flatnonzero((power[1:-1] > power[:-2]) & (power[1:-1] >= power[2:])) + 1
    lags_ms = np.round(LAGS_S * 1000.0)
    out = {}
    for name, side in (("early", lags_ms[inner] < 0), ("late", lags_ms[inner] >= 0)):
        if side.any():
            k = inner[side][power[inner[side]].argmax()]
            out[f"{name}_peak_ms"], out[f"{name}_peak_relative"] = float(lags_ms[k]), float(power[k] / power.max())
        else:
            out[f"{name}_peak_ms"], out[f"{name}_peak_relative"] = np.nan, np.nan
    return out


def measure(recording: dataset.Recording) -> tuple[dict, pd.DataFrame | None]:
    """Measure the heartbeat latency of one recording. Returns its row and the global field power."""
    row = dict(participant=recording.participant, task=recording.task, run=recording.run, recording=recording.name,
               usable=False)
    with h5py.File(recording.path, "r") as nwb:
        if nwb[f"acquisition/{dataset.SYNCSTATION}/data"].shape[0] == 0:
            return dict(row, note="no SyncStation data"), None
        shared = alignment.liveamp_syncstation_pulses(nwb)
        if len(shared) < alignment.MIN_PULSES:
            return dict(row, note="LiveAmp and SyncStation do not share enough pulses"), None
        found = probes.read_pulses(nwb)
        trains = dict(syncstation=found.syncstation, syncmini=found.syncmini)
        for probe in SPINE_PROBES:
            if probe in found.probes and not dataset.probe_in_test_mode(nwb, probe):
                line, train, _ = probes.fit_probe_line(found.probes[probe], trains)
                if line is not None:
                    break
        else:
            return dict(row, note="no spine probe with biosignals and an alignment"), None
        labels = tuple(f"{probe}_BIO_{k:02d}" for k in range(1, 33))
        columns, has_sample, _ = dataset.read_syncstation(nwb, labels + (f"{probe}_ACC2_COUNTER",), (probe,))
        liveamp = dataset.read_channels(nwb, dataset.LIVEAMP, dataset.eeg_labels(nwb) + ["SampleCounter"])

    # 1. Beats on the sample counter of the probe.
    rows = np.flatnonzero(has_sample[probe])
    positions = counters.sample_positions(columns[f"{probe}_ACC2_COUNTER"][rows])
    grid, received = counters.on_sample_grid(np.column_stack([columns[label][rows] for label in labels]), positions)
    peaks = heartbeat.r_peaks(heartbeat.virtual_ecg(grid, dataset.SYNCSTATION_RATE_HZ), dataset.SYNCSTATION_RATE_HZ)
    peaks = peaks[received[peaks]]

    # 2. Probe samples -> SyncStation time -> LiveAmp sample counter.
    to_syncstation_s = alignment.fit_line(shared.liveamp_count, shared.syncstation_time_s)
    beats = (line(peaks) / dataset.SYNCSTATION_RATE_HZ - to_syncstation_s.intercept) / to_syncstation_s.slope

    # 3. EEG around the beats, on the LiveAmp sample counter (in seconds at the nominal rate).
    count = liveamp.pop("SampleCounter").astype(np.float64)
    eeg = heartbeat.band_pass(np.column_stack(list(liveamp.values())).astype(np.float64), dataset.LIVEAMP_RATE_HZ)
    eeg -= eeg.mean(axis=1, keepdims=True)
    beats = beats[(beats > count[0] + EDGE_SAMPLES) & (beats < count[-1] - EDGE_SAMPLES)] / dataset.LIVEAMP_RATE_HZ
    row.update(probe=probe, probe_train=train, beats=int(len(beats)),
               probe_start_offset_ms=(found.probes[probe].arrival_time - line(0.0)) * 1000.0 / dataset.SYNCSTATION_RATE_HZ)
    if len(beats) < MIN_BEATS:
        return dict(row, note="fewer beats than required"), None
    row["heart_rate_bpm"] = 60.0 / float(np.median(np.diff(beats)))
    times = count / dataset.LIVEAMP_RATE_HZ
    row["latency_ms"], row["peak_to_baseline"], power = latency(times, eeg, beats)
    half = len(beats) // 2
    row["latency_first_half_ms"], _, _ = latency(times, eeg, beats[:half])
    row["latency_second_half_ms"], _, _ = latency(times, eeg, beats[half:])
    row.update(main_peaks(power))
    row["usable"] = bool(row["peak_to_baseline"] >= MIN_PEAK_TO_BASELINE)
    average = pd.DataFrame(dict(participant=recording.participant, recording=recording.name,
                                lag_ms=np.round(LAGS_S * 1000.0).astype(int), global_field_power_uv=power))
    return row, average


def summarise(table: pd.DataFrame) -> str:
    """Text summary of the table, for the console."""
    usable = table[table.usable]
    lines = [f"{len(usable)} of {len(table)} recordings with a usable latency "
             f"({usable.participant.nunique()} participants); beats per recording: median {usable.beats.median():.0f}",
             "not usable: " + (", ".join(f"{r.recording} ({r.note if isinstance(r.note, str) else f'peak {r.peak_to_baseline:.1f} times the baseline'})"
                                         for r in table[~table.usable].itertuples()) or "none"), "",
             "Per participant: recordings, latency (median, smallest to largest), range of the latency,",
             "and range of the start offset of the probe that the alignment removes:"]
    by = usable.groupby("participant").agg(recordings=("latency_ms", "size"), median=("latency_ms", "median"),
                                           low=("latency_ms", "min"), high=("latency_ms", "max"),
                                           start_low=("probe_start_offset_ms", "min"), start_high=("probe_start_offset_ms", "max"))
    for participant, r in by.iterrows():
        lines.append(f"  {participant}: {r.recordings:.0f} recordings, {r['median']:+.1f} ms ({r.low:+.0f} to {r.high:+.0f}), "
                     f"range {r.high - r.low:.0f} ms; start offset of the probe from {r.start_low:.0f} to {r.start_high:.0f} ms")
    spread, start = by.high - by.low, by.start_high - by.start_low
    halves = (usable.latency_second_half_ms - usable.latency_first_half_ms).abs()
    lines += ["", f"Range of the latency within a participant: median {spread.median():.1f} ms, largest {spread.max():.1f} ms",
              f"Range of the start offset of the probe within a participant: median {start.median():.0f} ms, largest {start.max():.0f} ms",
              f"Difference between the two halves of a recording: median {halves.median():.1f} ms, "
              f"at most 2 ms in {int((halves <= 2).sum())} of {len(halves)}, largest {halves.max():.0f} ms",
              "Probe used: " + ", ".join(f"{probe} in {n}" for probe, n in usable.probe.value_counts().items())]

    # Recordings whose largest peak is on the other side of the beat from the usual one of the participant.
    lines += ["", "Recordings whose largest peak is on the other side of the beat from the participant's median latency:"]
    odd = []
    for participant, group in usable.groupby("participant"):
        usual_late = group.latency_ms.median() >= 0
        other = group[(group.latency_ms >= 0) != usual_late]
        side = "late" if usual_late else "early"
        rest = group.drop(other.index)[f"{side}_peak_ms"]
        for r in other.itertuples():
            odd.append(f"  {r.recording}: largest peak at {r.latency_ms:+.0f} ms; {side} peak at "
                       f"{getattr(r, side + '_peak_ms'):+.0f} ms, {getattr(r, side + '_peak_relative'):.2f} of the largest "
                       f"(other recordings of {participant}: {rest.min():+.0f} to {rest.max():+.0f} ms)")
    lines += odd or ["  none"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the tables")
    parser.add_argument("--jobs", type=int, default=3, help="recordings processed in parallel")
    args = parser.parse_args(argv)

    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(measure, dataset.recordings(args.data, tasks=TASKS)))
    table = pd.DataFrame([row for row, _ in results])
    table["run"] = table["run"].astype("Int64")         # the reference block has no run index
    if "note" not in table:
        table["note"] = np.nan
    averages = pd.concat([average for _, average in results if average is not None], ignore_index=True)

    args.out.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(args.out / "heartbeat_latency.csv", index=False)
    averages.round(5).to_csv(args.out / "heartbeat_average.csv", index=False)
    pd.set_option("display.width", 200)
    text = summarise(table)
    (args.out / "heartbeat_latency_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
