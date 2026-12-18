# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""S1 - Do the spinal grids record the heartbeat? Checked against the PPG of another device.

The heartbeat is the largest component of the raw electrospinogram (ESG). Its rate, obtained from
the grids over the spine (SyncStation), should agree with the rate obtained from the
photoplethysmogram (PPG) of the Shimmer, a different sensor, on a different part of the body and with
its own clock.

In every recording with a participant (reference block and trials) and for each spinal grid (M1
cervical, M2 lumbar) with biosignals:

1. the probe samples are placed by their sample counter (``counters.on_sample_grid``), and the beats
   are detected on the first principal component of the grid between 10 and 40 Hz
   (``heartbeat.virtual_ecg`` and ``heartbeat.r_peaks``). Beats that fall on lost samples are dropped;
2. the heart rate of the grid is 60 divided by the median of the beat-to-beat intervals between
   0.33 and 1.5 s (40 to 180 beats per minute);
3. the pulses of the PPG are detected with NeuroKit2 (``ppg_clean`` and ``ppg_peaks``), and the heart
   rate of the PPG is computed in the same way, over the same span of the recording. The span is
   taken on the Lab Streaming Layer clock, whose error between the two devices (tens of milliseconds;
   see the synchronisation validation) is negligible over minutes;
4. the size of the beat on the grid: the monopolar signals, band-pass filtered between 20 and
   450 Hz, are averaged from 250 ms before to 250 ms after each beat, and the peak-to-peak amplitude
   of the average is compared with the root mean square of the signal between beats (from 300 ms
   after a beat to 200 ms before the next one, in intervals longer than 0.7 s), expressed as the
   peak-to-peak value of a sine wave of the same RMS (2 sqrt(2) RMS), in dB. The median over the
   electrodes is reported.

The agreement is counted within 3 beats per minute.

Outputs (``results/esg/``)
    heartbeat.csv          one row per recording and spinal grid.
    heartbeat_summary.txt  the summary printed at the end.

Usage, from the root of the repository::

    python -m technical_validation.esg.s1_heartbeat [--data DIR] [--out DIR] [--jobs N]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import signal

from multimodal_cycling import counters, dataset, heartbeat

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results" / "esg"

TASKS = ("reference", "passive", "active")      # recordings with a participant
SPINAL_GRIDS = {"M1": "cervical", "M2": "lumbar"}
RR_RANGE_S = (0.33, 1.5)                        # plausible beat-to-beat intervals
AGREEMENT_BPM = 3.0
EMG_BAND_HZ = (20.0, 450.0)
AVERAGE_HALF_WIDTH_S = 0.25
BETWEEN_BEATS_S = (0.3, 0.2)                    # left out after a beat and before the next one
MIN_GAP_S = 0.7                                 # shortest interval used for the level between beats


def heart_rate_bpm(beat_times_s: np.ndarray) -> float:
    """60 divided by the median of the plausible beat-to-beat intervals (NaN if there are none)."""
    intervals = np.diff(beat_times_s)
    intervals = intervals[(intervals > RR_RANGE_S[0]) & (intervals < RR_RANGE_S[1])]
    return 60.0 / float(np.median(intervals)) if len(intervals) else np.nan


def ppg_pulse_times(ppg: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Times of the pulses of a photoplethysmogram, with the detector of NeuroKit2."""
    import neurokit2

    rate = int(round(dataset.SHIMMER_RATE_HZ))
    clean = neurokit2.ppg_clean(ppg.astype(np.float64), sampling_rate=rate)
    centred = clean - clean.mean()
    if np.mean(centred ** 3) < 0:                    # pulses as positive peaks
        clean = -clean
    _, found = neurokit2.ppg_peaks(clean, sampling_rate=rate)
    return times[np.asarray(found["PPG_Peaks"], dtype=np.int64)]


def beat_size(grid: np.ndarray, received: np.ndarray, peaks: np.ndarray) -> tuple[float, float, float]:
    """Median over the electrodes of the beat (µV peak to peak), the level between beats and their ratio (dB)."""
    rate = dataset.SYNCSTATION_RATE_HZ
    level = grid.std(axis=0)
    good = (level >= heartbeat.FLAT_RMS) & (level <= heartbeat.NOISY_RMS_RATIO * np.median(level[level >= heartbeat.FLAT_RMS]))
    sos = signal.butter(4, EMG_BAND_HZ, btype="band", fs=rate, output="sos")
    emg = signal.sosfiltfilt(sos, grid[:, good].astype(np.float64), axis=0)
    half = int(AVERAGE_HALF_WIDTH_S * rate)
    inside = peaks[(peaks > half) & (peaks < len(emg) - half)]
    average = np.mean([emg[k - half:k + half] for k in inside], axis=0)
    peak_to_peak = average.max(axis=0) - average.min(axis=0)
    between = np.zeros(len(emg), bool)
    for a, b in zip(peaks[:-1], peaks[1:]):
        if b - a > MIN_GAP_S * rate:
            between[a + int(BETWEEN_BEATS_S[0] * rate):b - int(BETWEEN_BEATS_S[1] * rate)] = True
    rms = np.sqrt(np.mean(emg[between & received] ** 2, axis=0))
    ratio_db = 20.0 * np.log10(peak_to_peak / (2.0 * np.sqrt(2.0) * rms))
    return float(np.median(peak_to_peak)), float(np.median(2.0 * np.sqrt(2.0) * rms)), float(np.median(ratio_db))


def measure(recording: dataset.Recording) -> list[dict]:
    """Heart rate of each spinal grid and of the PPG in one recording."""
    base = dict(participant=recording.participant, task=recording.task, run=recording.run, recording=recording.name)
    rows = []
    with h5py.File(recording.path, "r") as nwb:
        if nwb[f"acquisition/{dataset.SYNCSTATION}/data"].shape[0] == 0:
            return [dict(base, grid=g, note="no SyncStation data") for g in SPINAL_GRIDS]
        grids = [p for p in SPINAL_GRIDS if not dataset.probe_in_test_mode(nwb, p)]
        for p in SPINAL_GRIDS:
            if p not in grids:
                rows.append(dict(base, grid=p, note="no biosignals (test mode or no data)"))
        labels = {p: tuple(f"{p}_BIO_{k:02d}" for k in range(1, 33)) for p in grids}
        wanted = tuple(label for p in grids for label in labels[p] + (f"{p}_ACC2_COUNTER",))
        columns, has_sample, _ = dataset.read_syncstation(nwb, wanted, tuple(grids))
        syncstation_lsl = dataset.read_timestamps(nwb, dataset.SYNCSTATION)
        shimmer_lsl = dataset.read_timestamps(nwb, dataset.SHIMMER)
        ppg = dataset.read_channels(nwb, dataset.SHIMMER, ("PPG_Optical",))["PPG_Optical"] if len(shimmer_lsl) else None
    pulses = ppg_pulse_times(ppg, shimmer_lsl) if ppg is not None and len(ppg) > 10 * dataset.SHIMMER_RATE_HZ else None

    for p in grids:
        row = dict(base, grid=p, location=SPINAL_GRIDS[p])
        sample_rows = np.flatnonzero(has_sample[p])
        if len(sample_rows) < 10 * dataset.SYNCSTATION_RATE_HZ:
            rows.append(dict(row, note="fewer than 10 s of samples"))
            continue
        positions = counters.sample_positions(columns[f"{p}_ACC2_COUNTER"][sample_rows])
        grid, received = counters.on_sample_grid(np.column_stack([columns[label][sample_rows] for label in labels[p]]), positions)
        peaks = heartbeat.r_peaks(heartbeat.virtual_ecg(grid, dataset.SYNCSTATION_RATE_HZ), dataset.SYNCSTATION_RATE_HZ)
        peaks = peaks[received[peaks]]
        row.update(beats=int(len(peaks)),
                   heart_rate_esg_bpm=heart_rate_bpm(peaks / dataset.SYNCSTATION_RATE_HZ))
        row["beat_uv"], row["between_beats_uv"], row["beat_to_between_db"] = beat_size(grid, received, peaks)
        if pulses is None:
            rows.append(dict(row, note="no PPG"))
            continue
        start, stop = syncstation_lsl[sample_rows[0]], syncstation_lsl[sample_rows[-1]]
        inside = pulses[(pulses >= start) & (pulses <= stop)]
        row.update(ppg_pulses=int(len(inside)), heart_rate_ppg_bpm=heart_rate_bpm(inside))
        rows.append(row)
    return rows


def summarise(table: pd.DataFrame) -> str:
    """Text summary of the table."""
    both = table.dropna(subset=["heart_rate_esg_bpm", "heart_rate_ppg_bpm"]).copy()
    both["difference_bpm"] = both.heart_rate_esg_bpm - both.heart_rate_ppg_bpm
    agree = both.difference_bpm.abs() <= AGREEMENT_BPM
    lines = [f"{len(table)} recording x grid rows; {len(both)} with a heart rate from the grid and from the PPG",
             f"within {AGREEMENT_BPM:.0f} bpm: {int(agree.sum())} of {len(both)}; "
             f"|difference| median {both.difference_bpm.abs().median():.2f} bpm",
             "not compared: " + (", ".join(f"{r.recording} {r.grid} ({r.note})" for r in table[table.note.notna()].itertuples()) or "none"),
             "", "Per grid (median over recordings):"]
    for p, g in both.groupby("grid"):
        a = g.difference_bpm.abs() <= AGREEMENT_BPM
        lines.append(f"  {p} ({SPINAL_GRIDS[p]}): within {AGREEMENT_BPM:.0f} bpm {int(a.sum())} of {len(g)}; beat {g.beat_uv.median():.0f} µV "
                     f"peak to peak, {g.beat_to_between_db.median():+.1f} dB over the signal between beats "
                     f"(range {g.beat_to_between_db.min():+.1f} to {g.beat_to_between_db.max():+.1f})")
    lines += ["", "Pairs outside the agreement:"]
    out = both[~agree]
    lines += [f"  {r.recording} {r.grid}: grid {r.heart_rate_esg_bpm:.1f}, PPG {r.heart_rate_ppg_bpm:.1f} bpm, "
              f"beat {r.beat_to_between_db:+.1f} dB, {r.beats} beats" for r in out.itertuples()] or ["  none"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the tables")
    parser.add_argument("--jobs", type=int, default=3, help="recordings processed in parallel")
    args = parser.parse_args(argv)

    with ProcessPoolExecutor(args.jobs) as pool:
        table = pd.DataFrame([row for rows in pool.map(measure, dataset.recordings(args.data, tasks=TASKS)) for row in rows])
    table["run"] = table["run"].astype("Int64")
    if "note" not in table:
        table["note"] = np.nan
    summary = summarise(table)
    args.out.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(args.out / "heartbeat.csv", index=False)
    (args.out / "heartbeat_summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
