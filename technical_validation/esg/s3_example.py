# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""S3 - Example recording for the figure of the ESG: the heartbeat before and after its removal.

Exports the data that panels a and c of the figure of the ESG (``figure_esg``) draw from one recording;
the other panels are drawn from the tables of S1 and S2. Nothing is measured here that is not
already measured in S1 and S2: this step only keeps the traces of one recording.

The recording is chosen from the tables of S1, S2 and D0, before reading any file: among the lumbar
grids whose heart rate agreed with the PPG, in recordings in which no second of the PPG reached the
limit of the sensor (D0, ``ppg_saturated_seconds``; in six participants the pulse wave is clipped, see
Usage Notes), the one whose beat-to-between ratio (S1) is closest to the median of the lumbar grids,
provided that the lumbar grid and the Shimmer are on the common clock.

In that recording, the lumbar grid goes through the same chain as in S2 (``s2_ats.grid_signals``:
comb filter and 20 Hz high-pass = "before"; adaptive template subtraction = "after"), and

1. the beat-locked average of every live electrode, from 250 ms before to 250 ms after the beats of
   the grid, before and after the ATS. The median over the electrodes of its peak-to-peak value is
   the value of S2 for this recording, which is printed as a check;
2. five seconds of one electrode before and after the ATS, with the beats of the grid, and the PPG of
   the hand over the same five seconds with its pulses (NeuroKit2, as in S1), both on the common clock.
   The electrode is the live one whose beat-locked peak-to-peak value before the ATS is closest to
   the median of the grid: the central one in order of that value or, with an even number of live
   electrodes, the upper of the two central ones, which are equally close. The five seconds start 0.1 s before a beat of the grid and lie wholly
   within one pedalling block of the trial (epochs 100 or 101). Of the windows from the middle of
   the recording on that have every sample of the electrode, no second marked
   saturated or flat, and every beat followed by its pulse within the window (and no pulse without
   its beat), the one with the lowest root mean square after the ATS is kept, so that the panel
   shows the heartbeat and not a burst of muscle activity, which the ATS does not remove.

Outputs (``results/esg/``)
    esg_example.csv          the five seconds of the electrode (2000 Hz), before and after the ATS.
    esg_example_ppg.csv      the PPG over the same five seconds (256 Hz).
    esg_example_events.csv   beats of the grid and pulses of the PPG in those five seconds.
    esg_example_average.csv  beat-locked averages of every live electrode, before and after the ATS.
    esg_example_summary.txt  the choice and the check against S2.

Usage, from the root of the repository (after S1 and S2)::

    python -m technical_validation.esg.s3_example [--data DIR] [--out DIR] [--channel-jobs N]

(It also needs ``results/eda_ppg/shimmer_quality.csv``, from step D0.)

The ATS of one grid takes a few minutes.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from multimodal_cycling import dataset, synchronised
from technical_validation.esg import s1_heartbeat, s2_ats

DEFAULT_OUT = s2_ats.DEFAULT_OUT
GRID = "M2"                      # lumbar grid
WINDOW_S = 5.0
RATE = s2_ats.RATE
SHIMMER_QUALITY = Path(__file__).resolve().parents[2] / "results" / "eda_ppg" / "shimmer_quality.csv"


def candidates(out: Path) -> pd.DataFrame:
    """Lumbar grids that agreed with the PPG and went through the ATS, closest to the median ratio first."""
    beats, ats = pd.read_csv(out / "heartbeat.csv"), pd.read_csv(out / "ats.csv")
    lumbar = beats[(beats.grid == GRID) & beats.heart_rate_ppg_bpm.notna() & beats.heart_rate_esg_bpm.notna()].copy()
    lumbar = lumbar[(lumbar.heart_rate_esg_bpm - lumbar.heart_rate_ppg_bpm).abs() <= s1_heartbeat.AGREEMENT_BPM]
    done = ats[(ats.grid == GRID) & ats.kr2_before.notna()][["recording", "beat_before_uv", "beat_after_uv"]]
    lumbar = lumbar.merge(done, on="recording")
    if not SHIMMER_QUALITY.exists():
        raise FileNotFoundError(f"{SHIMMER_QUALITY} not found: run step D0 first.")
    quality = pd.read_csv(SHIMMER_QUALITY)
    unclipped = quality.loc[quality.ppg_saturated_seconds == 0, "recording"]
    lumbar = lumbar[lumbar.recording.isin(unclipped)]
    median = beats[beats.grid == GRID].beat_to_between_db.median()
    lumbar["distance_db"] = (lumbar.beat_to_between_db - median).abs()
    return lumbar.sort_values(["distance_db", "recording"]).reset_index(drop=True), median


def beat_averages(traces: np.ndarray, beats: np.ndarray) -> np.ndarray:
    """Average of each channel around the beats (lags x channels), as ``s2_ats.beat_average_peak_to_peak``."""
    half = int(s2_ats.HALF_WIDTH_S * RATE)
    inside = beats[(beats > half) & (beats < len(traces) - half)]
    return np.mean([traces[k - half:k + half] for k in inside], axis=0)


LEAD_S = 0.1                     # the window starts this long before a beat
MAX_DELAY_S = 0.6                # a pulse later than this after a beat is not its pulse


BLOCKS = ("100", "101")          # pedalling blocks of a trial (attention on / away)


def quietest_window(usable: np.ndarray, time: np.ndarray, beats: np.ndarray, pulses: np.ndarray,
                    after: np.ndarray, blocks: list[tuple[float, float]]) -> int:
    """First sample of the window, among those that start LEAD_S before a beat from the middle on, in which
    every sample is usable and beats and pulses pair one to one (each beat followed by its pulse within the
    window), with the lowest root mean square of ``after`` (the electrode after the ATS)."""
    n = int(WINDOW_S * RATE)
    best = None
    for b in beats[beats >= len(usable) // 2]:
        start = b - int(LEAD_S * RATE)
        if start + n > len(usable) or not usable[start:start + n].all():
            continue
        t0, t1 = time[start], time[start] + WINDOW_S
        if not any(a <= t0 and t1 <= b for a, b in blocks):
            continue
        bt = time[beats[(time[beats] >= t0) & (time[beats] < t1)]]
        pt = pulses[(pulses >= t0) & (pulses < t1)]
        if len(bt) and len(bt) == len(pt) and np.all((pt - bt > 0) & (pt - bt < MAX_DELAY_S)):
            rms = float(np.sqrt(np.mean(after[start:start + n] ** 2)))
            if best is None or rms < best[0]:
                best = (rms, int(start))
    if best is None:
        raise RuntimeError("no window after the middle of the recording with clean samples and paired beats and pulses")
    return best[1]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder of the tables of S1 and S2")
    parser.add_argument("--channel-jobs", type=int, default=1, help="channels processed in parallel")
    args = parser.parse_args(argv)

    table, median_db = candidates(args.out)
    by_name = {r.name: r for r in dataset.recordings(args.data, tasks=s2_ats.TASKS)}
    for row in table.itertuples():
        recording = by_name[row.recording]
        with h5py.File(recording.path, "r") as nwb:
            if {GRID, "Shimmer"} <= set(synchronised.available(nwb)):
                break
    else:
        raise RuntimeError("no candidate recording with the lumbar grid and the Shimmer on the common clock")

    with h5py.File(recording.path, "r") as nwb:
        s = s2_ats.grid_signals(nwb, GRID, args.channel_jobs)
        time = s2_ats.grid_time(nwb, GRID, len(s["raw"]))
        shimmer = synchronised.read_device(nwb, "Shimmer")
        blocks = [(a, b) for code, a, b in dataset.read_epochs(nwb) if code in BLOCKS]
    live, labels = s["live"], s["labels"]

    before = beat_averages(s["filtered"][:, live], s["beats"])
    after = beat_averages(s["ats"][:, live], s["beats"])
    pp_before, pp_after = np.ptp(before, axis=0), np.ptp(after, axis=0)
    # Closest to the median, chosen by rank: with an even number of electrodes the two central ones are
    # equally close, and comparing their distances would leave the choice to the last bit of the arithmetic.
    chosen = int(np.argsort(pp_before, kind="stable")[len(pp_before) // 2])
    electrode = labels[chosen]      # labels holds the live electrodes only (s2_ats.grid_signals)

    ppg = shimmer.channel("PPG_Optical").astype(np.float64)
    pulses = s1_heartbeat.ppg_pulse_times(ppg, shimmer.time)
    marked = s2_ats.set_aside_marked_seconds(s["ats"][:, live[[chosen]]], [electrode], recording.name, GRID)[:, 0]
    start = quietest_window(s["received"] & np.isfinite(marked), time, s["beats"], pulses, s["ats"][:, live[chosen]], blocks)
    window = slice(start, start + int(WINDOW_S * RATE))
    t0 = float(time[start])
    t1 = t0 + WINDOW_S

    in_ppg = (shimmer.time >= t0) & (shimmer.time < t1)
    beat_times = time[s["beats"]]

    base = dict(participant=recording.participant, recording=recording.name, grid=GRID, electrode=electrode)
    pd.DataFrame(dict(base, time_s=time[window] - t0, before_uv=s["filtered"][window, live[chosen]],
                      after_uv=s["ats"][window, live[chosen]])).round(4).to_csv(args.out / "esg_example.csv", index=False)
    pd.DataFrame(dict(base, time_s=shimmer.time[in_ppg] - t0, ppg=ppg[in_ppg], ppg_unit=shimmer.units[shimmer.labels.index("PPG_Optical")])
                 ).round(4).to_csv(args.out / "esg_example_ppg.csv", index=False)
    events = pd.concat([pd.DataFrame(dict(base, kind="grid beat", time_s=beat_times[(beat_times >= t0) & (beat_times < t1)] - t0)),
                        pd.DataFrame(dict(base, kind="PPG pulse", time_s=pulses[(pulses >= t0) & (pulses < t1)] - t0))])
    events.round(4).to_csv(args.out / "esg_example_events.csv", index=False)
    lags_ms = (np.arange(before.shape[0]) - before.shape[0] // 2) / RATE * 1000
    pd.concat([pd.DataFrame(dict(base, average_electrode=label, lag_ms=lags_ms, before_uv=before[:, k], after_uv=after[:, k]))
               for k, label in enumerate(labels)]).round(4).to_csv(args.out / "esg_example_average.csv", index=False)

    summary = "\n".join([
        f"Recording: {recording.name}, lumbar grid ({GRID}); beat {row.beat_to_between_db:+.1f} dB over the signal between "
        f"beats, median of the lumbar grids {median_db:+.1f} dB",
        f"Heart rate: grid {row.heart_rate_esg_bpm:.1f}, PPG {row.heart_rate_ppg_bpm:.1f} bpm",
        f"Electrode shown: {electrode} (beat-locked {pp_before[chosen]:.0f} -> {pp_after[chosen]:.1f} µV peak to peak; "
        f"grid median {np.median(pp_before):.0f} -> {np.median(pp_after):.1f})",
        f"Window: {t0:.2f} to {t1:.2f} s of the session ({int(((beat_times >= t0) & (beat_times < t1)).sum())} grid beats, "
        f"{int(((pulses >= t0) & (pulses < t1)).sum())} PPG pulses)",
        f"Check against S2 (ats.csv, median over electrodes): before {row.beat_before_uv:.2f} vs {np.median(pp_before):.2f} µV, "
        f"after {row.beat_after_uv:.2f} vs {np.median(pp_after):.2f} µV -> "
        + ("same" if np.isclose(row.beat_before_uv, np.median(pp_before), atol=0.01)
           and np.isclose(row.beat_after_uv, np.median(pp_after), atol=0.01) else "DIFFERENT")])
    (args.out / "esg_example_summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
