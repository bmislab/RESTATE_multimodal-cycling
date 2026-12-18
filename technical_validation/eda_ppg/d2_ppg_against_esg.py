# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""D2 - Do the quality marks of the PPG agree with an independent heartbeat?

The rules of Orphanidou et al. (2015) mark windows of the photoplethysmogram (PPG) that a pulse detector
may not handle (D0). Whether a window really gives a wrong heart rate can be checked against the
heartbeat recorded by the grid over the lumbar spine (M2), which agreed with the PPG over the whole
recording in all the recordings in which it gave beats (S1 of the electrospinography). The cervical grid is
not used: its heartbeat is weaker and it disagreed with the PPG in all the recordings of one participant.

For each window of 10 s of D0 (same samples):

1. heart rate of the PPG: 60 divided by the median interval between the pulses detected in the window
   (NeuroKit2, as in D0);
2. heart rate of the spine: the same, with the beats detected on the grid (``heartbeat.virtual_ecg`` and
   ``heartbeat.r_peaks``, as in S1), placed in time with the Lab Streaming Layer time stamps of the
   SyncStation rows that carry the samples of the probe. The windows of the PPG are taken with the time
   stamps of the Shimmer. The error of these time stamps between the two devices (tens of
   milliseconds; see the synchronisation validation) is small against a window of 10 s;
3. the window agrees when the two rates differ by at most 3 beats per minute (the criterion of S1).

Windows in which the spine gives fewer than 5 beats, or a rate outside 40-180 beats per minute, are left
out (no reference).

Outputs (``results/eda_ppg/``)
    ppg_against_esg.csv          one row per PPG window, with the mark of D0 and the agreement.
    ppg_against_esg_summary.txt  the summary printed at the end.

Usage, from the root of the repository (after D0)::

    python -m technical_validation.eda_ppg.d2_ppg_against_esg [--data DIR] [--out DIR] [--jobs N]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from multimodal_cycling import counters, dataset, heartbeat

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results" / "eda_ppg"
RATE = dataset.SHIMMER_RATE_HZ
WINDOW_S = 10.0
AGREEMENT_BPM = 3.0
MIN_SPINE_BEATS = 5
HR_RANGE_BPM = (40.0, 180.0)


def median_rate(times: np.ndarray) -> float:
    return 60.0 / float(np.median(np.diff(times))) if len(times) >= 2 else np.nan


def spine_beats(nwb: h5py.File) -> tuple[str, np.ndarray] | tuple[None, None]:
    """Beats of the lumbar grid, on the LSL clock."""
    lsl = dataset.read_timestamps(nwb, dataset.SYNCSTATION)
    for probe in ("M2",):
        if dataset.probe_in_test_mode(nwb, probe):
            continue
        labels = tuple(f"{probe}_BIO_{k:02d}" for k in range(1, 33))
        columns, has_sample, _ = dataset.read_syncstation(nwb, labels + (f"{probe}_ACC2_COUNTER",), (probe,))
        rows = np.flatnonzero(has_sample[probe])
        if len(rows) < 60 * dataset.SYNCSTATION_RATE_HZ:
            continue
        positions = counters.sample_positions(columns[f"{probe}_ACC2_COUNTER"][rows])
        grid, received = counters.on_sample_grid(np.column_stack([columns[label][rows] for label in labels]), positions)
        peaks = heartbeat.r_peaks(heartbeat.virtual_ecg(grid, dataset.SYNCSTATION_RATE_HZ), dataset.SYNCSTATION_RATE_HZ)
        peaks = peaks[received[peaks]]
        if len(peaks) < 50:                # e.g. a grid that came loose
            continue
        # LSL time of each sample position: interpolate the time stamps of the rows over their positions
        rel = positions - positions[0]
        return probe, np.interp(peaks, rel, lsl[rows])
    return None, None


def measure(recording: dataset.Recording) -> list[dict]:
    import neurokit2

    with h5py.File(recording.path, "r") as nwb:
        if nwb[f"acquisition/{dataset.SYNCSTATION}/data"].shape[0] == 0:
            return []
        shimmer_lsl = dataset.read_timestamps(nwb, dataset.SHIMMER)
        if len(shimmer_lsl) == 0:
            return []
        ppg = dataset.read_channels(nwb, dataset.SHIMMER, ("PPG_Optical",))["PPG_Optical"].astype(np.float64)
        probe, beats = spine_beats(nwb)
    if beats is None:
        return []
    rate = int(round(RATE))
    clean = neurokit2.ppg_clean(ppg, sampling_rate=rate)
    _, found = neurokit2.ppg_peaks(clean, sampling_rate=rate)
    pulses = np.asarray(found["PPG_Peaks"], dtype=np.int64)
    n_win = int(WINDOW_S * RATE)
    rows = []
    for w, start in enumerate(range(0, len(ppg) - n_win + 1, n_win)):
        t0, t1 = shimmer_lsl[start], shimmer_lsl[start + n_win - 1]
        p = pulses[(pulses >= start) & (pulses < start + n_win)]
        b = beats[(beats >= t0) & (beats <= t1)]
        hr_ppg = median_rate(shimmer_lsl[p])
        hr_spine = median_rate(b)
        reference = len(b) >= MIN_SPINE_BEATS and HR_RANGE_BPM[0] <= hr_spine <= HR_RANGE_BPM[1]
        rows.append(dict(recording=recording.name, participant=recording.participant, window=w, spine_probe=probe,
                         heart_rate_ppg_bpm=hr_ppg, heart_rate_spine_bpm=hr_spine, spine_beats=int(len(b)),
                         reference=bool(reference),
                         agrees=bool(reference and np.isfinite(hr_ppg) and abs(hr_ppg - hr_spine) <= AGREEMENT_BPM)))
    print(recording.name, flush=True)
    return rows


def summarise(table: pd.DataFrame) -> str:
    t = table[table.reference]
    marked = ~t.ok.astype(bool)
    lines = [f"{len(table)} windows; {len(t)} with a spinal reference ({len(table) - len(t)} without)", "",
             "Mark of D0 (Orphanidou) against agreement with the spine (|difference| <= 3 bpm):",
             f"  passed ({int((~marked).sum())}): agree {int((~marked & t.agrees).sum())}, disagree {int((~marked & ~t.agrees).sum())}",
             f"  marked ({int(marked.sum())}): agree {int((marked & t.agrees).sum())}, disagree {int((marked & ~t.agrees).sum())}"]
    if marked.any():
        lines.append("  marked, by rule failed (agree / total): " + ", ".join(
            f"{k} {int(g.agrees.sum())}/{len(g)}" for k, g in t[marked].groupby("failed")))
    bad = ~t.agrees
    lines += [f"  of the windows that disagree ({int(bad.sum())}), marked: {int((bad & marked).sum())}",
              "", "Passed but disagree (the 10 largest differences):"]
    miss = t[~marked & ~t.agrees].assign(diff=lambda d: (d.heart_rate_ppg_bpm - d.heart_rate_spine_bpm).abs()).nlargest(10, "diff")
    lines += [f"  {r.recording} window {r.window}: PPG {r.heart_rate_ppg_bpm:.1f}, spine {r.heart_rate_spine_bpm:.1f} bpm" for r in miss.itertuples()] or ["  none"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the tables")
    parser.add_argument("--jobs", type=int, default=4, help="recordings processed in parallel")
    args = parser.parse_args(argv)

    with ProcessPoolExecutor(args.jobs) as pool:
        table = pd.DataFrame([r for rows in pool.map(measure, dataset.recordings(args.data, tasks=("reference", "passive", "active"))) for r in rows])
    marks = pd.read_csv(args.out / "shimmer_quality_windows.csv")[["recording", "window", "ok", "failed"]]
    table = table.merge(marks, on=["recording", "window"], how="left")
    summary = summarise(table)
    table.round(4).to_csv(args.out / "ppg_against_esg.csv", index=False)
    (args.out / "ppg_against_esg_summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
