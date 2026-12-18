# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""A2 - Does the EMG of the legs follow the revolution of the pedals, each muscle in its own phase?

If the leg grids record the muscles that drive the pedals, their activity in the active trials should
repeat from one revolution to the next, and the vastus lateralis and the gastrocnemius lateralis should be
active at different phases of the revolution, with a similar delay between them in every participant. In
the passive trials, in which the motor moves the legs, no such pattern is expected.

For every trial in which both leg probes have a synchronised series (they share the common clock):

1. revolutions are taken from the quaternion of the thigh probe (M3) with ``multimodal_cycling.pedal_cycles``
   and kept when they fall entirely within the pedalling blocks (codes 100 and 101). The detection is
   checked with the cadence of the passive trials, imposed by the motor;
2. the envelope of each grid is the mean, over its single-differential channels, of the rectified signal
   filtered between 20 and 450 Hz (``multimodal_cycling.emg``), without the electrodes without signal, the
   seconds marked saturated or flat (Q1) and the samples lost by the probe;
3. each revolution is divided into 36 bins of 10 degrees, from the start of the revolution, and the mean
   envelope in each bin gives the profile of the revolution. Revolutions with an empty bin are left out;
4. repetition: Pearson correlation between the mean profile of the even and of the odd revolutions of the
   trial, for each grid;
5. phase: the bin with the largest value of the mean profile of each grid; the delay of the
   gastrocnemius after the vastus is the difference, in degrees of the revolution. The trials of a
   participant are summarised with the circular mean, and the participants with the circular mean and its
   resultant length R (1 when every participant has the same delay).

Outputs (``results/emg/``)
    pedal_cycle.csv           one row per trial.
    pedal_cycle_profiles.csv  the mean profile of each trial and grid (36 bins).
    pedal_cycle_summary.txt   the summary printed at the end.

Usage, from the root of the repository::

    python -m technical_validation.emg.a2_pedal_cycle [--data DIR] [--out DIR] [--jobs N]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from multimodal_cycling import dataset, emg, pedal_cycles, synchronised

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results" / "emg"
Q1_INTERVALS = DEFAULT_OUT / "channel_quality_intervals.csv"
PEDALLING = ("100", "101")
BINS = 36
THIGH = "M3"


def envelope(stream: synchronised.Stream, probe: str, recording: str) -> np.ndarray:
    """Mean rectified single-differential EMG of a grid (NaN where no channel is usable)."""
    columns = [stream.labels.index(f"{probe}_BIO_{k:02d}") for k in range(1, 33)]
    mono = stream.data[:, columns].astype(np.float64)
    flat = np.nanstd(mono, axis=0) < emg.FLAT_UV
    marked = mono.copy()
    q1 = pd.read_csv(Q1_INTERVALS, keep_default_na=False)
    for r in q1[(q1.recording == recording) & (q1.probe == probe)].itertuples():
        for label in r.channels.split(","):
            marked[int(r.start_sample):int(r.stop_sample), int(label.rsplit("_", 1)[1]) - 1] = np.nan
    upper, lower = np.array(emg.sd_pairs()).T
    used = ~(flat[upper] | flat[lower])
    sd = emg.band_pass(emg.single_differential(mono))[:, used]
    sd[np.isnan(emg.single_differential(marked))[:, used]] = np.nan
    sd[~emg.reliable(np.isfinite(mono).any(axis=1))] = np.nan
    with np.errstate(all="ignore"):
        return np.nanmean(np.abs(sd), axis=1)


def profiles(time: np.ndarray, env: np.ndarray, starts: np.ndarray, stops: np.ndarray) -> np.ndarray:
    """Revolutions x BINS: mean envelope in each 10-degree bin (NaN if a bin is empty)."""
    out = np.full((len(starts), BINS), np.nan)
    i0, i1 = np.searchsorted(time, starts), np.searchsorted(time, stops)
    for k, (a, b) in enumerate(zip(i0, i1)):
        if b - a < BINS:
            continue
        phase = ((time[a:b] - starts[k]) / (stops[k] - starts[k]) * BINS).astype(int).clip(0, BINS - 1)
        seg = env[a:b]
        ok = np.isfinite(seg)
        sums = np.bincount(phase[ok], seg[ok], BINS)
        counts = np.bincount(phase[ok], minlength=BINS)
        with np.errstate(all="ignore"):
            out[k] = np.where(counts > 0, sums / counts, np.nan)
    return out


def measure(recording: dataset.Recording) -> tuple[dict, list[dict]]:
    row = dict(participant=recording.participant, task=recording.task, run=recording.run, recording=recording.name)
    with h5py.File(recording.path, "r") as nwb:
        epochs = [(a, b) for code, a, b in dataset.read_epochs(nwb) if code in PEDALLING]
        aligned = synchronised.available(nwb)
        if not all(p in aligned for p in emg.LEG_PROBES):
            return dict(row, note="a leg probe without synchronised series"), []
        if any(dataset.probe_in_test_mode(nwb, p) for p in emg.LEG_PROBES):
            return dict(row, note="a leg probe without biosignals"), []
        streams = {p: synchronised.read_device(nwb, p) for p in emg.LEG_PROBES}
    thigh = streams[THIGH]
    quaternion = thigh.data[:, [thigh.labels.index(f"{THIGH}_IMU_{i}") for i in range(1, 5)]]
    angle = pedal_cycles.pedalling_angle(thigh.time, quaternion)
    if angle is None or not epochs:
        return dict(row, note="no pedalling angle or no pedalling blocks"), []
    starts, stops = pedal_cycles.revolutions(*angle)
    inside = np.array([any(a <= s and e <= b for a, b in epochs) for s, e in zip(starts, stops)], bool) if len(starts) else np.array([], bool)
    starts, stops = starts[inside], stops[inside]
    row.update(revolutions=int(len(starts)), cadence_rpm=float(60.0 / np.median(stops - starts)) if len(starts) else np.nan)
    if len(starts) < 20:
        return dict(row, note="fewer than 20 revolutions"), []
    out = []
    peak = {}
    for probe, stream in streams.items():
        prof = profiles(stream.time, envelope(stream, probe, recording.name), starts, stops)
        complete = np.isfinite(prof).all(axis=1)
        prof = prof[complete]
        row[f"{probe}_revolutions"] = int(len(prof))
        if len(prof) < 20:
            continue
        mean = prof.mean(axis=0)
        row[f"{probe}_r_even_odd"] = float(np.corrcoef(prof[0::2].mean(axis=0), prof[1::2].mean(axis=0))[0, 1])
        row[f"{probe}_peak_deg"] = peak[probe] = float((np.argmax(mean) + 0.5) * 360.0 / BINS)
        row[f"{probe}_modulation"] = float(mean.max() / mean.min())
        out += [dict(recording=recording.name, participant=recording.participant, task=recording.task, probe=probe,
                     bin=k, phase_deg=(k + 0.5) * 360.0 / BINS, envelope_uv=float(mean[k])) for k in range(BINS)]
    if len(peak) == 2:
        row["delay_gl_after_vl_deg"] = float((peak["M4"] - peak["M3"]) % 360.0)
    return row, out


def circular(degrees: np.ndarray) -> tuple[float, float]:
    z = np.exp(1j * np.deg2rad(np.asarray(degrees, float))).mean()
    return float(np.rad2deg(np.angle(z)) % 360.0), float(abs(z))


def summarise(table: pd.DataFrame) -> str:
    lines = []
    for task in ("passive", "active"):
        t = table[table.task == task]
        lines.append(f"{task}: {t.cadence_rpm.notna().sum()} trials with revolutions; cadence median {t.cadence_rpm.median():.1f} rpm "
                     f"(range {t.cadence_rpm.min():.1f} to {t.cadence_rpm.max():.1f}); revolutions per trial median {t.revolutions.median():.0f}")
        for probe in emg.LEG_PROBES:
            r = t[f"{probe}_r_even_odd"].dropna()
            lines.append(f"  {probe}: even/odd correlation median {r.median():.3f} (range {r.min():.3f} to {r.max():.3f}), n = {len(r)}; "
                         f"modulation (max/min of the profile) median {t[f'{probe}_modulation'].median():.2f}")
    a = table[(table.task == "active")].dropna(subset=["delay_gl_after_vl_deg"])
    per = a.groupby("participant").delay_gl_after_vl_deg.apply(lambda x: circular(x)[0])
    within = a.groupby("participant").delay_gl_after_vl_deg.apply(lambda x: circular(x)[1])
    m, R = circular(per.to_numpy())
    lines += ["", f"Delay of the peak of the gastrocnemius after that of the vastus, active trials: {len(a)} trials of {len(per)} participants",
              f"  across participants: circular mean {m:.0f} degrees, R = {R:.2f}; per participant: "
              + ", ".join(f"{p} {v:.0f}" for p, v in per.items()),
              f"  R across the trials of a participant: median {within.median():.2f} (smallest {within.min():.2f})"]
    notes = table[table.note.notna()] if "note" in table else table.iloc[:0]
    lines.append("not analysed: " + (", ".join(f"{r.recording} ({r.note})" for r in notes.itertuples()) or "none"))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the tables")
    parser.add_argument("--jobs", type=int, default=2, help="recordings processed in parallel")
    parser.add_argument("--only", help="only the recordings whose name contains this text (quick test)")
    args = parser.parse_args(argv)
    recordings = dataset.recordings(args.data, tasks=("passive", "active"))
    if args.only:
        recordings = [r for r in recordings if args.only in r.name]
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(measure, recordings))
    table = pd.DataFrame([r for r, _ in results])
    table["run"] = table["run"].astype("Int64")
    if "note" not in table:
        table["note"] = np.nan
    prof = pd.DataFrame([p for _, ps in results for p in ps])
    summary = summarise(table)
    suffix = "_test" if args.only else ""
    args.out.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(args.out / f"pedal_cycle{suffix}.csv", index=False)
    prof.round(4).to_csv(args.out / f"pedal_cycle_profiles{suffix}.csv", index=False)
    (args.out / f"pedal_cycle_summary{suffix}.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
