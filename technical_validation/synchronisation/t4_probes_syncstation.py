# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""T4 - Are the MUOVI probes on the time of the SyncStation?

Each probe has its own clock and its own start. Two independent trigger trains reach the probes by
radio and are also recorded on the SyncStation clock (see ``multimodal_cycling.probes``), which
allows each probe to be aligned with one train and tested with the other:

1. alignment: a line converts the sample counter of the probe to SyncStation time
   (``probes.fit_probe_line``), fitted on the pulses of the SyncStation train. If the probe received
   fewer than five pulses of that train, the SyncMini train is used instead;
2. held-out pulses of the same train: block test (fit on the first 60 % of the pulses, error on
   the last 40 %) and alternate test, as for the LiveAmp;
3. independent train: the pulses of the other train, which took no part in the fit, are placed
   with the line and compared with their record on the SyncStation clock. This is done when the
   probe received at least five pulses of that train;
4. counter gaps: at every gap of the counter of the probe with pulses of the fitted train on both sides, the shift of
   the residuals across it (median of the ``GAP_PULSES`` pulses after minus that of the ``GAP_PULSES`` before). A shift
   would show samples that the counter did not count (``multimodal_cycling.probes``); the two found in the dataset
   are corrected in the line, so what remains measures what the correction leaves.

Probe and SyncStation both sample at 2000 Hz and each reports a pulse on the first sample after
its edge, so the difference between the two has a floor of 0.5 ms * sqrt(2 / 12) = 0.20 ms.

Outputs (``results/synchronisation/``)
    probe_alignment.csv         one row per recording and probe.
    probe_alignment_pulses.csv  one row per pulse: those of the fit and those of the independent train.
    probe_alignment_summary.txt  the summary printed at the end.

Usage, from the root of the repository::

    python -m technical_validation.synchronisation.t4_probes_syncstation [--data DIR] [--out DIR] [--jobs N]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from multimodal_cycling import alignment, dataset, probes

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results" / "synchronisation"

BLOCK_TRAIN_FRACTION = 0.6
GAP_PULSES = 4                # pulses on each side of a counter gap for the shift across it
SAMPLE_MS = 1000.0 / dataset.SYNCSTATION_RATE_HZ
QUANTISATION_FLOOR_MS = SAMPLE_MS * np.sqrt(2 / 12)


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def align_probe(found: probes.ProbePulses, trains: dict[str, probes.Train]) -> tuple[dict, list[dict]]:
    """Align one probe and test the alignment. Returns its results and its pulses."""
    line, used, pairs = probes.fit_probe_line(found, trains)
    row = dict(syncstation_train_pulses=len(pairs["syncstation"]), syncmini_train_pulses=len(pairs["syncmini"]),
               aligned_with="")
    if line is None:
        return row, []
    other = "syncmini" if used == "syncstation" else "syncstation"

    x = found.position[pairs[used][:, 0]].astype(float)
    y = trains[used].time[pairs[used][:, 1]]
    residual_ms = (y - line(x)) * SAMPLE_MS
    block_train = alignment.first_block(len(x), BLOCK_TRAIN_FRACTION)
    block_ms = alignment.held_out_errors(x, y, block_train) * SAMPLE_MS
    alternate_train = alignment.alternate(len(x))
    alternate_ms = alignment.held_out_errors(x, y, alternate_train) * SAMPLE_MS
    row.update(
        aligned_with=used, pulses=len(x),
        # offset between the first sample of the probe and the SyncStation frame of the row in which it arrived
        # (positive: the sample was acquired before that frame). It differs between probes and between recordings.
        start_offset_ms=(found.arrival_time - line(0.0)) * SAMPLE_MS,
        rate_difference_ppm=(1.0 / line.slope - 1.0) * 1e6,
        fit_rms_ms=rms(residual_ms), fit_max_ms=float(np.abs(residual_ms).max()),
        block_pulses=int(block_ms.size), block_rms_ms=rms(block_ms), block_max_ms=float(np.abs(block_ms).max()),
        alternate_pulses=int(alternate_ms.size), alternate_rms_ms=rms(alternate_ms),
        alternate_max_ms=float(np.abs(alternate_ms).max()))
    order = np.argsort(x)
    sorted_x, sorted_residual = x[order], residual_ms[order]
    shifts = []
    for gap in found.gap_position:                      # first sample after each jump of the counter
        before = int(np.searchsorted(sorted_x, gap - 1, side="right"))
        if 1 <= before < len(sorted_x):
            shifts.append(np.median(sorted_residual[before:before + GAP_PULSES])
                          - np.median(sorted_residual[max(0, before - GAP_PULSES):before]))
    row.update(counter_gaps=int(len(found.gap_position)), checkable_gaps=len(shifts),
               largest_gap_shift_ms=float(np.max(np.abs(shifts))) if shifts else np.nan,
               counter_steps_corrected=len(line.steps))
    pulse_rows = [dict(train=used, role="fit", syncstation_time_s=t / dataset.SYNCSTATION_RATE_HZ, error_ms=e,
                       block_error_ms=b, alternate_error_ms=a)
                  for t, e, b, a in zip(y, residual_ms, np.where(block_train, np.nan, 0.0), np.where(alternate_train, np.nan, 0.0))]
    for i, e in zip(np.flatnonzero(~block_train), block_ms):
        pulse_rows[i]["block_error_ms"] = e
    for i, e in zip(np.flatnonzero(~alternate_train), alternate_ms):
        pulse_rows[i]["alternate_error_ms"] = e

    # Independent train: its pulses took no part in the fit. They were paired above, before any alignment,
    # so neither the pairing nor the comparison depends on the line that is being tested.
    independent = pairs[other] if len(pairs[other]) >= alignment.MIN_PULSES else pairs[other][:0]
    row["independent_pulses"] = len(independent)
    if len(independent):
        expected = trains[other].time[independent[:, 1]]
        difference_ms = (expected - line(found.position[independent[:, 0]])) * SAMPLE_MS   # same sign as the residuals
        row.update(independent_median_ms=float(np.median(difference_ms)), independent_sd_ms=float(np.std(difference_ms)),
                   independent_max_ms=float(np.abs(difference_ms).max()))
        pulse_rows += [dict(train=other, role="independent", syncstation_time_s=t / dataset.SYNCSTATION_RATE_HZ, error_ms=e)
                       for t, e in zip(expected, difference_ms)]
    return row, pulse_rows


def align(recording: dataset.Recording) -> tuple[list[dict], list[dict]]:
    """Align the probes of one recording. Returns one row per probe and one per pulse."""
    identity = dict(participant=recording.participant, task=recording.task, run=recording.run,
                    recording=recording.name)
    with h5py.File(recording.path, "r") as nwb:
        if nwb[f"acquisition/{dataset.SYNCSTATION}/data"].shape[0] == 0:
            return [dict(identity, probe=probe, has_data=False) for probe in dataset.PROBES], []
        found = probes.read_pulses(nwb)
    trains = dict(syncstation=found.syncstation, syncmini=found.syncmini)
    rows, pulse_rows = [], []
    for probe in dataset.PROBES:
        row = dict(identity, probe=probe, has_data=probe in found.probes or probe in found.errors)
        if probe in found.errors:
            row["note"] = f"counter error: {found.errors[probe]}"
        if probe in found.probes:
            result, per_pulse = align_probe(found.probes[probe], trains)
            row.update(result)
            pulse_rows += [dict(identity, probe=probe, **pulse) for pulse in per_pulse]
        rows.append(row)

    # Separation between the starts of the probes of this recording, before any alignment.
    delays = [row["start_offset_ms"] for row in rows if row.get("aligned_with")]
    for row in rows:
        row["probe_start_spread_ms"] = float(np.ptp(delays)) if len(delays) > 1 else np.nan
    return rows, pulse_rows


def describe(errors_ms: pd.Series) -> str:
    absolute = errors_ms.abs()
    return (f"{len(errors_ms)} pulses, RMS {rms(errors_ms):.2f} ms, |error| median {absolute.median():.2f}, "
            f"95th percentile {absolute.quantile(0.95):.2f}, 99th {absolute.quantile(0.99):.2f}, max {absolute.max():.2f} ms")


def summarise(table: pd.DataFrame, per_pulse: pd.DataFrame) -> str:
    """Text summary of the two tables, for the console."""
    data = table[table.has_data]
    aligned = data[data.aligned_with != ""]
    spread = lambda frame, column, digits=2: (f"{frame[column].median():.{digits}f} "            # noqa: E731
                                              f"({frame[column].min():.{digits}f} to {frame[column].max():.{digits}f})")
    lines = [f"{len(aligned)} of {len(data)} recording-probe pairs aligned "
             f"({int((aligned.aligned_with == 'syncstation').sum())} with the SyncStation train, "
             f"{int((aligned.aligned_with == 'syncmini').sum())} with the SyncMini train)", "",
             "By probe: with data / aligned with the SyncStation train / with the SyncMini train / not aligned"]
    for probe, group in data.groupby("probe"):
        lines.append(f"  {probe}: {len(group)} / {int((group.aligned_with == 'syncstation').sum())} / "
                     f"{int((group.aligned_with == 'syncmini').sum())} / {int((group.aligned_with == '').sum())}")
    not_aligned = data[data.aligned_with == ""]
    lines += ["", "Not aligned: " + ", ".join(not_aligned.recording + " " + not_aligned.probe), "",
              f"Floor set by sampling both devices at 2000 Hz: {QUANTISATION_FLOOR_MS:.2f} ms", "",
              "Per recording and probe, median (range):",
              f"  pulses in the fit              {spread(aligned, 'pulses', 0)}",
              f"  residual of the fit, RMS       {spread(aligned, 'fit_rms_ms')} ms",
              f"  block test, RMS                {spread(aligned, 'block_rms_ms')} ms",
              f"  alternate test, RMS            {spread(aligned, 'alternate_rms_ms')} ms",
              f"  start offset of the probe      {spread(aligned, 'start_offset_ms', 1)} ms",
              f"  rate difference                {spread(aligned, 'rate_difference_ppm', 1)} ppm"]
    lines += ["  rate difference by probe       " + ", ".join(
        f"{probe} {group.rate_difference_ppm.median():+.1f}" for probe, group in aligned.groupby("probe")) + " ppm"]
    per_recording = aligned.drop_duplicates("recording")
    lines += [f"  spread of probe starts within a recording  {spread(per_recording, 'probe_start_spread_ms', 1)} ms", "",
              "All held-out pulses together:",
              f"  block test      {describe(per_pulse.block_error_ms.dropna())}",
              f"  alternate test  {describe(per_pulse.alternate_error_ms.dropna())}", ""]

    tested = aligned[aligned.independent_pulses > 0]
    independent = per_pulse[per_pulse.role == "independent"]
    lines += [f"Independent train (at least {alignment.MIN_PULSES} pulses): {len(tested)} of {len(aligned)} aligned pairs",
              f"  per pair, median difference    {spread(tested, 'independent_median_ms')} ms",
              f"  per pair, standard deviation   {spread(tested, 'independent_sd_ms')} ms",
              f"  all pulses together            {describe(independent.error_ms)}"]
    for train, group in independent.groupby("train"):
        lines.append(f"    tested with the {train} train: {len(group)} pulses, median {group.error_ms.median():+.2f} ms")

    worst = aligned.loc[aligned.largest_gap_shift_ms.idxmax()] if aligned.largest_gap_shift_ms.notna().any() else None
    corrected = aligned[aligned.counter_steps_corrected > 0]
    lines += ["", f"Counter gaps: {int(aligned.counter_gaps.sum())} in the aligned pairs, "
                  f"{int(aligned.checkable_gaps.sum())} with pulses of the fitted train on both sides",
              "  counter steps corrected in the line: " + (", ".join(corrected.recording + " " + corrected.probe) or "none")]
    if worst is not None:
        lines.append(f"  largest shift of the residuals across a gap ({GAP_PULSES} pulses on each side), after the correction: "
                     f"{worst.largest_gap_shift_ms:.2f} ms ({worst.recording} {worst.probe})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the tables")
    parser.add_argument("--jobs", type=int, default=3, help="recordings processed in parallel")
    args = parser.parse_args(argv)

    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(align, dataset.recordings(args.data)))
    table = pd.DataFrame([row for rows, _ in results for row in rows])
    per_pulse = pd.DataFrame([row for _, rows in results for row in rows])
    table["aligned_with"] = table["aligned_with"].fillna("")
    for frame in (table, per_pulse):                    # the reference block has no run index
        frame["run"] = frame["run"].astype("Int64")

    args.out.mkdir(parents=True, exist_ok=True)
    table.round(6).to_csv(args.out / "probe_alignment.csv", index=False)
    per_pulse.round(6).to_csv(args.out / "probe_alignment_pulses.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 200)
    text = summarise(table, per_pulse)
    (args.out / "probe_alignment_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
