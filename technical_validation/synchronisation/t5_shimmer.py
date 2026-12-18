# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""T5 - What can be said about the time of the Shimmer?

The Shimmer has no trigger input, so it records neither pulse train and, during the reference block
and the trials, its samples can only be placed with their Lab Streaming Layer time stamps. The
synchronisation recordings give the one opportunity to check those time stamps: the optical probe
of the Shimmer faces the light of the SyncMini, and each pulse appears as a sharp fall of the
photoplethysmogram (PPG).

In every synchronisation recording, each flash is located in the PPG as the steepest fall within
0.5 s after the marker of the pulse (``pulses.steepest_falls``), and three things are measured:

1. the clock of the Shimmer: a line converts its tick counter (32,768 ticks per second) to
   SyncStation time, using the TTL of the same pulses, and is tested on held-out pulses as for the
   other devices. This tells whether the Shimmer could be aligned if it had the pulses;
2. the offset of its time stamps: time of the fall minus time stamp of the SyncMini marker, with the
   time of the fall taken from a line fitted from the tick counter to the time stamps over the whole
   recording, which removes their jitter (the jitter itself is measured in ``t2_lsl_time_stamps``).
   This is the offset that the synchronised streams subtract from the same line (``common_clock``).
   It includes the response time of the optical front end, so it is an upper bound of the delay of
   the time stamps;
3. for comparison, the same offset with the raw time stamp of the fall.

A recording is usable when the probe saw the light, which shows as falls at a constant delay; when
it did not, the steepest fall is at a random place of the window. Two tests, in this order:

* spread: at least 10 pulses and an interquartile range of the offset (2.) of at most 5 ms; the
  offset is the median of all pulses;
* window, for the recordings that fail the first test: the window of 20 ms that holds the most
  offsets must hold at least half of the pulses, and at least 10; the offset is the median of the
  pulses in it, and only those pulses are used for the clock (1.). This keeps recordings in which
  the light was seen but the spread is a little wider (weaker flash) or a stretch of the PPG was
  disturbed (the falls of that stretch land at random and are left out).

The table also gives the size of the falls and, for comparison, the 99th percentile of the change
between consecutive samples over the whole recording.

The Shimmer samples every 3.9 ms, so the time of a flash has a floor of 3.9 / sqrt(12) = 1.13 ms.

Outputs (``results/synchronisation/``)
    shimmer_offset.csv         one row per synchronisation recording.
    shimmer_offset_pulses.csv  one row per pulse.
    shimmer_offset_summary.txt  the summary printed at the end.

Usage, from the root of the repository::

    python -m technical_validation.synchronisation.t5_shimmer [--data DIR] [--out DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from multimodal_cycling import alignment, counters, dataset, pulses

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results" / "synchronisation"

SEARCH_WINDOW_S = 0.5            # the flash is searched from the marker to 0.5 s after it
MIN_PULSES = 10                  # usable recording: at least 10 pulses...
MAX_USABLE_IQR_MS = 5.0          # ...and an interquartile range of the offset of at most 5 ms
WINDOW_MS = 20.0                 # otherwise: the densest window of 20 ms of the offsets...
MIN_WINDOW_FRACTION = 0.5        # ...must hold at least half of the pulses (and at least MIN_PULSES)
BLOCK_TRAIN_FRACTION = 0.6
SHIMMER_TICKS_PER_S = 32768.0
QUANTISATION_FLOOR_MS = 1000.0 / dataset.SHIMMER_RATE_HZ / np.sqrt(12)


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def densest_window(values: np.ndarray, width: float) -> np.ndarray:
    """Mask of the values inside the window of the given width that holds the most of them."""
    ordered = np.sort(values)
    ends = np.searchsorted(ordered, ordered + width, side="right")
    start = ordered[int(np.argmax(ends - np.arange(len(ordered))))]
    return (values >= start) & (values <= start + width)


def measure(recording: dataset.Recording) -> tuple[dict, pd.DataFrame | None]:
    """Measure the Shimmer in one synchronisation recording. Returns its row and its table of pulses."""
    identity = dict(participant=recording.participant, run=recording.run, recording=recording.name)
    with h5py.File(recording.path, "r") as nwb:
        shimmer = dataset.read_channels(nwb, dataset.SHIMMER, ("PPG_Optical", "Tick_Counter"))
        shimmer_lsl = dataset.read_timestamps(nwb, dataset.SHIMMER)
        marker_lsl = dataset.read_timestamps(nwb, dataset.SYNCMINI)
        has_syncstation = nwb[f"acquisition/{dataset.SYNCSTATION}/data"].shape[0] > 0
        if has_syncstation:
            columns, _, has_own_sample = dataset.read_syncstation(nwb, ("AUX", "SS_ACC2_COUNTER"))
            own = np.flatnonzero(has_own_sample)        # rows that hold a sample of the SyncStation itself
            aux, syncstation_count = columns["AUX"][own], columns["SS_ACC2_COUNTER"][own]
            syncstation_lsl = dataset.read_timestamps(nwb, dataset.SYNCSTATION)[own]

    fall = pulses.steepest_falls(shimmer["PPG_Optical"], shimmer_lsl, marker_lsl, SEARCH_WINDOW_S)
    seen = fall >= 0
    row = dict(identity, markers=int(marker_lsl.size), pulses=int(seen.sum()), usable=False)
    if seen.sum() < MIN_PULSES:
        return row, None
    fall, marker = fall[seen], marker_lsl[seen]
    tick_s = shimmer["Tick_Counter"].astype(np.float64) / SHIMMER_TICKS_PER_S
    ppg = shimmer["PPG_Optical"].astype(np.float64)
    fall_mv = ppg[fall - 1] - ppg[fall]                  # size of the fall, to compare with the changes without a flash
    row.update(fall_median_mv=float(np.median(fall_mv)),
               background_step_p99_mv=float(np.percentile(np.abs(np.diff(ppg)), 99)))

    # 3. For comparison: offset with the raw time stamp of the fall (fall minus marker, both on the LSL clock).
    offset_ms = (shimmer_lsl[fall] - marker) * 1000.0
    quartiles = np.percentile(offset_ms, [25, 75])
    row.update(offset_median_ms=float(np.median(offset_ms)), offset_iqr_ms=float(quartiles[1] - quartiles[0]))

    # 2. The offset: the time of the fall taken from a line on the tick counter, i.e. without the jitter of the stamps.
    stamps_line = alignment.fit_line(tick_s[::64], shimmer_lsl[::64])        # every 0.25 s is enough for the line
    smooth_offset_ms = (stamps_line(tick_s[fall]) - marker) * 1000.0
    smooth_quartiles = np.percentile(smooth_offset_ms, [25, 75])
    row.update(smooth_offset_median_ms=float(np.median(smooth_offset_ms)),
               smooth_offset_iqr_ms=float(smooth_quartiles[1] - smooth_quartiles[0]))
    kept = np.ones(len(fall), bool)
    if row["smooth_offset_iqr_ms"] <= MAX_USABLE_IQR_MS:
        row.update(usable=True, rule="spread", used_iqr_ms=row["smooth_offset_iqr_ms"])
    else:
        inside = densest_window(smooth_offset_ms, WINDOW_MS)
        row.update(window_pulses=int(inside.sum()))
        if inside.sum() >= max(MIN_PULSES, MIN_WINDOW_FRACTION * len(fall)):
            kept = inside
            window_quartiles = np.percentile(smooth_offset_ms[inside], [25, 75])
            row.update(usable=True, rule="window", smooth_offset_median_ms=float(np.median(smooth_offset_ms[inside])),
                       window_iqr_ms=float(window_quartiles[1] - window_quartiles[0]))
            row["used_iqr_ms"] = row["window_iqr_ms"]
        else:
            row.update(rule="none")

    per_pulse = pd.DataFrame(dict(identity, pulse=np.flatnonzero(seen), marker_lsl_s=marker, offset_ms=offset_ms,
                                  fall_mv=fall_mv, smooth_offset_ms=smooth_offset_ms, used=kept, clock_error_ms=np.nan,
                                  block_error_ms=np.nan))

    # 1. Clock of the Shimmer against the SyncStation, on the TTL of the same pulses.
    if has_syncstation and row["usable"]:
        onsets = pulses.ttl_onsets(aux)
        syncstation_s = counters.unwrap_counter(syncstation_count) / dataset.SYNCSTATION_RATE_HZ
        pairs = alignment.pair_by_time(marker, syncstation_lsl[onsets])
        pairs = pairs[kept[pairs[:, 0]]]                # only the pulses that the offset uses
        if len(pairs) >= MIN_PULSES:
            x, y = tick_s[fall[pairs[:, 0]]], syncstation_s[onsets[pairs[:, 1]]]
            line = alignment.fit_line(x, y)
            error_ms = (y - line(x)) * 1000.0
            train = alignment.first_block(len(x), BLOCK_TRAIN_FRACTION)
            block_ms = alignment.held_out_errors(x, y, train) * 1000.0
            row.update(clock_pulses=len(x), rate_difference_ppm=(1.0 / line.slope - 1.0) * 1e6,
                       clock_fit_rms_ms=rms(error_ms), clock_block_rms_ms=rms(block_ms),
                       clock_block_max_ms=float(np.abs(block_ms).max()))
            per_pulse.loc[pairs[:, 0], "clock_error_ms"] = error_ms
            per_pulse.loc[pairs[~train, 0], "block_error_ms"] = block_ms
    return row, per_pulse


def summarise(table: pd.DataFrame) -> str:
    """Text summary of the table, for the console."""
    usable = table[table.usable]
    spread = lambda frame, column, digits=1: (f"{frame[column].median():.{digits}f} "            # noqa: E731
                                              f"({frame[column].min():.{digits}f} to {frame[column].max():.{digits}f})")
    lines = [f"{len(usable)} of {len(table)} synchronisation recordings usable "
             f"({usable.participant.nunique()} of {table.participant.nunique()} participants)",
             "not usable: " + (", ".join(f"{r.recording} (IQR {r.smooth_offset_iqr_ms:.1f} ms)" if r.pulses >= MIN_PULSES
                                         else f"{r.recording} ({r.pulses} pulses)" for r in table[~table.usable].itertuples())
                               or "none"),
             "usable by the window test (spread above 5 ms): " + (", ".join(
                 f"{r.recording} ({int(r.window_pulses)} of {r.pulses} pulses in {WINDOW_MS:.0f} ms, IQR of all "
                 f"{r.smooth_offset_iqr_ms:.1f} ms, of the window {r.window_iqr_ms:.1f} ms)"
                 for r in table[table.rule == "window"].itertuples()) or "none"),
             "", f"Floor set by the 3.9 ms sampling period of the Shimmer: {QUANTISATION_FLOOR_MS:.2f} ms", "",
             "Usable recordings, median (range):",
             f"  offset of the time stamps (fall - marker)   {spread(usable, 'smooth_offset_median_ms')} ms",
             f"  its interquartile range (pulses used)       {spread(usable, 'used_iqr_ms', 2)} ms",
             f"  for comparison, with the raw time stamps    {spread(usable, 'offset_median_ms')} ms "
             f"(interquartile range {spread(usable, 'offset_iqr_ms', 2)} ms)",
             f"  clock: block test, RMS                      {spread(usable, 'clock_block_rms_ms', 2)} ms",
             f"  clock: rate difference to the SyncStation   {spread(usable, 'rate_difference_ppm')} ppm", ""]
    by_session = usable.groupby("participant").smooth_offset_median_ms.agg(["size", "min", "max"])
    repeated = by_session[by_session["size"] == 2]
    by_rule = usable.groupby("rule").clock_block_rms_ms.agg(["size", "median", "min", "max"]).round(2)
    lines += ["Clock block test by rule (RMS, ms):", by_rule.to_string(), ""]
    lines += [f"Sessions with two usable recordings: {len(repeated)}; difference between the two offsets: "
              f"median {(repeated['max'] - repeated['min']).median():.1f} ms, largest {(repeated['max'] - repeated['min']).max():.1f} ms",
              f"Sessions without a usable recording: "
              f"{', '.join(sorted(set(table.participant) - set(usable.participant))) or 'none'}", "",
              table[["recording", "pulses", "usable", "rule", "smooth_offset_median_ms", "smooth_offset_iqr_ms", "fall_median_mv",
                     "background_step_p99_mv", "offset_median_ms", "offset_iqr_ms", "clock_block_rms_ms",
                     "rate_difference_ppm"]].round(2).to_string(index=False)]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the tables")
    args = parser.parse_args(argv)

    results = [measure(recording) for recording in dataset.recordings(args.data, tasks=("sync",))]
    table = pd.DataFrame([row for row, _ in results])
    per_pulse = pd.concat([pulses_ for _, pulses_ in results if pulses_ is not None], ignore_index=True)

    args.out.mkdir(parents=True, exist_ok=True)
    table.round(6).to_csv(args.out / "shimmer_offset.csv", index=False)
    per_pulse.round(6).to_csv(args.out / "shimmer_offset_pulses.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 200)
    text = summarise(table)
    (args.out / "shimmer_offset_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
