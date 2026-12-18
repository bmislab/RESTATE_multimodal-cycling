# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""T3 - Are the LiveAmp and the SyncStation on the same time?

The SyncMini delivers every pulse by cable to both devices, so both sample one physical event on
their own clock. In every recording in which both recorded the pulses:

1. the pulses are located on the sample counter of each device and paired
   (``alignment.liveamp_syncstation_pulses``);
2. a line converts the LiveAmp counter to SyncStation time (``alignment.fit_line``);
3. the line is tested on pulses that were not used to fit it, in two ways:

   * block test: fitted on the first 60 % of the pulses of the recording, evaluated on the last
     40 %. It is the stricter test, because it predicts a part of the recording that the fit has
     not seen;
   * alternate test: fitted on every other pulse, evaluated on the pulses in between.

The LiveAmp samples every 4 ms and reports a pulse on the first sample after its edge, so the time
of a pulse is known within one sample. The error of a perfect alignment is therefore uniform over
4 ms, with a standard deviation of 4 / sqrt(12) = 1.15 ms: the floor against which the errors are
read.

The table of pulses also keeps the difference between the Lab Streaming Layer time stamps of the two
devices at each pulse, which shows what the alignment would be without the pulses.

Outputs (``results/synchronisation/``)
    liveamp_syncstation.csv         one row per recording.
    liveamp_syncstation_pulses.csv  one row per shared pulse.
    liveamp_syncstation_summary.txt  the summary printed at the end.

Usage, from the root of the repository::

    python -m technical_validation.synchronisation.t3_liveamp_syncstation [--data DIR] [--out DIR] [--jobs N]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from multimodal_cycling import alignment, dataset

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results" / "synchronisation"

BLOCK_TRAIN_FRACTION = 0.6                      # block test: share of the pulses used for the fit
LIVEAMP_SAMPLE_MS = 1000.0 / dataset.LIVEAMP_RATE_HZ
QUANTISATION_FLOOR_MS = LIVEAMP_SAMPLE_MS / np.sqrt(12)


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def align(recording: dataset.Recording) -> tuple[dict, pd.DataFrame | None]:
    """Fit and test the line of one recording. Returns its row and its table of pulses."""
    identity = dict(participant=recording.participant, task=recording.task, run=recording.run,
                    recording=recording.name)
    with h5py.File(recording.path, "r") as nwb:
        if nwb[f"acquisition/{dataset.SYNCSTATION}/data"].shape[0] == 0:
            return dict(identity, pulses=0), None
        shared = alignment.liveamp_syncstation_pulses(nwb)
    row = dict(identity, pulses=len(shared))
    if len(shared) < alignment.MIN_PULSES:
        return row, None

    x, y = shared.liveamp_count, shared.syncstation_time_s
    line = alignment.fit_line(x, y)
    residual_ms = (y - line(x)) * 1000.0

    block_train = alignment.first_block(len(x), BLOCK_TRAIN_FRACTION)
    block_ms = alignment.held_out_errors(x, y, block_train) * 1000.0
    alternate_train = alignment.alternate(len(x))
    alternate_ms = alignment.held_out_errors(x, y, alternate_train) * 1000.0
    lsl_difference_ms = (shared.liveamp_lsl_s - shared.syncstation_lsl_s) * 1000.0

    row.update(
        liveamp_rate_hz=1.0 / line.slope,       # LiveAmp samples per second of the SyncStation clock
        rate_difference_ppm=(1.0 / (line.slope * dataset.LIVEAMP_RATE_HZ) - 1.0) * 1e6,
        fit_rms_ms=rms(residual_ms),
        pulses_beyond_one_sample=int(np.sum(np.abs(residual_ms) > LIVEAMP_SAMPLE_MS)),
        block_pulses=int(block_ms.size), block_rms_ms=rms(block_ms), block_mean_ms=float(block_ms.mean()),
        block_max_ms=float(np.abs(block_ms).max()),
        alternate_pulses=int(alternate_ms.size), alternate_rms_ms=rms(alternate_ms),
        alternate_max_ms=float(np.abs(alternate_ms).max()),
        lsl_difference_median_ms=float(np.median(lsl_difference_ms)),
        lsl_difference_range_ms=float(np.ptp(lsl_difference_ms)),
    )

    per_pulse = pd.DataFrame(dict(
        identity, pulse=np.arange(len(shared)), syncstation_time_s=y, liveamp_count=x.astype(np.int64),
        residual_ms=residual_ms, block_error_ms=np.nan, alternate_error_ms=np.nan,
        lsl_difference_ms=lsl_difference_ms, liveamp_width_samples=shared.liveamp_width,
        syncstation_width_ms=shared.syncstation_width_ms))
    per_pulse.loc[~block_train, "block_error_ms"] = block_ms
    per_pulse.loc[~alternate_train, "alternate_error_ms"] = alternate_ms
    return row, per_pulse


def describe(errors_ms: pd.Series) -> str:
    """One line with the distribution of a set of held-out errors."""
    absolute = errors_ms.abs()
    return (f"{len(errors_ms)} pulses, RMS {rms(errors_ms):.2f} ms, |error| median {absolute.median():.2f}, "
            f"95th percentile {absolute.quantile(0.95):.2f}, 99th {absolute.quantile(0.99):.2f}, "
            f"max {absolute.max():.2f} ms; within one LiveAmp sample (4 ms): {100 * (absolute <= 4).mean():.1f} %")


def summarise(table: pd.DataFrame, per_pulse: pd.DataFrame) -> str:
    """Text summary of the two tables, for the console."""
    done = table[table.fit_rms_ms.notna()]
    spread = lambda column, digits=2: (f"{done[column].median():.{digits}f} "                      # noqa: E731
                                       f"({done[column].min():.{digits}f} to {done[column].max():.{digits}f})")
    lines = [
        f"{len(done)} of {len(table)} recordings aligned ({int(done.pulses.sum())} shared pulses, "
        f"median {done.pulses.median():.0f} per recording)",
        f"not aligned: {', '.join(table[table.fit_rms_ms.isna()].recording) or 'none'}", "",
        f"Floor set by the 4 ms sampling period of the LiveAmp: {QUANTISATION_FLOOR_MS:.2f} ms", "",
        "Per recording, median (range):",
        f"  residual of the fit, RMS      {spread('fit_rms_ms')} ms",
        f"  block test, RMS               {spread('block_rms_ms')} ms",
        f"  block test, mean error        {spread('block_mean_ms')} ms",
        f"  alternate test, RMS           {spread('alternate_rms_ms')} ms",
        f"  LiveAmp rate                  {spread('liveamp_rate_hz', 4)} Hz of the SyncStation clock",
        f"  rate difference               {spread('rate_difference_ppm', 1)} ppm",
        f"  time stamp difference, median {spread('lsl_difference_median_ms', 1)} ms",
        f"  time stamp difference, range  {spread('lsl_difference_range_ms', 1)} ms", "",
        "All held-out pulses together:",
        f"  block test      {describe(per_pulse.block_error_ms.dropna())}",
        f"  alternate test  {describe(per_pulse.alternate_error_ms.dropna())}", "",
    ]
    far = per_pulse[per_pulse.residual_ms.abs() > LIVEAMP_SAMPLE_MS]
    lines += [f"Pulses more than one LiveAmp sample away from the line ({len(far)} of {len(per_pulse)}):",
              far[["recording", "pulse", "residual_ms", "liveamp_width_samples", "syncstation_width_ms"]]
              .round(1).to_string(index=False)]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the tables")
    parser.add_argument("--jobs", type=int, default=3, help="recordings processed in parallel")
    args = parser.parse_args(argv)

    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(align, dataset.recordings(args.data)))
    table = pd.DataFrame([row for row, _ in results])
    per_pulse = pd.concat([pulses for _, pulses in results if pulses is not None], ignore_index=True)
    for frame in (table, per_pulse):                    # the reference block has no run index
        frame["run"] = frame["run"].astype("Int64")

    args.out.mkdir(parents=True, exist_ok=True)
    table.round(6).to_csv(args.out / "liveamp_syncstation.csv", index=False)
    per_pulse.round(6).to_csv(args.out / "liveamp_syncstation_pulses.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 200)
    text = summarise(table, per_pulse)
    (args.out / "liveamp_syncstation_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
