# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""C1 - How many samples did each device lose?

Every device numbers its samples with a hardware counter that advances whether or not the sample reaches
the computer, so a lost sample is a position that the counter skips between two received samples:

* LiveAmp: ``SampleCounter``, +1 per sample;
* Shimmer: ``Tick_Counter``, a clock of 32,768 ticks per second, +128 ticks per sample at 256 Hz
  (24 bits);
* each MUOVI probe (M1-M4): its sample counter (``M*_ACC2_COUNTER``, 16 bits), read on the rows that hold a
  sample of the probe (``dataset.read_syncstation``). Rows in which the SyncStation filled the probe with
  zeros are not losses: the sample arrives in a later row, with its own counter value.

Only losses between the first and the last received sample are seen; a device that starts late or stops
early is a matter of coverage, not of loss. Probes in test mode (without biosignals) are left out.

Gaps are grouped by size (1, 2-9, 10-99, 100-999 and 1,000 samples or more), and gaps of 2,400 to 2,600
samples of a probe (about 1.25 s, the size of the buffer of the SyncStation) are counted apart.

Outputs (``results/integrity/``)
    data_completeness.csv          one row per recording and device.
    data_completeness_summary.txt  the summary printed at the end.

Usage, from the root of the repository::

    python -m technical_validation.integrity.c1_data_completeness [--data DIR] [--out DIR] [--jobs N]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from multimodal_cycling import counters, dataset

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results" / "integrity"
SIZES = ((1, 1, "1"), (2, 9, "2-9"), (10, 99, "10-99"), (100, 999, "100-999"), (1000, None, "1000+"))
BUFFER_GAP = (2400, 2600)
LARGE_GAP = 1000                 # gaps of at least this many samples (none between 100 and 999 in the dataset)
SHIMMER_TICKS = 32768.0 / dataset.SHIMMER_RATE_HZ


def gap_row(positions: np.ndarray) -> dict:
    """Expected, received and lost samples from the positions (sample indices) of the received samples."""
    positions = np.sort(np.asarray(positions, dtype=np.int64))
    steps = np.diff(positions)
    gaps = steps[steps > 1] - 1
    expected = int(positions[-1] - positions[0] + 1) if len(positions) else 0
    row = dict(expected=expected, received=int(len(positions)), lost=int(gaps.sum()),
               lost_pct=float(100 * gaps.sum() / expected) if expected else np.nan,
               gaps=int(len(gaps)), largest_gap=int(gaps.max()) if len(gaps) else 0,
               buffer_gaps=int(((gaps >= BUFFER_GAP[0]) & (gaps <= BUFFER_GAP[1])).sum()),
               lost_in_buffer_gaps=int(gaps[(gaps >= BUFFER_GAP[0]) & (gaps <= BUFFER_GAP[1])].sum()))
    large = gaps[gaps >= LARGE_GAP]
    row.update(lost_in_large_gaps=int(large.sum()), smallest_large_gap=int(large.min()) if len(large) else np.nan)
    for low, high, name in SIZES:
        row[f"gaps_{name}"] = int(((gaps >= low) & ((gaps <= high) if high else True)).sum())
    return row


def measure(recording: dataset.Recording) -> list[dict]:
    base = dict(participant=recording.participant, task=recording.task, run=recording.run, recording=recording.name,
                with_participant=recording.task != "sync")
    rows = []
    with h5py.File(recording.path, "r") as nwb:
        count = dataset.read_channels(nwb, dataset.LIVEAMP, ("SampleCounter",))["SampleCounter"]
        if len(count):
            rows.append(dict(base, device="LiveAmp", **gap_row(np.round(count).astype(np.int64))))
        ticks = dataset.read_channels(nwb, dataset.SHIMMER, ("Tick_Counter",))["Tick_Counter"]
        if len(ticks):
            unwrapped = counters.unwrap_counter(np.round(ticks).astype(np.int64), bits=24)
            rows.append(dict(base, device="Shimmer", **gap_row(np.round(unwrapped / SHIMMER_TICKS).astype(np.int64))))
        if nwb[f"acquisition/{dataset.SYNCSTATION}/data"].shape[0]:
            probes = [p for p in dataset.PROBES if not dataset.probe_in_test_mode(nwb, p)]
            columns, has_sample, _ = dataset.read_syncstation(nwb, tuple(f"{p}_ACC2_COUNTER" for p in probes), tuple(probes))
            for p in probes:
                rows_p = np.flatnonzero(has_sample[p])
                if len(rows_p) < 2:
                    continue
                rows.append(dict(base, device=p, **gap_row(counters.sample_positions(columns[f"{p}_ACC2_COUNTER"][rows_p]))))
    return rows


def summarise(table: pd.DataFrame) -> str:
    lines = []
    for label, part in (("Recordings with a participant", table[table.with_participant]), ("Synchronisation recordings", table[~table.with_participant])):
        lines += [f"{label} ({part.recording.nunique()}):"]
        for device, g in part.groupby("device", sort=False):
            pct = 100 * g.lost.sum() / g.expected.sum()
            worst = g.sort_values("lost_pct", ascending=False).iloc[0]
            lines.append(f"  {device}: lost {int(g.lost.sum())} of {int(g.expected.sum())} samples ({pct:.3f} %) in {int(g.gaps.sum())} gaps, "
                         f"{int((g.lost > 0).sum())} of {len(g)} recordings with any; gaps by size "
                         + ", ".join(f"{n} {int(g[f'gaps_{n}'].sum())}" for *_x, n in SIZES)
                         + (f"; buffer gaps (2400-2600) {int(g.buffer_gaps.sum())} in {int((g.buffer_gaps > 0).sum())} recordings, "
                            f"{100 * g.lost_in_buffer_gaps.sum() / max(g.lost.sum(), 1):.1f} % of the loss" if device.startswith("M") else "")
                         + f"; largest {worst.lost_pct:.2f} % ({worst.recording})")
        lines.append("")
    probes = table[table.device.str.startswith("M") & table.with_participant]
    large = probes[probes[f"gaps_{SIZES[-1][2]}"] > 0]
    lines += [f"Probes, recordings with a participant: {int(large[f'gaps_{SIZES[-1][2]}'].sum())} gaps of at least {LARGE_GAP} "
              f"samples, from {int(large.smallest_large_gap.min())} to {int(large.largest_gap.max())} samples "
              f"({large.smallest_large_gap.min() / dataset.SYNCSTATION_RATE_HZ:.2f} to {large.largest_gap.max() / dataset.SYNCSTATION_RATE_HZ:.2f} s), "
              f"in {large.recording.nunique()} recordings, {100 * probes.lost_in_large_gaps.sum() / max(probes.lost.sum(), 1):.1f} % of the loss of the probes",
              ""]
    lines.append("Recordings with a participant and more than 1 % lost in a probe: "
                 + (", ".join(f"{r.recording} {r.device} {r.lost_pct:.1f} %" for r in probes[probes.lost_pct > 1].sort_values("lost_pct", ascending=False).itertuples()) or "none"))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the tables")
    parser.add_argument("--jobs", type=int, default=3, help="recordings processed in parallel")
    args = parser.parse_args(argv)
    with ProcessPoolExecutor(args.jobs) as pool:
        table = pd.DataFrame([r for rows in pool.map(measure, dataset.recordings(args.data)) for r in rows])
    table["run"] = table["run"].astype("Int64")
    summary = summarise(table)
    args.out.mkdir(parents=True, exist_ok=True)
    table.round(5).to_csv(args.out / "data_completeness.csv", index=False)
    (args.out / "data_completeness_summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
