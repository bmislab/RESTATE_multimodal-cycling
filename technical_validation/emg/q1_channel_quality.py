# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Q1 - Which electrodes and seconds of the MUOVI probes are saturated, flat or of atypical amplitude?

The quality marks of ``multimodal_cycling.emg_quality``, for every recording with participant (reference
block and the six trials) and the four probes (M1 cervical and M2 lumbar spinal grids, M3 vastus lateralis and
M4 gastrocnemius lateralis):

* saturated seconds: a sample at the largest or smallest code of the converter;
* flat seconds: a constant value for the whole second; electrodes constant over the whole recording
  have no signal;
* electrodes of atypical amplitude in their grid (Gracia et al. 2026, |z| > 3), computed without the
  saturated and flat seconds; on the spinal grids, after the removal of the heartbeat (``multimodal_cycling.ats``).

With the removal of the heartbeat, a recording takes a few minutes per spinal grid (about 2 h for the
dataset).

The same marks are written next to the signals in the published files (channel table and
``invalid_times``); this script recomputes them from the raw signals and gives the numbers of the paper.

Outputs (``results/emg/``)
    channel_quality_probes.csv     one row per recording and probe.
    channel_quality.csv            one row per recording, probe and electrode.
    channel_quality_intervals.csv  one row per interval of saturated or flat seconds.
    channel_quality_summary.txt    the summary printed at the end.

Usage, from the root of the repository::

    python -m technical_validation.emg.q1_channel_quality [--data DIR] [--out DIR] [--jobs N]
"""
from __future__ import annotations

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from multimodal_cycling import dataset, emg, emg_quality

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results" / "emg"
TASKS = ("reference", "passive", "active")


def measure(recording: dataset.Recording) -> tuple[list[dict], list[dict], list[dict]]:
    warnings.simplefilter("ignore", RuntimeWarning)      # all-NaN segments inside long gaps
    probes_rows, channels, intervals = [], [], []
    with h5py.File(recording.path, "r") as nwb:
        signals = {p: emg.read_probe(nwb, p) for p in dataset.PROBES}
    for probe, sig in signals.items():
        base = dict(participant=recording.participant, recording=recording.name, task=recording.task, probe=probe)
        if sig is None:
            probes_rows.append(base | dict(note="no biosignals (test mode or no data)"))
            continue
        q = emg_quality.assess(sig)
        received = emg_quality.by_window(sig.received[:, None])[:, 0]      # seconds with at least one sample
        n_s = int(received.sum())
        c = q.channels
        live = (c.status != "no_signal").to_numpy()
        atypical = (np.abs(c.z) > emg_quality.NOISY_Z).to_numpy() & live
        # Seconds of the electrodes with signal; electrodes without signal are counted apart.
        sat, flat = q.saturated[received][:, live], q.flat[received][:, live]
        probes_rows.append(base | dict(
            muscle=sig.muscle, seconds=n_s, electrodes_with_signal=int(live.sum()),
            saturated_pct=100 * sat.mean() if live.any() else np.nan,
            flat_pct=100 * flat.mean() if live.any() else np.nan,
            invalid_pct=100 * (sat | flat).mean() if live.any() else np.nan,
            no_signal=" ".join(l[-2:] for l in c.label[c.status == "no_signal"]),
            marked=" ".join(l[-2:] for l in c.label[c.status == "marked"]),
            atypical=" ".join(l[-2:] for l in c.label[atypical]),
            n_no_signal=int((c.status == "no_signal").sum()), n_marked=int((c.status == "marked").sum()),
            n_atypical=int(atypical.sum())))
        for row in c.itertuples(index=False):
            channels.append(base | row._asdict())
        for row in q.intervals.itertuples(index=False):
            intervals.append(base | row._asdict() | dict(
                start_s=row.start_sample / emg_quality.RATE_HZ, stop_s=row.stop_sample / emg_quality.RATE_HZ,
                n_channels=row.channels.count(",") + 1))
    return probes_rows, channels, intervals


def summarise(table: pd.DataFrame) -> str:
    done = table[table.seconds.notna()]
    lines = [f"{done.recording.nunique()} recordings, {len(done)} probe x recording assessed; not assessed: "
             + (", ".join(f"{r.recording} {r.probe}" for r in table[table.seconds.isna()].itertuples()) or "none"), ""]
    for probe in dataset.PROBES:
        q = done[done.probe == probe]
        if q.empty:
            continue
        live = q[q.electrodes_with_signal > 0]
        w = live.seconds * live.electrodes_with_signal          # electrode x seconds with signal
        n_el = 32 * len(q)
        lines += [
            f"{probe} ({q.muscle.iloc[0]}), {len(q)} recordings; seconds of the electrodes with signal:",
            f"  saturated electrode x seconds  {np.average(live.saturated_pct, weights=w):.2f} %"
            f" (recordings with any: {(live.saturated_pct > 0).sum()})",
            f"  flat electrode x seconds       {np.average(live.flat_pct, weights=w):.2f} %"
            f" (recordings with any: {(live.flat_pct > 0).sum()})",
            f"  saturated or flat              {np.average(live.invalid_pct, weights=w):.2f} %",
            f"  electrodes without signal      {q.n_no_signal.sum()} of {n_el} ({100 * q.n_no_signal.sum() / n_el:.1f} %)",
            f"  electrodes of atypical amplitude {q.n_atypical.sum()} of {n_el} ({100 * q.n_atypical.sum() / n_el:.1f} %)",
            f"  electrodes marked (any saturated or flat second, or atypical) {q.n_marked.sum()} of {n_el}"
            f" ({100 * q.n_marked.sum() / n_el:.1f} %)",
            "  recordings with more than 1 % saturated or flat: "
            + (", ".join(f"{r.recording.removeprefix('sub-')} {r.invalid_pct:.1f} %"
                         for r in q[q.invalid_pct > 1].sort_values("invalid_pct", ascending=False).itertuples()) or "none"),
            ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the tables")
    parser.add_argument("--jobs", type=int, default=3, help="recordings processed in parallel")
    args = parser.parse_args(argv)

    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(measure, dataset.recordings(args.data, tasks=TASKS)))
    table = pd.DataFrame([r for rows, _, _ in results for r in rows])
    channels = pd.DataFrame([r for _, rows, _ in results for r in rows])
    intervals = pd.DataFrame([r for _, _, rows in results for r in rows])
    args.out.mkdir(parents=True, exist_ok=True)
    table.round(3).to_csv(args.out / "channel_quality_probes.csv", index=False)
    channels.round(3).to_csv(args.out / "channel_quality.csv", index=False)
    intervals.round(3).to_csv(args.out / "channel_quality_intervals.csv", index=False)
    text = summarise(table)
    (args.out / "channel_quality_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
