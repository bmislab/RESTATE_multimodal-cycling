# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""T1 - Which synchronisation pulses does each recording contain?

Alignment between devices rests on pulses that several devices record at once (see
``multimodal_cycling.pulses``). Before any alignment is computed, this script counts, in every
recording of the dataset, the pulses that each device received. The counts tell in which recordings
each alignment is possible:

* LiveAmp and SyncStation share the SyncMini pulse delivered by cable. They can be aligned when both
  recorded it.
* Each MUOVI probe can be aligned to the SyncStation when it received by radio the pulses of one of
  the two trains, the one of the SyncStation or the one of the SyncMini. The two trains use codes in
  the same range, so the pulses of a probe are assigned to each train with
  ``multimodal_cycling.probes.shared_pulses``.

Nothing is fitted here. The alignments and their errors are measured in the following steps.

Outputs (``results/synchronisation/``)
    pulse_inventory.csv         one row per recording.
    pulse_inventory_probes.csv  one row per recording and probe.
    pulse_inventory_summary.txt  the summary printed at the end.

Usage, from the root of the repository::

    python -m technical_validation.synchronisation.t1_pulse_inventory [--data DIR] [--out DIR] [--jobs N]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from multimodal_cycling import dataset, probes, pulses
from multimodal_cycling.alignment import MIN_PULSES

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results" / "synchronisation"


def count_pulses(recording: dataset.Recording) -> tuple[dict, list[dict]]:
    """Count the pulses of one recording. Returns its row and one row per probe."""
    identity = dict(participant=recording.participant, task=recording.task, run=recording.run,
                    recording=recording.name)
    row = dict(identity)
    with h5py.File(recording.path, "r") as nwb:
        liveamp_time = dataset.read_timestamps(nwb, dataset.LIVEAMP)
        trigger = dataset.read_channels(nwb, dataset.LIVEAMP, ["Trigger"])["Trigger"]
        row["duration_s"] = round(float(liveamp_time[-1] - liveamp_time[0]), 1) if liveamp_time.size else np.nan
        row["syncmini_markers"] = int(nwb[f"acquisition/{dataset.SYNCMINI}/data"].shape[0])
        row["ttl_liveamp"] = int(pulses.liveamp_pulse_onsets(trigger).size)
        row["syncstation_rows"] = int(nwb[f"acquisition/{dataset.SYNCSTATION}/data"].shape[0])
        found = probes.read_pulses(nwb) if row["syncstation_rows"] else None

    row["ttl_syncstation"] = found.ttl_pulses if found else 0
    row["syncstation_train"] = len(found.syncstation.time) if found else 0

    probe_rows = []
    for probe in dataset.PROBES:
        probe_row = dict(identity, probe=probe, has_data=False, trigger_bits=0, codes=0, train_pulses=0,
                         syncmini_pulses=0, other_codes=0)
        if found and probe in found.errors:
            probe_row.update(has_data=True, trigger_bits=found.trigger_bits[probe], note=f"counter error: {found.errors[probe]}")
        elif found and probe in found.probes:
            received = found.probes[probe]
            of_syncstation = len(probes.shared_pulses(received, found.syncstation))
            of_syncmini = len(probes.shared_pulses(received, found.syncmini))
            codes = len(received) + received.codes_without_bit
            probe_row.update(has_data=True, trigger_bits=found.trigger_bits[probe], codes=codes,
                             train_pulses=of_syncstation, syncmini_pulses=of_syncmini,
                             other_codes=codes - of_syncstation - of_syncmini)
        row[f"{probe}_train_pulses"] = probe_row["train_pulses"]
        probe_rows.append(probe_row)

    row["liveamp_syncstation_possible"] = bool(min(row["ttl_liveamp"], row["ttl_syncstation"]) >= MIN_PULSES)
    row["probes_with_data"] = int(sum(r["has_data"] for r in probe_rows))
    row["probes_possible"] = int(sum(r["train_pulses"] >= MIN_PULSES for r in probe_rows))
    row["probes_possible_either_train"] = int(sum(max(r["train_pulses"], r["syncmini_pulses"]) >= MIN_PULSES
                                                  for r in probe_rows))
    return row, probe_rows


def summarise(table: pd.DataFrame, probe_table: pd.DataFrame) -> str:
    """Text summary of the two tables, for the console."""
    lines = [f"{len(table)} recordings, {table.participant.nunique()} participants", ""]
    by_task = table.groupby("task", sort=False).agg(
        recordings=("recording", "size"), syncmini_markers=("syncmini_markers", "median"),
        ttl_syncstation=("ttl_syncstation", "median"), ttl_liveamp=("ttl_liveamp", "median"),
        syncstation_train=("syncstation_train", "median"),
        liveamp_syncstation_possible=("liveamp_syncstation_possible", "sum"))
    lines += ["Median pulses per recording, and recordings in which LiveAmp and SyncStation share pulses:",
              by_task.to_string(), ""]

    different = table[(table.ttl_liveamp != table.ttl_syncstation) | (table.syncmini_markers != table.ttl_syncstation)]
    lines += ["Recordings in which the three records of the SyncMini train do not agree:",
              different[["recording", "syncmini_markers", "ttl_syncstation", "ttl_liveamp"]].to_string(index=False), ""]

    with_data = probe_table[probe_table.has_data]
    by_probe = with_data.groupby("probe").agg(
        recordings=("recording", "size"), possible=("train_pulses", lambda x: int((x >= MIN_PULSES).sum())),
        median_train_pulses=("train_pulses", "median"), median_syncmini_pulses=("syncmini_pulses", "median"),
        median_other_codes=("other_codes", "median"))
    lines += [f"Probes: recordings with data, and with at least {MIN_PULSES} pulses of the SyncStation train:",
              by_probe.to_string(), ""]
    short = with_data[with_data.train_pulses < MIN_PULSES]
    lines += [f"Probes with data and fewer than {MIN_PULSES} pulses of the SyncStation train ({len(short)}):",
              short[["recording", "probe", "codes", "train_pulses", "syncmini_pulses"]].to_string(index=False), ""]
    without = probe_table[~probe_table.has_data]
    lines += [f"Probes without data ({len(without)}): " + ", ".join(without.recording + " " + without.probe)]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the tables")
    parser.add_argument("--jobs", type=int, default=3, help="recordings processed in parallel")
    args = parser.parse_args(argv)

    found = dataset.recordings(args.data)
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(count_pulses, found))
    table = pd.DataFrame([row for row, _ in results])
    probe_table = pd.DataFrame([row for _, rows in results for row in rows])
    for frame in (table, probe_table):                       # the reference block has no run index
        frame["run"] = frame["run"].astype("Int64")

    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "pulse_inventory.csv", index=False)
    probe_table.to_csv(args.out / "pulse_inventory_probes.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 200)
    text = summarise(table, probe_table)
    (args.out / "pulse_inventory_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
