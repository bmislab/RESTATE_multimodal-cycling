# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Known incidences per recording, read from the released files (Data Records, table of incidences).

For every NWB file of the dataset it lists what a user must know before choosing recordings:

- recordings missing from the expected set of a session (two synchronisation recordings, reference block, two passive
  and four active trials);
- acquisition streams that are empty;
- devices that could not be placed on the common clock (rows of the `alignment` table whose method starts with
  "not aligned", with the reason stored there), and devices absent from that table;
- probes without a row index in the `synchronization` module;
- the earlier version of the reference block (epoch code 209);
- synchronisation recordings with less than 239 s of common pulses (epoch code 301), and recordings whose SyncStation
  stream ends before the end of the common pulses;
- trials and reference blocks recorded with the probes in test mode (test ramps, unit `arbitrary`), which hold no EMG
  or ESG;
- probes with at least half of their electrodes without signal (`status` = no_signal) or flat for more than half of the
  recording (from `status_description`), as written by the quality marks.

Each incidence has a category (`protocol`: the recording differs from the protocol; `synchronisation`: a device could
not be placed on the common clock; `signal`: data missing or without physiological signal) and its consequence for the
user. A device that is not on the common clock keeps its data and its LSL time stamps.

The files are only read. Outputs (``results/integrity/``):
- incidences.csv: one row per raw incidence (as read from the files);
- incidences.tsv + incidences.json: the table released with the dataset (one row per recording and incidence, with
  category and consequence; columns described in the JSON file);
- incidences_table.md: the same, grouped by participant.

Usage, from the root of the repository::

    python -m technical_validation.integrity.incidences
"""
from __future__ import annotations

import collections
import csv
import json
import re
from pathlib import Path

import h5py

from multimodal_cycling import dataset

OUT = Path(__file__).resolve().parents[2] / "results" / "integrity"
EXPECTED = [("sync", 1), ("sync", 2), ("reference", None), ("passive", 1), ("passive", 2)] + \
    [("active", i) for i in range(1, 5)]
DEVICES = ["SyncStation", "LiveAmp", "M1", "M2", "M3", "M4", "Shimmer"]
MIN_PULSES_S = 239.0
MIN_LOST = 16                      # half of the 32 electrodes of a probe


def text(x) -> str:
    return x.decode() if isinstance(x, bytes) else str(x)


def flat_most(description: str) -> bool:
    """True when the mark says the electrode was flat for more than half of the recording."""
    m = re.search(r"flat in (\d+) s of (\d+)", description)
    return bool(m) and int(m.group(1)) > 0.5 * int(m.group(2))


def file_incidences(rec) -> list[tuple[str, str]]:
    out = []
    with h5py.File(rec.path, "r") as f:
        acq = f["acquisition"]
        empty = {k for k in acq if "data" in acq[k] and acq[k]["data"].shape[0] == 0}
        for k in sorted(empty):
            out.append((k, "stream empty"))
        sync = f.get("processing/synchronization")
        if sync is not None and "alignment" in sync:
            al = sync["alignment"]
            dev = [text(d) for d in al["device"][:]]
            met = [text(m) for m in al["method"][:]]
            for d, m in zip(dev, met):
                if m.startswith("not aligned"):
                    out.append((d, m.replace("not aligned: ", "not on the common clock: ")))
            for d in DEVICES:
                if d not in dev:
                    out.append((d, "absent from the alignment table"))
        ss_empty = any(k.startswith("SyncStation") for k in empty)
        if sync is not None and not ss_empty:
            for p in ("M1", "M2", "M3", "M4"):
                if f"{p}_row_index" not in sync:
                    out.append((p, "no row index"))
        ch = acq.get("SyncStation-OTB-MUOVI_channels")
        if ch is not None and "status" in ch:
            lab = [text(x) for x in ch["label"][:]]
            st = [text(x) for x in ch["status"][:]]
            de = [text(x) for x in ch["status_description"][:]]
            for p in ("M1", "M2", "M3", "M4"):
                idx = [i for i, l in enumerate(lab) if l.startswith(f"{p}_BIO")]
                lost = [i for i in idx if st[i] == "no_signal" or flat_most(de[i])]
                if len(lost) >= MIN_LOST:
                    out.append((p, f"{len(lost)} of {len(idx)} electrodes without signal or flat for most of the recording"))
        if rec.task != "sync" and ch is not None and "unit" in ch:
            units = {text(u) for l, u in zip(lab, (text(x) for x in ch["unit"][:])) if "_BIO" in l}
            if units == {"arbitrary"}:
                out.append(("M1-M4", "probes in test mode"))
        codes = [c for c, _, _ in dataset.read_epochs(f)]
        if rec.task == "reference" and "209" in codes:
            out.append(("protocol", "earlier version of the reference block (one 15 s contraction, code 209)"))
        if rec.task == "sync":
            ep301 = [(a, b) for c, a, b in dataset.read_epochs(f) if c == "301"]
            pulses = sum(b - a for a, b in ep301)
            if pulses < MIN_PULSES_S:
                out.append(("protocol", f"{pulses:.0f} s of common pulses instead of 240 s"))
            ss = next((k for k in acq if k.startswith("SyncStation") and "timestamps" in acq[k]), None)
            if ep301 and ss is not None and ss not in empty:
                end = float(acq[ss]["timestamps"][-1])
                stop = max(b for _, b in ep301)
                if end < stop - 1.0:
                    out.append((ss, f"stream ends at {end:.0f} s, before the end of the common pulses ({stop:.0f} s)"))
    return out


ORDER = {t: i for i, t in enumerate(["sync_run-1", "sync_run-2", "reference", "passive_run-1", "active_run-1",
                                       "active_run-2", "active_run-3", "active_run-4", "passive_run-2"])}
SHORT = {"sync_run-1": "sync 1", "sync_run-2": "sync 2", "reference": "reference", "passive_run-1": "passive 1",
         "passive_run-2": "passive 2", **{f"active_run-{i}": f"active {i}" for i in range(1, 5)}}


def describe(device: str, inc: str) -> tuple[str, str, str] | None:
    """(category, incidence, consequence) as released; None for rows folded into another one."""
    kept = "; its data and LSL time stamps are kept"
    if inc == "recording missing":
        return "protocol", "Not acquired (one synchronisation recording only)", "—"
    if "common pulses instead of 240 s" in inc:
        return "protocol", f"Common pulses (epoch 301) last {inc.split(' s ')[0]} s instead of 240 s", "—"
    if "before the end of the common pulses" in inc:
        return "signal", f"SyncStation {inc}", "Probes have common pulses only until the SyncStation stream ends"
    if inc == "stream empty" and device.startswith("SyncStation"):
        return "signal", "SyncStation stream empty (no probe data)", "No device on the common clock; each keeps its data and LSL time stamps"
    if inc == "stream empty" and device.endswith("Markers"):
        return "synchronisation", "No marker reached the LiveAmp", "LiveAmp not on the common clock" + kept
    if inc == "stream empty" and device.startswith("SyncMini"):
        return "synchronisation", "No SyncMini marker recorded", "No device on the common clock; each keeps its data and LSL time stamps"
    if inc == "probes in test mode":
        return "signal", "Probes M1-M4 in test mode: test ramps of the manufacturer (unit arbitrary)", \
            "No EMG or ESG in this recording"
    if inc.startswith("earlier version"):
        return "protocol", "Earlier version of the reference block: one 15 s contraction of both muscles (code 209)", \
            "No alternating contractions"
    if device == "M2" and "no sample of the probe" in inc:
        return "signal", "Probe M2 recorded only zeros", "No M2 data, no M2 row index and M2 not on the common clock"
    if "fewer than 5 pulses" in inc:
        return "synchronisation", f"Probe {device} received fewer than five pulses of either trigger train", \
            f"{device} not on the common clock" + kept
    if device == "Shimmer" and "no usable offset" in inc:
        return "synchronisation", "No usable Shimmer delay in the synchronisation recordings", \
            "Shimmer not on the common clock" + kept
    if "electrodes without signal or flat" in inc:
        n = inc.split(" of ")[0]
        return "signal", f"Probe {device}: {n} of 32 electrodes without signal or flat for more than half of the " \
            "recording", "Marked electrode by electrode in the channel table (status, status_description)"
    return None                                   # folded: consequences of the rows above


COLUMNS = {
    "participant": "Participant code, as in the folder names.",
    "recording": "Name of the NWB file, without the extension.",
    "device": "Device or probe affected (SyncStation, LiveAmp, Shimmer, SyncMini, M1 to M4), 'M1-M4' when all four probes are affected, or 'all'.",
    "category": "protocol: the recording differs from the protocol; synchronisation: a device could not be placed on "
                "the common clock; signal: data missing or without physiological signal.",
    "incidence": "What happened, as read from the file.",
    "consequence": "What it means for the use of the recording. A device that is not on the common clock keeps its "
                   "data and its LSL time stamps.",
}


def released(rows: list[dict]) -> list[dict]:
    out, seen = [], set()
    for r in rows:
        d = describe(r["device"], r["incidence"])
        if d is None:
            continue
        dev = r["device"].split("-")[0] if r["device"].startswith(("SyncStation", "SyncMini")) else r["device"]
        dev = "LiveAmp" if r["device"].endswith("Markers") else dev
        dev = "all" if dev == "protocol" else dev
        key = (r["recording"], d[1])
        if key in seen:
            continue
        seen.add(key)
        out.append(dict(participant=r["participant"], recording=r["recording"], device=dev, category=d[0],
                        incidence=d[1], consequence=d[2]))
    out.sort(key=lambda r: (r["participant"], ORDER[r["recording"].split("_task-")[1]]))
    return out


def table(rows: list[dict]) -> str:
    groups: dict[tuple, list[str]] = collections.defaultdict(list)
    for r in released(rows):
        key = r["recording"].split("_task-")[1]
        groups[(r["participant"], r["incidence"], r["consequence"])].append(key)
    out = ["| Participant | Recordings | Incidence | Consequence |", "|---|---|---|---|"]
    for (p, inc, cons), recs in sorted(groups.items(), key=lambda kv: (kv[0][0], min(ORDER[k] for k in kv[1]))):
        recs = sorted(recs, key=ORDER.get)
        txt = "all" if len(recs) == 9 else ", ".join(SHORT[k] for k in recs)
        out.append(f"| {p} | {txt} | {inc} | {cons} |")
    return "\n".join(out) + "\n"


def main() -> None:
    recs = dataset.recordings()
    rows = []
    by_participant = collections.defaultdict(set)
    for r in recs:
        by_participant[r.participant].add((r.task, r.run if r.task != "reference" else None))
    for p in sorted(by_participant):
        for task, run in EXPECTED:
            if (task, run) not in by_participant[p]:
                name = f"sub-{p}_task-{task}" + (f"_run-{run}" if run else "")
                rows.append(dict(participant=f"sub-{p}", recording=name, device="all", incidence="recording missing"))
    for r in recs:
        for device, inc in file_incidences(r):
            rows.append(dict(participant=f"sub-{r.participant}", recording=r.name, device=device, incidence=inc))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "incidences.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["participant", "recording", "device", "incidence"])
        w.writeheader()
        w.writerows(rows)
    rel = released(rows)
    with open(OUT / "incidences.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(COLUMNS), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rel)
    (OUT / "incidences.json").write_text(json.dumps({k: {"Description": v} for k, v in COLUMNS.items()}, indent=2)
                                         + "\n", encoding="utf-8")
    (OUT / "incidences_table.md").write_text(table(rows), encoding="utf-8")
    print(f"released table: {len(rel)} rows -> incidences.tsv, incidences.json")
    print(f"{len(recs)} files, {len(rows)} incidences -> {OUT / 'incidences.csv'}, incidences_table.md")
    for row in rows:
        print(f"  {row['recording']:<34} {row['device']:<28} {row['incidence']}")


if __name__ == "__main__":
    main()
