# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Check a BIDS conversion against the NWB files it came from.

For every recording written by ``conversion.nwb_to_bids``, the BIDS files are read back with MNE-BIDS, as a
user would read them, and compared with the NWB file:

1. samples: the 34 channels of the LiveAmp, sample by sample, must be identical (EEG and EOG are compared in
   microvolts, as stored in the NWB file; the BrainVision files keep the 32-bit floats of the recording);
   The raw bytes of the ``.eeg`` file are also compared with the NWB samples.
2. events: every epoch of the NWB file that overlaps the EEG must be an event whose first sample is the first EEG
   sample at or after the start of the epoch, on the clock given in ``_scans.tsv``, with its code and label;
3. channels: the channels marked in the NWB file must be the bad channels of the BIDS file;
4. Shimmer: every value of ``_physio.tsv.gz`` must be the 32-bit float of the NWB file, in the row given by its
   tick counter, with ``n/a`` exactly in the rows of lost samples, and ``StartTime`` must be the time of the first
   Shimmer sample from the first EEG sample;
5. probes (``emg/``): read with the BDF reader of MNE, the integer counts of every channel must be those of the
   NWB file and the microvolts equal within the precision of a 32-bit float (the NWB files hold the counts times
   0.2861 rounded to 32 bits); lost samples (NaN in the NWB file) must hold the digital minimum and be exactly the
   ``missing_samples`` events; the epochs must start on the first probe sample at or after their start; acq_time in
   ``_scans.tsv`` must be the time of the first sample; and the bad channels must be the marked ones.

Usage, from the root of the repository::

    python -m conversion.verify_bids --bids DIR [--data DIR]

Prints one line per recording and exits with an error if any check fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import timedelta
import warnings
from pathlib import Path

import h5py
import mne
import numpy as np
import pandas as pd
from mne_bids import read_raw_bids

from conversion import emg_bids
from conversion.nwb_to_bids import PHYSIO_COLUMNS, SFREQ, TASKS, UV, bids_path, read_physio
from multimodal_cycling import dataset, synchronised


def _strings(values) -> list[str]:
    return [v.decode() if isinstance(v, bytes) else str(v) for v in values]


def check(recording: dataset.Recording, root: Path) -> list[str]:
    """Problems found in one recording (empty if it is correct)."""
    path = bids_path(recording, root)
    if not path.fpath.exists():
        return ["not converted"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = read_raw_bids(path, verbose=False)
    problems = []
    with h5py.File(recording.path, "r") as nwb:
        data = nwb[f"acquisition/{dataset.LIVEAMP}/data"][()]
        table = nwb[f"acquisition/{dataset.LIVEAMP}_channels"]
        labels, status = _strings(table["label"][()]), _strings(table["status"][()])
        clock = "common" if "LiveAmp" in synchronised.available(nwb) else "lsl"
        time = (synchronised.read_device(nwb, "LiveAmp").time if clock == "common"
                else nwb[f"acquisition/{dataset.LIVEAMP}/timestamps"][()])
        epochs = dataset.read_epochs(nwb)

    # 1. Samples.
    if raw.ch_names != labels:
        problems.append("channel names differ")
    else:
        bids = raw.get_data()
        for i, kind in enumerate(raw.get_channel_types()):
            column = bids[i] / UV if kind in ("eeg", "eog") else bids[i]
            if not np.array_equal(column.astype(np.float32), data[:, i]):
                problems.append(f"samples of {labels[i]} differ")

    stored = np.fromfile(path.copy().update(suffix="eeg", extension=".eeg").fpath, dtype="<f4")
    if stored.size != data.size or not np.array_equal(stored.reshape(data.shape), data):
        problems.append("the .eeg file does not hold the NWB samples byte for byte")

    # 2. Events, on the clock stated in the scans table.
    scans = pd.read_csv(root / f"sub-{path.subject}" / f"sub-{path.subject}_scans.tsv", sep="\t")
    vhdr = path.copy().update(suffix="eeg", extension=".vhdr").basename
    stated = scans.loc[scans["filename"] == f"eeg/{vhdr}", "clock"]
    if stated.empty or stated.iloc[0] != clock:
        problems.append(f"clock in scans.tsv is not {clock}")
    events = pd.read_csv(path.copy().update(suffix="events", extension=".tsv").fpath, sep="\t")
    expected = []
    for code, t0, t1 in epochs:
        first, last = np.searchsorted(time, [t0, t1], side="left")
        if last > first:
            expected.append((int(first), int(code)))
    found = list(zip(events["sample"].astype(int), events["value"].astype(int)))
    if found != expected:
        problems.append(f"events differ ({len(found)} in BIDS, {len(expected)} expected)")
    if not np.allclose(events["onset"], events["sample"] / SFREQ):
        problems.append("onsets are not sample / 250 Hz")

    # 3. Bad channels.
    marked = sorted(n for n, s in zip(labels, status) if s == "marked")
    if sorted(raw.info["bads"]) != marked:
        problems.append(f"bad channels {sorted(raw.info['bads'])} differ from the marks {marked}")
    # 4. Shimmer.
    physio_path = path.copy().update(recording="shimmer", suffix="physio", extension=".tsv.gz")
    if not physio_path.fpath.exists():
        problems.append("no physio file")
        return problems
    physio = read_physio(recording.path)
    sidecar = json.loads(physio_path.copy().update(extension=".json").fpath.read_text(encoding="utf-8"))
    table = pd.read_csv(physio_path.fpath, sep="\t", header=None, names=sidecar["Columns"], dtype=str,
                        keep_default_na=False)
    stored = np.where(table.to_numpy() == "n/a", np.nan, table.to_numpy()).astype(np.float32)
    if stored.shape != physio["grid"].shape or not np.array_equal(stored, physio["grid"], equal_nan=True):
        problems.append("physio values differ from the NWB samples")
    with h5py.File(recording.path, "r") as nwb:
        shimmer = nwb[f"acquisition/{dataset.SHIMMER}/data"]
        labels = _strings(nwb[f"acquisition/{dataset.SHIMMER}_channels/label"][()])
        recorded = shimmer[()][:, [labels.index(name) for name in PHYSIO_COLUMNS]]  # h5py needs sorted indices
    present = ~np.isnan(stored).all(axis=1)
    if present.sum() != len(recorded) or not np.array_equal(stored[present], recorded):
        problems.append("physio rows are not the NWB samples in order")
    if abs(sidecar["StartTime"] - (physio["start"] - time[0])) > 1e-9:
        problems.append("StartTime differs")

    # 5. Probes.
    problems += check_probes(recording, root, path, scans)
    return problems


def check_probes(recording: dataset.Recording, root: Path, path, scans: pd.DataFrame) -> list[str]:
    problems = []
    folder = root / f"sub-{path.subject}" / "emg"
    with h5py.File(recording.path, "r") as nwb:
        session_start = pd.Timestamp(nwb["session_start_time"][()].decode())
        epochs = dataset.read_epochs(nwb)
        probes = {name: emg_bids.read_probe(nwb, name) for name in emg_bids.PROBES}
    for name, probe in probes.items():
        bdf_file = folder / f"{path.basename}_recording-{name}_emg.bdf"
        if probe is None:
            if bdf_file.exists():
                problems.append(f"{name} converted without a synchronised series")
            continue
        if not bdf_file.exists():
            problems.append(f"{name} not converted")
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = mne.io.read_raw_bdf(bdf_file, preload=True, verbose=False)
        if raw.ch_names != probe["labels"]:
            problems.append(f"{name}: channel names differ")
            continue
        read = raw.get_data().T
        steps = np.array([emg_bids.UV_PER_COUNT if u == "uV" else 1.0 for u in probe["units"]])
        physical = read * np.where(steps != 1.0, 1e6, 1.0)                    # microvolts, or raw integers
        lost = np.isnan(probe["data"])
        expected = np.round(np.where(lost, 0.0, probe["data"] / steps))
        found = np.round(physical / steps)
        if not np.array_equal(found[~lost], expected[~lost]):
            problems.append(f"{name}: counts differ")
        ulp = np.spacing(np.abs(probe["data"][~lost]).astype(np.float32)).astype(np.float64)  # one 32-bit step
        if (np.abs(physical[~lost] - probe["data"][~lost]) > ulp).any():
            problems.append(f"{name}: microvolts differ beyond 32-bit precision")
        if not (found[lost] == emg_bids.LOST).all():
            problems.append(f"{name}: lost samples not marked")
        events = pd.read_csv(folder / f"{path.basename}_recording-{name}_events.tsv", sep="\t", keep_default_na=False)
        runs = np.flatnonzero(np.diff(np.concatenate([[0], lost[:, 0].astype(int), [0]])))
        expected_lost = list(zip(runs[::2].tolist(), (runs[1::2] - runs[::2]).tolist()))
        missing = events[events["trial_type"] == "missing_samples"]
        if list(zip(missing["sample"].astype(int), (missing["duration"] * emg_bids.SFREQ).round().astype(int))) \
                != expected_lost:
            problems.append(f"{name}: missing_samples events differ from the lost samples")
        time = probe["start"] + np.arange(len(probe["data"])) / probe["rate"]
        expected_epochs = [(int(np.searchsorted(time, t0)), int(code)) for code, t0, t1 in epochs
                           if np.searchsorted(time, t1) > np.searchsorted(time, t0)]
        epoch_rows = events[events["trial_type"] != "missing_samples"]
        if list(zip(epoch_rows["sample"].astype(int), epoch_rows["value"].astype(int))) != expected_epochs:
            problems.append(f"{name}: epochs differ")
        stated = scans.loc[scans["filename"] == f"emg/{bdf_file.name}", "acq_time"]
        first = (session_start + timedelta(seconds=probe["start"])).tz_convert("UTC")
        if stated.empty or abs((pd.Timestamp(stated.iloc[0]) - first).total_seconds()) > 1e-6:
            problems.append(f"{name}: acq_time is not the first sample")
        channels = pd.read_csv(folder / f"{path.basename}_recording-{name}_channels.tsv", sep="\t", keep_default_na=False)
        marked = sorted(l for l, s in zip(probe["labels"], probe["status"]) if s in ("marked", "no_signal"))
        if sorted(channels.loc[channels["status"] == "bad", "name"]) != marked:
            problems.append(f"{name}: bad channels differ from the marks")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bids", required=True, type=Path, help="folder of the BIDS dataset")
    parser.add_argument("--data", help="folder of the NWB dataset (default: see multimodal_cycling.dataset.data_root)")
    args = parser.parse_args()

    converted = [r for r in dataset.recordings(args.data, tasks=TASKS) if bids_path(r, args.bids).fpath.exists()]
    failed = 0
    for recording in converted:
        problems = check(recording, args.bids)
        failed += bool(problems)
        print(f"{recording.name}: {'ok' if not problems else '; '.join(problems)}", flush=True)
    print(f"{len(converted) - failed} of {len(converted)} recordings identical to their NWB files")
    sys.exit(1 if failed or not converted else 0)


if __name__ == "__main__":
    main()
