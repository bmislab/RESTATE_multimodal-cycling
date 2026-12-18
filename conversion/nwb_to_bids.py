# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Convert the dataset to the Brain Imaging Data Structure (BIDS): EEG, EOG, EDA, PPG, ESG and HD-EMG.

The dataset is published in NWB. This script writes, for users who prefer BIDS, the EEG and EOG of every
recording with a participant (reference block and trials; the synchronisation recordings have no participant
and are left out) as an EEG-BIDS dataset:

* ``sub-<code>/eeg/sub-<code>_task-<task>[_run-<index>]_eeg.vhdr`` (+ ``.eeg``, ``.vmrk``): the 34 channels of
  the LiveAmp as recorded (28 EEG, 4 EOG, trigger code and sample counter), in BrainVision format with
  32-bit floats, the type in which they are stored in the NWB files, so the samples are copied without loss;
* ``_channels.tsv``: type, unit and quality mark of each channel (``marked`` in the NWB files becomes ``bad``,
  with the reason in ``status_description``; a mark describes the channel and does not by itself mean that it
  must be discarded, see the Usage Notes of the paper);
* ``_events.tsv`` and ``_events.json``: the epochs of the protocol, with their code, label and description;
* ``_electrodes.tsv`` and ``_coordsystem.json``: positions of the standard 10-05 template, because the
  positions of the electrodes were not digitised;
* ``_eeg.json``: amplifier, filters, reference and ground, as described in the Methods of the paper;
* ``_recording-shimmer_physio.tsv.gz`` and ``_physio.json``: the Shimmer unit (PPG as ``cardiac``, EDA and
  acceleration), with the samples of the NWB files on a regular grid (see Time);
* ``sub-<code>/emg/…_recording-<probe>_emg.bdf`` (+ ``_emg.json``, ``_channels.tsv``, ``_events.tsv``): each Muovi
  probe (M1 and M2, electrospinography; M3 and M4, high-density EMG) in EMG-BIDS, with the integer counts of the
  converter and lost samples marked, not filled (``conversion.emg_bids``); and the positions of the electrodes in the
  grid (``_electrodes.tsv``, ``_coordsystem.json``). A probe without a synchronised series is not converted.
* at the root: ``dataset_description.json``, ``participants.tsv`` and ``participants.json`` (copied from the
  dataset), ``README`` and the task descriptions.

Time. The epochs of the NWB files are on the LSL clock of the session. The onset of each event is the first
EEG sample at or after the start of the epoch, located on the time of each EEG sample on the common clock
(``processing/synchronization/LiveAmp_synchronized``) or, in the few recordings in which the LiveAmp could
not be placed on the common clock, on its LSL time stamps; the clock used is stated in ``_scans.tsv``
(column ``clock``). Onsets are written as sample / 250 Hz, so every event falls exactly on a sample.

The Shimmer samples at 256 Hz on its own clock, which runs between 255.98 and 256.02 Hz on the common clock, and
it lost a few samples in some recordings. Each sample is placed on a regular grid by its tick counter (128
ticks per sample; a lost sample leaves a row of ``n/a``); ``SamplingFrequency`` is the rate measured on the
common clock in that recording, and ``StartTime`` the time of the first Shimmer sample from the first EEG
sample. On the common clock, the grid reproduces the time of every sample within 0.1 ms. In the recording in
which the Shimmer could not be placed on the common clock, its time is a line of its tick counter on its LSL
time stamps. Values are written with the shortest decimal form that gives back the same 32-bit float.

Usage, from the root of the repository::

    python -m conversion.nwb_to_bids --out DIR [--data DIR] [--recording sub-R17/sub-R17_task-active_run-1.nwb]

Without ``--recording`` all 77 recordings with a participant are converted. Requires ``mne-bids`` and
``pybv`` (see ``requirements.txt``). The NWB files are only read.
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import tempfile
import warnings
from pathlib import Path

import h5py
import mne
import numpy as np
import pandas as pd
import pybv
from mne_bids import BIDSPath, make_dataset_description, update_sidecar_json, write_raw_bids

from conversion import emg_bids
from multimodal_cycling import alignment, dataset, synchronised

SFREQ = 250.0
UV = 1e-6  # MNE stores EEG and EOG in volts; the NWB files, in microvolts
TICKS_PER_SAMPLE = 128      # Shimmer tick counter at 32768 Hz, 256 Hz sampling
TICKS_PER_S = 32768.0
PHYSIO_COLUMNS = {  # NWB label of the Shimmer: (BIDS column, description); "cardiac" is the name BIDS reserves for the pulse
    "PPG_Optical": ("cardiac", "Photoplethysmogram of the ring finger (optical pulse sensor of the Shimmer3 GSR+)."),
    "GSR_Conductance": ("eda", "Skin conductance between the index and middle fingers (electrodermal activity), "
                               "range 0 of the amplifier, steps of 0.0364 microsiemens."),
    "LowAcc_X": ("accel_x", "Acceleration of the Shimmer unit on the wrist, axis X."),
    "LowAcc_Y": ("accel_y", "Acceleration of the Shimmer unit on the wrist, axis Y."),
    "LowAcc_Z": ("accel_z", "Acceleration of the Shimmer unit on the wrist, axis Z."),
}
TASKS = ("reference", "passive", "active")  # the synchronisation recordings have no participant
CHANNEL_TYPES = {"EEG": "eeg", "EOG": "eog"}  # other channels of the LiveAmp: trigger code ("stim"), counter ("misc")
STATUS = {"good": "good", "marked": "bad"}

TASK_DESCRIPTIONS = {  # from the Methods of the paper
    "reference": "Reference block, seated, without pedalling: 30 s each of rest with eyes open, rest with eyes closed, "
                 "intermittent voluntary eye blinks, intermittent jaw clenching and head movements, followed by three 5 s "
                 "voluntary contractions of the gastrocnemius alternating with three of the quadriceps (submaximal "
                 "reference contractions, not maximal voluntary contractions).",
    "passive": "Passive pedalling on a CycleMotus A4 cycle ergometer: the motor drove the pedals at a set cadence of 30 rpm. "
               "Five pairs of 30 s blocks, with attention on the pedalling (code 100) and away from it (code 101).",
    "active": "Active pedalling on a CycleMotus A4 cycle ergometer against resistance level 20, the maximum of the device. "
              "Five pairs of 30 s blocks, with attention on the pedalling (code 100) and away from it (code 101).",
}
INSTRUCTIONS = {  # from the Methods of the paper
    "reference": "Each task was announced by a spoken cue during the 4 s preceding it. In the contractions, participants "
                 "were asked to tense the muscle.",
    "passive": "Participants were asked not to exert force. In blocks 100 they were instructed to concentrate on the task, "
               "feeling their muscles and attending to how their legs moved; in blocks 101, to think about matters "
               "unrelated to the task, without attending to the pedalling. Each block was preceded by a 4 s spoken cue.",
    "active": "Participants were asked to keep approximately the cadence of the passive trials, with no cadence feedback. "
              "In blocks 100 they were instructed to concentrate on the task, feeling their muscles and attending to how "
              "their legs moved; in blocks 101, to think about matters unrelated to the task, without attending to the "
              "pedalling. Each block was preceded by a 4 s spoken cue.",
}
EEG_SIDECAR = {
    "Manufacturer": "Brain Products GmbH",
    "ManufacturersModelName": "LiveAmp 32",
    "DeviceSerialNumber": "100709-0810",
    "SoftwareVersions": "BrainVision LSL Connector for LiveAmp 1.0.5",
    "CapManufacturer": "EASYCAP GmbH",
    "CapManufacturersModelName": "actiCAP snap, 64 positions, actiCAP slim active electrodes",
    "EEGPlacementScheme": "28 positions of the 10-10 system, frontal to parieto-occipital (see the Methods of the paper)",
    "EEGReference": "left earlobe",
    "EEGGround": "right earlobe",
    "PowerLineFrequency": 50,
    "HardwareFilters": {"Low-pass sinc filter": {"Order": 3, "-3 dB frequency (Hz)": 65}},  # DC-coupled: no high-pass
    "SoftwareFilters": "n/a",
    "RecordingType": "continuous",
    "InstitutionName": "Miguel Hernandez University of Elche",
    "InstitutionAddress": "Avenida de la Universidad s/n, 03202 Elche, Spain",
    "InstitutionalDepartmentName": "Brain-Machine Interface Systems Lab",
}
# Template positions (MNE-Python renames standard_1005 as colin27_1005 from version 1.14).
TEMPLATE = "colin27_1005" if "colin27_1005" in mne.channels.get_builtin_montages() else "standard_1005"
COORDSYSTEM_NOTE = ("Positions of the 10-05 template of MNE-Python (" + TEMPLATE + "), in the CapTrak orientation; "
                    "the positions of the electrodes were not digitised in the sessions.")


def _strings(values) -> list[str]:
    return [v.decode() if isinstance(v, bytes) else str(v) for v in values]


def bids_path(recording: dataset.Recording, root: Path) -> BIDSPath:
    return BIDSPath(subject=recording.participant.removeprefix("sub-"), task=recording.task, run=recording.run,
                    datatype="eeg", root=root)


def read_recording(path: Path) -> dict:
    """What the conversion needs from one NWB file: samples, channels, epochs as EEG samples, clock and date."""
    with h5py.File(path, "r") as nwb:
        series = nwb[f"acquisition/{dataset.LIVEAMP}"]
        data = series["data"][()]                                   # samples x 34, float32, as recorded
        table = nwb[f"acquisition/{dataset.LIVEAMP}_channels"]
        labels, kinds = _strings(table["label"][()]), _strings(table["ch_type"][()])
        status, reasons = _strings(table["status"][()]), _strings(table["status_description"][()])
        if "LiveAmp" in synchronised.available(nwb):
            time, clock = synchronised.read_device(nwb, "LiveAmp").time, "common"
        else:
            time, clock = series["timestamps"][()], "lsl"
        epochs = dataset.read_epochs(nwb)
        attrs = nwb["intervals/epochs"].attrs
        label_of = {k.removeprefix("label."): str(v) for k, v in attrs.items() if k.startswith("label.")}
        legend_of = {k.removeprefix("legend."): str(v) for k, v in attrs.items() if k.startswith("legend.")}
        start = nwb["session_start_time"][()].decode()

    types = [CHANNEL_TYPES.get(k, "stim" if name == "Trigger" else "misc") for name, k in zip(labels, kinds)]
    events = []
    for code, t0, t1 in epochs:  # first EEG sample at or after the start and the stop of each epoch
        first, last = np.searchsorted(time, [t0, t1], side="left")
        if last > first:  # epochs outside the EEG recording are left out
            events.append((int(first), int(last), label_of.get(code, code)))
    return {
        "data": data, "labels": labels, "types": types, "clock": clock,
        "bads": [name for name, s in zip(labels, status) if s == "marked"],
        "reasons": {name: r for name, s, r in zip(labels, status, reasons) if s == "marked"},
        "events": events,
        "event_id": {label_of.get(code, code): int(code) for code, _, _ in epochs},
        "legends": {label_of.get(code, code): legend_of.get(code, "") for code, _, _ in epochs},
        # time of the first EEG sample (acq_time of the scans table), in UTC as MNE requires
        "date": (pd.Timestamp(start) + pd.Timedelta(seconds=float(time[0]))).tz_convert("UTC").to_pydatetime(),
        "session_start": pd.Timestamp(start).to_pydatetime(),
        "epochs": epochs, "label_of": label_of, "legend_of": legend_of,
        "eeg_start": float(time[0]),
    }


def as_raw(content: dict, folder: Path, name: str) -> mne.io.BaseRaw:
    """Write the samples as BrainVision without any change and open them as an MNE object to be copied to BIDS.

    pybv takes EEG and EOG in volts and stores them in the unit given (microvolts) divided by the resolution, as
    32-bit floats. With a resolution of 1, the value stored is the microvolt value of the NWB file: the scaling to
    volts and back is far below the precision of a 32-bit float, so every sample is written as recorded (checked
    by ``conversion.verify_bids``). The trigger code and the counter have no unit and are not scaled.
    """
    volts = np.array([UV if t in ("eeg", "eog") else 1.0 for t in content["types"]])
    units = ["µV" if t in ("eeg", "eog") else "n/a" for t in content["types"]]
    pybv.write_brainvision(data=content["data"].T.astype(np.float64) * volts[:, None], sfreq=SFREQ, ch_names=content["labels"],
                           fname_base=name, folder_out=str(folder), overwrite=True, resolution=1.0, unit=units,
                           fmt="binary_float32", meas_date=content["date"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = mne.io.read_raw_brainvision(folder / f"{name}.vhdr", preload=False, verbose=False)
    raw.set_channel_types(dict(zip(content["labels"], content["types"])), on_unit_change="ignore", verbose=False)
    raw.set_montage(mne.channels.make_standard_montage(TEMPLATE), on_missing="ignore", verbose=False)
    raw.info["bads"] = content["bads"]
    with raw.info._unlock():
        raw.info["highpass"], raw.info["lowpass"] = 0.0, 65.0  # DC-coupled; -3 dB of the amplifier low-pass
    raw.set_annotations(mne.Annotations([a / SFREQ for a, _, _ in content["events"]],
                                        [(b - a) / SFREQ for a, b, _ in content["events"]],
                                        [label for _, _, label in content["events"]],
                                        orig_time=raw.info["meas_date"]))
    return raw


def read_physio(path: Path) -> dict:
    """The Shimmer samples of one NWB file on a regular grid: rows, time of the first sample, rate and clock."""
    with h5py.File(path, "r") as nwb:
        series = nwb[f"acquisition/{dataset.SHIMMER}"]
        data = series["data"][()]                                   # samples x 7, float32, as recorded
        table = nwb[f"acquisition/{dataset.SHIMMER}_channels"]
        labels, units = _strings(table["label"][()]), _strings(table["unit"][()])
        status, reasons = _strings(table["status"][()]), _strings(table["status_description"][()])
        ticks = data[:, labels.index("Tick_Counter")].astype(np.float64)
        if "Shimmer" in synchronised.available(nwb):
            time, clock = synchronised.read_device(nwb, "Shimmer").time, "common"
        else:  # the line of the tick counter on the LSL time stamps, as on the common clock but without offset
            stamps = series["timestamps"][()]
            line = alignment.fit_line(ticks[::64] / TICKS_PER_S, stamps[::64])
            time, clock = line(ticks / TICKS_PER_S), "lsl"
    rows = np.round((ticks - ticks[0]) / TICKS_PER_SAMPLE).astype(int)  # position of each sample on the grid
    rate = rows[-1] / (time[-1] - time[0])
    grid = np.full((rows[-1] + 1, len(PHYSIO_COLUMNS)), np.nan, dtype=np.float32)
    columns = [labels.index(name) for name in PHYSIO_COLUMNS]
    grid[rows] = data[:, columns]
    notes = {}
    for name in PHYSIO_COLUMNS:
        i = labels.index(name)
        notes[name] = {"Units": units[i],
                       "QualityMark": f"{status[i]}: {reasons[i]}" if status[i] != "n/a" else "n/a"}
    return {"grid": grid, "start": float(time[0]), "rate": float(rate), "clock": clock,
            "lost": int(rows[-1] + 1 - len(rows)), "notes": notes,
            "error_ms": float(np.abs(time - (time[0] + rows / rate)).max() * 1000)}


def _float32_text(values: np.ndarray) -> list[str]:
    """Shortest decimal text that gives back the same 32-bit float; n/a for a lost sample."""
    return ["n/a" if np.isnan(v) else np.format_float_positional(v, unique=True, trim="-") for v in values]


def write_physio(recording: dataset.Recording, root: Path, eeg_start: float) -> dict:
    physio = read_physio(recording.path)
    path = bids_path(recording, root).update(recording="shimmer", suffix="physio", extension=".tsv.gz")
    table = pd.DataFrame({bids: _float32_text(physio["grid"][:, j])
                          for j, (bids, _) in enumerate(PHYSIO_COLUMNS.values())})
    text = table.to_csv(sep="\t", header=False, index=False, lineterminator="\n").encode("utf-8")
    with open(path.fpath, "wb") as raw_file, gzip.GzipFile(filename="", mode="wb", fileobj=raw_file, mtime=0) as gz:
        gz.write(text)  # no file name and no time in the gzip header: reproducible, as the validator asks
    sidecar = {
        "TaskName": recording.task,
        "PhysioType": "generic",  # not eye tracking (the other type of BIDS 1.10)
        "SamplingFrequency": physio["rate"],
        "StartTime": physio["start"] - eeg_start,
        "Columns": [bids for bids, _ in PHYSIO_COLUMNS.values()],
        "Manufacturer": "Shimmer Sensing",
        "ManufacturersModelName": "Shimmer3 GSR+",
        "SoftwareFilters": "n/a",
        "Description": "Samples of the NWB file placed on a regular grid by the tick counter of the Shimmer; lost samples "
                       "are n/a. SamplingFrequency is the rate measured on the clock of the events "
                       f"({physio['clock']}); StartTime is the time of the first sample from the first EEG sample.",
    }
    for name, (bids, text) in PHYSIO_COLUMNS.items():
        sidecar[bids] = {"Description": text, "Units": physio["notes"][name]["Units"],
                         "QualityMark": physio["notes"][name]["QualityMark"]}
    path.copy().update(extension=".json").fpath.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    return {"physio_clock": physio["clock"], "physio_lost": physio["lost"], "physio_error_ms": physio["error_ms"]}


EMG_SIDECAR = {  # from the Methods of the paper and the attributes of the NWB files
    "SamplingFrequency": emg_bids.SFREQ,
    "PowerLineFrequency": 50,
    "RecordingType": "continuous",
    "SoftwareFilters": "n/a",
    "HardwareFilters": {
        "High-pass filter of the probe firmware": {"Order": 1, "Cutoff frequency (Hz)": 10.5,
                                                   "Implementation": "subtraction of an exponential moving average"},
        "Low-pass filter of the converter": {"Cutoff frequency (Hz)": 500}},
    "EMGPlacementScheme": "Other",
    "Gain": 8,
    "InterelectrodeDistance": emg_bids.IED_MM,
    "ElectrodeType": "semi-reusable adhesive matrix of 32 electrodes (8 rows x 4 columns), conductive paste in the "
                     "holes of a double-sided adhesive foam",
    "ElectrodeMaterial": "gold-plated copper",
    "ElectrodeManufacturer": "OT Bioelettronica",
    "ElectrodeManufacturersModelName": "HD10MM0804",
    "SkinPreparation": "shaved where needed, cleaned with ethanol, abraded with an abrasive paste and cleaned again",
    "Manufacturer": "OT Bioelettronica",
    "ManufacturersModelName": "Muovi probe (MuoviPro system, SyncStation base)",
    "InstitutionName": "Miguel Hernandez University of Elche",
    "InstitutionAddress": "Avenida de la Universidad s/n, 03202 Elche, Spain",
    "InstitutionalDepartmentName": "Brain-Machine Interface Systems Lab",
}
EMG_COORDSYSTEM = {
    "EMGCoordinateSystem": "Other",
    "EMGCoordinateUnits": "mm",
    "EMGCoordinateSystemDescription": "Position of each electrode within its grid: origin at electrode 1 (upper end of "
                                      "the first column), x across the columns, y along the columns. Columns run along "
                                      "the spine on the back and along the muscle fibres on the leg.",
}


def write_probes(recording: dataset.Recording, root: Path, content: dict) -> list[dict]:
    """Write every probe with a synchronised series, and the positions of its electrodes (once per participant)."""
    folder = root / f"sub-{recording.participant.removeprefix('sub-')}" / "emg"
    folder.mkdir(parents=True, exist_ok=True)
    stem = bids_path(recording, root).basename
    written = []
    with h5py.File(recording.path, "r") as nwb:
        for name in emg_bids.PROBES:
            probe = emg_bids.read_probe(nwb, name)
            if probe is None:
                continue
            common = {**EMG_SIDECAR, "TaskName": recording.task, "TaskDescription": TASK_DESCRIPTIONS[recording.task],
                      "Instructions": INSTRUCTIONS[recording.task]}
            row = emg_bids.write_probe(name, probe, folder / f"{stem}_recording-{name}", content["session_start"],
                                       content["epochs"], content["label_of"], content["legend_of"], common)
            subject = folder.parent.name
            electrodes = folder / f"{subject}_recording-{name}_electrodes.tsv"
            if not electrodes.exists():
                emg_bids.electrodes(name).to_csv(electrodes, sep="\t", index=False, lineterminator="\n")
                (folder / f"{subject}_space-grid_recording-{name}_coordsystem.json").write_text(
                    json.dumps(EMG_COORDSYSTEM, indent=2) + "\n", encoding="utf-8")
            row["file"] = f"emg/{stem}_recording-{name}_emg.bdf"
            written.append(row)
    return written


def write_recording(recording: dataset.Recording, root: Path) -> dict:
    content = read_recording(recording.path)
    path = bids_path(recording, root)
    with tempfile.TemporaryDirectory() as folder:
        raw = as_raw(content, Path(folder), recording.name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            write_raw_bids(raw, path, event_id=content["event_id"], allow_preload=False, overwrite=True,
                           verbose=False)  # BrainVision in, BrainVision out: the files are copied, not rewritten
        del raw

    sidecar = path.copy().update(suffix="eeg", extension=".json")
    update_sidecar_json(sidecar, {**EEG_SIDECAR, "TaskDescription": TASK_DESCRIPTIONS[recording.task],
                                  "Instructions": INSTRUCTIONS[recording.task]}, verbose=False)

    channels = path.copy().update(suffix="channels", extension=".tsv")
    table = pd.read_csv(channels.fpath, sep="\t", keep_default_na=False)
    reasons = content["reasons"]
    table["status_description"] = [f"quality mark of the dataset: {reasons[n]}" if n in reasons else "n/a"
                                   for n in table["name"]]
    table.to_csv(channels.fpath, sep="\t", index=False, lineterminator="\n")

    events_json = path.copy().update(suffix="events", extension=".json")
    events_json.fpath.write_text(json.dumps({
        "trial_type": {"Description": "Label of the epoch of the protocol (NWB: intervals/epochs).",
                       "Levels": content["legends"]},
        "value": {"Description": "Numeric code of the epoch (Data Records of the paper, table of epoch codes)."},
        "sample": {"Description": "First EEG sample of the epoch, counted from 0."},
    }, indent=2) + "\n", encoding="utf-8")

    for coordsystem in path.fpath.parent.glob("*_coordsystem.json"):  # named with its space entity by MNE-BIDS
        values = json.loads(coordsystem.read_text(encoding="utf-8"))
        values["EEGCoordinateSystemDescription"] = COORDSYSTEM_NOTE + " " + values.get("EEGCoordinateSystemDescription", "")
        values["AnatomicalLandmarkCoordinateSystemDescription"] = "Landmarks of the same template."
        coordsystem.write_text(json.dumps(values, indent=4) + "\n", encoding="utf-8")
    physio = write_physio(recording, root, content["eeg_start"])
    probes = write_probes(recording, root, content)
    return {"recording": recording.name, "clock": content["clock"], "bads": ",".join(content["bads"]) or "n/a",
            "events": len(content["events"]), **physio, "probes": probes}


def write_root(root: Path, data_root: Path, log: list[dict]) -> None:
    make_dataset_description(
        path=root, overwrite=True, verbose=False,
        name="Synchronised EEG, electrospinography, high-density EMG, skin conductance and photoplethysmography "
             "in cycling",
        dataset_type="raw", data_license="CC-BY-4.0",
        authors=["Nikolay P. Petkov", "Lucas Sebastián-Peris", "Desirée I. Gracia", "Eduardo Iáñez",
                 "José M. Azorín", "Mario Ortiz"],
        doi="doi:10.5281/zenodo.25167896",
        references_and_links=["https://doi.org/10.5281/zenodo.25167896"],
        generated_by=[{"Name": "multimodal_cycling conversion.nwb_to_bids",
                       "Description": "Converted from the NWB files of the dataset"}],
        source_datasets=[{"DOI": "doi:10.5281/zenodo.25167896",
                          "URL": "https://doi.org/10.5281/zenodo.25167896"}])
    for name in ("participants.tsv", "participants.json"):  # the tables of the dataset replace the default ones
        if (data_root / name).exists():
            shutil.copyfile(data_root / name, root / name)
    for task in sorted({row["recording"].split("_task-")[1].split("_")[0] for row in log}):  # tasks present only
        (root / f"task-{task}_eeg.json").write_text(json.dumps({
            "TaskName": task, "TaskDescription": TASK_DESCRIPTIONS[task], "Instructions": INSTRUCTIONS[task]},
            indent=2) + "\n", encoding="utf-8")
    (root / "README").write_text(
        "EEG, EOG, EDA, PPG, electrospinography and high-density EMG of the multimodal cycling dataset, converted to\n"
        "BIDS from its NWB files with"
        " conversion/nwb_to_bids.py of the code repository of the dataset. The dataset is published in NWB, with\n"
        "all devices on a common clock: https://doi.org/10.5281/zenodo.25167896. Here the devices are in separate\n"
        "files; acq_time in each _scans.tsv gives the time of the first sample of each file on that clock, and the\n"
        "events of every file are the same epochs placed on its own samples. In the EMG files, lost samples are not\n"
        "filled: they hold the digital minimum of the file and are listed as missing_samples events. Read the Usage\n"
        "Notes of the data descriptor before an analysis (for example, the EEG is DC-coupled and must be high-pass\n"
        "filtered).\n", encoding="utf-8")
    for subject in sorted({row["recording"].split("_")[0] for row in log}):
        scans = root / subject / f"{subject}_scans.tsv"
        if scans.exists():
            table = pd.read_csv(scans, sep="\t", keep_default_na=False)
            clocks = {f"eeg/{row['recording']}_eeg.vhdr": row["clock"] for row in log}
            table["clock"] = [clocks.get(f, "n/a") for f in table["filename"]]
            probe_rows = [{"filename": p["file"], "acq_time": pd.Timestamp(p["acq_time"]).tz_convert("UTC").strftime(
                              "%Y-%m-%dT%H:%M:%S.%fZ"), "clock": "common"}
                          for row in log if row["recording"].startswith(subject + "_") for p in row["probes"]]
            table = pd.concat([table[~table["filename"].str.startswith("emg/")], pd.DataFrame(probe_rows)])
            table.to_csv(scans, sep="\t", index=False, lineterminator="\n")
            (root / subject / f"{subject}_scans.json").write_text(json.dumps({"clock": {
                "Description": "Clock on which the events were placed on the EEG samples: common (the common clock of "
                               "the dataset) or lsl (LSL time stamps of the LiveAmp, when it could not be placed on the "
                               "common clock)."}}, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path, help="folder of the BIDS dataset (created)")
    parser.add_argument("--data", help="folder of the NWB dataset (default: see multimodal_cycling.dataset.data_root)")
    parser.add_argument("--recording", help="convert only this file, relative to the dataset folder")
    args = parser.parse_args()

    data_root = dataset.data_root(args.data)
    recordings = [r for r in dataset.recordings(data_root, tasks=TASKS)
                  if args.recording is None or r.path == data_root / args.recording]
    if not recordings:
        raise SystemExit("no recording to convert")
    args.out.mkdir(parents=True, exist_ok=True)
    log = []
    for recording in recordings:
        row = write_recording(recording, args.out)
        log.append(row)
        print(f"{row['recording']}: {row['events']} events, clock {row['clock']}, bad channels {row['bads']}; "
              f"Shimmer clock {row['physio_clock']}, {row['physio_lost']} samples lost, grid within "
              f"{row['physio_error_ms']:.3f} ms", flush=True)
    write_root(args.out, data_root, log)
    print(f"{len(log)} recordings written to {args.out}")


if __name__ == "__main__":
    main()
