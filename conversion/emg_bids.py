# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""The Muovi probes (electrospinography and high-density EMG) of one recording in EMG-BIDS.

Each probe is written to its own file, ``…_recording-<probe>_emg.bdf``, because each probe has its own clock and
start (BIDS requires the ``recording`` entity then). The file holds the 38 channels of the probe as in
``processing/synchronization/<probe>_synchronized`` of the NWB file: the 32 electrodes of the grid, the four
components of the orientation quaternion, the trigger word and the sample counter, in the order of the hardware
counter of the probe.

Samples. The electrodes are stored as the integer counts of the converter (0.2861 microvolts per count at gain 8;
the NWB files hold the same counts in microvolts). The BDF ranges are chosen so that readers convert a count to
exactly 0.2861 microvolts: digital +-8,380,000 for physical +-2,397,518 microvolts. The other channels are integers
and are stored with a step of 1.

Lost samples. A sample that the probe lost (NaN in the NWB file) cannot be written as NaN in BDF: it is written
as the digital minimum, which reads as -2,397,518 microvolts (outside the +-9.375 mV range of the probe, so it
cannot be mistaken for a recorded value), and every run of lost samples is listed in ``_events.tsv`` with
``trial_type`` ``missing_samples``. No value is invented for a lost sample.

Time. The file is written at the nominal 2000 Hz; the probe runs at its own rate on the common clock (given in
``_emg.json`` as ``MeasuredSamplingFrequency``). The epochs are placed on the first probe sample at or after their
start on the common clock, as for the EEG, and ``acq_time`` in ``_scans.tsv`` is the time of the first sample.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from conversion import bdf
from multimodal_cycling import dataset, synchronised

SFREQ = 2000.0
UV_PER_COUNT = 0.2861          # gain 8 (Methods of the paper; attribute lsl_calibration.* of the stream)
DIGITAL = 8_380_000            # digital range +-DIGITAL ...
PHYSICAL_UV = 2_397_518        # ... is +-PHYSICAL_UV microvolts: exactly UV_PER_COUNT per count
LOST = -DIGITAL                # value of a lost sample
COLUMNS_PER_PROBE = 38
GRID_ROWS, GRID_COLUMNS, IED_MM = 8, 4, 10
TYPES = {"EMG": "EMG", "AUX": "MISC", "TRIG": "TRIG", "COUNTER": "MISC"}
PROBES = {  # what each probe recorded in this dataset (attribute lsl_acq.probe_muscle_map of the NWB files)
    "M1": {"target": "n/a", "kind": "electrospinography over the cervical spine",
           "reference": "pre-gelled electrode on the scapula, shared with M2"},
    "M2": {"target": "n/a", "kind": "electrospinography over the lumbar spine",
           "reference": "pre-gelled electrode on the scapula, shared with M1"},
    "M3": {"target": "vastus lateralis", "kind": "high-density surface EMG of the vastus lateralis",
           "reference": "pre-gelled electrode on the patella, shared with M4"},
    "M4": {"target": "gastrocnemius lateralis", "kind": "high-density surface EMG of the gastrocnemius lateralis",
           "reference": "pre-gelled electrode on the patella, shared with M3"},
}
STATUS = {"good": "good", "marked": "bad", "no_signal": "bad"}
SHORT = {"TRIG": "TRIG", "COUNTER": "COUNTER"}  # BDF labels have at most 16 characters


def bids_label(probe_name: str, nwb_label: str, kind: str) -> str:
    """Channel name in BIDS: the NWB label, shortened for the trigger word and the counter (e.g. M1_TRIG)."""
    return f"{probe_name}_{SHORT[kind]}" if kind in SHORT else nwb_label


def _strings(values) -> list[str]:
    return [v.decode() if isinstance(v, bytes) else str(v) for v in values]


def read_probe(nwb: h5py.File, probe: str) -> dict | None:
    """The synchronised series of one probe and its channel table; ``None`` if it has no synchronised series."""
    if probe not in synchronised.available(nwb):
        return None
    series = nwb[f"{synchronised.MODULE}/{probe}_synchronized"]
    data = series["data"][()]
    start = float(series["starting_time"][()])
    rate = float(series["starting_time"].attrs["rate"])
    table = nwb[f"acquisition/{dataset.SYNCSTATION}_channels"]
    labels = _strings(table["label"][()])
    first = labels.index(f"{probe}_BIO_01")
    rows = range(first, first + COLUMNS_PER_PROBE)
    column = {name: _strings(table[name][()]) for name in ("label", "unit", "ch_type", "status", "status_description")}
    attrs = nwb[f"acquisition/{dataset.SYNCSTATION}"].attrs
    return {
        "data": data, "start": start, "rate": rate,
        "nwb_labels": [column["label"][i] for i in rows],
        "labels": [bids_label(probe, column["label"][i], column["ch_type"][i]) for i in rows],
        "units": [column["unit"][i] for i in rows],
        "kinds": [column["ch_type"][i] for i in rows], "status": [column["status"][i] for i in rows],
        "reasons": [column["status_description"][i] for i in rows],
        "location": str(attrs.get(f"lsl_electrode_placement.{probe}.location", "n/a")),
        "side": str(attrs.get(f"lsl_electrode_placement.{probe}.side", "n/a")),
    }


def counts(probe: dict) -> tuple[np.ndarray, list[float]]:
    """Digital values of the 38 channels (lost samples as ``LOST``) and the step of each channel."""
    data = probe["data"]
    steps = [UV_PER_COUNT if unit == "uV" else 1.0 for unit in probe["units"]]
    values = data / np.array(steps, dtype=np.float64)
    lost = np.isnan(data)
    digital = np.round(np.where(lost, 0.0, values))
    # The NWB files hold counts x 0.2861 as 32-bit floats: near full scale (about 30,000 counts) a 32-bit float is
    # off by up to about 0.002 counts. Anything within 0.01 counts is a whole count without ambiguity.
    if np.abs(values[~lost] - digital[~lost]).max(initial=0.0) > 0.01:
        raise ValueError("samples that are not whole counts: the conversion would not be exact")
    return np.where(lost, LOST, digital).astype(np.int64), steps


def bids_channels(probe_name: str, probe: dict) -> pd.DataFrame:
    rows = []
    for label, nwb_label, unit, kind, status, reason in zip(probe["labels"], probe["nwb_labels"], probe["units"],
                                                             probe["kinds"], probe["status"], probe["reasons"]):
        electrode = kind == "EMG"
        rows.append({
            "name": label, "type": TYPES.get(kind, "MISC"), "units": unit if unit in ("uV",) else "n/a",
            "description": PROBES[probe_name]["kind"] if electrode else {
                "AUX": "component of the orientation quaternion of the probe (norm 16384)",
                "TRIG": f"trigger word of the probe ({nwb_label} in the NWB file)",
                "COUNTER": f"sample counter of the probe ({nwb_label} in the NWB file)"}.get(kind, "n/a"),
            "sampling_frequency": SFREQ,
            "signal_electrode": label if electrode else "n/a",
            "reference": "REF" if electrode else "n/a",
            "group": probe_name,
            "target_muscle": PROBES[probe_name]["target"] if electrode else "n/a",
            "placement_scheme": "other" if electrode else "n/a",
            "placement_description": probe["location"] if electrode else "n/a",
            "interelectrode_distance": IED_MM if electrode else "n/a",
            "low_cutoff": 10.5 if electrode else "n/a",
            "high_cutoff": 500 if electrode else "n/a",
            "status": STATUS.get(status, "n/a"),
            "status_description": f"quality mark of the dataset: {reason}" if status in STATUS and status != "good"
                                  else "n/a",
        })
    return pd.DataFrame(rows)


def electrodes(probe_name: str) -> pd.DataFrame:
    """Positions of the 32 electrodes in the grid, numbered column by column (channel 1 at the upper end of column 1)."""
    rows = []
    for k in range(GRID_ROWS * GRID_COLUMNS):
        column, row = divmod(k, GRID_ROWS)
        rows.append({"name": f"{probe_name}_BIO_{k + 1:02d}", "x": column * IED_MM, "y": row * IED_MM,
                     "coordinate_system": "grid", "type": "oval", "material": "gold-plated copper",
                     "group": probe_name})
    return pd.DataFrame(rows)


def epochs_on_probe(epochs: list[tuple[str, float, float]], probe: dict, label_of: dict[str, str]) -> list[dict]:
    """Epochs as events on the probe samples, and the runs of lost samples."""
    n = len(probe["data"])
    time = probe["start"] + np.arange(n) / probe["rate"]
    events = []
    for code, t0, t1 in epochs:
        first, last = np.searchsorted(time, [t0, t1], side="left")
        if last > first:
            events.append({"sample": int(first), "n": int(last - first), "trial_type": label_of.get(code, code),
                           "value": int(code)})
    lost = np.isnan(probe["data"][:, 0])
    edges = np.flatnonzero(np.diff(np.concatenate([[0], lost.astype(int), [0]])))
    for begin, end in zip(edges[::2], edges[1::2]):
        events.append({"sample": int(begin), "n": int(end - begin), "trial_type": "missing_samples", "value": "n/a"})
    events.sort(key=lambda e: e["sample"])
    return events


def write_probe(probe_name: str, probe: dict, base: Path, session_start: datetime, epochs, label_of, legend_of,
                sidecar_common: dict) -> dict:
    """Write the BDF, channels, events and sidecar of one probe; ``base`` is the path without ``_emg.bdf``."""
    digital, steps = counts(probe)
    signals = [bdf.Signal(label, "uV" if step != 1.0 else "",
                          -PHYSICAL_UV if step != 1.0 else -DIGITAL, PHYSICAL_UV if step != 1.0 else DIGITAL,
                          -DIGITAL, DIGITAL, prefilter="HP:10.5Hz LP:500Hz" if step != 1.0 else "")
               for label, step in zip(probe["labels"], steps)]
    first_sample = session_start + timedelta(seconds=probe["start"])
    # The BDF header keeps whole seconds; written in UTC, as acq_time in _scans.tsv and as readers such as MNE assume.
    bdf.write(f"{base}_emg.bdf", signals, digital, 1 / SFREQ, first_sample.astimezone(timezone.utc))

    bids_channels(probe_name, probe).to_csv(f"{base}_channels.tsv", sep="\t", index=False, lineterminator="\n")
    Path(f"{base}_channels.json").write_text(json.dumps({
        "interelectrode_distance": {"Description": "Distance between adjacent electrodes of the grid.", "Units": "mm"},
    }, indent=2) + "\n", encoding="utf-8")

    events = epochs_on_probe(epochs, probe, label_of)
    pd.DataFrame([{"onset": e["sample"] / SFREQ, "duration": e["n"] / SFREQ, "trial_type": e["trial_type"],
                   "value": e["value"], "sample": e["sample"]} for e in events]).to_csv(
        f"{base}_events.tsv", sep="\t", index=False, lineterminator="\n")
    levels = {label_of.get(code, code): legend_of.get(code, "") for code, _, _ in epochs}
    levels["missing_samples"] = (f"Samples lost by the probe; stored as the digital minimum ({LOST}, read as "
                                 f"-{PHYSICAL_UV} microvolts). Not recorded values.")
    Path(f"{base}_events.json").write_text(json.dumps({
        "trial_type": {"Description": "Label of the epoch of the protocol, or missing_samples.", "Levels": levels},
        "value": {"Description": "Numeric code of the epoch (Data Records of the paper); n/a for missing samples."},
        "sample": {"Description": "First sample of the event in the file, counted from 0."},
    }, indent=2) + "\n", encoding="utf-8")

    lost = int(np.isnan(probe["data"][:, 0]).sum())
    sidecar = {
        **sidecar_common,
        "EMGChannelCount": int(sum(k == "EMG" for k in probe["kinds"])),
        "TriggerChannelCount": int(sum(k == "TRIG" for k in probe["kinds"])),
        "MiscChannelCount": int(sum(k in ("AUX", "COUNTER") for k in probe["kinds"])),
        "EMGReference": f"monopolar, referred to the patient reference electrode of the probe ({PROBES[probe_name]['reference']})",
        "EMGPlacementSchemeDescription": f"{PROBES[probe_name]['kind']}: {probe['location']}"
                                         + (f" Side: {probe['side']}." if probe["side"] != "n/a" else ""),
        "RecordingDuration": len(probe["data"]) / SFREQ,
        "MeasuredSamplingFrequency": probe["rate"],
        "MissingSamples": lost,
        "MissingSampleValue": f"digital {LOST} (physical -{PHYSICAL_UV} microvolts); listed in _events.tsv",
    }
    Path(f"{base}_emg.json").write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    return {"probe": probe_name, "acq_time": first_sample, "lost": lost, "samples": len(probe["data"])}
