# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""A minimal writer of BioSemi Data Format (BDF) files, for integer samples.

BDF is the 24-bit version of the European Data Format (EDF): an ASCII header followed by data records, each
holding a fixed number of samples of every signal as 24-bit little-endian integers. Each signal declares a
digital and a physical range, and readers convert a digital value d to physical units as
``physical_min + (d - digital_min) * (physical_max - physical_min) / (digital_max - digital_min)``.

This writer stores integer samples as they are (``digital`` values) and lets the caller choose ranges whose
ratio is the exact step of the recording, so that readers recover the physical values without rounding. Every
data record holds one sample of every signal, so a recording of any length is written without padding.

Header fields are ASCII and of fixed width (EDF specification, Kemp et al. 1992; BDF, BioSemi); a value that
does not fit raises an error rather than being cut.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

DIGITAL_LIMIT = 2 ** 23 - 1  # 24-bit signed integers


@dataclass(frozen=True)
class Signal:
    """One signal of a BDF file."""

    label: str            # up to 16 characters
    unit: str             # physical dimension, up to 8 characters ("" if none)
    physical_min: float
    physical_max: float
    digital_min: int
    digital_max: int
    prefilter: str = ""   # up to 80 characters
    transducer: str = ""  # up to 80 characters


def _field(value, width: int, name: str) -> bytes:
    text = value if isinstance(value, str) else (f"{value:g}" if isinstance(value, float) else str(value))
    data = text.encode("ascii")
    if len(data) > width:
        raise ValueError(f"BDF header field {name!r} does not fit in {width} characters: {text!r}")
    return data.ljust(width, b" ")


def write(path: str | Path, signals: list[Signal], samples: np.ndarray, sample_seconds: float,
          start: datetime, patient: str = "X", recording: str = "X") -> None:
    """Write a BDF file.

    Parameters
    ----------
    path : the file to write (``.bdf``).
    signals : one ``Signal`` per column of ``samples``.
    samples : samples x signals, integer digital values within the digital range of each signal.
    sample_seconds : duration of one sample (one data record).
    start : start date and time of the recording (the header keeps whole seconds).
    patient, recording : identification fields (anonymised by default).
    """
    samples = np.asarray(samples)
    n_samples, n_signals = samples.shape
    if n_signals != len(signals):
        raise ValueError("one Signal is needed per column of samples")
    if not np.issubdtype(samples.dtype, np.integer):
        raise ValueError("BDF stores integers: pass digital values")
    for j, signal in enumerate(signals):
        if not -DIGITAL_LIMIT - 1 <= signal.digital_min < signal.digital_max <= DIGITAL_LIMIT:
            raise ValueError(f"digital range of {signal.label} outside 24 bits")
        column = samples[:, j]
        if column.size and (column.min() < signal.digital_min or column.max() > signal.digital_max):
            raise ValueError(f"samples of {signal.label} outside their digital range")

    header = b"".join([
        b"\xffBIOSEMI",
        _field(patient, 80, "patient"),
        _field(recording, 80, "recording"),
        _field(start.strftime("%d.%m.%y"), 8, "start date"),
        _field(start.strftime("%H.%M.%S"), 8, "start time"),
        _field(256 * (n_signals + 1), 8, "header bytes"),
        _field("24BIT", 44, "reserved"),
        _field(n_samples, 8, "number of data records"),
        _field(f"{sample_seconds:.10g}", 8, "duration of a data record"),
        _field(n_signals, 4, "number of signals"),
    ])
    columns = [
        (lambda s: s.label, 16, "label"),
        (lambda s: s.transducer, 80, "transducer"),
        (lambda s: s.unit, 8, "physical dimension"),
        (lambda s: f"{s.physical_min:.10g}", 8, "physical minimum"),
        (lambda s: f"{s.physical_max:.10g}", 8, "physical maximum"),
        (lambda s: s.digital_min, 8, "digital minimum"),
        (lambda s: s.digital_max, 8, "digital maximum"),
        (lambda s: s.prefilter, 80, "prefiltering"),
        (lambda s: 1, 8, "samples per data record"),
        (lambda s: "", 32, "reserved"),
    ]
    for get, width, name in columns:
        header += b"".join(_field(get(s), width, f"{name} of {s.label}") for s in signals)
    if len(header) != 256 * (n_signals + 1):
        raise AssertionError("BDF header of unexpected length")

    # One sample of every signal per data record: the record order is the sample order.
    raw = samples.astype("<i4").view(np.uint8).reshape(n_samples, n_signals, 4)[:, :, :3]
    with open(path, "wb") as file:
        file.write(header)
        file.write(np.ascontiguousarray(raw).tobytes())
