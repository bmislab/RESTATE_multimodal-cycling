# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
# Parts of this file are translations of third-party code released under the MIT licence: see THIRD_PARTY_NOTICES.md.
"""Channel and segment quality marks of the MUOVI probes: saturation, flat signal and atypical amplitude.

The marks annotate the recordings; the signals are not modified. Three checks, none of them with a
threshold of our own:

* **saturated**: a sample at the largest or smallest code of the 16-bit converter of the probe
  (+32767 or -32768 counts, +-9.375 mV at 0.2861 microvolt per count). Marked by second: a second of a
  channel is saturated if any of its samples is.
* **flat**: the electrode gave a constant value (standard deviation below ``FLAT_UV``) for a whole
  second, or for the whole recording (then it has no signal at all). This is how a probe that comes
  off the skin appears when its inputs stick to one value.
* **atypical amplitude**: the criterion of Gracia et al. (2026) for noisy electrodes, applied to the
  whole recording. The mean range of each electrode in 0.5 s segments, with outlying samples left out
  within each segment, is compared with the other electrodes of the grid with a robust z score
  (median and 1.4826 x MAD); ``|z| > 3`` marks the electrode. It describes an electrode that differs
  from the rest of its grid, which can be physiological (for example, more muscle activity under one
  edge of the grid), so the electrode is marked, not discarded.

In the channel table, an electrode is ``no_signal`` if it is constant over the whole recording, and
``marked`` if it has any saturated or flat second or an atypical amplitude; the description gives the
number of seconds and the z score, and the intervals are listed apart. No proportion of the recording
is used as a threshold: the user decides from the numbers.

Lost samples (located with the counter of the probe) are not marks: they are NaN in the signal.

Signal used for the atypical amplitude, the processing chain of Gracia et al. (2026)
(``multimodal_cycling.ats``): comb filter and 20 Hz high-pass on every probe, and, on the grids over the
spine (M1, M2), the removal of the heartbeat by adaptive template subtraction in between, as Gracia et
al. do; the leg probes (M3, M4) do not need it. The rule for noisy electrodes is translated from the
MATLAB code published with that paper (bmislab/ReGAIT_ESG, ``ESG_processing_validation.m``, commit
41692ad9).

The threshold for outlying samples within each segment is 3, as stated in the paper and in its code.

Reference: Gracia et al. (2026), Scientific Data, doi:10.5281/zenodo.19065545 (data and code).

``mean_range_z`` is translated from the code of Gracia et al. (MIT license); the filters come from
``multimodal_cycling.ats``. The copyright notices are in ``THIRD_PARTY_NOTICES.md``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from multimodal_cycling import ats, emg

RATE_HZ = int(emg.RATE_HZ)
N_ELECTRODES = emg.N_ROWS * emg.N_COLUMNS
UV_PER_COUNT = 0.2861                 # MUOVI, EMG mode with gain 8 (attribute lsl_calibration.* of the stream)
ADC_MAX, ADC_MIN = 32767, -32768      # 16-bit converter
FLAT_UV = emg.FLAT_UV                 # standard deviation below this: constant value
WINDOW_S = 1                          # resolution of the segment marks
SEGMENT_S = 0.5                       # Gracia et al. (2026): segments for the range
OUTLIER_Z = 3.0                       # Gracia et al. (2026): outlying samples within a segment
NOISY_Z = 3.0                         # Gracia et al. (2026): noisy electrode
MAD_TO_SD = 1.4826
SPINAL_PROBES = ("M1", "M2")         # grids over the spine, where the heartbeat is removed first


# ----------------------------------------------------------------------------------- the three checks

def saturated_samples(monopolar: np.ndarray) -> np.ndarray:
    """samples x electrodes, true at the largest or smallest code of the converter (NaN is not saturated)."""
    counts = np.rint(np.nan_to_num(monopolar) / UV_PER_COUNT)
    return ((counts >= ADC_MAX) | (counts <= ADC_MIN)) & ~np.isnan(monopolar)


def by_window(samples: np.ndarray, rate_hz: int = RATE_HZ, window_s: int = WINDOW_S) -> np.ndarray:
    """samples x electrodes boolean -> windows x electrodes, true if any sample of the window is.
    The last, incomplete window is kept."""
    n = int(np.ceil(len(samples) / (rate_hz * window_s)))
    padded = np.zeros((n * rate_hz * window_s, samples.shape[1]), bool)
    padded[:len(samples)] = samples
    return padded.reshape(n, rate_hz * window_s, -1).any(axis=1)


def flat_windows(monopolar: np.ndarray, rate_hz: int = RATE_HZ, window_s: int = WINDOW_S) -> np.ndarray:
    """windows x electrodes, true if the received samples of the window (at least two) are constant."""
    w = rate_hz * window_s
    n = int(np.ceil(len(monopolar) / w))
    padded = np.full((n * w, monopolar.shape[1]), np.nan)
    padded[:len(monopolar)] = monopolar
    blocks = padded.reshape(n, w, -1)
    with np.errstate(all="ignore"):
        sd = np.nanstd(blocks, axis=1)
    return (np.sum(~np.isnan(blocks), axis=1) >= 2) & (sd < FLAT_UV)


def no_signal(monopolar: np.ndarray) -> np.ndarray:
    """Electrodes with a constant value over the whole recording."""
    with np.errstate(all="ignore"):
        return np.nan_to_num(np.nanstd(monopolar, axis=0), nan=0.0) < FLAT_UV


def mean_range_z(x: np.ndarray, rate_hz: int = RATE_HZ) -> tuple[np.ndarray, np.ndarray]:
    """Gracia et al. (2026). x: samples x electrodes, NaN where not used. Returns the mean range / 2 of each
    electrode (microvolts) and its robust z score among the electrodes."""
    seg = x.T                                                     # electrodes x samples
    length = int(round(SEGMENT_S * rate_hz))
    n_seg = seg.shape[1] // length
    seg = seg[:, :n_seg * length].reshape(seg.shape[0], n_seg, length).copy()
    with np.errstate(all="ignore"):
        median = np.nanmedian(seg, axis=2, keepdims=True)
        mad = np.nanmedian(np.abs(seg - median), axis=2, keepdims=True)
        seg[np.abs((seg - median) / (MAD_TO_SD * mad)) > OUTLIER_Z] = np.nan
        mean_range = np.nanmean(np.nanmax(seg, axis=2) - np.nanmin(seg, axis=2), axis=1) / 2
        centre = np.nanmedian(mean_range)
        z = (mean_range - centre) / (MAD_TO_SD * np.nanmedian(np.abs(mean_range - centre)))
    return mean_range, z


# ----------------------------------------------------------------------------------- one probe

@dataclass
class ProbeQuality:
    """Quality marks of one probe in one recording."""

    probe: str
    channels: pd.DataFrame       # one row per electrode: label, status, status_description, mean_range_uV, z
    intervals: pd.DataFrame      # one row per interval: start_sample, stop_sample (excluded), reason, channels
    saturated: np.ndarray        # windows x electrodes
    flat: np.ndarray             # windows x electrodes


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def intervals_of(marks: dict[str, np.ndarray], labels: tuple[str, ...], n_samples: int,
                 rate_hz: int = RATE_HZ, window_s: int = WINDOW_S) -> pd.DataFrame:
    """Runs of marked windows per electrode, joined into one row when several electrodes share the same run."""
    rows: dict[tuple[str, int, int], list[str]] = {}
    w = rate_hz * window_s
    for reason, windows in marks.items():
        for k, label in enumerate(labels):
            for a, b in runs(windows[:, k]):
                rows.setdefault((reason, a * w, min(b * w, n_samples)), []).append(label)
    table = pd.DataFrame([dict(start_sample=a, stop_sample=b, reason=r, channels=",".join(ch))
                          for (r, a, b), ch in rows.items()],
                         columns=["start_sample", "stop_sample", "reason", "channels"])
    return table.sort_values(["start_sample", "reason"]).reset_index(drop=True)


def assess(probe: emg.ProbeSignal, jobs: int = 1) -> ProbeQuality:
    """Saturated and flat seconds, electrodes without signal and electrodes of atypical amplitude."""
    x = probe.monopolar
    labels = emg.bio_labels(probe.probe)
    saturated = by_window(saturated_samples(x))
    flat = flat_windows(x)
    dead = no_signal(x)

    # Atypical amplitude on the samples that are neither lost, saturated nor in a flat second.
    w = RATE_HZ * WINDOW_S
    invalid = np.repeat(saturated | flat, w, axis=0)[:len(x)]
    if probe.probe in SPINAL_PROBES:
        filtered = ats.remove_heartbeat(np.where(dead, 0.0, np.nan_to_num(x)), RATE_HZ, jobs=jobs)
    else:
        filtered = np.zeros(x.shape)
        for k in np.flatnonzero(~dead):
            filtered[:, k] = ats.tapered_high_pass(ats.comb_filter(np.nan_to_num(x[:, k]), RATE_HZ), RATE_HZ)
    filtered[np.isnan(x) | invalid] = np.nan
    filtered[:, dead] = np.nan
    mean_range, z = mean_range_z(filtered)
    atypical = (np.abs(z) > NOISY_Z) & ~dead

    # Any saturated or flat second marks the electrode in the channel table too; the description gives the
    # numbers and the intervals are in invalid_times. No proportion of the recording is used as a threshold.
    n_seconds = len(saturated)
    n_sat, n_flat = saturated.sum(axis=0), flat.sum(axis=0)
    status, description = [], []
    for k in range(N_ELECTRODES):
        if dead[k]:
            status.append("no_signal")
            description.append("constant value over the whole recording")
            continue
        reasons = []
        if n_sat[k]:
            reasons.append(f"saturated in {n_sat[k]} s")
        if n_flat[k]:
            reasons.append(f"flat in {n_flat[k]} s")
        text = (" and ".join(reasons) + f" of {n_seconds} (see invalid_times)") if reasons else ""
        if atypical[k]:
            text = "; ".join(filter(None, [text, f"atypical amplitude in the grid (z = {z[k]:+.1f}; Gracia et al. 2026)"]))
        status.append("marked" if text else "good")
        description.append(text)
    channels = pd.DataFrame(dict(label=labels, status=status, status_description=description,
                                 mean_range_uV=mean_range, z=z, saturated_s=n_sat, flat_s=n_flat))
    # Electrodes without signal are described by the channel table; their seconds are not repeated as intervals.
    marks = {"saturated": saturated & ~dead, "flat": flat & ~dead}
    return ProbeQuality(probe=probe.probe, channels=channels, intervals=intervals_of(marks, labels, len(x)),
                        saturated=saturated, flat=flat)
