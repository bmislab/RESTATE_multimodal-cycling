# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
# Parts of this file are translations of third-party code released under the MIT licence: see THIRD_PARTY_NOTICES.md.
"""Removal of the heartbeat from the electrode grids over the spine (adaptive template subtraction, ATS).

The processing chain of Gracia et al. (2026) for spinal surface recordings, channel by channel:

1. comb filter: detrend, 10 Hz high-pass and 500 Hz low-pass Butterworth of order 2, band-stop of
   order 3 at +-2 Hz around each multiple of 50 Hz up to 500 Hz, all in one pass;
2. detection of the heartbeats on the comb-filtered signal;
3. 20 Hz high-pass Butterworth of order 6, applied forwards and backwards to the signal tapered with a
   Hann window at both ends;
4. adaptive template subtraction (Petersen et al., 2020): for each beat, a template is built from the
   40 surrounding beats; its QRS part is stretched or compressed (up to +-10 samples on each side) and
   fitted with its own gain and offset, and the best fit is subtracted.

One step differs from the published chain. Gracia et al. detect the beats in each channel with the
detector of the toolbox of Petersen et al., which derives from the Open Source ECG Toolbox of R. Sameni
under the GNU General Public License. That code is not used here. The beats are first found once per
grid, on the trace that the heartbeat dominates (``heartbeat.virtual_ecg``) with the detector of
NeuroKit2 (Makowski et al., 2021); each channel then refines them with the second stage of the
detector of Petersen et al. (each beat is moved to the best correlation with the average beat and to
the nearest peak within +-5 samples, and dropped if it moves 150 ms or more), as in the published
chain. The polarity of each channel (whether its beats are positive or negative peaks) is the sign of
its average beat at the largest deflection.

Translated from the toolbox of Petersen et al. (MIT license; ``filters/butter_filt_stabilized.m``,
``ecg_utils/peak_detection.m``, ``template_subtraction/build_template.m`` and
``template_subtraction/adaptive_template_subtraction.m``, release 1.1) and from the code of Gracia et al.
(MIT license; ``comb_filter``); their copyright notices are in ``THIRD_PARTY_NOTICES.md``. The logic of
the translated functions is kept as in the originals.

References: Gracia et al. (2026), Scientific Data (code: bmislab/ReGAIT_ESG); Petersen, Sauer,
Graßhoff and Rostalski (2020), IEEE Access 8, 30905 (code: ime-luebeck/ecg-removal).
"""
from __future__ import annotations

import numpy as np
from scipy import interpolate, signal

from multimodal_cycling import heartbeat

LINE_HZ = 50.0
TEMPLATE_BEATS = 40                 # Petersen et al.: beats averaged for each template
FLAT_UV = 1e-3


# ----------------------------------------------------------------------------------- filters

def comb_filter(x: np.ndarray, rate_hz: float, low_hz: float = 10.0, high_hz: float = 500.0) -> np.ndarray:
    """Comb filter of Gracia et al. (2026): detrend, high-pass, low-pass and band-stop at the multiples of 50 Hz."""
    y = signal.detrend(x)
    nyquist = rate_hz / 2
    y = signal.lfilter(*signal.butter(2, low_hz / nyquist, btype="high"), y)
    y = signal.lfilter(*signal.butter(2, high_hz / nyquist, btype="low"), y)
    for f in np.arange(LINE_HZ, 501, LINE_HZ):
        y = signal.lfilter(*signal.butter(3, [(f - 2) / nyquist, (f + 2) / nyquist], btype="stop"), y)
    return y


def tapered_high_pass(x: np.ndarray, rate_hz: float, cutoff_hz: float = 20.0, order: int = 6) -> np.ndarray:
    """``butter_filt_stabilized`` of Petersen et al.: Hann taper at both ends (2 periods of the cutoff, at most
    120 s), then Butterworth forwards and backwards."""
    half = int(min(round(2 * rate_hz / cutoff_hz), min(round(rate_hz * 120), len(x) // 2)))
    taper = np.ones(len(x))
    if half > 0:
        hann = np.hanning(2 * half)
        taper[:half], taper[-half:] = hann[:half], hann[half:]
    sos = signal.butter(order, cutoff_hz / (rate_hz / 2), btype="high", output="sos")
    return signal.sosfiltfilt(sos, taper * x)


# ----------------------------------------------------------------------------------- beats

def build_template(r_index: np.ndarray, length_left: int, length_right: int, sig: np.ndarray, num: int, i: int,
                   centered: bool = True) -> np.ndarray:
    """``build_template.m`` of Petersen et al.: average of ``num`` beats around beat ``i`` (or before it)."""
    if centered:
        start, stop = int(i - np.ceil(num / 2.0)), int(i + np.floor(num / 2.0) - 1)
    else:
        start, stop = i - num, i - 1
    length = length_left + length_right + 1
    template, count = np.zeros(length), np.zeros(length)
    for b in range(start, stop + 1):
        if b < 0 or b >= len(r_index):
            continue
        left, right = r_index[b] - length_left, r_index[b] + length_right
        s0, s1 = max(0, left), min(len(sig), right + 1)
        t0, t1 = max(0, -left), length - max(0, right + 1 - len(sig))
        if (s1 - s0) == (t1 - t0) and s1 > s0:
            template[t0:t1] += sig[s0:s1]
            count[t0:t1] += 1
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(count > 0, template / count, 0)


def polarity(sig: np.ndarray, beats: np.ndarray, rate_hz: float) -> int:
    """+1 if the beats of this channel are positive peaks, -1 if negative: sign of its average beat at the
    largest deflection (within +-50 ms of the beats)."""
    half = int(np.ceil(0.05 * rate_hz))
    average = build_template(beats, half, half, sig, len(beats), len(beats), centered=False)
    return 1 if average[np.argmax(np.abs(average))] >= 0 else -1


def refine_beats(sig: np.ndarray, beats: np.ndarray, rate_hz: float) -> np.ndarray:
    """Second stage of ``peak_detection.m`` of Petersen et al.: each beat is moved to the lag of best
    correlation with the average beat and to the largest sample of the right sign within +-5 samples;
    a beat that moves 150 ms or more is dropped, and so is one within 10 ms of the previous beat.
    Returns a 0/1 train of the length of ``sig`` (as the original)."""
    peaks = np.zeros(len(sig), dtype=int)
    beats = np.asarray(beats, dtype=int)
    beats = beats[(beats > 0) & (beats < len(sig) - 1)]
    peaks[beats] = 1
    n = len(beats)
    if n == 0:
        return peaks
    sign = polarity(sig, beats, rate_hz)
    length_left = length_right = int(np.ceil(0.2 * rate_hz))
    max_lag = int(np.ceil(0.15 * rate_hz))
    average = build_template(beats, length_left, length_right, sig, n, n, centered=False)
    last = -np.inf
    for ii in range(1, n - 1):
        idx = beats[ii]
        current = sig[max(0, idx - length_left):min(len(sig), idx + length_right + 1)]
        corr = signal.correlate(current - np.mean(current), average - np.mean(average), mode="full")
        lags = np.arange(-len(average) + 1, len(current))
        lag_corr = lags[np.argmax(corr)]
        search = [idx + lag_corr + k for k in range(-5, 6) if 0 <= idx + lag_corr + k < len(sig)]
        lag_opt = (search[int(np.argmax(sign * sig[search]))] - idx) if search else lag_corr
        peaks[idx] = 0
        if abs(lag_opt) >= max_lag:
            continue
        if idx + lag_opt - last > np.ceil(0.01 * rate_hz):
            peaks[idx + lag_opt] = 1
            last = idx + lag_opt
    return peaks


def grid_beats(grid: np.ndarray, rate_hz: float) -> np.ndarray:
    """Beats of a grid (samples x channels), found once on the trace that the heartbeat dominates."""
    return heartbeat.r_peaks(heartbeat.virtual_ecg(grid, rate_hz), rate_hz)


# ----------------------------------------------------------------------------------- subtraction

def adaptive_template_subtraction(sig: np.ndarray, r_peaks: np.ndarray, rate_hz: float,
                                  num: int = TEMPLATE_BEATS) -> np.ndarray:
    """``adaptive_template_subtraction.m`` of Petersen et al.: the QRS part of each template is stretched
    or compressed and fitted separately; the best fit is subtracted. ``r_peaks``: 0/1 train."""
    sig = np.asarray(sig, dtype=float).ravel()
    r_index = np.flatnonzero(r_peaks)
    n_qrs = len(r_index)
    if n_qrs < 2:
        return sig
    inc_max = 10
    qrs_left = int(np.ceil(0.055 * rate_hz))
    qrs_right = qrs_left
    subtraction = np.zeros_like(sig)
    centre = np.floor(np.diff(r_index) / 2).astype(int) + r_index[:-1]
    centre = np.concatenate(([0], centre, [len(sig) - 1]))
    for i in range(n_qrs):
        length_left = r_index[i] - centre[i]
        length_right = centre[i + 1] - r_index[i]
        if length_left < 0 or length_right < 0:
            continue
        start = max(0, r_index[i] - length_left)
        stop = min(len(sig), r_index[i] + length_right + 1)
        segment = sig[start:stop]
        template = build_template(r_index, length_left, length_right, sig, num, i)
        m = min(len(segment), len(template))
        segment, template = segment[:m], template[:m]
        qrs_left_end = length_left - qrs_left
        qrs_right_end = length_left + qrs_right
        if not (qrs_left_end > inc_max and qrs_right_end < len(template) - inc_max):
            subtraction[start:start + m] = template
            continue
        qrs = template[qrs_left_end:qrs_right_end + 1]
        error = np.zeros(2 * inc_max + 1)
        fitted = np.zeros((len(template), 2 * inc_max + 1))
        for inc in range(-inc_max, inc_max + 1):
            k = inc + inc_max
            target = len(qrs) + 2 * inc
            if target < 2:
                error[k] = np.inf
                continue
            qrs_mod = interpolate.PchipInterpolator(np.linspace(0, 1, len(qrs)), qrs)(np.linspace(0, 1, target))
            if inc > 0:
                left_part = template[inc:qrs_left_end]
                right_part = template[qrs_right_end + 1:-inc]
            else:
                left_part = np.concatenate((np.zeros(-inc), template[:qrs_left_end]))
                right_part = np.concatenate((template[qrs_right_end + 1:], np.zeros(-inc)))
            mod = np.concatenate((left_part, qrs_mod, right_part))
            if len(mod) > len(template):
                mod = mod[:len(template)]
            elif len(mod) < len(template):
                mod = np.pad(mod, (0, len(template) - len(mod)))
            corr = signal.correlate(segment - np.mean(segment), mod - np.mean(mod), mode="full")
            lag = np.arange(-len(mod) + 1, len(segment))[np.argmax(corr)]
            if lag > length_left or lag < -length_right:
                lag = 0
            if lag > 0:
                right_end = mod[-lag:].copy()
                mod[lag:] = mod[:-lag]
                mod[:lag] = right_end
            elif lag < 0:
                left_end = mod[:-lag].copy()
                mod[:lag] = mod[-lag:]
                mod[lag:] = left_end
            left_mod = len(left_part) + lag
            right_mod = len(right_part) - lag
            baseline = np.zeros(len(mod))
            if left_mod > 0 and right_mod > 0 and left_mod < len(mod) - right_mod:
                try:
                    a1 = np.vstack([np.ones(left_mod), mod[:left_mod]]).T
                    c1 = np.linalg.lstsq(a1, segment[:left_mod], rcond=None)[0]
                    middle = slice(left_mod, len(mod) - right_mod)
                    a2 = np.vstack([np.ones(middle.stop - middle.start), mod[middle]]).T
                    c2 = np.linalg.lstsq(a2, segment[middle], rcond=None)[0]
                    a3 = np.vstack([np.ones(right_mod), mod[-right_mod:]]).T
                    c3 = np.linalg.lstsq(a3, segment[-right_mod:], rcond=None)[0]
                    baseline[:left_mod], baseline[middle], baseline[-right_mod:] = c1[0], c2[0], c3[0]
                    mod = np.concatenate((c1[1] * mod[:left_mod], c2[1] * mod[middle], c3[1] * mod[-right_mod:]))
                except Exception:      # noqa: BLE001 - as the original: fall back to one gain for the whole beat
                    c = np.linalg.lstsq(np.vstack([np.ones(len(mod)), mod]).T, segment, rcond=None)[0]
                    mod, baseline = c[1] * mod, np.full(len(mod), c[0])
            else:
                c = np.linalg.lstsq(np.vstack([np.ones(len(mod)), mod]).T, segment, rcond=None)[0]
                mod, baseline = c[1] * mod, np.full(len(mod), c[0])
            fitted[:, k] = mod
            error[k] = np.sum((segment - mod - baseline) ** 2)
        subtraction[start:start + m] = fitted[:, int(np.argmin(error))]
    return sig - subtraction


# ----------------------------------------------------------------------------------- one grid

def _one_channel(args) -> np.ndarray:
    combed, beats, rate_hz = args
    peaks = refine_beats(combed, beats, rate_hz)
    return adaptive_template_subtraction(tapered_high_pass(combed, rate_hz), peaks, rate_hz)


def remove_heartbeat(grid: np.ndarray, rate_hz: float, beats: np.ndarray | None = None, jobs: int = 1) -> np.ndarray:
    """The chain of Gracia et al. on every channel of a grid (samples x channels, lost samples at zero).
    Channels without signal are returned as zeros. ``beats``: grid beats, found if not given.
    ``jobs``: channels processed in parallel (the result does not depend on it)."""
    out = np.zeros(grid.shape)
    live = np.flatnonzero(grid.std(axis=0) >= FLAT_UV)
    if not len(live):
        return out
    combed = np.zeros(grid.shape)
    for k in live:
        combed[:, k] = comb_filter(grid[:, k], rate_hz)
    if beats is None:
        beats = grid_beats(combed[:, live], rate_hz)
    tasks = [(combed[:, k], beats, rate_hz) for k in live]
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(jobs) as pool:
            results = list(pool.map(_one_channel, tasks))
    else:
        results = [_one_channel(t) for t in tasks]
    for k, y in zip(live, results):
        out[:, k] = y
    return out
