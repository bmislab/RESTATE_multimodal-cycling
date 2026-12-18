# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Synchronisation pulses, as each device recorded them.

Two independent pulse trains are present in every recording:

SyncMini train
    A trigger generator (SyncMini) emits a pulse of about 20 ms every 3 to 5 s. Each pulse reaches

    * the SyncStation by cable, as a 0/5 V level on its auxiliary input (channel ``AUX``);
    * the LiveAmp by cable, on its trigger input (channel ``Trigger``: 255 on the sample of the
      rising edge, 127 on the sample of the falling edge, -1 otherwise);
    * the MUOVI probes by radio, in their trigger word;
    * the computer, as one marker of the ``SyncMini-OTB-Trigger`` stream.

SyncStation train
    The SyncStation emits its own pulses, every 3 to 5 s, which reach the probes by radio. They
    are stored in the trigger word of the SyncStation and of each probe.

Trigger word
    ``SS_ACC1_TRIG_TRCODE_BUF`` and ``<probe>_ACC1_TRIG_TRCODE_BUF`` hold a 16-bit word per sample:
    bit 15 is the trigger bit, bits 14-8 a 7-bit pulse code (1 to 127, incremented at every pulse of
    a train) and bits 7-0 a buffer level. In a probe the trigger bit rises on the sample of the
    pulse and the code follows about 8 ms later; the code identifies the pulse and the bit gives
    its time.
"""
from __future__ import annotations

import numpy as np

TTL_THRESHOLD_V = 2.5           # half of the 0/5 V swing of the TTL pulse on the SyncStation input
LIVEAMP_PULSE_ONSET = 255       # value of the LiveAmp ``Trigger`` channel on the rising edge of a pulse
LIVEAMP_PULSE_OFFSET = 127      # value on the falling edge


def ttl_onsets(level: np.ndarray, threshold: float = TTL_THRESHOLD_V) -> np.ndarray:
    """Indices of the samples at which an analogue TTL level rises above ``threshold``."""
    level = np.asarray(level)
    return np.flatnonzero((level[:-1] <= threshold) & (level[1:] > threshold)) + 1


def ttl_offsets(level: np.ndarray, threshold: float = TTL_THRESHOLD_V) -> np.ndarray:
    """Indices of the samples at which an analogue TTL level falls to ``threshold`` or below."""
    level = np.asarray(level)
    return np.flatnonzero((level[:-1] > threshold) & (level[1:] <= threshold)) + 1


def liveamp_pulse_onsets(trigger: np.ndarray) -> np.ndarray:
    """Indices of the LiveAmp samples that carry the rising edge of a pulse."""
    return np.flatnonzero(np.asarray(trigger) == LIVEAMP_PULSE_ONSET)


def split_trigger_word(word: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split the trigger word of the SyncStation or of a probe.

    Returns
    -------
    trigger_bit : 0 or 1 per sample (bit 15).
    code : pulse code per sample, 0 when no code is present (bits 14-8).
    """
    bits = np.asarray(word).astype(np.int64) & 0xFFFF
    return bits >> 15, (bits >> 8) & 0x7F


def bit_onsets(trigger_bit: np.ndarray) -> np.ndarray:
    """Indices of the samples at which the trigger bit goes from 0 to 1."""
    previous = np.concatenate(([0], trigger_bit[:-1]))
    return np.flatnonzero((trigger_bit == 1) & (previous == 0))


def code_onsets(code: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start of every pulse code.

    A code is held for several samples, so only the first sample of each run counts.

    Returns
    -------
    index : index of the first sample of each code.
    value : the code that starts there.
    """
    previous = np.concatenate(([0], code[:-1]))
    index = np.flatnonzero((code != 0) & (code != previous))
    return index, code[index]


def match_by_code(times: np.ndarray, codes: np.ndarray, reference_times: np.ndarray,
                  reference_codes: np.ndarray, window: float, tolerance: float) -> np.ndarray:
    """Pair the pulses that a receiver recorded with the pulses that the emitter sent.

    A probe receives two trains whose codes share the range 1-127, so an equal code alone does not
    tell which train a pulse belongs to. The pulses of the emitter, however, all reach the
    receiver with nearly the same delay, while chance matches with the other train fall anywhere.
    The pairing therefore has two steps:

    1. candidates: every received pulse with every emitted pulse of the same code within
       ``window``;
    2. consensus: the delay shared by most candidates is located (the interval of width
       ``2 * tolerance`` that holds the most candidates), and the candidates within ``tolerance``
       of the median delay of that interval are kept.

    Times can be in any unit (samples, seconds) as long as all arguments share it. They must be
    on a clock that does not jump, i.e. derived from sample counters rather than from row
    numbers or arrival times.

    Parameters
    ----------
    times, codes : time and code of each pulse in the receiver.
    reference_times, reference_codes : time and code of each pulse in the emitter.
    window : largest delay, in either direction, at which a pair is considered.
    tolerance : largest distance from the consensus delay at which a pair is accepted. It has to
        cover the change of the delay along the recording (clock drift between the two devices).

    Returns
    -------
    ``(n, 2)`` integer array of ``(index in the receiver, index in the emitter)``, each pulse used
    at most once. Empty if there are no candidates.
    """
    by_code: dict[int, list[int]] = {}
    for j, code in enumerate(reference_codes):
        by_code.setdefault(int(code), []).append(j)
    candidates = [(i, j, float(times[i] - reference_times[j]))
                  for i, code in enumerate(codes) for j in by_code.get(int(code), ())
                  if abs(times[i] - reference_times[j]) <= window]
    if not candidates:
        return np.zeros((0, 2), np.int64)

    delays = np.array([delay for _, _, delay in candidates])
    ordered = np.sort(delays)
    in_interval = np.searchsorted(ordered, ordered + 2 * tolerance, side="right") - np.arange(len(ordered))
    start = int(np.argmax(in_interval))
    consensus = np.median(ordered[start:start + in_interval[start]])

    pairs, used_received, used_emitted = [], set(), set()
    for (i, j, delay) in candidates:
        if abs(delay - consensus) <= tolerance and i not in used_received and j not in used_emitted:
            pairs.append((i, j))
            used_received.add(i)
            used_emitted.add(j)
    return np.array(pairs, np.int64).reshape(-1, 2)


def steepest_falls(signal: np.ndarray, times: np.ndarray, references: np.ndarray, window: float) -> np.ndarray:
    """Locate, after each reference time, the steepest fall of a signal.

    Used for the light flash of the SyncMini in the photoplethysmogram of the Shimmer, which has no
    electrical trigger input: in the synchronisation recordings the optical probe faces the light
    of the SyncMini, and each flash produces a sharp fall of the signal.

    Parameters
    ----------
    signal, times : samples of the signal and their time.
    references : approximate time of each event, on the clock of ``times``.
    window : the fall is searched from each reference to ``window`` after it.

    Returns
    -------
    For each reference, the index of the sample that completes the largest drop between two
    consecutive samples of the window, or -1 if the window holds fewer than two samples.
    """
    signal = np.asarray(signal, float)
    first = np.searchsorted(times, references, side="left")
    last = np.searchsorted(times, np.asarray(references) + window, side="right")
    found = np.full(len(first), -1, np.int64)
    for k, (a, b) in enumerate(zip(first, last)):
        if b - a >= 2:
            found[k] = a + int(np.argmin(np.diff(signal[a:b]))) + 1
    return found
