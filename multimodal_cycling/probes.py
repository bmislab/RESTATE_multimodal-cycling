# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Pulses of the two trigger trains in the MUOVI probes and in the SyncStation.

Each probe has its own clock and starts on its own: the sample counter of a probe orders its
samples, but it does not tell when the probe started with respect to the SyncStation or to the
other probes. The link is given by the trigger pulses that the probe receives by radio, which are
stored within its samples (see ``pulses`` for the two trains and the trigger word).

A pulse is defined in a probe by a code, which tells which pulse of a train it is, and by the
rising edge of the trigger bit that precedes the code, which gives its time. On the SyncStation
side, each train has a record made on the SyncStation clock:

* SyncStation train: the trigger word of the SyncStation itself;
* SyncMini train: the TTL level on the auxiliary input, with the code of each pulse taken from the
  marker that the SyncMini sent to the computer.

All times in this module are in samples of the SyncStation counter (2000 Hz), and positions in
samples of the probe counted from its first received sample.

Counter steps. When a probe loses samples its counter jumps over them, so the samples after the gap
keep their place on the line. In two of the 379 recording-probe pairs of the dataset, however, the
pulses after a gap arrived about 12 samples (6 ms) later than the line predicted, and stayed there:
more time passed than the counter counted. ``fit_probe_line`` looks for such a step at every gap of
the counter that has enough pulses on both sides and, where it finds one, adds the uncounted samples
to the positions after it (``ProbeLine``). A probe without a step gets the same line as before.

Where the uncounted samples went is known only to within the pulses: in one of the two pairs a pulse
of the other train that arrived after the gap still agreed with the line without the step, so the
time was lost after the gap, where the counter does not jump. The step is therefore placed with the
pulses of both trains (``place_steps``): midway between the last pulse that agrees with the line
without the step and the first that agrees with the line with it. The samples between those two
pulses (``CounterStep.first`` and ``CounterStep.last``) may be off by up to the size of the step.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import alignment, counters, dataset, pulses

BIT_BEFORE_CODE_S = 0.020   # the code follows the trigger bit by about 8 ms; the bit is searched up to 20 ms before
MATCH_WINDOW_S = 3.0        # a probe pulse is compared with the pulses of a train with the same code within +-3 s
MATCH_TOLERANCE_S = 0.020   # accepted spread of the delay within a recording (probe clock drift: ~10 ms in 6 min)
STEP_THRESHOLD_S = 0.002    # a step at a gap is corrected above 2 ms (largest step without correction in the dataset: 0.60 ms)
STEP_SEARCH = 2             # margin, in samples, of the search for the uncounted samples
MAX_STEPS = 3               # steps corrected per probe at most (the dataset has at most one)


@dataclass(frozen=True)
class CounterStep:
    """Samples that passed in a probe and that its counter did not count.

    position  probe position (as given by the counter) from which the uncounted samples are added.
    samples   uncounted samples, added to that position and to every later one.
    lost      samples that the counter does count as lost between ``first`` and ``last`` (or at the gap
              where the step was found, before ``place_steps``).
    first, last  probe positions of the last pulse that agrees with the line without the step and of the
              first that agrees with it (``place_steps``); ``position`` is midway between them, and the
              samples between them may be off by up to ``samples``. ``None`` before ``place_steps``.
    """

    position: int
    samples: int
    lost: int
    first: int | None = None
    last: int | None = None


@dataclass(frozen=True)
class ProbeLine(alignment.Line):
    """Line from the position of a probe sample to SyncStation samples, with the counter steps.

    ``slope`` and ``intercept`` apply to the corrected position (``corrected``). Calling the line on
    positions given by the counter applies the steps first, so it can be used as a plain line.
    """

    steps: tuple[CounterStep, ...] = ()

    def corrected(self, position: np.ndarray | float) -> np.ndarray | float:
        """Position plus the uncounted samples of every step at or before it."""
        position = np.asarray(position)
        shift = np.zeros(position.shape, np.int64)
        for step in self.steps:
            shift += np.where(position >= step.position, step.samples, 0)
        return position + shift

    def __call__(self, position: np.ndarray | float) -> np.ndarray | float:
        return alignment.Line.__call__(self, self.corrected(position))


@dataclass(frozen=True)
class Train:
    """The pulses of one trigger train, on the SyncStation clock."""

    name: str
    time: np.ndarray      # SyncStation samples
    code: np.ndarray


@dataclass(frozen=True)
class ProbePulses:
    """The trigger pulses that one probe received.

    position        probe sample of the rising edge of the trigger bit of each pulse.
    code            code of each pulse.
    arrival_time    SyncStation sample of the row in which the first sample of the probe arrived.
                    ``arrival_time + position`` is the time of a probe sample if the probe had
                    started at that row and ran at the rate of the SyncStation: a first guess,
                    good to about one second, used only to pair pulses.
    codes_without_bit  codes with no rising edge of the trigger bit before them, which are left out.
    gap_position    position of the first sample after each jump of the counter.
    gap_lost        samples that the counter skipped in each of those jumps.
    """

    position: np.ndarray
    code: np.ndarray
    arrival_time: float
    codes_without_bit: int
    gap_position: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    gap_lost: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))

    def __len__(self) -> int:
        return len(self.position)


def syncstation_train(trigger_word: np.ndarray, time: np.ndarray) -> Train:
    """Pulses of the SyncStation train, from the trigger word of the SyncStation.

    In the SyncStation the trigger bit and the code start on the same sample.
    """
    _, code = pulses.split_trigger_word(trigger_word)
    index, value = pulses.code_onsets(code)
    return Train("syncstation", time[index].astype(float), value)


def syncmini_train(aux: np.ndarray, time: np.ndarray, syncstation_lsl: np.ndarray,
                   marker_lsl: np.ndarray, marker_code: np.ndarray) -> Train:
    """Pulses of the SyncMini train, from the TTL level on the auxiliary input of the SyncStation.

    The TTL level carries no code. Each rising edge takes the code of the SyncMini marker of the
    same pulse, found by coarse time (``alignment.pair_by_time`` on the Lab Streaming Layer time
    stamps). Edges without a marker are left out, because a pulse without code cannot be told
    apart in a probe.
    """
    onsets = pulses.ttl_onsets(aux)
    pairs = alignment.pair_by_time(syncstation_lsl[onsets], marker_lsl)
    return Train("syncmini", time[onsets[pairs[:, 0]]].astype(float), np.asarray(marker_code)[pairs[:, 1]].astype(np.int64))


def probe_pulses(trigger_word: np.ndarray, counter: np.ndarray, rows: np.ndarray, time: np.ndarray) -> ProbePulses:
    """Find the trigger pulses in the samples of one probe.

    Parameters
    ----------
    trigger_word, counter : columns of the probe, for all rows of the stream.
    rows : indices of the rows that hold a sample of the probe (``dataset.read_syncstation``).
    time : SyncStation counter of every row, unwrapped (``counters.unwrap_counter_by_row``).

    Raises ``counters.CounterError`` if the counter of the probe does not advance.
    """
    position = counters.sample_positions(counter[rows])
    trigger_bit, code = pulses.split_trigger_word(trigger_word[rows])
    bit_position = position[pulses.bit_onsets(trigger_bit)]
    code_index, code_value = pulses.code_onsets(code)
    code_position = position[code_index]

    # Rising edge of the trigger bit that precedes each code, at most BIT_BEFORE_CODE_S before it.
    last = np.searchsorted(bit_position, code_position, side="right") - 1
    candidate = bit_position[np.clip(last, 0, None)] if bit_position.size else np.zeros(code_position.size, np.int64)
    has_bit = (last >= 0) & (code_position - candidate <= BIT_BEFORE_CODE_S * dataset.SYNCSTATION_RATE_HZ)
    jump = np.diff(position)
    gap = np.flatnonzero(jump > 1)
    return ProbePulses(position=candidate[has_bit], code=code_value[has_bit], arrival_time=float(time[rows[0]]),
                       codes_without_bit=int((~has_bit).sum()),
                       gap_position=position[gap + 1].astype(np.int64), gap_lost=(jump[gap] - 1).astype(np.int64))


def shared_pulses(probe: ProbePulses, train: Train, line: alignment.Line | None = None) -> np.ndarray:
    """Pair the pulses of a probe with the pulses of a train (``pulses.match_by_code``).

    The time of the probe pulses is taken from ``line`` if the probe is already aligned, and from
    its arrival time otherwise.

    Returns an ``(n, 2)`` array of ``(index in the probe, index in the train)``, sorted by time.
    """
    probe_time = line(probe.position) if line is not None else probe.arrival_time + probe.position
    pairs = pulses.match_by_code(probe_time, probe.code, train.time, train.code,
                                 MATCH_WINDOW_S * dataset.SYNCSTATION_RATE_HZ,
                                 MATCH_TOLERANCE_S * dataset.SYNCSTATION_RATE_HZ)
    return pairs[np.argsort(pairs[:, 0])]


def _fit(x: np.ndarray, y: np.ndarray, steps: list[CounterStep]) -> ProbeLine:
    corrected = ProbeLine(0.0, 0.0, tuple(steps)).corrected(x).astype(float)
    line = alignment.fit_line(corrected, y)
    return ProbeLine(line.slope, line.intercept, tuple(steps))


def find_counter_steps(x: np.ndarray, y: np.ndarray, gap_position: np.ndarray,
                       gap_lost: np.ndarray) -> ProbeLine:
    """Fit the line of a probe on its pulses and correct the steps at the gaps of its counter.

    Parameters
    ----------
    x : position of the pulses in the probe (counter).
    y : time of the same pulses on the SyncStation clock.
    gap_position, gap_lost : the gaps of the counter (``ProbePulses``).

    At every gap with at least ``alignment.MIN_PULSES`` pulses on each side, the step is the median
    residual of the pulses after it minus that of the pulses before it; medians, so that a single
    late pulse does not count as a step. The largest step is corrected if it exceeds
    ``STEP_THRESHOLD_S``: the uncounted samples are the whole number that leaves the smallest residuals
    when the line is fitted again. The line fitted before the correction partly follows the step, so
    the step measured on it falls short; the search goes from that step to twice it, with a margin of
    ``STEP_SEARCH`` samples. Gaps between the same two
    pulses cannot be told apart by the pulses; the step is then put at the gap with most lost
    samples. The search is repeated, up to ``MAX_STEPS`` times, until no step remains.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    order = np.argsort(x)
    x, y = x[order], y[order]
    steps: list[CounterStep] = []
    line = _fit(x, y, steps)
    threshold = STEP_THRESHOLD_S * dataset.SYNCSTATION_RATE_HZ
    for _ in range(MAX_STEPS):
        residual = y - line(x)
        before = np.searchsorted(x, gap_position, side="left")       # pulses before each gap
        best = None
        for gap in np.flatnonzero((before >= alignment.MIN_PULSES) & (x.size - before >= alignment.MIN_PULSES)):
            if any(step.position == gap_position[gap] for step in steps):
                continue
            size = float(np.median(residual[before[gap]:]) - np.median(residual[:before[gap]]))
            key = (round(abs(size), 6), int(gap_lost[gap]))           # equal steps: the gap with most lost samples
            if best is None or key > best[0]:
                best = (key, gap, size)
        if best is None or abs(best[2]) <= threshold:
            break
        _, gap, size = best
        candidates = []
        low, high = sorted((int(round(size)), 2 * int(round(size))))
        for samples in range(low - STEP_SEARCH, high + STEP_SEARCH + 1):
            if samples == 0:
                continue
            trial = steps + [CounterStep(int(gap_position[gap]), samples, int(gap_lost[gap]))]
            fitted = _fit(x, y, trial)
            candidates.append((float(np.sqrt(np.mean(np.square(y - fitted(x))))), samples, trial, fitted))
        _, _, steps, line = min(candidates, key=lambda c: c[0])
    return line


def place_steps(line: ProbeLine, x_fit: np.ndarray, y_fit: np.ndarray, x_all: np.ndarray, y_all: np.ndarray,
                gap_position: np.ndarray, gap_lost: np.ndarray) -> ProbeLine:
    """Place each step of a line midway between the pulses that bracket it, with the pulses of both trains.

    Parameters
    ----------
    line : the line with its steps (``find_counter_steps``), fitted on ``x_fit``, ``y_fit``.
    x_fit, y_fit : position and SyncStation time of the pulses of the train used for the fit.
    x_all, y_all : the same for the pulses of both trains.
    gap_position, gap_lost : the gaps of the counter (``ProbePulses``).

    For each step, every pulse is compared with the line without that step and with it; the pulses are
    split, in order of position, where the fewest of them disagree with their side (a late pulse does
    not move the split). The step goes midway between the last pulse of the first side and the first
    of the second, and the line is fitted again on ``x_fit``, ``y_fit`` with the step there. A pulse
    of the other train can thus decide where a step goes, but it takes no part in the fit.
    """
    if not line.steps:
        return line
    x_all, y_all = np.asarray(x_all, float), np.asarray(y_all, float)
    order = np.argsort(x_all)
    x_all, y_all = x_all[order], y_all[order]
    steps = list(line.steps)
    for k, step in enumerate(steps):
        others = steps[:k] + steps[k + 1:]
        without = ProbeLine(line.slope, line.intercept, tuple(others))
        with_step = ProbeLine(line.slope, line.intercept, tuple(others + [step]))
        # for a step at the first pulse after ``position``, both lines differ only after it
        before_side = np.abs(y_all - without(x_all)) <= np.abs(y_all - with_step(x_all))
        # split index s: pulses [0, s) on the side without the step, [s, n) with it
        disagree = [int((~before_side[:s]).sum() + before_side[s:].sum()) for s in range(1, len(x_all))]
        if not disagree:
            continue
        split = 1 + int(np.argmin(disagree))
        first, last = int(x_all[split - 1]), int(x_all[split])
        inside = (gap_position > first) & (gap_position <= last)
        steps[k] = CounterStep((first + last) // 2, step.samples, int(np.asarray(gap_lost)[inside].sum()), first, last)
    return _fit(np.asarray(x_fit, float), np.asarray(y_fit, float), steps)


def fit_probe_line(probe: ProbePulses, trains: dict[str, Train]) -> tuple[ProbeLine | None, str, dict[str, np.ndarray]]:
    """Fit the line that converts the sample position of a probe to SyncStation samples.

    The line is fitted (``alignment.fit_line``) on the pulses of the SyncStation train. If the probe
    received fewer than ``alignment.MIN_PULSES`` pulses of that train, the SyncMini train is used
    instead. Steps at the gaps of the counter are corrected (``find_counter_steps``) and placed with the
    pulses of both trains (``place_steps``).

    Parameters
    ----------
    probe : pulses of the probe (``probe_pulses``).
    trains : ``{"syncstation": Train, "syncmini": Train}``.

    Returns
    -------
    line : the line, or ``None`` if neither train has enough pulses.
    train : name of the train used for the fit (``""`` if none).
    pairs : per train, the pulses shared with the probe (``shared_pulses``), paired before any
        alignment.
    """
    pairs = {name: shared_pulses(probe, train) for name, train in trains.items()}
    usable = [name for name in ("syncstation", "syncmini") if len(pairs[name]) >= alignment.MIN_PULSES]
    if not usable:
        return None, "", pairs
    used = usable[0]
    x_fit, y_fit = probe.position[pairs[used][:, 0]], trains[used].time[pairs[used][:, 1]]
    line = find_counter_steps(x_fit, y_fit, probe.gap_position, probe.gap_lost)
    if line.steps:
        x_all = np.concatenate([probe.position[pairs[name][:, 0]] for name in trains])
        y_all = np.concatenate([trains[name].time[pairs[name][:, 1]] for name in trains])
        line = place_steps(line, x_fit, y_fit, x_all, y_all, probe.gap_position, probe.gap_lost)
    return line, used, pairs


@dataclass(frozen=True)
class RecordingPulses:
    """Everything that the SyncStation stream of one recording holds about the two trains.

    syncstation, syncmini  the two trains on the SyncStation clock.
    ttl_pulses             rising edges of the SyncMini TTL, with or without a marker.
    trigger_bits           per probe, rising edges of its trigger bit.
    probes                 per probe with data, its pulses. A probe whose counter cannot be read
                           is in ``errors`` instead, with the reason.
    """

    syncstation: Train
    syncmini: Train
    ttl_pulses: int
    trigger_bits: dict[str, int]
    probes: dict[str, ProbePulses]
    errors: dict[str, str]


def read_pulses(nwb) -> RecordingPulses:
    """Read the pulses of the two trains and of every probe from an open NWB file."""
    channels = ("AUX", "SS_ACC1_TRIG_TRCODE_BUF", "SS_ACC2_COUNTER") + tuple(
        f"{probe}_{name}" for probe in dataset.PROBES for name in ("ACC1_TRIG_TRCODE_BUF", "ACC2_COUNTER"))
    columns, has_sample, has_own_sample = dataset.read_syncstation(nwb, channels, dataset.PROBES)
    marker_code = nwb[f"acquisition/{dataset.SYNCMINI}/data"][()].ravel()
    marker_lsl = dataset.read_timestamps(nwb, dataset.SYNCMINI)

    # The trains are read on the rows that hold a sample of the SyncStation itself. The probes only need
    # the SyncStation time of the row in which their first sample arrived, whatever that row holds.
    time = counters.unwrap_counter_by_row(columns["SS_ACC2_COUNTER"], has_own_sample)
    own = np.flatnonzero(has_own_sample)
    aux, own_time = columns["AUX"][own], time[own]
    syncstation_lsl = dataset.read_timestamps(nwb, dataset.SYNCSTATION)[own]
    found, errors, trigger_bits = {}, {}, {}
    for probe, present in has_sample.items():
        rows = np.flatnonzero(present)
        if rows.size == 0:
            continue
        word = columns[f"{probe}_ACC1_TRIG_TRCODE_BUF"]
        trigger_bits[probe] = int(pulses.bit_onsets(pulses.split_trigger_word(word[rows])[0]).size)
        try:
            found[probe] = probe_pulses(word, columns[f"{probe}_ACC2_COUNTER"], rows, time)
        except counters.CounterError as error:
            errors[probe] = str(error)
    return RecordingPulses(
        syncstation=syncstation_train(columns["SS_ACC1_TRIG_TRCODE_BUF"][own], own_time),
        syncmini=syncmini_train(aux, own_time, syncstation_lsl, marker_lsl, marker_code),
        ttl_pulses=int(pulses.ttl_onsets(aux).size),
        trigger_bits=trigger_bits, probes=found, errors=errors)
