# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""E7 - Is the alpha peak found during pedalling the alpha rhythm of the participant?

Step E6 shows that the posterior spectrum of most trials has a peak between 8 and 12 Hz that noise
without any rhythm does not produce. A peak alone does not show where it comes from: a movement
artefact that repeats with every pedal turn would also put power at the harmonics of the cadence.
This step makes three checks.

1. Frequency. The individual alpha frequency of each participant is the centre of the alpha peak
   with the eyes closed at rest (E6). If the peak of the trials is the alpha rhythm, its frequency
   should be closer to that of the same participant than to that of the others. Trials of one
   participant are not independent, so the check is made on the median peak frequency of each
   participant (Spearman's correlation, n = participants) and with a permutation test that shuffles
   the individual alpha frequencies among participants (10,000 permutations): the statistic is the
   median absolute difference between the peak frequency of the trials and the individual alpha
   frequency, and the permutations also give the proportion of trials within 1 Hz expected by chance.
2. Cadence. The cadence of every trial is measured from the orientation quaternion of the inertial
   sensor of the probe on the thigh (M3, vastus lateralis), which turns once per pedal revolution: the
   quaternion component with the largest variance is resampled at 100 Hz and the frequency of the
   largest peak of its spectrum between 0.2 and 2.5 Hz is taken, after averaging the spectra of the
   pedalling blocks. A movement artefact repeated at every revolution would put the peak at a
   harmonic of the cadence. In passive trials the motor sets the same cadence for everybody, so such
   a peak would have the same frequency in all of them; its spread across participants is given. In
   active trials the cadence changes from trial to trial within each participant; a harmonic would
   move with it, by the peak frequency times the relative change of cadence. For every participant
   with at least two active trials with the alpha rhythm, the change of the peak frequency from the
   mean of the participant is compared with that expected for a harmonic (slope of observed on
   expected, 1 for a harmonic and 0 for a rhythm that does not depend on the cadence; 95% interval by
   bootstrap over participants).
3. Topography. The spectrum of every good channel is estimated and parameterised as in E6, and the
   power above the aperiodic component is averaged between 8 and 12 Hz (in dB). With the eyes
   closed at rest this is largest over the posterior positions (E3); the same is checked during
   pedalling, posterior positions (P3, Pz, POz and P4) against frontal ones (AF3 and AF4), in all
   trials, not only in those in which E6 found the alpha rhythm (which were selected on the
   posterior spectrum).

This step feeds the sentences on the origin of the alpha peak during the trials of "Technical
Validation, Electroencephalography".

Outputs (``results/eeg/``)
    alpha_origin.csv          one row per trial: whether E6 found the alpha rhythm, peak frequency, individual
                              alpha frequency, cadence, posterior and frontal alpha above 1/f.
    alpha_origin_channels.csv alpha above 1/f of every good channel in every trial (for a scalp map).
    alpha_origin_summary.txt  the three checks.

Usage, from the root of the repository (after step E6)::

    python -m technical_validation.eeg.e7_alpha_origin [--data DIR] [--out DIR] [--jobs N]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import signal, stats

from multimodal_cycling import dataset, eeg
from technical_validation.eeg import shared
from technical_validation.eeg.e6_alpha_trials import HIGH_PASS_HZ, SEGMENT_S

ALPHA_HZ = (8.0, 12.0)
THIGH_PROBE = "M3"
QUATERNION_SCALE = 16384.0           # unit quaternion = 16384 counts (MuoviPro manual)
IMU_RATE_HZ = 100.0                  # the quaternion is updated at 100 Hz (MuoviPro manual)
CADENCE_SEARCH_HZ = (0.2, 2.5)       # 12 to 150 rpm
CADENCE_FFT = 2 ** 15                # zero padding: 0.003 Hz between frequency bins
PERMUTATIONS = 10_000
BOOTSTRAP = 10_000
RANDOM_SEED = 20261116


def cadence_hz(recording: dataset.Recording) -> float:
    """Pedalling frequency (Hz) of a trial, from the quaternion of the probe on the thigh."""
    labels = tuple(f"{THIGH_PROBE}_IMU_{i}" for i in range(1, 5))
    with h5py.File(recording.path, "r") as nwb:
        columns, has_sample, _ = dataset.read_syncstation(nwb, labels, (THIGH_PROBE,))
        timestamps = dataset.read_timestamps(nwb, dataset.SYNCSTATION)
        epochs = dataset.read_epochs(nwb)
    if THIGH_PROBE not in has_sample or not has_sample[THIGH_PROBE].any():
        return np.nan
    rows = has_sample[THIGH_PROBE]
    q = np.column_stack([columns[label][rows] for label in labels]).astype(float) / QUATERNION_SCALE
    t = timestamps[rows]
    spectra = []
    for code, start, stop in epochs:
        if code not in shared.PEDALLING:
            continue
        inside = (t >= start + 2.0) & (t <= stop - 1.0)              # same part of the block as the EEG
        if inside.sum() < 10 * IMU_RATE_HZ:
            continue
        uniform = np.arange(t[inside][0], t[inside][-1], 1.0 / IMU_RATE_HZ)
        x = np.column_stack([np.interp(uniform, t[inside], q[inside, i]) for i in range(4)])
        x -= x.mean(axis=0)
        component = x[:, np.argmax(x.var(axis=0))]
        frequencies, spectrum = signal.periodogram(signal.detrend(component), IMU_RATE_HZ, window="hann", nfft=CADENCE_FFT)
        spectra.append(spectrum / spectrum.sum())
    if not spectra:
        return np.nan
    spectrum = np.mean(spectra, axis=0)
    search = (frequencies >= CADENCE_SEARCH_HZ[0]) & (frequencies <= CADENCE_SEARCH_HZ[1])
    return float(frequencies[search][np.argmax(spectrum[search])])


def alpha_above_aperiodic(frequencies: np.ndarray, spectrum: np.ndarray) -> float:
    """Mean power above the aperiodic component between 8 and 12 Hz (dB), from the parameterisation of E6."""
    model = eeg.spectral_model(frequencies, spectrum)
    band = (model.freqs >= ALPHA_HZ[0]) & (model.freqs <= ALPHA_HZ[1])
    return float(10 * np.mean(model.power_spectrum[band] - eeg.aperiodic_fit(model)[band]))


def measure(recording: dataset.Recording, bad: dict[str, set[str]]) -> tuple[dict, pd.DataFrame]:
    """Cadence and alpha topography of one trial."""
    x = shared.read(recording, bad)
    y = eeg.average_reference(eeg.high_pass(x.eeg, HIGH_PASS_HZ), x.good)
    spectra = []
    for code, start, stop in x.epochs:
        if code in shared.PEDALLING:
            frequencies, spectrum = eeg.power_spectrum(y[eeg.epoch_samples(x.timestamps, start, stop)], segment_s=SEGMENT_S)
            spectra.append(spectrum)
    spectrum = np.mean(spectra, axis=0)                                # frequencies x channels
    good = np.flatnonzero(x.good)
    per_channel = pd.DataFrame(dict(recording=recording.name, participant=recording.participant,
                                    channel=[x.labels[i] for i in good],
                                    alpha_above_1f_db=[alpha_above_aperiodic(frequencies, spectrum[:, i]) for i in good]))
    by_channel = per_channel.set_index("channel").alpha_above_1f_db
    posterior = [c for c in eeg.POSTERIOR if c in by_channel.index]
    frontal = [c for c in eeg.FRONTAL if c in by_channel.index]
    row = dict(recording=recording.name, cadence_hz=cadence_hz(recording),
               posterior_alpha_db=float(by_channel[posterior].mean()), frontal_alpha_db=float(by_channel[frontal].mean()),
               largest_alpha_channel=by_channel.idxmax(), largest_alpha_is_posterior=by_channel.idxmax() in eeg.POSTERIOR)
    return row, per_channel


def permutation_test(table: pd.DataFrame, rng: np.random.Generator) -> tuple[float, float, float]:
    """Median |peak - individual alpha frequency| against shuffling the individual frequencies among participants.

    Returns the p value (one-sided: as close or closer by chance) and, under the permutations, the median
    of the statistic and the mean proportion of trials within 1 Hz.
    """
    participants = np.array(sorted(table.participant.unique()))
    individual = table.groupby("participant").individual_alpha_hz.first().loc[participants].to_numpy()
    which = np.searchsorted(participants, table.participant.to_numpy())
    peak = table.peak_hz.to_numpy()
    observed = np.median(np.abs(peak - individual[which]))
    null, within = np.empty(PERMUTATIONS), np.empty(PERMUTATIONS)
    for i in range(PERMUTATIONS):
        difference = np.abs(peak - rng.permutation(individual)[which])
        null[i], within[i] = np.median(difference), np.mean(difference <= 1.0)
    return float((np.sum(null <= observed) + 1) / (PERMUTATIONS + 1)), float(np.median(null)), float(within.mean())


def harmonic_slope(active: pd.DataFrame, rng: np.random.Generator) -> tuple[float, float, float, pd.DataFrame]:
    """Within-participant change of the peak frequency against that expected for a cadence harmonic."""
    rows = []
    for participant, group in active.groupby("participant"):
        if len(group) < 2:
            continue
        mean_peak, mean_cadence = group.peak_hz.mean(), group.cadence_hz.mean()
        rows.append(pd.DataFrame(dict(participant=participant, observed_hz=group.peak_hz - mean_peak,
                                      expected_hz=mean_peak * (group.cadence_hz / mean_cadence - 1))))
    changes = pd.concat(rows, ignore_index=True)

    def slope(c: pd.DataFrame) -> float:
        return float(np.sum(c.observed_hz * c.expected_hz) / np.sum(c.expected_hz ** 2))

    groups = [g for _, g in changes.groupby("participant")]
    resampled = [slope(pd.concat([groups[j] for j in rng.integers(len(groups), size=len(groups))])) for _ in range(BOOTSTRAP)]
    low, high = np.percentile(resampled, [2.5, 97.5])
    return slope(changes), float(low), float(high), changes


def summarise(table: pd.DataFrame) -> str:
    rng = np.random.default_rng(RANDOM_SEED)
    present = table[table.above_noise]
    n, k = len(present), present.participant.nunique()
    by_participant = present.groupby("participant")[["peak_hz", "individual_alpha_hz"]].median()
    rho, p_rho = stats.spearmanr(by_participant.peak_hz, by_participant.individual_alpha_hz)
    p_perm, null_median, null_within = permutation_test(present, rng)
    difference = (present.peak_hz - present.individual_alpha_hz).abs()
    passive, active = present[present.task == "passive"], present[present.task == "active"]
    slope, low, high, changes = harmonic_slope(active, rng)
    cadence_change = active.groupby("participant").cadence_hz.transform(lambda c: (c / c.mean() - 1).abs())
    order = np.round(present.peak_hz / present.cadence_hz)
    rpm_passive = 60 * table[table.task == "passive"].cadence_hz
    rpm_active = 60 * table[table.task == "active"].cadence_hz
    lines = [f"{len(table)} trials; alpha rhythm (step E6) in {n}, from {k} participants", "",
             "1. Frequency (trials with the alpha rhythm)",
             f"   median peak frequency of each participant vs individual alpha frequency (eyes closed): "
             f"rho = {rho:.2f} (p = {p_rho:.2g}, n = {k})",
             f"   absolute difference: median {difference.median():.2f} Hz (range {difference.min():.2f} to {difference.max():.2f}); "
             f"within 1 Hz in {int((difference <= 1).sum())} of {n} ({100 * (difference <= 1).mean():.0f}%)",
             f"   shuffling the individual frequencies among participants ({PERMUTATIONS} permutations): median difference "
             f"{null_median:.2f} Hz, within 1 Hz {100 * null_within:.0f}% of trials; p = {p_perm:.2g}", "",
             "2. Cadence (inertial sensor of the thigh probe)",
             f"   cadence measured in {int(table.cadence_hz.notna().sum())} of {len(table)}: passive {rpm_passive.min():.1f} to "
             f"{rpm_passive.max():.1f} rpm, active median {rpm_active.median():.1f} rpm (range {rpm_active.min():.1f} to {rpm_active.max():.1f})",
             f"   passive trials (same cadence): peak frequency {passive.peak_hz.min():.1f} to {passive.peak_hz.max():.1f} Hz "
             f"across {passive.participant.nunique()} participants; difference between the two passive trials of a participant "
             f"median {passive.groupby('participant').peak_hz.agg(lambda x: x.max() - x.min()).median():.2f} Hz",
             f"   order of the cadence harmonic at the peak: {int(order.min())} to {int(order.max())}",
             f"   active trials, within participant ({changes.participant.nunique()} participants, {len(changes)} trials): "
             f"cadence change from the participant mean median {100 * cadence_change.median():.0f}%, "
             f"expected change of a harmonic median {changes.expected_hz.abs().median():.2f} Hz, observed median "
             f"{changes.observed_hz.abs().median():.2f} Hz; slope observed on expected {slope:.2f} (95% {low:.2f} to {high:.2f})", "",
             "3. Topography (alpha above the aperiodic component, 8-12 Hz)"]
    for name, group in (("all trials", table), ("trials with the alpha rhythm", present)):
        lines += [f"   {name} ({len(group)}): posterior median {group.posterior_alpha_db.median():.1f} dB, frontal median "
                  f"{group.frontal_alpha_db.median():.1f} dB; posterior larger in {int((group.posterior_alpha_db > group.frontal_alpha_db).sum())} "
                  f"of {len(group)}; largest at a posterior position in {int(group.largest_alpha_is_posterior.sum())} of {len(group)}"]
    other = table[~table.largest_alpha_is_posterior]
    lines += ["   largest elsewhere: " + ", ".join(f"{r.recording} {r.largest_alpha_channel}" for r in other.itertuples())]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=shared.DEFAULT_OUT, help="folder for the tables")
    parser.add_argument("--jobs", type=int, default=4, help="recordings processed in parallel")
    args = parser.parse_args(argv)

    peaks = pd.read_csv(args.out / "alpha_peak.csv")
    individual = (peaks[(peaks.task == "reference") & (peaks.condition == "eyes closed")]
                  .set_index("participant").peak_hz.rename("individual_alpha_hz"))
    trials = peaks[peaks.task != "reference"][["participant", "task", "run", "recording", "above_noise", "peak_hz"]]
    trials = trials.join(individual, on="participant")

    bad = shared.load_bad_channels(args.out)
    recordings = [r for r in dataset.recordings(args.data, tasks=("passive", "active")) if r.name in set(trials.recording)]
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(partial(measure, bad=bad), recordings))
    table = trials.merge(pd.DataFrame([r[0] for r in results]), on="recording")

    table.round(4).to_csv(args.out / "alpha_origin.csv", index=False)
    pd.concat([r[1] for r in results], ignore_index=True).round(4).to_csv(args.out / "alpha_origin_channels.csv", index=False)
    summary = summarise(table)
    (args.out / "alpha_origin_summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
