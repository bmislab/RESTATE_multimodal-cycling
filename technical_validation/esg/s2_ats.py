# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""S2 - Does the removal of the heartbeat work, and what do the two spinal grids share after it?

The heartbeat is removed from the grids over the spine with the processing chain of Gracia et al.
(2026) (``multimodal_cycling.ats``: comb filter, 20 Hz high-pass and adaptive template subtraction,
ATS). Their technical validation is repeated here with their measures:

1. kurtosis ratio (KR2) of each electrode before and after the ATS, as an index of cardiac
   contamination (Thongpanja et al., 2016): (q97.5 - q2.5) / (q75 - q25) - 2.91, with the quantiles
   taken as in the code of Gracia et al. "Before" is the signal after the comb filter and the 20 Hz
   high-pass, so that the ATS is the only difference;
2. beat-locked average (250 ms on each side of the beats of the grid) before and after the ATS,
   peak to peak, and the root mean square of the signal after the ATS;
3. coherence between the cervical and the lumbar grid (multiple coherence of all the cervical
   electrodes with each lumbar electrode, averaged over the lumbar electrodes, as ``mscohere`` with
   the option 'mimo' in the code of Gracia et al.: Hamming windows of 1 s with 75 % overlap), for the
   raw signals, the signals before the ATS and after it. The two grids are on different probes, each
   with its own clock, so they are paired on the common clock of the synchronised series; windows
   with a lost sample in either grid are left out.

4. the quality metrics of Table 2 of Gracia et al., computed on the signals after the ATS as in their code
   (``compute_noisy_outliers`` and ``compute_metric_table``): in segments of 0.5 s, samples whose robust z
   score within their electrode and segment exceeds a threshold are outliers (set aside); an electrode is
   noisy when the robust z score of its mean range (half the peak-to-peak value of the segments) across the
   electrodes of the grid exceeds 3; the mean range is then taken over segments of 1 s of the remaining
   signal. Their published data were processed with an outlier threshold of 2.5 and their text gives 3: both
   are computed. Unlike their recordings, ours contain seconds saturated or flat (quality marks of the
   electrode grids, ``technical_validation/emg/q1_channel_quality.py``), which are set aside first.

Electrodes without signal are left out, and so is the second of each sample that a probe did not
deliver. The atypical-amplitude mark is not applied.

Outputs (``results/esg/``)
    ats.csv                one row per recording and spinal grid.
    ats_coherence.csv      coherence spectra, one row per recording and frequency (1 Hz bins).
    ats_summary.txt        the summary printed at the end.

Usage, from the root of the repository::

    python -m technical_validation.esg.s2_ats [--data DIR] [--out DIR] [--jobs N] [--channel-jobs N]

The ATS takes a few minutes per grid and recording.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from multimodal_cycling import ats, counters, dataset, synchronised

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results" / "esg"

TASKS = ("reference", "passive", "active")
SPINAL_GRIDS = {"M1": "cervical", "M2": "lumbar"}
RATE = dataset.SYNCSTATION_RATE_HZ
HALF_WIDTH_S = 0.25
MIN_BEATS = 2        # a grid with fewer beats gives no heart rate in S1 and is left out here
COHERENCE_MAX_HZ = 500
BANDS_HZ = {"20-45": (20, 45), "55-450": (55, 450)}     # the second without the multiples of 50 Hz (+-2 Hz)
GRACIA_SEGMENT_S = 0.5
GRACIA_OUTLIER_Z = (2.5, 3.0)
GRACIA_NOISY_Z = 3.0
Q1_INTERVALS = Path(__file__).resolve().parents[2] / "results" / "emg" / "channel_quality_intervals.csv"


def _mad(x: np.ndarray, axis: int) -> np.ndarray:
    """MATLAB mad(x, 1, dim): median of |x - median|, ignoring NaN."""
    med = np.nanmedian(x, axis=axis, keepdims=True)
    return np.nanmedian(np.abs(x - med), axis=axis, keepdims=True)


def gracia_metrics(signals: np.ndarray, outlier_z: float) -> dict:
    """Table 2 of Gracia et al. on electrodes x samples (NaN = set aside), as compute_noisy_outliers + compute_metric_table."""
    n_el, n = signals.shape
    length = int(round(GRACIA_SEGMENT_S * RATE))
    n_seg = n // length
    seg = signals[:, :n_seg * length].reshape(n_el, n_seg, length).transpose(0, 2, 1).copy()   # electrode, time, segment
    with np.errstate(all="ignore"):
        z = (seg - np.nanmedian(seg, axis=1, keepdims=True)) / (1.4826 * _mad(seg, 1))
    outlier = np.abs(z) > outlier_z
    outlier_values = seg[outlier]
    seg[outlier] = np.nan
    with np.errstate(all="ignore"):
        mean_range = np.nanmean(np.nanmax(seg, axis=1) - np.nanmin(seg, axis=1), axis=1) / 2
        z_el = (mean_range - np.nanmedian(mean_range)) / (1.4826 * _mad(mean_range, 0).ravel())
    noisy = np.abs(z_el) > GRACIA_NOISY_Z
    seg[noisy] = np.nan
    kept = seg.transpose(0, 2, 1).reshape(n_el, -1)
    per_second = int(RATE)
    n_sec = kept.shape[1] // per_second
    sec = kept[:, :n_sec * per_second].reshape(n_el, n_sec, per_second)
    with np.errstate(all="ignore"):
        range_uv = np.nanmean(np.nanmean(np.nanmax(sec, axis=2) - np.nanmin(sec, axis=2), axis=1) / 2)
    available = np.isfinite(signals[:, :n_seg * length]).sum()
    return dict(range_uv=float(range_uv), noisy_pct=float(100 * noisy.mean()),
                outlier_pct=float(100 * outlier.sum() / available) if available else np.nan,
                outlier_amplitude_uv=float(np.nanmean(np.abs(outlier_values))) if outlier.any() else np.nan)


def set_aside_marked_seconds(signals: np.ndarray, labels: list[str], recording: str, probe: str) -> np.ndarray:
    """NaN in the seconds marked saturated or flat by Q1 (signals: samples x electrodes, labels of those electrodes)."""
    q1 = pd.read_csv(Q1_INTERVALS, keep_default_na=False)
    q1 = q1[(q1.recording == recording) & (q1.probe == probe)]
    out = signals.copy()
    column = {label: k for k, label in enumerate(labels)}
    for r in q1.itertuples():
        for label in r.channels.split(","):
            if label in column:
                out[int(r.start_sample):int(r.stop_sample), column[label]] = np.nan
    return out


def kr2(values: np.ndarray) -> float:
    """Kurtosis ratio KR2, with the quantiles of the code of Gracia et al. (empirical distribution)."""
    y = np.sort(np.asarray(values, float)[np.isfinite(values)])
    cumulative = np.arange(1, len(y) + 1) / len(y)

    def quantile(p: float) -> float:
        below = np.flatnonzero(cumulative <= p)
        above = np.flatnonzero(cumulative >= p)[0]
        below = below[-1] if len(below) else 0
        return float(y[min(below, above):max(below, above) + 1].mean())

    return (quantile(0.975) - quantile(0.025)) / (quantile(0.75) - quantile(0.25)) - 2.91


def beat_average_peak_to_peak(traces: np.ndarray, beats: np.ndarray) -> np.ndarray:
    """Peak-to-peak amplitude of the average of each channel around the beats."""
    half = int(HALF_WIDTH_S * RATE)
    inside = beats[(beats > half) & (beats < len(traces) - half)]
    average = np.mean([traces[k - half:k + half] for k in inside], axis=0)
    return average.max(axis=0) - average.min(axis=0)


def mimo_coherence(x: np.ndarray, y: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """Multiple coherence of the inputs x (samples x p) with each output y (samples x q), averaged over the outputs.

    C_j(f) = Sxy_j^H Sxx^-1 Sxy_j / Syy_j, Hamming windows of RATE samples with 75 % overlap; only the
    windows in which every sample is ``usable`` are averaged.
    """
    n_fft, step = int(RATE), int(RATE) // 4
    window = np.hamming(n_fft)
    n_bins = COHERENCE_MAX_HZ + 1
    starts = np.arange(0, len(x) - n_fft + 1, step)
    bad = np.concatenate([[0], np.cumsum(~usable)])
    starts = starts[bad[starts + n_fft] - bad[starts] == 0]
    p, q = x.shape[1], y.shape[1]
    sxx = np.zeros((n_bins, p, p), complex)
    sxy = np.zeros((n_bins, p, q), complex)
    syy = np.zeros((n_bins, q))
    for k in range(0, len(starts), 64):
        index = starts[k:k + 64, None] + np.arange(n_fft)[None, :]
        fx = np.fft.rfft(x[index] * window[None, :, None], axis=1)[:, :n_bins]
        fy = np.fft.rfft(y[index] * window[None, :, None], axis=1)[:, :n_bins]
        sxx += np.einsum("sfi,sfj->fij", fx.conj(), fx)
        sxy += np.einsum("sfi,sfj->fij", fx.conj(), fy)
        syy += (np.abs(fy) ** 2).sum(axis=0)
    out = np.full(n_bins, np.nan)
    for f in range(1, n_bins):
        solved = np.linalg.lstsq(sxx[f], sxy[f], rcond=None)[0]
        out[f] = float(np.mean(np.real(np.sum(sxy[f].conj() * solved, axis=0)) / syy[f]))
    return out, len(starts)


def band_mean(spectrum: np.ndarray, band: tuple[int, int]) -> float:
    """Mean of a 1 Hz spectrum over a band, without the bins within 2 Hz of a multiple of 50 Hz."""
    f = np.arange(len(spectrum))
    keep = (f >= band[0]) & (f <= band[1]) & (np.abs(((f + 25) % 50) - 25) > 2)
    return float(np.nanmean(spectrum[keep]))


def grid_signals(nwb: h5py.File, probe: str, channel_jobs: int) -> dict | None:
    """Raw, filtered and ATS signals of a grid on its sample counter, with the beats and the live channels."""
    labels = tuple(f"{probe}_BIO_{k:02d}" for k in range(1, 33))
    columns, has_sample, _ = dataset.read_syncstation(nwb, labels + (f"{probe}_ACC2_COUNTER",), (probe,))
    rows = np.flatnonzero(has_sample[probe])
    if len(rows) < 10 * RATE:
        return None
    positions = counters.sample_positions(columns[f"{probe}_ACC2_COUNTER"][rows])
    grid, received = counters.on_sample_grid(np.column_stack([columns[label][rows] for label in labels]), positions)
    grid = np.nan_to_num(grid.astype(np.float64))
    live = np.flatnonzero(grid.std(axis=0) >= ats.FLAT_UV)
    filtered = np.zeros(grid.shape)
    for k in live:
        filtered[:, k] = ats.tapered_high_pass(ats.comb_filter(grid[:, k], RATE), RATE)
    combed = np.column_stack([ats.comb_filter(grid[:, k], RATE) for k in live])
    beats = ats.grid_beats(combed, RATE)
    cleaned = ats.remove_heartbeat(grid, RATE, beats=beats, jobs=channel_jobs)
    return dict(raw=grid, filtered=filtered, ats=cleaned, received=received, live=live, beats=beats,
                labels=[labels[k] for k in live])


def grid_time(nwb: h5py.File, probe: str, n_rows: int) -> np.ndarray:
    """Time on the common clock of each row of the grid of a probe (``grid_signals``, rows on its counter).

    The synchronised series of the probe holds its counter, so each received sample is found there by
    its counter position, whatever samples the series adds (lost samples, and those that the counter
    did not count, which the series inserts where the line has a step). Rows of lost samples, which
    hold no data, get the time interpolated between their neighbours.
    """
    stream = synchronised.read_device(nwb, probe)
    counter = stream.channel(f"{probe}_ACC2_COUNTER")
    has = np.isfinite(counter)
    positions = counters.sample_positions(counter[has].astype(np.int64))
    if int(positions[-1]) + 1 != n_rows:
        raise RuntimeError(f"{probe}: the synchronised series and the sample counter do not cover the same samples")
    return np.interp(np.arange(n_rows), positions, stream.time[has])


def measure(recording: dataset.Recording, channel_jobs: int = 1) -> tuple[list[dict], pd.DataFrame | None]:
    base = dict(participant=recording.participant, task=recording.task, run=recording.run, recording=recording.name)
    rows, signals = [], {}
    with h5py.File(recording.path, "r") as nwb:
        if nwb[f"acquisition/{dataset.SYNCSTATION}/data"].shape[0] == 0:
            return [dict(base, grid=p, note="no SyncStation data") for p in SPINAL_GRIDS], None
        aligned = synchronised.available(nwb)
        for probe in SPINAL_GRIDS:
            if dataset.probe_in_test_mode(nwb, probe):
                rows.append(dict(base, grid=probe, note="no biosignals (test mode or no data)"))
                continue
            s = grid_signals(nwb, probe, channel_jobs)
            if s is None:
                rows.append(dict(base, grid=probe, note="fewer than 10 s of samples"))
                continue
            if len(s["beats"]) < MIN_BEATS:
                # As in S1, which gives no heart rate without two beats: there is no template to subtract.
                rows.append(dict(base, grid=probe, note="no heartbeat detected", beats=int(len(s["beats"]))))
                continue
            s["time"] = grid_time(nwb, probe, len(s["raw"])) if probe in aligned else None
            signals[probe] = s

    for probe, s in signals.items():
        live, ok = s["live"], s["received"]
        before = [kr2(s["filtered"][ok, k]) for k in live]
        after = [kr2(s["ats"][ok, k]) for k in live]
        pp_before = beat_average_peak_to_peak(s["filtered"][:, live], s["beats"])
        pp_after = beat_average_peak_to_peak(s["ats"][:, live], s["beats"])
        row = dict(base, grid=probe, location=SPINAL_GRIDS[probe], electrodes=int(len(live)), beats=int(len(s["beats"])),
                   kr2_before=float(np.median(before)), kr2_after=float(np.median(after)),
                   beat_before_uv=float(np.median(pp_before)), beat_after_uv=float(np.median(pp_after)),
                   rms_after_uv=float(np.median(np.sqrt(np.mean(s["ats"][ok][:, live] ** 2, axis=0)))),
                   null_pct=float(100 * (32 - len(live)) / 32))
        cleaned = s["ats"][:, live].copy()
        cleaned[~ok] = np.nan
        cleaned = set_aside_marked_seconds(cleaned, s["labels"], recording.name, probe)
        for z in GRACIA_OUTLIER_Z:
            for k, v in gracia_metrics(cleaned.T, z).items():
                row[f"gracia_{k}_z{z:g}"] = v
        rows.append(row)

    coherence = None
    if len(signals) == 2 and all(s["time"] is not None for s in signals.values()):
        c, l = signals["M1"], signals["M2"]
        start, stop = max(c["time"][0], l["time"][0]), min(c["time"][-1], l["time"][-1])
        ic = np.flatnonzero((c["time"] >= start) & (c["time"] <= stop))
        il = np.clip(np.searchsorted(l["time"], c["time"][ic]), 0, len(l["time"]) - 1)
        usable = c["received"][ic] & l["received"][il]
        spectra = {}
        for kind in ("raw", "filtered", "ats"):
            spectra[kind], windows = mimo_coherence(c[kind][ic][:, c["live"]], l[kind][il][:, l["live"]], usable)
        coherence = pd.DataFrame(dict(participant=recording.participant, recording=recording.name,
                                      frequency_hz=np.arange(COHERENCE_MAX_HZ + 1), windows=windows,
                                      **{f"coherence_{k}": v for k, v in spectra.items()}))
    print(recording.name, flush=True)
    return rows, coherence


def summarise(table: pd.DataFrame, coherence: pd.DataFrame) -> str:
    done = table.dropna(subset=["kr2_before"])
    lines = [f"{len(done)} recording x grid pairs with the ATS; not done: "
             + (", ".join(f"{r.recording} {r.grid} ({r.note})" for r in table[table.kr2_before.isna()].itertuples()) or "none"), ""]
    for p, g in done.groupby("grid"):
        reduction = 100 * (1 - g.kr2_after / g.kr2_before)
        lines += [f"{p} ({SPINAL_GRIDS[p]}), median over {len(g)} recordings:",
                  f"  KR2 {g.kr2_before.median():.2f} -> {g.kr2_after.median():.2f}; reduction per recording median {reduction.median():.0f} % "
                  f"(more than 90 % in {int((reduction > 90).sum())} of {len(g)})",
                  f"  beat-locked average {g.beat_before_uv.median():.0f} -> {g.beat_after_uv.median():.1f} µV peak to peak; "
                  f"RMS after the ATS {g.rms_after_uv.median():.1f} µV",
                  "  Table 2 of Gracia et al. (mean over recordings): null electrodes "
                  f"{g.null_pct.mean():.2f} %; " + "; ".join(
                      f"outlier z {z:g}: range {g[f'gracia_range_uv_z{z:g}'].mean():.2f} µV, noisy {g[f'gracia_noisy_pct_z{z:g}'].mean():.2f} %, "
                      f"outliers {g[f'gracia_outlier_pct_z{z:g}'].mean():.2f} %, outlier amplitude {g[f'gracia_outlier_amplitude_uv_z{z:g}'].mean():.2f} µV"
                      for z in GRACIA_OUTLIER_Z)]
    if coherence is not None and len(coherence):
        per = coherence.groupby("recording")
        lines += ["", f"Coherence cervical-lumbar, {per.ngroups} recordings (median over recordings of the band mean):"]
        for band, limits in BANDS_HZ.items():
            values = {k: per[f"coherence_{k}"].apply(lambda s: band_mean(s.to_numpy(), limits)) for k in ("raw", "filtered", "ats")}
            lines.append(f"  {band} Hz: raw {values['raw'].median():.2f}, before ATS {values['filtered'].median():.2f}, "
                         f"after ATS {values['ats'].median():.2f}; lower after than before in "
                         f"{int((values['ats'] < values['filtered']).sum())} of {per.ngroups}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the tables")
    parser.add_argument("--jobs", type=int, default=3, help="recordings processed in parallel")
    parser.add_argument("--channel-jobs", type=int, default=1, help="channels processed in parallel within a recording")
    parser.add_argument("--only", help="process only the recordings whose name contains this text (for a quick test)")
    args = parser.parse_args(argv)

    recordings = dataset.recordings(args.data, tasks=TASKS)
    if args.only:
        recordings = [r for r in recordings if args.only in r.name]
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(partial(measure, channel_jobs=args.channel_jobs), recordings))
    table = pd.DataFrame([row for rows, _ in results for row in rows])
    table["run"] = table["run"].astype("Int64")
    for column in ("note", "kr2_before"):
        if column not in table:
            table[column] = np.nan
    spectra = [c for _, c in results if c is not None]
    coherence = pd.concat(spectra, ignore_index=True) if spectra else None
    summary = summarise(table, coherence)
    args.out.mkdir(parents=True, exist_ok=True)
    suffix = "" if not args.only else "_test"
    table.round(4).to_csv(args.out / f"ats{suffix}.csv", index=False)
    if coherence is not None:
        coherence.round(4).to_csv(args.out / f"ats_coherence{suffix}.csv", index=False)
    (args.out / f"ats_summary{suffix}.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
