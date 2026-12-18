# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""D0 - Quality of the electrodermal activity (EDA) and of the photoplethysmogram (PPG), second by second.

The quality of the two signals of the Shimmer is assessed with published rules, in every recording
with a participant (reference block and trials):

EDA, procedure of Kleckner et al. (2018). The conductance is first low-pass filtered with their
"despiking" filter: a linear-phase FIR filter with a cutoff at 0.35 Hz and a length of 2,057 taps at 32 Hz
(64.3 s), here designed with the same cutoff and duration at 256 Hz (16,457 taps, Hamming window) and
applied without delay, after padding each end with its first or last value. A sample of the filtered
signal is then invalid when it is outside 0.05-60 µS or changes faster than 10 µS/s, and so is any sample
within 5 s of an invalid one. (Their third rule, on skin temperature, does not apply: the Shimmer does not
record it.)

PPG, rules of Orphanidou et al. (2015), in consecutive windows of 10 s. The pulses are detected with
NeuroKit2 (``ppg_clean`` and ``ppg_peaks``). A window is acceptable when (1) the heart rate is between
40 and 180 beats per minute, (2) no interval between pulses is longer than 3 s, (3) the longest
interval is less than 2.2 times the shortest, and (4) the pulse waves correlate with their average
over the window (template, one interval wide, centred on the pulse) with a mean coefficient of at
least 0.86. Seconds in which a sample of the PPG is at an extreme of its range are marked as saturated,
as for the electrode grids: at 0 mV, or at 2795.6 mV or above, the values (2795.6-2800.7 mV) at which the
samples of the whole dataset pile up at the top of the range (the analogue limit of the sensor, below the
full scale of the converter).

Signal-to-noise ratio of the EDA, as in Ishmakhametov et al. (2026): power between 0.01 and 1 Hz over
power above 1 Hz (Welch's method, Hann windows of 128 s with 50 % overlap, after removing the mean), in
dB, compared with their threshold of 25 dB.

Outputs (``results/eda_ppg/``)
    shimmer_quality.csv            one row per recording.
    shimmer_quality_windows.csv    one row per PPG window of 10 s, with the rule that failed.
    shimmer_quality_eda.csv        one row per interval of invalid EDA.
    shimmer_quality_saturated.csv  one row per run of saturated seconds of the PPG (start and stop sample, and which end).
    shimmer_quality_summary.txt    the summary printed at the end.

Usage, from the root of the repository::

    python -m technical_validation.eda_ppg.d0_shimmer_quality [--data DIR] [--out DIR] [--jobs N]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from scipy import signal

from multimodal_cycling import dataset

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results" / "eda_ppg"

TASKS = ("reference", "passive", "active")
RATE = dataset.SHIMMER_RATE_HZ
# Kleckner et al. (2018)
EDA_RANGE_US = (0.05, 60.0)
EDA_MAX_SLOPE_US_S = 10.0
EDA_LOW_PASS_HZ = 0.35
EDA_FILTER_S = 2057 / 32.0
EDA_MARGIN_S = 5.0
# Orphanidou et al. (2015)
WINDOW_S = 10.0
HR_RANGE_BPM = (40.0, 180.0)
MAX_INTERVAL_S = 3.0
MAX_INTERVAL_RATIO = 2.2
MIN_CORRELATION = 0.86
PPG_FLOOR_MV = 0.0
PPG_CEILING_MV = 2795.5            # values from 2795.6 mV upwards (one step is 0.73 mV)
# Ishmakhametov et al. (2026)
SNR_SIGNAL_HZ = (0.01, 1.0)
SNR_SEGMENT_S = 128.0
SNR_THRESHOLD_DB = 25.0


def eda_snr_db(eda: np.ndarray) -> float:
    """Power between 0.01 and 1 Hz over power above 1 Hz, in dB."""
    n = min(len(eda), int(SNR_SEGMENT_S * RATE))
    f, p = signal.welch(eda - eda.mean(), fs=RATE, window="hann", nperseg=n, noverlap=n // 2)
    df = f[1] - f[0]
    band = (f >= SNR_SIGNAL_HZ[0]) & (f <= SNR_SIGNAL_HZ[1])
    return float(10 * np.log10(p[band].sum() * df / (p[f > SNR_SIGNAL_HZ[1]].sum() * df)))


def eda_invalid(eda: np.ndarray) -> np.ndarray:
    """Boolean per sample: invalid by the rules of Kleckner et al. (2018)."""
    taps = int(round(EDA_FILTER_S * RATE)) | 1                  # odd number of taps: linear phase, integer delay
    fir = signal.firwin(taps, EDA_LOW_PASS_HZ, fs=RATE)
    half = taps // 2
    padded = np.pad(eda, half, mode="edge")
    smooth = signal.oaconvolve(padded, fir, mode="valid")        # centred: no delay
    bad = (smooth < EDA_RANGE_US[0]) | (smooth > EDA_RANGE_US[1])
    slope = np.abs(np.diff(smooth)) * RATE
    steep = slope > EDA_MAX_SLOPE_US_S
    bad[1:] |= steep
    bad[:-1] |= steep
    if bad.any():                                    # 5 s on each side
        margin = int(EDA_MARGIN_S * RATE)
        edges = np.convolve(bad.astype(float), np.ones(2 * margin + 1), mode="same") > 0
        bad = edges
    return bad


def intervals(mask: np.ndarray) -> list[tuple[int, int]]:
    """(first, last + 1) of each run of true values."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def ppg_windows(ppg: np.ndarray) -> list[dict]:
    """Rules of Orphanidou et al. (2015) in consecutive windows of 10 s."""
    import neurokit2

    rate = int(round(RATE))
    clean = neurokit2.ppg_clean(ppg, sampling_rate=rate)
    _, found = neurokit2.ppg_peaks(clean, sampling_rate=rate)
    peaks = np.asarray(found["PPG_Peaks"], dtype=np.int64)
    n_win = int(WINDOW_S * RATE)
    rows = []
    for w, start in enumerate(range(0, len(ppg) - n_win + 1, n_win)):
        stop = start + n_win
        inside = peaks[(peaks >= start) & (peaks < stop)]
        row = dict(window=w, start_sample=start, stop_sample=stop, start_s=start / RATE)
        if len(inside) < 3:
            rows.append(dict(row, ok=False, failed="fewer than 3 pulses", pulses=int(len(inside))))
            continue
        gaps = np.diff(inside) / RATE          # Orphanidou et al.: gaps between successive pulse peaks
        hr = 60.0 * (len(inside) - 1) / (gaps.sum())
        row.update(pulses=int(len(inside)), heart_rate_bpm=hr, longest_interval_s=float(gaps.max()),
                   interval_ratio=float(gaps.max() / gaps.min()))
        half = int(np.median(gaps) * RATE / 2)
        usable = inside[(inside - half >= 0) & (inside + half < len(clean))]
        waves = np.array([clean[k - half:k + half] for k in usable])
        template = waves.mean(axis=0)
        correlation = float(np.mean([np.corrcoef(wave, template)[0, 1] for wave in waves]))
        row["correlation"] = correlation
        failed = ("heart rate out of range" if not HR_RANGE_BPM[0] <= hr <= HR_RANGE_BPM[1]
                  else "interval longer than 3 s" if row["longest_interval_s"] > MAX_INTERVAL_S
                  else "interval ratio" if row["interval_ratio"] >= MAX_INTERVAL_RATIO
                  else "correlation with the template" if correlation < MIN_CORRELATION else "")
        rows.append(dict(row, ok=not failed, failed=failed or np.nan))
    return rows


def measure(recording: dataset.Recording) -> tuple[dict, list[dict], list[dict], list[dict]]:
    base = dict(participant=recording.participant, task=recording.task, run=recording.run, recording=recording.name)
    with h5py.File(recording.path, "r") as nwb:
        time = dataset.read_timestamps(nwb, dataset.SHIMMER)
        if len(time) == 0:
            return dict(base, note="no Shimmer data"), [], [], []
        channels = dataset.read_channels(nwb, dataset.SHIMMER, ("GSR_Conductance", "PPG_Optical"))
    eda = channels["GSR_Conductance"].astype(np.float64)
    ppg = channels["PPG_Optical"].astype(np.float64)

    bad = eda_invalid(eda)
    eda_rows = [dict(base, start_s=a / RATE, stop_s=b / RATE, duration_s=(b - a) / RATE) for a, b in intervals(bad)]
    windows = [dict(base, **w) for w in ppg_windows(ppg)]
    ok = np.array([w["ok"] for w in windows])
    n_sec = int(np.ceil(len(ppg) / RATE))
    second = [ppg[int(k * RATE):int((k + 1) * RATE)] for k in range(n_sec)]
    at_floor = np.array([x.min() <= PPG_FLOOR_MV for x in second])
    at_ceiling = np.array([x.max() >= PPG_CEILING_MV for x in second])
    floor_seconds, ceiling_seconds = int(at_floor.sum()), int(at_ceiling.sum())
    saturated = [dict(base, end=end, start_sample=int(a * RATE), stop_sample=int(min(b * RATE, len(ppg))), seconds=int(b - a))
                 for end, mask in (("floor", at_floor), ("ceiling", at_ceiling)) for a, b in intervals(mask)]
    row = dict(base, duration_s=len(eda) / RATE, eda_invalid_pct=float(100 * bad.mean()), eda_invalid_intervals=len(eda_rows),
               ppg_windows=int(len(ok)), ppg_bad_windows=int((~ok).sum()), ppg_bad_pct=float(100 * (~ok).mean()),
               ppg_floor_seconds=floor_seconds, ppg_ceiling_seconds=ceiling_seconds,
               ppg_saturated_seconds=int((at_floor | at_ceiling).sum()), eda_snr_db=eda_snr_db(eda))
    return row, windows, eda_rows, saturated


def summarise(table: pd.DataFrame, windows: pd.DataFrame, eda: pd.DataFrame) -> str:
    t = table.dropna(subset=["eda_invalid_pct"])
    lines = [f"{len(t)} recordings with a participant and Shimmer data ({t.duration_s.sum() / 60:.0f} min)", "",
             f"EDA invalid (Kleckner et al.): {100 * (t.eda_invalid_pct * t.duration_s).sum() / t.duration_s.sum() / 100:.2f} % of the time; "
             f"recordings with any: {int((t.eda_invalid_pct > 0).sum())}"]
    for r in t[t.eda_invalid_pct > 0].sort_values("eda_invalid_pct", ascending=False).itertuples():
        lines.append(f"  {r.recording}: {r.eda_invalid_pct:.1f} % in {r.eda_invalid_intervals} intervals")
    lines += ["", f"PPG windows of 10 s failing the rules of Orphanidou et al.: {int(t.ppg_bad_windows.sum())} of {int(t.ppg_windows.sum())} "
              f"({100 * t.ppg_bad_windows.sum() / t.ppg_windows.sum():.1f} %)",
              "  by first rule failed: " + ", ".join(f"{k} {v}" for k, v in windows.failed.value_counts().items()),
              "  per task: " + ", ".join(f"{k} {100 * g.ppg_bad_windows.sum() / g.ppg_windows.sum():.1f} %" for k, g in t.groupby("task")),
              "  per participant: " + ", ".join(f"{k} {100 * g.ppg_bad_windows.sum() / g.ppg_windows.sum():.0f} %" for k, g in t.groupby("participant")),
              "  recordings above 20 %: " + (", ".join(f"{r.recording} {r.ppg_bad_pct:.0f} %" for r in t[t.ppg_bad_pct > 20].sort_values('ppg_bad_pct', ascending=False).itertuples()) or "none"),
              "", f"EDA signal-to-noise ratio (0.01-1 Hz over > 1 Hz): median {t.eda_snr_db.median():.1f} dB, "
              f"range {t.eda_snr_db.min():.1f} to {t.eda_snr_db.max():.1f}; at least {SNR_THRESHOLD_DB:.0f} dB in "
              f"{int((t.eda_snr_db >= SNR_THRESHOLD_DB).sum())} of {len(t)} recordings; below: "
              + (", ".join(f"{r.recording} {r.eda_snr_db:.1f}" for r in t[t.eda_snr_db < SNR_THRESHOLD_DB].itertuples()) or "none"),
              "", f"PPG saturated seconds: {100 * t.ppg_saturated_seconds.sum() / t.duration_s.sum():.1f} % of the time "
              f"(at 0 mV {int(t.ppg_floor_seconds.sum())} s, at the top {int(t.ppg_ceiling_seconds.sum())} s); per participant: "
              + ", ".join(f"{k} {100 * g.ppg_saturated_seconds.sum() / g.duration_s.sum():.0f} %" for k, g in t.groupby("participant")),
              "", "Seconds with the PPG at 0 mV: " + (", ".join(f"{r.recording} {r.ppg_floor_seconds}" for r in t[t.ppg_floor_seconds > 0].itertuples()) or "none")]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the tables")
    parser.add_argument("--jobs", type=int, default=6, help="recordings processed in parallel")
    args = parser.parse_args(argv)

    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(measure, dataset.recordings(args.data, tasks=TASKS)))
    table = pd.DataFrame([r for r, _, _, _ in results])
    table["run"] = table["run"].astype("Int64")
    windows = pd.DataFrame([w for _, ws, _, _ in results for w in ws])
    eda = pd.DataFrame([e for _, _, es, _ in results for e in es], columns=["participant", "task", "run", "recording", "start_s", "stop_s", "duration_s"])
    saturated = pd.DataFrame([x for _, _, _, xs in results for x in xs])
    summary = summarise(table, windows, eda)
    args.out.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(args.out / "shimmer_quality.csv", index=False)
    windows.round(4).to_csv(args.out / "shimmer_quality_windows.csv", index=False)
    eda.round(3).to_csv(args.out / "shimmer_quality_eda.csv", index=False)
    saturated.round(4).to_csv(args.out / "shimmer_quality_saturated.csv", index=False)
    (args.out / "shimmer_quality_summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
