# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""D1 - Are the electrodermal activity (EDA) and the photoplethysmogram (PPG) of the Shimmer sound?

1. Resolution and zero of the EDA. The skin conductance is read in steps of one code of the
   converter; the step is the smallest change between consecutive samples. The synchronisation
   recordings were acquired with the EDA leads disconnected, so their conductance should be zero
   within one step.
2. Level of the EDA: the median skin conductance level (SCL) of each participant during the 30 s of
   rest with eyes open of the reference block.
3. Physiological responses of the EDA. The reference block contains six brief voluntary
   contractions (codes 207 and 208, about 5 s each, 4 s apart), which are expected to evoke skin
   conductance responses (SCRs) that habituate with repetition. The conductance is low-pass filtered
   at 1 Hz (second-order Butterworth, zero phase); the response to an event is the largest
   conductance between 1 and 5 s after it minus the mean conductance in the first second after it,
   and it is counted as an SCR when it reaches 0.05 µS, the upper value of the amplitude criteria in
   use (Boucsein et al., 2012). The same measure is taken at three times of the eyes-open rest
   (3, 12 and 21 s after its start), where no event occurred, as a control.
4. Range of the PPG: proportion of samples at the lowest (0 mV) and at the highest value of the
   channel in each recording.
5. Lost samples of the Shimmer, from its tick counter (32,768 ticks per second, 128 ticks per sample
   at 256 Hz; 24 bits): an interval longer than 1.5 samples is a gap, and the samples missing in it
   are counted.

Outputs (``results/eda_ppg/``)
    eda_ppg.csv           one row per recording.
    eda_responses.csv     one row per event of the reference block (contractions and rest controls).
    eda_ppg_summary.txt   the summary printed at the end.

Usage, from the root of the repository::

    python -m technical_validation.eda_ppg.d1_eda_ppg [--data DIR] [--out DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import signal

from multimodal_cycling import dataset

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results" / "eda_ppg"

RATE = dataset.SHIMMER_RATE_HZ
LOW_PASS_HZ = 1.0
BASELINE_S = (0.0, 1.0)            # after the event
RESPONSE_S = (1.0, 5.0)            # after the event
SCR_MIN_US = 0.05
CONTRACTIONS = ("207", "208")
EYES_OPEN = "201"
REST_CONTROLS_S = (3.0, 12.0, 21.0)  # after the start of the eyes-open rest
TICKS_PER_SAMPLE = 32768.0 / RATE
TICK_BITS = 24


def response(time: np.ndarray, conductance: np.ndarray, onset: float) -> float:
    """Largest conductance 1-5 s after ``onset`` minus the mean in the first second after it (µS)."""
    base = (time >= onset + BASELINE_S[0]) & (time < onset + BASELINE_S[1])
    after = (time >= onset + RESPONSE_S[0]) & (time < onset + RESPONSE_S[1])
    if not base.any() or not after.any():
        return np.nan
    return float(conductance[after].max() - conductance[base].mean())


def lost_samples(ticks: np.ndarray) -> tuple[int, int]:
    """Number of gaps and of samples missing in them, from the tick counter."""
    step = np.diff(ticks.astype(np.float64)) % 2 ** TICK_BITS
    gaps = step > 1.5 * TICKS_PER_SAMPLE
    return int(gaps.sum()), int(np.round(step[gaps] / TICKS_PER_SAMPLE - 1).sum())


def measure(recording: dataset.Recording) -> tuple[dict, list[dict]]:
    row = dict(participant=recording.participant, task=recording.task, run=recording.run, recording=recording.name)
    with h5py.File(recording.path, "r") as nwb:
        time = dataset.read_timestamps(nwb, dataset.SHIMMER)
        if len(time) == 0:
            return dict(row, note="no Shimmer data"), []
        channels = dataset.read_channels(nwb, dataset.SHIMMER, ("GSR_Conductance", "PPG_Optical", "Tick_Counter"))
        epochs = dataset.read_epochs(nwb)
    eda = channels["GSR_Conductance"].astype(np.float64)
    ppg = channels["PPG_Optical"].astype(np.float64)
    changes = np.abs(np.diff(eda))
    changes = changes[changes > 1e-6]
    gaps, missing = lost_samples(channels["Tick_Counter"])
    row.update(samples=int(len(eda)), duration_s=float(len(eda) / RATE), gaps=gaps, missing_samples=missing,
               eda_step_us=float(changes.min()) if len(changes) else np.nan,
               eda_mean_us=float(eda.mean()), eda_sd_us=float(eda.std()), eda_min_us=float(eda.min()), eda_max_us=float(eda.max()),
               ppg_at_lowest_pct=float(100 * np.mean(ppg <= 0.0)), ppg_at_highest_pct=float(100 * np.mean(ppg >= ppg.max())),
               ppg_highest_mv=float(ppg.max()))

    events = []
    if recording.task == "reference":
        smooth = signal.sosfiltfilt(signal.butter(2, LOW_PASS_HZ, fs=RATE, output="sos"), eda)
        rest = [(start, stop) for code, start, stop in epochs if code == EYES_OPEN]
        if rest:
            row["scl_eyes_open_us"] = float(np.median(eda[(time >= rest[0][0]) & (time < rest[0][1])]))
            for k, delay in enumerate(REST_CONTROLS_S, start=1):
                events.append(dict(participant=recording.participant, event="rest control", order=k,
                                   response_us=response(time, smooth, rest[0][0] + delay)))
        for k, (code, start, _) in enumerate([e for e in epochs if e[0] in CONTRACTIONS], start=1):
            events.append(dict(participant=recording.participant, event=f"contraction {code}", order=k,
                               response_us=response(time, smooth, start)))
    return row, events


def summarise(table: pd.DataFrame, events: pd.DataFrame) -> str:
    sync = table[table.task == "sync"].dropna(subset=["eda_mean_us"])
    data = table.dropna(subset=["eda_mean_us"])
    lines = [f"{len(data)} recordings with Shimmer data; without: "
             + (", ".join(table[table.eda_mean_us.isna()].recording) or "none"),
             f"EDA step: {', '.join(f'{v:.4f}' for v in sorted(data.eda_step_us.round(4).unique()))} µS",
             f"Leads disconnected ({len(sync)} synchronisation recordings): mean {sync.eda_mean_us.min():+.3f} to "
             f"{sync.eda_mean_us.max():+.3f} µS, SD {sync.eda_sd_us.min():.3f} to {sync.eda_sd_us.max():.3f} µS, "
             f"extremes {sync.eda_min_us.min():+.3f} to {sync.eda_max_us.max():+.3f} µS"]
    ref = table[table.task == "reference"].dropna(subset=["scl_eyes_open_us"])
    lines.append(f"SCL at rest with eyes open ({len(ref)} participants): median {ref.scl_eyes_open_us.median():.2f} µS, "
                 f"range {ref.scl_eyes_open_us.min():.2f} to {ref.scl_eyes_open_us.max():.2f}")

    contractions = events[events.event.str.startswith("contraction")]
    controls = events[events.event == "rest control"]
    first = contractions[contractions.order == 1].set_index("participant").response_us
    rest_max = controls.groupby("participant").response_us.max()
    paired = pd.concat([first.rename("first"), rest_max.rename("rest")], axis=1).dropna()
    by = contractions.groupby("participant").response_us
    responders = by.apply(lambda s: bool((s >= SCR_MIN_US).any()))
    lines += ["", f"Contractions: {contractions.participant.nunique()} participants with contractions, "
              f"{len(contractions)} contractions; SCR (>= {SCR_MIN_US} µS) in {int((contractions.response_us >= SCR_MIN_US).sum())}",
              f"  participants with at least one SCR: {int(responders.sum())} of {len(responders)} "
              f"(without: {', '.join(responders[~responders].index) or 'none'})",
              f"  SCR to the first contraction: {int((first >= SCR_MIN_US).sum())} of {len(first)}; median response "
              f"first {first.median():.3f} µS, others {contractions[contractions.order > 1].response_us.median():.3f} µS",
              f"  first contraction larger than every rest control: {int((paired['first'] > paired['rest']).sum())} of {len(paired)}",
              f"  rest controls: SCR in {int((controls.response_us >= SCR_MIN_US).sum())} of {len(controls)} "
              f"({', '.join(controls[controls.response_us >= SCR_MIN_US].participant) or 'none'})",
              "  response by order (median over participants): "
              + ", ".join(f"{k}: {v:.3f}" for k, v in contractions.groupby('order').response_us.median().items())]

    trials = table[table.task.isin(("reference", "passive", "active"))].dropna(subset=["eda_mean_us"])
    low = trials[trials.ppg_at_lowest_pct > 0.5].sort_values("ppg_at_lowest_pct", ascending=False)
    high = trials[trials.ppg_at_highest_pct > 0.5].sort_values("ppg_at_highest_pct", ascending=False)
    lines += ["", "PPG at its lowest value (0 mV) in more than 0.5 % of the samples: "
              + (", ".join(f"{r.recording} {r.ppg_at_lowest_pct:.1f} %" for r in low.itertuples()) or "none"),
              "PPG at its highest value in more than 0.5 % of the samples: "
              + (", ".join(f"{r.recording} {r.ppg_at_highest_pct:.1f} % ({r.ppg_highest_mv:.0f} mV)" for r in high.itertuples()) or "none"),
              f"Highest PPG values: {', '.join(f'{v:.1f}' for v in sorted(trials.ppg_highest_mv.round(1).unique()))} mV",
              "", f"Lost samples: {int(data.missing_samples.sum())} in {int(data.gaps.sum())} gaps over "
              f"{data.duration_s.sum() / 60:.0f} min of {len(data)} recordings; recordings with gaps: "
              + (", ".join(f"{r.recording} ({r.missing_samples})" for r in data[data.gaps > 0].itertuples()) or "none")]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the tables")
    args = parser.parse_args(argv)

    results = [measure(r) for r in dataset.recordings(args.data)]
    table = pd.DataFrame([row for row, _ in results])
    table["run"] = table["run"].astype("Int64")
    for column in ("note", "scl_eyes_open_us"):
        if column not in table:
            table[column] = np.nan
    events = pd.DataFrame([e for _, ev in results for e in ev])
    summary = summarise(table, events)
    args.out.mkdir(parents=True, exist_ok=True)
    table.round(5).to_csv(args.out / "eda_ppg.csv", index=False)
    events.round(5).to_csv(args.out / "eda_responses.csv", index=False)
    (args.out / "eda_ppg_summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
