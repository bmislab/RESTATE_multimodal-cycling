# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""D3 - Example traces of the electrodermal activity (EDA) and of the photoplethysmogram (PPG) for the figure.

The examples are chosen by fixed rules from the tables of D0 and D1, not by eye:

EDA. The participant whose response to the first voluntary contraction of the reference block is the
closest to the median of the first responses of all participants (D1). Its conductance, raw and low-pass
filtered as in D1 (1 Hz, second-order Butterworth, zero phase), is kept from 10 s before the first
contraction to 15 s after the start of the last one, with the epochs of the six contractions and the
response measured after each.

PPG. Among the trials (passive and active) in which every 10 s window met the rules of Orphanidou et al.
(2015) (D0), the one with the largest proportion of seconds with the PPG at the top of its range. The
first 5 s of its first window are kept, with the pulses found by NeuroKit2 as in D0.

Outputs (``results/eda_ppg/``)
    example_eda.csv              time (s from the start of the excerpt), raw and filtered conductance (µS).
    example_eda_events.csv       the contractions of the excerpt: start and stop (s), code and response (µS).
    example_ppg.csv              time (s from the start of the excerpt) and PPG (mV).
    example_ppg_pulses.csv       time of the pulses found in the excerpt (s).
    example_summary.txt          which recordings were chosen and why.

Usage, from the root of the repository (after D0 and D1)::

    python -m technical_validation.eda_ppg.d3_examples [--data DIR] [--out DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import signal

from multimodal_cycling import dataset
from technical_validation.eda_ppg import d0_shimmer_quality as d0
from technical_validation.eda_ppg import d1_eda_ppg as d1

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results" / "eda_ppg"
RATE = dataset.SHIMMER_RATE_HZ
EDA_BEFORE_S, EDA_AFTER_S = 10.0, 15.0
PPG_EXCERPT_S = 5.0


def choose_eda(responses: pd.DataFrame) -> tuple[str, float, float]:
    """Participant whose first response is closest to the median first response."""
    first = responses[responses.event.str.startswith("contraction") & (responses.order == 1)].set_index("participant").response_us
    median = float(first.median())
    chosen = (first - median).abs().sort_values(kind="stable").index[0]
    return chosen, float(first[chosen]), median


def choose_ppg(quality: pd.DataFrame) -> pd.Series:
    """Trial without marked windows with the largest share of seconds at the top of the range."""
    trials = quality[quality.task.isin(("passive", "active")) & (quality.ppg_bad_windows == 0)].copy()
    trials["ceiling_share"] = trials.ppg_ceiling_seconds / trials.duration_s
    return trials.sort_values(["ceiling_share", "recording"], ascending=[False, True], kind="stable").iloc[0]


def find(recordings: list[dataset.Recording], name: str) -> dataset.Recording:
    return next(r for r in recordings if r.name == name)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder of the tables of D0 and D1, and for the output")
    args = parser.parse_args(argv)

    responses = pd.read_csv(args.out / "eda_responses.csv")
    quality = pd.read_csv(args.out / "shimmer_quality.csv")
    recordings = dataset.recordings(args.data)
    lines = []

    participant, first, median = choose_eda(responses)
    rec = find(recordings, f"sub-{participant}_task-reference")
    with h5py.File(rec.path, "r") as nwb:
        time = dataset.read_timestamps(nwb, dataset.SHIMMER)
        eda = dataset.read_channels(nwb, dataset.SHIMMER, ("GSR_Conductance",))["GSR_Conductance"].astype(np.float64)
        epochs = dataset.read_epochs(nwb)
    smooth = signal.sosfiltfilt(signal.butter(2, d1.LOW_PASS_HZ, fs=RATE, output="sos"), eda)
    contractions = [e for e in epochs if e[0] in d1.CONTRACTIONS]
    t0, t1 = contractions[0][1] - EDA_BEFORE_S, contractions[-1][1] + EDA_AFTER_S
    keep = (time >= t0) & (time < t1)
    pd.DataFrame(dict(time_s=time[keep] - t0, eda_us=eda[keep], eda_filtered_us=smooth[keep])).round(5).to_csv(
        args.out / "example_eda.csv", index=False)
    events = pd.DataFrame([dict(order=k, code=code, start_s=start - t0, stop_s=stop - t0,
                                response_us=d1.response(time, smooth, start))
                           for k, (code, start, stop) in enumerate(contractions, start=1)])
    events.round(5).to_csv(args.out / "example_eda_events.csv", index=False)
    lines.append(f"EDA: {rec.name}; first response {first:.3f} µS, median of the first responses {median:.3f} µS; "
                 f"excerpt {t1 - t0:.1f} s, {len(events)} contractions, responses "
                 + ", ".join(f"{v:.3f}" for v in events.response_us))

    row = choose_ppg(quality)
    rec = find(recordings, row.recording)
    with h5py.File(rec.path, "r") as nwb:
        ppg = dataset.read_channels(nwb, dataset.SHIMMER, ("PPG_Optical",))["PPG_Optical"].astype(np.float64)
    import neurokit2

    clean = neurokit2.ppg_clean(ppg, sampling_rate=int(round(RATE)))
    _, found = neurokit2.ppg_peaks(clean, sampling_rate=int(round(RATE)))
    peaks = np.asarray(found["PPG_Peaks"], dtype=np.int64)
    n = int(PPG_EXCERPT_S * RATE)
    pd.DataFrame(dict(time_s=np.arange(n) / RATE, ppg_mv=ppg[:n])).round(4).to_csv(args.out / "example_ppg.csv", index=False)
    pd.DataFrame(dict(time_s=peaks[peaks < n] / RATE)).round(5).to_csv(args.out / "example_ppg_pulses.csv", index=False)
    lines.append(f"PPG: {rec.name}; all {int(row.ppg_windows)} windows met the rules; "
                 f"{100 * row.ceiling_share:.0f} % of the seconds at the top of the range; "
                 f"excerpt {PPG_EXCERPT_S:.0f} s, {int((peaks < n).sum())} pulses, "
                 f"{100 * np.mean(ppg[:n] >= d0.PPG_CEILING_MV):.1f} % of its samples at the top")

    summary = "\n".join(lines)
    (args.out / "example_summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
