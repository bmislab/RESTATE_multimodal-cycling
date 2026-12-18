# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""A1 - Does each leg grid record the activity of its own muscle?

The reference block contains three brief voluntary contractions of the gastrocnemius (code 207) and three
of the quadriceps (code 208), about 5 s each. If the grids record EMG from the muscle under them, the grid
over the gastrocnemius lateralis (M4) should be activated by the contractions of the gastrocnemius and much
less by those of the quadriceps, and the grid over the vastus lateralis (M3) the other way round. During
the trials, the same grids should be more active when the participant pedals against resistance than when
the motor moves the legs.

Signals: single differential between adjacent electrodes along each column of the grid, band-pass filtered
between 20 and 450 Hz (``multimodal_cycling.emg``, as for the noise floor). Samples lost by the probe, the
first 100 ms after a gap, and the seconds marked saturated or flat for either electrode of a pair
(``technical_validation/emg/q1_channel_quality.py``) are left out, and so are electrodes without signal.

1. Reference block. The root mean square (RMS) of each channel is taken in each contraction, without its
   first and last 0.5 s, and in the 30 s of rest with eyes open, without its first and last second; the
   median over the channels of the grid is the level of the grid. The activation of a contraction is its
   level over the level at rest, in dB, and each grid is summarised by its median activation over the three
   contractions of each kind.
2. Trials. The level of each grid is taken over the pedalling blocks (codes 100 and 101) of each trial. The
   passive trials are compared with the rest of the reference block (does the movement of the legs alone
   add signal?) and the active trials with the passive ones (does the signal grow with effort?), with the
   median over the trials of each kind, in dB.

Outputs (``results/emg/``)
    activation.csv           one row per epoch (contraction or rest) or trial, and grid.
    activation_summary.txt   the summary printed at the end.

Usage, from the root of the repository::

    python -m technical_validation.emg.a1_activation [--data DIR] [--out DIR] [--jobs N]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from multimodal_cycling import dataset, emg

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results" / "emg"
Q1_INTERVALS = DEFAULT_OUT / "channel_quality_intervals.csv"
REST = "201"
CONTRACTIONS = {"207": "gastrocnemius", "208": "quadriceps"}
PEDALLING = ("100", "101")
REST_EDGE_S = 1.0
CONTRACTION_EDGE_S = 0.5
MIN_RELIABLE_S = 2.0


def set_aside_marked(monopolar: np.ndarray, probe: str, recording: str) -> np.ndarray:
    """NaN in the seconds marked saturated or flat by Q1, electrode by electrode."""
    q1 = pd.read_csv(Q1_INTERVALS, keep_default_na=False)
    q1 = q1[(q1.recording == recording) & (q1.probe == probe)]
    out = monopolar.copy()
    for r in q1.itertuples():
        for label in r.channels.split(","):
            k = int(label.rsplit("_", 1)[1]) - 1
            out[int(r.start_sample):int(r.stop_sample), k] = np.nan
    return out


def level(sd: np.ndarray, ok: np.ndarray, used: np.ndarray, a: int, b: int) -> tuple[float, float]:
    """Median over the used channels of the RMS between samples a and b, and the reliable seconds."""
    a, b = max(a, 0), min(b, len(sd))
    if b <= a:
        return np.nan, 0.0
    seg, good = sd[a:b][:, used], ok[a:b]
    rms = np.sqrt(np.nanmean(seg[good] ** 2, axis=0)) if good.sum() else np.full(used.sum(), np.nan)
    return float(np.nanmedian(rms)), float(good.sum() / emg.RATE_HZ)


def measure(recording: dataset.Recording) -> list[dict]:
    rows = []
    with h5py.File(recording.path, "r") as nwb:
        epochs = dataset.read_epochs(nwb)
        probes = {p: emg.read_probe(nwb, p) for p in emg.LEG_PROBES}
    for probe, sig in probes.items():
        if sig is None:
            continue
        mono = set_aside_marked(sig.monopolar, probe, recording.name)
        flat = np.nanstd(sig.monopolar, axis=0) < emg.FLAT_UV
        upper, lower = np.array(emg.sd_pairs()).T
        used = ~(flat[upper] | flat[lower])
        filtered = emg.band_pass(emg.single_differential(sig.monopolar))     # NaN at lost samples
        filtered[np.isnan(emg.single_differential(mono))] = np.nan           # and in the marked seconds, per channel
        ok = emg.reliable(sig.received)
        base = dict(participant=recording.participant, task=recording.task, run=recording.run, recording=recording.name,
                    probe=probe, muscle=sig.muscle, channels=int(used.sum()))
        if recording.task == "reference":
            todo = [("rest", a + REST_EDGE_S, b - REST_EDGE_S) for code, a, b in epochs if code == REST]
            todo += [(CONTRACTIONS[code], a + CONTRACTION_EDGE_S, b - CONTRACTION_EDGE_S)
                     for code, a, b in epochs if code in CONTRACTIONS]
            for kind, a, b in todo:
                value, seconds = level(filtered, ok, used, sig.index(a), sig.index(b))
                rows.append(dict(base, epoch=kind, start_lsl_s=a, rms_uv=value if seconds >= MIN_RELIABLE_S else np.nan,
                                 reliable_s=seconds))
        elif recording.task in ("passive", "active"):
            mask = np.zeros(len(filtered), bool)
            for code, a, b in epochs:
                if code in PEDALLING:
                    mask[max(sig.index(a), 0):max(sig.index(b), 0)] = True
            good = mask & ok
            rms = np.sqrt(np.nanmean(filtered[good][:, used] ** 2, axis=0)) if good.sum() else [np.nan]
            rows.append(dict(base, epoch="trial", rms_uv=float(np.nanmedian(rms)), reliable_s=float(good.sum() / emg.RATE_HZ)))
    return rows


def summarise(table: pd.DataFrame) -> str:
    ref = table[table.task == "reference"]
    lines = []
    act = []
    for (participant, probe), g in ref.groupby(["participant", "probe"]):
        rest = g[g.epoch == "rest"].rms_uv
        if rest.isna().all() or rest.iloc[0] <= 0:
            continue
        r = dict(participant=participant, probe=probe, muscle=g.muscle.iloc[0], rest_uv=float(rest.iloc[0]))
        for kind in CONTRACTIONS.values():
            v = g[g.epoch == kind].rms_uv.dropna()
            r[kind] = float(np.median(20 * np.log10(v / rest.iloc[0]))) if len(v) else np.nan
            r[f"{kind}_n"] = int(len(v))
        act.append(r)
    act = pd.DataFrame(act)
    for probe, g in act.groupby("probe"):
        own = "gastrocnemius" if probe == "M4" else "quadriceps"
        other = "quadriceps" if own == "gastrocnemius" else "gastrocnemius"
        both = g.dropna(subset=[own, other])
        lines += [f"{probe} ({g.muscle.iloc[0]}), {len(g)} participants, rest {g.rest_uv.median():.1f} µV:",
                  f"  activation by contractions of the {own}: median {g[own].median():+.1f} dB (range {g[own].min():+.1f} to {g[own].max():+.1f})",
                  f"  activation by contractions of the {other}: median {g[other].median():+.1f} dB (range {g[other].min():+.1f} to {g[other].max():+.1f})",
                  f"  larger for its own muscle in {int((both[own] > both[other]).sum())} of {len(both)}; difference median "
                  f"{(both[own] - both[other]).median():+.1f} dB",
                  "  per participant (own / other, dB): " + ", ".join(f"{r.participant} {r[own]:+.1f}/{r[other]:+.1f}" for _, r in both.iterrows())]
    trials = table[table.epoch == "trial"].dropna(subset=["rms_uv"])
    lines.append("")
    rest = act.set_index(["participant", "probe"]).rest_uv if len(act) else pd.Series(dtype=float)
    for probe, g in trials.groupby("probe"):
        per = g.groupby(["participant", "task"]).rms_uv.median().unstack()
        per["rest"] = [rest.get((pp, probe), np.nan) for pp in per.index]
        pr = per.dropna(subset=["passive", "rest"])
        dbr = 20 * np.log10(pr.passive / pr.rest)
        lines.append(f"{probe} trials: passive over rest median {dbr.median():+.1f} dB (range {dbr.min():+.1f} to {dbr.max():+.1f}), "
                     f"within 3 dB in {int((dbr.abs() <= 3).sum())} of {len(dbr)} participants")
        per = per.dropna(subset=["active", "passive"])
        db = 20 * np.log10(per.active / per.passive)
        lines.append(f"{probe} trials: active over passive median {db.median():+.1f} dB (range {db.min():+.1f} to {db.max():+.1f}); "
                     f"larger in active in {int((db > 0).sum())} of {len(db)} participants; level passive {per.passive.median():.1f} µV, active {per.active.median():.1f} µV")
    return "\n".join(lines), act


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the tables")
    parser.add_argument("--jobs", type=int, default=3, help="recordings processed in parallel")
    parser.add_argument("--only", help="only the recordings whose name contains this text (quick test)")
    args = parser.parse_args(argv)
    recordings = dataset.recordings(args.data, tasks=("reference", "passive", "active"))
    if args.only:
        recordings = [r for r in recordings if args.only in r.name]
    with ProcessPoolExecutor(args.jobs) as pool:
        table = pd.DataFrame([r for rows in pool.map(measure, recordings) for r in rows])
    table["run"] = table["run"].astype("Int64")
    summary, act = summarise(table)
    suffix = "_test" if args.only else ""
    args.out.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(args.out / f"activation{suffix}.csv", index=False)
    act.round(3).to_csv(args.out / f"activation_participants{suffix}.csv", index=False)
    (args.out / f"activation_summary{suffix}.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
