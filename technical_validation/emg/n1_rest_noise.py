# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""N1 - How much noise is there in the leg HD-EMG without contraction?

The noise floor against which muscle activity is compared, measured at rest: the 30 s of quiet
sitting with eyes open (epoch 201) of the reference block, without its first and last second, on
the reliable samples only (see ``multimodal_cycling.emg``).

For each leg probe (M3 vastus lateralis, M4 gastrocnemius lateralis) and session:

1. monopolar (32 electrodes) and single differential (28 channels along the columns), band-pass
   filtered 20-450 Hz (De Luca et al. 2010), without a notch filter;
2. RMS of every channel;
3. power-line peak of every channel: power in 49-51 Hz against 40-48 and 52-60 Hz, in dB, from
   Welch's method (1 s Hann segments, 50% overlap) on each run of at least 2 s of reliable samples.
   A descriptive measure, with no published threshold.

Electrodes with a constant value (RMS below 1e-3 microvolt: no signal) are counted and left out,
and so is every differential channel that uses one of them, since it would be a monopolar signal.
Channels with signal but much higher than the others are left to the bad-channel step. Each
session is summarised by the median over its channels.

The reference block of sub-R02 is left out: its probes sent the test ramps of the manufacturer
(attribute ``lsl_acq.probe_modes``).

Without a recording with shorted inputs, the values are an upper bound of the noise of the
equipment: they include residual muscle activity at rest and the skin-electrode interface.

Outputs (``results/emg/``)
    rest_noise.csv           one row per session and probe.
    rest_noise_channels.csv  one row per session, probe and channel.
    rest_noise_summary.txt   the summary printed at the end.

Usage, from the root of the repository::

    python -m technical_validation.emg.n1_rest_noise [--data DIR] [--out DIR] [--jobs N]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import signal

from multimodal_cycling import dataset, emg

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results" / "emg"
REST = "201"
EDGE_S = 1.0
MIN_RELIABLE_S = 10.0
MIN_SEGMENT_S = 2.0


def welch(x: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Welch spectrum (1 s Hann segments, 50% overlap) on each run of reliable samples of at least
    2 s, averaged with the number of segments of each run as weight."""
    rate = int(emg.RATE_HZ)
    total, weight, f = 0.0, 0, None
    for a, b in emg.segments(ok):
        if b - a < MIN_SEGMENT_S * rate:
            continue
        f, p = signal.welch(x[a:b], rate, nperseg=rate, axis=0)
        n = 1 + (b - a - rate) // (rate // 2)
        total, weight = total + p * n, weight + n
    return (f, total / weight) if weight else None


def mains_peak_db(f: np.ndarray, p: np.ndarray) -> np.ndarray:
    peak = (f >= 49) & (f <= 51)
    near = ((f >= 40) & (f <= 48)) | ((f >= 52) & (f <= 60))
    with np.errstate(invalid="ignore", divide="ignore"):
        return 10 * np.log10(p[peak].mean(axis=0) / p[near].mean(axis=0))


def measure(recording: dataset.Recording) -> tuple[list[dict], list[dict]]:
    rows, channels = [], []
    with h5py.File(recording.path, "r") as nwb:
        rest = [(a, b) for code, a, b in dataset.read_epochs(nwb) if code == REST]
        probes = {p: emg.read_probe(nwb, p) for p in emg.LEG_PROBES} if rest else {}
    for probe, sig in probes.items():
        base = dict(participant=recording.participant, recording=recording.name, probe=probe)
        if sig is None:
            rows.append(base | dict(note="no biosignals (test mode or no data)"))
            continue
        a, b = rest[0]
        i0 = max(0, sig.index(a + EDGE_S))
        i1 = min(len(sig.monopolar), sig.index(b - EDGE_S))
        mono = emg.band_pass(sig.monopolar)
        sd = emg.single_differential(sig.monopolar)
        present = ~np.isnan(sd).any(axis=1)
        sd = emg.band_pass(sd)
        ok = emg.reliable(present)[i0:i1]
        if ok.sum() < MIN_RELIABLE_S * emg.RATE_HZ:
            rows.append(base | dict(muscle=sig.muscle, note="too few reliable samples at rest"))
            continue
        m, s = mono[i0:i1], sd[i0:i1]
        rms_m = np.sqrt(np.nanmean(m[ok] ** 2, axis=0))
        rms_s = np.sqrt(np.nanmean(s[ok] ** 2, axis=0))
        (f, pm), (_, ps) = welch(m, ok), welch(s, ok)
        line_m, line_s = mains_peak_db(f, pm), mains_peak_db(f, ps)
        flat = rms_m < emg.FLAT_UV
        upper, lower = np.array(emg.sd_pairs()).T
        sd_used = ~(flat[upper] | flat[lower]) & (rms_s >= emg.FLAT_UV)
        rows.append(base | dict(
            muscle=sig.muscle, reliable_s=round(ok.sum() / emg.RATE_HZ, 1),
            flat_electrodes=" ".join(str(k + 1) for k in np.flatnonzero(flat)), n_flat=int(flat.sum()),
            sd_channels=int(sd_used.sum()),
            rms_mono_uv=float(np.median(rms_m[~flat])), rms_sd_uv=float(np.median(rms_s[sd_used])),
            rms_sd_max_uv=float(rms_s[sd_used].max()),
            line_mono_db=float(np.nanmedian(line_m[~flat])), line_sd_db=float(np.nanmedian(line_s[sd_used]))))
        for k in range(32):
            channels.append(base | dict(channel=f"BIO_{k + 1:02d}", derivation="monopolar", rms_uv=rms_m[k],
                                        line_db=line_m[k], used=bool(~flat[k])))
        for k, label in enumerate(emg.sd_labels()):
            channels.append(base | dict(channel=label, derivation="single differential", rms_uv=rms_s[k],
                                        line_db=line_s[k], used=bool(sd_used[k])))
    return rows, channels


def summarise(table: pd.DataFrame) -> str:
    done = table[table.rms_sd_uv.notna()]
    lines = [f"{done.recording.nunique()} sessions with the rest epoch measured; "
             + "not measured: " + (", ".join(f"{r.recording} {r.probe} ({r.note})"
                                             for r in table[table.rms_sd_uv.isna()].itertuples()) or "none"), ""]
    for probe in emg.LEG_PROBES:
        q = done[done.probe == probe]
        if q.empty:
            continue
        lines += [f"{probe} ({q.muscle.iloc[0]}), {len(q)} sessions, median (range) over sessions:",
                  f"  RMS monopolar          {q.rms_mono_uv.median():.1f} uV ({q.rms_mono_uv.min():.1f} to {q.rms_mono_uv.max():.1f})",
                  f"  mains peak monopolar   {q.line_mono_db.median():+.1f} dB ({q.line_mono_db.min():+.1f} to {q.line_mono_db.max():+.1f})",
                  f"  RMS single differential {q.rms_sd_uv.median():.1f} uV ({q.rms_sd_uv.min():.1f} to {q.rms_sd_uv.max():.1f})",
                  f"  mains peak differential {q.line_sd_db.median():+.1f} dB ({q.line_sd_db.min():+.1f} to {q.line_sd_db.max():+.1f})",
                  "  sessions by mains peak in the differential: "
                  + ", ".join(f"{r.participant} {r.line_sd_db:+.1f}" for r in q.sort_values("line_sd_db", ascending=False).itertuples()),
                  "  electrodes without signal: "
                  + (", ".join(f"{r.participant} ({r.flat_electrodes})" for r in q[q.n_flat > 0].itertuples()) or "none"),
                  "  largest differential channel: "
                  + ", ".join(f"{r.participant} {r.rms_sd_max_uv:.0f}" for r in q.sort_values("rms_sd_max_uv", ascending=False).head(4).itertuples())
                  + " uV", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the tables")
    parser.add_argument("--jobs", type=int, default=3, help="recordings processed in parallel")
    args = parser.parse_args(argv)

    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(measure, dataset.recordings(args.data, tasks=("reference",))))
    table = pd.DataFrame([row for rows, _ in results for row in rows])
    channels = pd.DataFrame([row for _, chans in results for row in chans])
    args.out.mkdir(parents=True, exist_ok=True)
    table.round(3).to_csv(args.out / "rest_noise.csv", index=False)
    channels.round(4).to_csv(args.out / "rest_noise_channels.csv", index=False)
    text = summarise(table)
    (args.out / "rest_noise_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
