# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""N2 - Spectra of the leg HD-EMG at rest, for panel a of the figure.

The same signals as step N1 (``n1_rest_noise.py``): the 30 s of quiet sitting with eyes open (epoch 201)
of the reference block, without its first and last second, on the reliable samples only; monopolar
(32 electrodes) and single differential (28 channels along the columns), band-pass filtered 20-450 Hz,
without a notch filter; Welch's method with 1 s Hann segments and 50% overlap. Electrodes without signal,
and the differential channels that use one of them, are left out as in N1.

For each session and leg probe, the spectrum of the grid is the median over its channels, frequency by
frequency. The figure draws the median of these spectra across sessions. N1 measures the power-line peak
on the same spectra; this step only keeps them.

Outputs (``results/emg/``)
    rest_spectra.csv  one row per session, probe, derivation and frequency (1 Hz steps, 0-500 Hz).

Usage, from the root of the repository::

    python -m technical_validation.emg.n2_rest_spectra [--data DIR] [--out DIR] [--jobs N]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from multimodal_cycling import dataset, emg
from technical_validation.emg import n1_rest_noise as n1

MAX_HZ = 500


def spectra(recording: dataset.Recording) -> list[dict]:
    rows = []
    with h5py.File(recording.path, "r") as nwb:
        rest = [(a, b) for code, a, b in dataset.read_epochs(nwb) if code == n1.REST]
        probes = {p: emg.read_probe(nwb, p) for p in emg.LEG_PROBES} if rest else {}
    for probe, sig in probes.items():
        if sig is None:
            continue
        a, b = rest[0]
        i0 = max(0, sig.index(a + n1.EDGE_S))
        i1 = min(len(sig.monopolar), sig.index(b - n1.EDGE_S))
        mono = emg.band_pass(sig.monopolar)
        sd = emg.single_differential(sig.monopolar)
        present = ~np.isnan(sd).any(axis=1)
        sd = emg.band_pass(sd)
        ok = emg.reliable(present)[i0:i1]
        if ok.sum() < n1.MIN_RELIABLE_S * emg.RATE_HZ:
            continue
        m, s = mono[i0:i1], sd[i0:i1]
        rms_m = np.sqrt(np.nanmean(m[ok] ** 2, axis=0))
        rms_s = np.sqrt(np.nanmean(s[ok] ** 2, axis=0))
        flat = rms_m < emg.FLAT_UV
        upper, lower = np.array(emg.sd_pairs()).T
        sd_used = ~(flat[upper] | flat[lower]) & (rms_s >= emg.FLAT_UV)
        (f, pm), (_, ps) = n1.welch(m, ok), n1.welch(s, ok)
        keep = f <= MAX_HZ
        for derivation, p, used in (("monopolar", pm, ~flat), ("single differential", ps, sd_used)):
            median = np.median(p[keep][:, used], axis=1)
            rows += [dict(participant=recording.participant, recording=recording.name, probe=probe,
                          muscle=sig.muscle, derivation=derivation, frequency_hz=float(fk), psd_uv2_hz=float(pk))
                     for fk, pk in zip(f[keep], median)]
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset)")
    parser.add_argument("--out", type=Path, default=n1.DEFAULT_OUT, help="folder for the table")
    parser.add_argument("--jobs", type=int, default=3, help="recordings processed in parallel")
    args = parser.parse_args(argv)

    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(spectra, dataset.recordings(args.data, tasks=("reference",))))
    table = pd.DataFrame([row for rows in results for row in rows])
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "rest_spectra.csv", index=False, float_format="%.6g")
    sessions = table.groupby("probe").recording.nunique()
    print(f"written {args.out / 'rest_spectra.csv'}: " + ", ".join(f"{p} {n} sessions" for p, n in sessions.items()))


if __name__ == "__main__":
    main()
