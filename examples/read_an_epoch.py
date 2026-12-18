# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Read one epoch of a recording from every device, on the common clock.

Every NWB file of the dataset holds, in the processing module ``synchronization``, one series per device
on a common clock (seconds of the session, the same clock as the epochs). This example:

1. opens one trial and lists its epochs (code, start, stop);
2. reads the synchronised series of the EEG amplifier (LiveAmp), the vastus lateralis probe (M3) and the
   Shimmer unit (EDA and PPG; the PPG is plotted);
3. cuts the first block with attention on the pedalling (epoch code 100) from the three devices with the
   same start and stop times;
4. prints what was read and plots one channel of each device on a shared time axis.

Each device keeps its own sampling rate (LiveAmp 250 Hz, Muovi probes 2000 Hz, Shimmer 256 Hz); lost
samples of the probes are NaN. A device that could not be placed on the common clock has no synchronised
series: ``synchronised.alignment`` gives the reason, and ``incidences.tsv`` of the dataset lists them.

Usage, from the root of the repository::

    python -m examples.read_an_epoch [--data DIR] [--recording sub-R17/sub-R17_task-active_run-1.nwb]
                                     [--no-plot]
"""
from __future__ import annotations

import argparse

import h5py
import numpy as np

from multimodal_cycling import dataset, synchronised

DEFAULT_RECORDING = "sub-R17/sub-R17_task-active_run-1.nwb"
DEVICES = ("LiveAmp", "M3", "Shimmer")
EPOCH_CODE = "100"  # block with attention on the pedalling (epoch codes: Data Records, Table 2)
CHANNELS = {"LiveAmp": "Cz", "M3": "M3_BIO_12", "Shimmer": "PPG_Optical"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder of the dataset (default: see multimodal_cycling.dataset.data_root)")
    parser.add_argument("--recording", default=DEFAULT_RECORDING, help="file, relative to the dataset folder")
    parser.add_argument("--no-plot", action="store_true", help="print the summary only")
    args = parser.parse_args()

    path = dataset.data_root(args.data) / args.recording

    # 1. Epochs, and how each device was placed on the common clock.
    with h5py.File(path, "r") as nwb:
        epochs = dataset.read_epochs(nwb)  # [(code, start, stop), ...] in seconds of the session
        aligned = synchronised.alignment(nwb)
    code, start, stop = next(e for e in epochs if e[0] == EPOCH_CODE)
    print(f"{path.name}: {len(epochs)} epochs; first block {code} from {start:.2f} s to {stop:.2f} s")

    # 2. Synchronised series (devices that could not be aligned are left out).
    streams = synchronised.read(path, DEVICES)
    for device in DEVICES:
        if device not in streams:
            print(f"  {device}: no synchronised series ({aligned[device]['method']})")

    # 3. The same epoch on every device.
    epoch = {device: stream.between(start, stop) for device, stream in streams.items()}
    for device, stream in epoch.items():
        rate = (len(stream.time) - 1) / (stream.time[-1] - stream.time[0])
        print(f"  {device:8s} {len(stream.time):7d} samples x {len(stream.labels):2d} channels, "
              f"{rate:7.1f} Hz, aligned by: {aligned[device]['method']}")

    if args.no_plot:
        return

    # 4. One channel of each device, on the shared time axis. The median of each channel is removed for the
    #    plot only: the EEG is DC-coupled and carries electrode offsets of several millivolts, so a high-pass
    #    filter is needed before any analysis (Usage Notes of the paper).
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(epoch), 1, sharex=True, figsize=(9, 2.2 * len(epoch)), constrained_layout=True)
    for ax, (device, stream) in zip(np.atleast_1d(axes), epoch.items()):
        label = CHANNELS[device]
        samples = stream.channel(label)
        ax.plot(stream.time - start, samples - np.nanmedian(samples), lw=0.5)
        ax.set_ylabel(f"{label}\n({stream.units[stream.labels.index(label)]}, median removed)")
        ax.set_title(device, loc="left", fontsize=9)
    np.atleast_1d(axes)[-1].set_xlabel(f"time from the start of epoch {code} (s)")
    fig.suptitle(path.name)
    plt.show()


if __name__ == "__main__":
    main()
