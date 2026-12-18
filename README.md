# Multimodal cycling dataset: code

Code of the data descriptor *Synchronised EEG, electrospinography, high-density EMG, skin conductance and
photoplethysmography in cycling*. It contains:

- **`multimodal_cycling`**, a Python package to read the dataset: the synchronised series of every device on
  a common clock, the epochs of the protocol, and the raw streams, counters and pulses;
- **`technical_validation`**, the scripts that produce every figure, table and number of the Technical
  Validation of the paper, and the quality marks stored in the files;
- **`examples`**, a short example that cuts the same epoch from every device;
- **`conversion`**, a converter of the whole dataset to BIDS (EEG, EOG, EDA, PPG, electrospinography and high-density
  EMG), with a check of the result against the NWB files.

The dataset itself (98 NWB files from 11 participants, about 28 GB) is published separately in Zenodo:
https://doi.org/10.5281/zenodo.25167896. The scripts only read it.

## Installation

Tested with Python 3.14, with the versions of the packages in `requirements.txt`. From the root of the
repository:

```
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` gives the exact versions with which the results of the paper were produced.

## Data

Download the dataset from Zenodo and unpack the participant archives into one folder:

```
<data root>/
├── participants.tsv, participants.json, incidences.tsv, incidences.json
└── sub-<code>/sub-<code>_task-<task>[_run-<index>].nwb
```

The scripts look for `<data root>` in the `--data` option, then in the environment variable
`MULTIMODAL_CYCLING_DATA`, then in a folder named `multimodal_cycling_data` next to this repository.

## Quick start

```
python -m examples.read_an_epoch --data <data root>
```

reads one trial, cuts the first block with attention on the pedalling from the EEG, a leg grid and the
Shimmer unit, and plots one channel of each on the same time axis. In code:

```python
import h5py
from multimodal_cycling import dataset, synchronised

path = "<data root>/sub-R17/sub-R17_task-active_run-1.nwb"
streams = synchronised.read(path)                      # {device: Stream(time, data, labels, units)}
with h5py.File(path, "r") as nwb:
    epochs = dataset.read_epochs(nwb)                  # [(code, start, stop), ...] in seconds
    print(synchronised.alignment(nwb)["M3"])           # how probe M3 was placed on the common clock
code, start, stop = next(e for e in epochs if e[0] == "100")
eeg = streams["LiveAmp"].between(start, stop)          # the same epoch on every device
vastus = streams["M3"].between(start, stop)
cz = eeg.channel("Cz")
```

Each device keeps its own sampling rate (LiveAmp 250 Hz, Muovi probes 2000 Hz, Shimmer 256 Hz). Probe
samples are in the order of their hardware counter, with lost samples as NaN. A device that could not be
placed on the common clock has no synchronised series: `synchronised.alignment` gives the reason, and
`incidences.tsv` of the dataset lists every such case. Before an analysis, read the Usage Notes of the paper
(for example, the EEG is DC-coupled and must be high-pass filtered).

## Repository layout

```
multimodal_cycling/          the package
    dataset.py               locate the recordings and read their streams and epochs
    synchronised.py          read the synchronised series of a recording
    common_clock.py          time of every sample of every device on the common clock
    counters.py              hardware sample counters as continuous sample indices
    pulses.py                synchronisation pulses, as each device recorded them
    probes.py                pulses of the two trigger trains in the Muovi probes
    alignment.py             line between two clocks and its error on held-out pulses
    heartbeat.py             the heartbeat as an event shared by two devices
    eeg.py                   filters, reference, spectra and bad channels of the EEG
    emg.py                   leg HD-EMG: single differential and band-pass filter
    emg_quality.py           quality marks of the probes: saturated, flat, atypical amplitude
    ats.py                   removal of the heartbeat from the spinal grids (adaptive template subtraction)
    pedal_cycles.py          pedal revolutions from the orientation of a probe
data_records/                figure_file.py: the figure of the content of the files (Data Records)
technical_validation/        one script per question, grouped by section of the paper
    synchronisation/         T1-T6
    eeg/                     E1-E7
    esg/                     S1-S3
    emg/                     N1-N2, Q1, A1-A2
    eda_ppg/                 D0-D3
    integrity/               C1 and the table of incidences
examples/                    read_an_epoch.py
conversion/                  nwb_to_bids.py and emg_bids.py (to BIDS), bdf.py (BDF writer), verify_bids.py
tests/                       tests of the package on synthetic signals
```

Each script starts with a description of what it computes, its inputs and outputs, and how to run it.

## Reproducing the Technical Validation

All commands are run from the root of the repository. Each script writes its tables to
`results/<section>/` (created on first use). The scripts that read the dataset accept `--data` (or use
`MULTIMODAL_CYCLING_DATA`), and the longer ones accept `--jobs N` to use several processes; the figures and
tables read the tables of earlier steps. Run the steps in the order below.

| Order | Scripts | Paper |
|---|---|---|
| 1 | `technical_validation.synchronisation.t1_pulse_inventory` … `t6_heartbeat` | Synchronisation; table of the alignment |
| 2 | `technical_validation.emg.q1_channel_quality` (about 2 h) | quality marks of the probes; needed by A1, A2 and S2 |
| 3 | `technical_validation.emg.n1_rest_noise`, `n2_rest_spectra`, `a1_activation`, `a2_pedal_cycle` | High-density EMG |
| 4 | `technical_validation.eda_ppg.d0_shimmer_quality`, `d1_eda_ppg` | EDA and PPG; D0 is needed by D2, D3 and S3 |
| 5 | `technical_validation.esg.s1_heartbeat`, `s2_ats` (about 2 h), `s3_example` | Electrospinography |
| 6 | `technical_validation.eda_ppg.d2_ppg_against_esg`, `d3_examples` | EDA and PPG |
| 7 | `technical_validation.eeg.e1_bad_channels` … `e7_alpha_origin` (E6 takes about 25 min with `--jobs 6`), `table_eeg` | EEG and EOG; table of the EEG |
| 8 | `technical_validation.integrity.c1_data_completeness`, `incidences` | data completeness; table of incidences released with the dataset |
| 9 | `figure_synchronisation`, `figure_eeg`, `figure_esg`, `figure_hdemg`, `figure_eda_ppg` (each in its section) | figures of the Technical Validation |
| any | `data_records.figure_file` (reads the dataset only) | figure of the content of the files (Data Records) |

For example:

```
python -m technical_validation.synchronisation.t1_pulse_inventory --data <data root>
python -m technical_validation.eeg.figure_eeg
```

`e2_rest_noise` is kept for comparison only and is not used in the paper (see its description).

## Conversion to BIDS

The dataset is published in NWB, which keeps all devices on a common clock in one file per recording. For
users who work with BIDS, the 77 recordings with a participant can be converted to a BIDS dataset with EEG and
EMG data types:

```
python -m conversion.nwb_to_bids --out <bids folder> --data <data root>
python -m conversion.verify_bids --bids <bids folder> --data <data root>
```

The converter writes the 34 channels of the amplifier in BrainVision format with the 32-bit floats of the NWB
files, so the samples are copied without loss; the epochs as events (`_events.tsv`, placed on the EEG samples
with the common clock); the quality marks of the channels (`status` in `_channels.tsv`); template electrode
positions, because the positions were not digitised; the amplifier, filters, reference and ground in
`_eeg.json`; and the Shimmer unit (PPG as `cardiac`, EDA and acceleration) as `_recording-shimmer_physio.tsv.gz`,
with each sample on a regular grid placed by its tick counter, lost samples as `n/a`, and the rate and start time
measured on the common clock; and each Muovi probe (M1 and M2, electrospinography; M3 and M4, high-density
EMG) as `emg/…_recording-<probe>_emg.bdf`, with the integer counts of the converter (read back as exactly
0.2861 µV per count), the positions of the electrodes in the grid, and lost samples marked with the digital
minimum of the file and listed as `missing_samples` events (never filled). Each device keeps its own file, and
`acq_time` in `_scans.tsv` gives the time of its first sample on the common clock. `verify_bids` reads the result back with MNE-BIDS and checks, recording by recording, that the
samples are identical byte for byte, that every event starts on the right sample with its code, and that the
bad channels are the marked ones, that every Shimmer value is the one of the NWB file in its row, and, for every
probe, that the counts are those of the NWB file and the lost samples are exactly the `missing_samples` events.
The full conversion (77 recordings, 296 probe files, 24.8 GB) passes the official BIDS validator without errors.

## Tests

Each test module runs on its own, for example:

```
python -m tests.test_counters
```

or all of them with `pytest` (`pip install pytest`, then `python -m pytest tests`). The tests use synthetic
signals and do not need the dataset.

## Notes on the raw streams

A row of the SyncStation stream is not one instant: it holds one sample of each probe and one of the
SyncStation itself, each on the clock of its device, and any of them can be missing (zeros). The package
reads every device on the rows that hold its samples and takes its time from its sample counter
(`dataset.read_syncstation`, `counters`). `common_clock` recomputes the synchronised series from the raw
streams, so they can be checked against the pulses and counters in `acquisition/`.

## License

MIT, see `LICENSE`. Some functions are translations of third-party code released under the MIT license;
their notices are in `THIRD_PARTY_NOTICES.md`. The dependencies keep their own licenses (BSD, MIT or
Apache 2.0).

## Citation

If you use this code, please cite the data descriptor and the dataset (see `CITATION.cff`):

- Dataset: Petkov, N. P. *et al.* Synchronised EEG, electrospinography, high-density EMG, skin conductance
  and photoplethysmography in cycling. *Zenodo* https://doi.org/10.5281/zenodo.25167896 (2026).

## Funding

This work was supported by Grant PID2024-156759OB-C31 (Development of a neural interface for lower-limb rehabilitation based on real-time assessment of cognitive and physical status) funded by MICIU/AEI/10.13039/501100011033
and ERDF, EU, and by Grant PREP2024-003039 funded by MICIU/AEI/10.13039/501100011033 and by ESF+.

## Contact

Nikolay P. Petkov (npetkov@umh.es), Brain-Machine Interface Systems Lab, Miguel Hernandez University of
Elche.
