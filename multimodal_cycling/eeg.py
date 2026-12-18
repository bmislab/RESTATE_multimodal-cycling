# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Signal operations shared by the validation of the EEG and EOG channels of the LiveAmp.

The LiveAmp stream holds 28 scalp channels, labelled with their 10-10 position, and four
electrooculography (EOG) channels: ``EOG_VU`` and ``EOG_VD`` above and below the right eye,
``EOG_HR`` and ``EOG_HL`` at the outer canthi. All of them are in microvolts, at 250 Hz, referenced
to the left earlobe and recorded without a high-pass filter.

Every analysis follows the same steps: filter the whole recording, re-reference the scalp channels
to the average of the channels that are not flagged as bad, cut the part of an epoch that is free
of the transition from the previous instruction, and estimate the power spectrum with Welch's
method.
"""
from __future__ import annotations

import h5py
import numpy as np
from scipy import signal

from . import dataset

RATE_HZ = dataset.LIVEAMP_RATE_HZ
EOG_LABELS = ("EOG_VU", "EOG_VD", "EOG_HR", "EOG_HL")
POSTERIOR = ("P3", "Pz", "POz", "P4")        # the most posterior positions of the montage
FRONTAL = ("AF3", "AF4")                     # the most anterior positions of the montage

SKIP_AFTER_START_S = 2.0                     # part of each epoch left out after its start...
SKIP_BEFORE_STOP_S = 1.0                     # ...and before its end
WELCH_SEGMENT_S = 2.0                        # segment of the power spectra (0.5 Hz resolution)
FILTER_ORDER = 4                             # Butterworth, applied forwards and backwards

# Bad-channel detection: the PREP pipeline with its default parameters.
LINE_FREQUENCIES_HZ = (50.0, 100.0)          # mains frequency and its harmonic below the Nyquist frequency
PREP_RANDOM_SEED = 435656                    # fixes the random subsets of RANSAC, so that the result repeats
PREP_CRITERIA = ("nan", "flat", "deviation", "hf_noise", "correlation", "SNR", "dropout", "ransac")


def read_liveamp(nwb: h5py.File) -> tuple[np.ndarray, list[str], dict[str, np.ndarray], np.ndarray]:
    """Read the scalp and EOG channels of a recording.

    Returns
    -------
    eeg : samples x channels, microvolts, as recorded.
    labels : 10-10 position of each column of ``eeg``.
    eog : ``{label: samples}`` for the four EOG channels.
    timestamps : Lab Streaming Layer time stamp (s) of every sample.
    """
    names = dataset.channel_labels(nwb, dataset.LIVEAMP)
    labels = dataset.eeg_labels(nwb)
    data = nwb[f"acquisition/{dataset.LIVEAMP}/data"][()].astype(np.float64)
    eeg = data[:, [names.index(label) for label in labels]]
    eog = {label: data[:, names.index(label)] for label in EOG_LABELS}
    return eeg, labels, eog, dataset.read_timestamps(nwb, dataset.LIVEAMP)


def first_epoch(epochs: list[tuple[str, float, float]], code: str) -> tuple[float, float] | None:
    """Start and stop of the first epoch with a given code, or ``None`` if the recording has none."""
    return next(((start, stop) for tag, start, stop in epochs if tag == code), None)


def epoch_samples(timestamps: np.ndarray, start: float, stop: float) -> slice:
    """Samples of an epoch, without its first 2 s and its last second."""
    first, last = np.searchsorted(timestamps, [start + SKIP_AFTER_START_S, stop - SKIP_BEFORE_STOP_S])
    return slice(int(first), int(last))


def band_pass(x: np.ndarray, low_hz: float, high_hz: float, rate_hz: float = RATE_HZ) -> np.ndarray:
    """Zero-phase Butterworth band-pass filter along the first axis."""
    sos = signal.butter(FILTER_ORDER, [low_hz, high_hz], btype="band", fs=rate_hz, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0)


def high_pass(x: np.ndarray, cutoff_hz: float, rate_hz: float = RATE_HZ) -> np.ndarray:
    """Zero-phase Butterworth high-pass filter along the first axis."""
    sos = signal.butter(FILTER_ORDER, cutoff_hz, btype="high", fs=rate_hz, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0)


def remove_line_noise(x: np.ndarray, rate_hz: float = RATE_HZ, quality: float = 30.0) -> np.ndarray:
    """Zero-phase notch filters at the mains frequency and its harmonic."""
    for frequency in LINE_FREQUENCIES_HZ:
        b, a = signal.iirnotch(frequency, quality, rate_hz)
        x = signal.filtfilt(b, a, x, axis=0)
    return x


def average_reference(x: np.ndarray, good: np.ndarray) -> np.ndarray:
    """Subtract from every channel the mean of the channels marked in the boolean array ``good``."""
    return x - x[:, good].mean(axis=1, keepdims=True)


def power_spectrum(x: np.ndarray, rate_hz: float = RATE_HZ,
                   segment_s: float = WELCH_SEGMENT_S) -> tuple[np.ndarray, np.ndarray]:
    """Power spectral density of each column with Welch's method (Hann segments of 2 s by default, 50 % overlap).

    Returns the frequencies (Hz) and the spectra (frequencies x channels).
    """
    return signal.welch(x, rate_hz, nperseg=int(segment_s * rate_hz), axis=0)


def spectral_model(frequencies: np.ndarray, spectrum: np.ndarray, fit_range_hz: tuple[float, float] = (2.0, 40.0)):
    """Parameterise a power spectrum (Donoghue et al., 2020) with the default settings of ``fooof`` 1.1.

    Returns the fitted ``fooof.FOOOF`` model: ``model.freqs``, ``model.power_spectrum`` (log10 power),
    ``model.fooofed_spectrum_`` (the full fit) and ``model.aperiodic_params_``.
    """
    import warnings
    with warnings.catch_warnings():                               # fooof 1.1 announces its successor, specparam
        warnings.simplefilter("ignore", DeprecationWarning)
        from fooof import FOOOF

    model = FOOOF(verbose=False)
    model.fit(np.asarray(frequencies), np.asarray(spectrum), list(fit_range_hz))
    return model


def aperiodic_fit(model) -> np.ndarray:
    """Aperiodic (1/f) component of a fitted spectral model, in log10 power, at ``model.freqs``."""
    offset, exponent = model.aperiodic_params_                    # 'fixed' mode: offset and exponent
    return offset - exponent * np.log10(model.freqs)


def alpha_peak(frequencies: np.ndarray, spectrum: np.ndarray, fit_range_hz: tuple[float, float] = (2.0, 40.0),
               alpha_hz: tuple[float, float] = (8.0, 12.0)) -> dict:
    """Look for an alpha peak above the aperiodic (1/f) component of one power spectrum.

    The spectrum is parameterised with the method of Donoghue et al. (Nat. Neurosci. 23, 1655-1665,
    2020), implemented in the ``fooof`` package (version 1.1), with its default settings, between 2
    and 40 Hz. Its default minimum peak width, 0.5 Hz, requires a frequency resolution of 0.25 Hz or
    finer, that is, Welch segments of at least 4 s.

    Returns whether a peak was found with its centre between 8 and 12 Hz and, for the largest of
    them, its centre (Hz) and its height above the aperiodic component (dB); also the R-squared of
    the fit and the exponent of the aperiodic component.

    With these default settings the method also reports small peaks in spectra that have no rhythm
    at all, so the presence of a peak alone does not show a rhythm: its height has to be compared with
    that of the peaks found in aperiodic noise (``aperiodic_noise``) analysed in the same way.
    """
    model = spectral_model(frequencies, spectrum, fit_range_hz)
    peaks = model.get_params("peak_params")                       # centre (Hz), height (log10 power), width (Hz)
    peaks = np.atleast_2d(peaks) if np.size(peaks) else np.empty((0, 3))
    in_alpha = peaks[(peaks[:, 0] >= alpha_hz[0]) & (peaks[:, 0] <= alpha_hz[1])]
    largest = in_alpha[np.argmax(in_alpha[:, 1])] if len(in_alpha) else None
    return dict(alpha_peak=largest is not None,
                peak_hz=float(largest[0]) if largest is not None else np.nan,
                peak_height_db=float(10 * largest[1]) if largest is not None else np.nan,
                fit_r_squared=float(model.get_params("r_squared")),
                aperiodic_exponent=float(model.get_params("aperiodic_params", "exponent")))


def aperiodic_noise(n_samples: int, exponent: float, rng: np.random.Generator, rate_hz: float = RATE_HZ) -> np.ndarray:
    """Gaussian noise whose power spectrum falls as 1/f^exponent, with no rhythm.

    Built in the frequency domain: random complex amplitudes scaled by f^(-exponent/2), so that the
    power follows f^(-exponent), and transformed back to time.
    """
    frequencies = np.fft.rfftfreq(n_samples, 1.0 / rate_hz)
    frequencies[0] = frequencies[1]                               # avoid dividing by zero at 0 Hz
    amplitudes = (rng.normal(size=frequencies.size) + 1j * rng.normal(size=frequencies.size)) * frequencies ** (-exponent / 2)
    return np.fft.irfft(amplitudes, n_samples)


def band_power(frequencies: np.ndarray, spectrum: np.ndarray, low_hz: float, high_hz: float) -> np.ndarray:
    """Mean power of each channel between two frequencies, both included."""
    band = (frequencies >= low_hz) & (frequencies <= high_hz)
    return spectrum[band].mean(axis=0)


def change_db(power: np.ndarray | float, reference_power: np.ndarray | float) -> np.ndarray | float:
    """Power relative to a reference, in decibels."""
    return 10.0 * np.log10(np.asarray(power) / np.asarray(reference_power))


def signal_to_noise_db(frequencies: np.ndarray, spectrum: np.ndarray, signal_band_hz: tuple[float, float] = (1.0, 60.0)) -> np.ndarray:
    """Signal-to-noise ratio of each channel in the frequency domain, in decibels.

    Ratio of the power within the signal band (1 to 60 Hz) to the power above it, up to the Nyquist
    frequency, as defined for the EEG by Ishmakhametov et al. (Sci. Data 13, 1158, 2026).
    """
    in_band = (frequencies >= signal_band_hz[0]) & (frequencies <= signal_band_hz[1])
    above = frequencies > signal_band_hz[1]
    return 10.0 * np.log10(spectrum[in_band].sum(axis=0) / spectrum[above].sum(axis=0))


def windows_above(x: np.ndarray, threshold: float, window_s: float = 1.0, rate_hz: float = RATE_HZ) -> np.ndarray:
    """Whether the peak-to-peak amplitude of any channel exceeds a threshold, in consecutive windows.

    Returns one boolean per complete window of ``x`` (samples x channels).
    """
    length = int(round(window_s * rate_hz))
    count = len(x) // length
    windows = x[:count * length].reshape(count, length, -1)
    return np.ptp(windows, axis=1).max(axis=1) > threshold


def detect_bad_channels(eeg_uv: np.ndarray, labels: list[str], rate_hz: float = RATE_HZ) -> dict[str, list[str]]:
    """Find the bad scalp channels of a recording with the PREP pipeline.

    PREP (Bigdely-Shamlo et al., Front. Neuroinform. 9, 16, 2015) is run with its default parameters
    through pyprep (version 0.10, cited through its Zenodo archive; see the reference list of the paper) in the mode that
    reproduces the original MATLAB implementation. The channels returned are those detected in the
    recorded signals, after removing the trend below 1 Hz and the line noise and before PREP
    re-references the data. Electrode positions are the standard ones of the 10-05 system.

    Returns ``{criterion: [labels]}`` for each criterion of ``PREP_CRITERIA``, plus ``"all"`` with
    the channels flagged by any of them.
    """
    import mne
    from pyprep import PrepPipeline

    mne.set_log_level("ERROR")
    raw = mne.io.RawArray(eeg_uv.T * 1e-6, mne.create_info(list(labels), rate_hz, "eeg"))      # microvolts to volts
    raw.set_montage("standard_1005")
    parameters = {"ref_chs": "eeg", "reref_chs": "eeg", "line_freqs": list(LINE_FREQUENCIES_HZ)}
    pipeline = PrepPipeline(raw, parameters, raw.get_montage(), ransac=True, random_state=PREP_RANDOM_SEED,
                            matlab_strict=True)
    pipeline.fit()
    found = pipeline.noisy_channels_original
    result = {criterion: sorted(found.get(f"bad_by_{criterion}", [])) for criterion in PREP_CRITERIA}
    result["all"] = sorted(found.get("bad_all", []))
    return result
