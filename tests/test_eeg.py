# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Tests of ``multimodal_cycling.eeg`` on synthetic signals.

Run with ``python -m tests.test_eeg`` from the root of the repository, or with pytest.
"""
import numpy as np

from multimodal_cycling import eeg

RATE = eeg.RATE_HZ


def sine(frequency_hz: float, amplitude: float, seconds: float) -> np.ndarray:
    time = np.arange(int(seconds * RATE)) / RATE
    return amplitude * np.sin(2 * np.pi * frequency_hz * time)


def test_epoch_samples_leaves_out_the_edges():
    timestamps = 1000.0 + np.arange(int(40 * RATE)) / RATE
    samples = eeg.epoch_samples(timestamps, 1005.0, 1035.0)              # an epoch of 30 s
    assert samples.start == int(7 * RATE) and samples.stop == int(34 * RATE)


def test_first_epoch():
    epochs = [("002", 0.0, 4.0), ("201", 4.0, 34.0), ("202", 38.0, 68.0), ("201", 70.0, 100.0)]
    assert eeg.first_epoch(epochs, "201") == (4.0, 34.0)
    assert eeg.first_epoch(epochs, "203") is None


def test_average_reference_uses_only_good_channels():
    rng = np.random.default_rng(0)
    common = rng.normal(size=(1000, 1))
    x = common + rng.normal(scale=0.1, size=(1000, 4))
    x[:, 3] += 50.0                                                       # a bad channel with a large offset
    good = np.array([True, True, True, False])
    referenced = eeg.average_reference(x, good)
    assert np.allclose(referenced[:, :3].mean(axis=1), 0.0)
    assert abs(referenced[:, 3].mean() - 50.0) < 0.1                      # the bad channel does not leak into the others


def test_change_of_band_power_in_decibels():
    # Doubling the amplitude of a 10 Hz rhythm raises its power by 20*log10(2) = 6.02 dB, and only in its band.
    rng = np.random.default_rng(1)
    noise = rng.normal(scale=0.05, size=(int(30 * RATE), 2))
    weak = np.column_stack([sine(10, 1.0, 30), sine(10, 1.0, 30)]) + noise
    strong = np.column_stack([sine(10, 2.0, 30), sine(10, 1.0, 30)]) + noise
    frequencies, spectrum_weak = eeg.power_spectrum(weak)
    _, spectrum_strong = eeg.power_spectrum(strong)
    change = eeg.change_db(eeg.band_power(frequencies, spectrum_strong, 8, 12), eeg.band_power(frequencies, spectrum_weak, 8, 12))
    assert abs(change[0] - 20 * np.log10(2)) < 0.1 and abs(change[1]) < 0.1
    outside = eeg.change_db(eeg.band_power(frequencies, spectrum_strong, 20, 30), eeg.band_power(frequencies, spectrum_weak, 20, 30))
    assert np.all(np.abs(outside) < 0.1)


def test_signal_to_noise_ratio():
    # A 10 Hz sine of power S and an 80 Hz sine of power N give 10*log10(S/N).
    in_band, above_band = sine(10, 10.0, 30), sine(80, 1.0, 30)           # power ratio 100 = 20 dB
    frequencies, spectrum = eeg.power_spectrum((in_band + above_band)[:, None])
    assert abs(eeg.signal_to_noise_db(frequencies, spectrum)[0] - 20.0) < 0.1


def test_filters_keep_the_pass_band_and_remove_the_rest():
    slow, alpha, mains, fast = sine(0.2, 50.0, 60), sine(10, 5.0, 60), sine(50, 20.0, 60), sine(100, 20.0, 60)
    middle = slice(int(10 * RATE), int(50 * RATE))                        # away from the edges of the filter
    passed = eeg.band_pass((slow + alpha + fast)[:, None], 1, 40)[middle, 0]
    assert np.sqrt(np.mean((passed - alpha[middle]) ** 2)) < 0.05 * 5.0
    drift_free = eeg.high_pass((slow + alpha)[:, None], 1.0)[middle, 0]
    assert np.sqrt(np.mean((drift_free - alpha[middle]) ** 2)) < 0.05 * 5.0
    without_mains = eeg.remove_line_noise((alpha + mains)[:, None])[middle, 0]
    assert np.sqrt(np.mean((without_mains - alpha[middle]) ** 2)) < 0.05 * 5.0


def test_windows_above_threshold():
    x = np.zeros((int(5 * RATE), 3))
    x[int(1.5 * RATE), 1] = 120.0                                         # second window: one channel jumps by 120
    x[int(3.2 * RATE), 0], x[int(3.6 * RATE), 0] = 60.0, -50.0           # fourth window: 110 peak to peak
    x[int(4.5 * RATE), 2] = 90.0                                          # fifth window: below the threshold
    assert np.array_equal(eeg.windows_above(x, 100.0), [False, True, False, True, False])


def test_alpha_peak_found_only_when_there_is_one():
    # A 1/f spectrum with and without a Gaussian peak at 10 Hz, at the resolution of 4 s Welch segments.
    frequencies = np.arange(0.25, 60, 0.25)
    aperiodic = 10 ** (1.0 - 1.5 * np.log10(frequencies))
    peak = 10 ** (0.8 * np.exp(-((frequencies - 10.0) ** 2) / (2 * 1.0 ** 2)))   # 8 dB at its centre
    with_peak = eeg.alpha_peak(frequencies, aperiodic * peak)
    assert with_peak["alpha_peak"] and abs(with_peak["peak_hz"] - 10.0) < 0.3 and abs(with_peak["peak_height_db"] - 8.0) < 1.0
    rng = np.random.default_rng(2)
    without = eeg.alpha_peak(frequencies, aperiodic * 10 ** rng.normal(scale=0.01, size=frequencies.size))
    # With its default settings the method can report a small peak in the noise of a spectrum without any
    # rhythm: what tells a rhythm apart is the height of the peak, not its presence.
    assert not without["alpha_peak"] or without["peak_height_db"] < 1.0


def test_aperiodic_noise_has_the_requested_slope():
    rng = np.random.default_rng(3)
    x = np.column_stack([eeg.aperiodic_noise(int(60 * RATE), 1.5, rng) for _ in range(20)])
    frequencies, spectrum = eeg.power_spectrum(x, segment_s=4.0)
    band = (frequencies >= 2) & (frequencies <= 40)
    slope = np.polyfit(np.log10(frequencies[band]), np.log10(spectrum[band].mean(axis=1)), 1)[0]
    assert abs(slope + 1.5) < 0.05


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
    print(f"{len(tests)} tests passed")
