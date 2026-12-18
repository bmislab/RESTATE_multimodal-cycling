# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Pedal revolutions from the orientation quaternion of a MUOVI probe.

Each probe carries an inertial unit that delivers its orientation as a unit quaternion (``M*_IMU_1..4`` =
W, X, Y, Z; 16,384 counts = 1). On the thigh, the orientation oscillates once per revolution of the pedals.

1. Samples with a quaternion whose norm is below half the median are left out; the others are normalised
   and given the same sign (W >= 0).
2. The rotation of each sample relative to the mean orientation is converted to a rotation vector, and the
   vector is projected on its first principal component: a signed angle that oscillates once per
   revolution.
3. The angle is resampled at 50 Hz and band-pass filtered between 0.15 and 3 Hz (second-order Butterworth,
   zero phase), which covers 9 to 180 revolutions per minute.
4. A revolution starts each time the angle rises above +20% of the 90th percentile of its absolute value,
   after having fallen below -20% (an upward crossing with hysteresis); revolutions whose period is outside 0.5 to 1.6 times the median period
   (split by a gap in the data, or a missed crossing) are left out.

No published standard exists for this step; the values above were chosen for this dataset, and the detection
is checked in the passive trials, in which the motor imposes the cadence.
The start of a revolution is a crossing of the angle of that probe, not a fixed crank angle such as top
dead centre: it differs between probes and can differ between recordings.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

RESAMPLE_HZ = 50.0
BAND_HZ = (0.15, 3.0)
HYSTERESIS = 0.2
PERIOD_RANGE = (0.5, 1.6)


def _multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a.T
    w2, x2, y2, z2 = b.T
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=1)


def pedalling_angle(time: np.ndarray, quaternion: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Signed angle (degrees) that oscillates once per revolution, at 50 Hz: (time, angle), or None.

    time : seconds of each sample; quaternion : samples x 4 (W, X, Y, Z), NaN where the probe lost samples.
    """
    keep = np.isfinite(quaternion).all(axis=1)
    t, q = time[keep], quaternion[keep].astype(np.float64)
    if len(t) < 2:
        return None
    norm = np.linalg.norm(q, axis=1)
    good = norm > 0.5 * np.median(norm)
    t, q = t[good], q[good] / norm[good, None]
    if t[-1] - t[0] < 60.0:
        return None
    q[q[:, 0] < 0] *= -1
    mean = q.mean(axis=0)
    mean /= np.linalg.norm(mean)
    relative = _multiply(np.tile(mean * np.array([1, -1, -1, -1]), (len(q), 1)), q)
    relative[relative[:, 0] < 0] *= -1
    v = relative[:, 1:]
    s = np.linalg.norm(v, axis=1)
    rotation = v * (2 * np.arctan2(s, relative[:, 0]) / np.maximum(s, 1e-12))[:, None]
    rotation -= rotation.mean(axis=0)
    _, _, vt = np.linalg.svd(rotation[::20], full_matrices=False)
    angle = np.degrees(rotation @ vt[0])
    uniform = np.arange(t[0], t[-1], 1.0 / RESAMPLE_HZ)
    sos = signal.butter(2, BAND_HZ, btype="band", fs=RESAMPLE_HZ, output="sos")
    return uniform, signal.sosfiltfilt(sos, np.interp(uniform, t, angle))


def revolutions(time: np.ndarray, angle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start and stop times (s) of each revolution, from the upward crossings with hysteresis."""
    amplitude = np.percentile(np.abs(angle), 90)
    up, down = angle > HYSTERESIS * amplitude, angle < -HYSTERESIS * amplitude
    state, crossings = 0, []
    for i in range(len(angle)):
        if state <= 0 and up[i]:
            crossings.append(time[i])
            state = 1
        elif state >= 0 and down[i]:
            state = -1
    crossings = np.asarray(crossings)
    if len(crossings) < 6:
        return np.array([]), np.array([])
    period = np.diff(crossings)
    ok = (period > PERIOD_RANGE[0] * np.median(period)) & (period < PERIOD_RANGE[1] * np.median(period))
    return crossings[:-1][ok], crossings[1:][ok]
