# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Tests of the window test of T5 (Shimmer offset): ``t5_shimmer.densest_window``.

Run with ``python -m tests.test_shimmer_window`` from the root of the repository, or with pytest.
"""
import numpy as np

from technical_validation.synchronisation.t5_shimmer import densest_window


def test_window_keeps_the_cluster_and_leaves_random_falls_out():
    rng = np.random.default_rng(0)
    cluster = 44.0 + rng.normal(0, 2.0, 40)           # flashes seen: delays around 44 ms
    random = rng.uniform(0, 500, 20)                  # disturbed stretch: falls at random
    values = np.concatenate([random, cluster])
    inside = densest_window(values, 20.0)
    assert inside[20:].all()                          # every flash of the cluster is kept
    assert inside[:20].sum() <= 2                     # at most a couple of random falls land in the window by chance
    assert abs(np.median(values[inside]) - 44.0) < 1.0


def test_window_width_is_inclusive():
    values = np.array([10.0, 29.0, 30.0, 200.0])       # 30 is exactly 20 ms after 10
    assert densest_window(values, 20.0).tolist() == [True, True, True, False]


if __name__ == "__main__":
    test_window_keeps_the_cluster_and_leaves_random_falls_out()
    test_window_width_is_inclusive()
    print("ok")
