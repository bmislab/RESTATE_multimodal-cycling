# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Tools to read the multimodal cycling dataset and to reproduce its technical validation.

Modules
-------
dataset    locate the recordings and read their streams (read-only).
counters   turn the hardware sample counters of the devices into continuous sample indices.
pulses     find the synchronisation pulses that each device recorded.
alignment  line between the clocks of two devices, and its error on pulses left out of the fit.
probes     pulses of the two trigger trains in the MUOVI probes and in the SyncStation.
"""
