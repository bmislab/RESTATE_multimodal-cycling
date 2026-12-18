# Copyright (c) 2026 Brain-Machine Interface Systems Lab, Miguel Hernandez University of Elche
# SPDX-License-Identifier: MIT
"""Table of the technical validation of the EEG and EOG channels, one row per participant.

Built from the tables written by steps E1, E3, E4 and E5; it does not read the recordings. Run those
steps first.

Columns
    Bad channels      channel-recordings flagged by PREP in the seven recordings of the participant
                      (28 channels x 7 recordings = 196), step E1.
    Alpha change      change of posterior alpha power (8 to 12 Hz) with eyes closed, step E3.
    Alpha peak        frequency of the largest posterior power between 7 and 13 Hz with eyes closed, step E3.
    Blink change      change of power at 1 to 5 Hz of the vertical EOG from rest to blinking, step E4.
    Largest at        scalp channel with the largest blink change, step E4.
    > 100 uV          1 s windows with any good channel above 100 uV peak to peak, all pedalling blocks
                      of the six trials together (rest: the eyes-open epoch), step E5.

Outputs (``results/eeg/``)
    table_eeg.csv  the table, with full precision.
    table_eeg.md   the same table, rounded, as a Markdown table for the manuscript.

Usage, from the root of the repository::

    python -m technical_validation.eeg.table_eeg [--out DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from technical_validation.eeg import shared


def build(out: Path) -> pd.DataFrame:
    def read(name: str) -> pd.DataFrame:
        path = out / name
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run steps E1 to E5 first.")
        return pd.read_csv(path)

    bad, alpha, blinks, amplitude = (read("bad_channels.csv"), read("alpha_reactivity.csv"),
                                     read("blink_response.csv"), read("amplitude_criterion.csv"))
    pooled = (amplitude.assign(condition=amplitude.task.where(amplitude.task == "reference", "trials"))
              .groupby(["participant", "condition"])[["windows", "windows_above"]].sum())
    percent = (100 * pooled.windows_above / pooled.windows).unstack()
    table = pd.DataFrame({
        "participant": alpha.participant,
        "bad_channel_recordings": alpha.participant.map(bad.groupby("participant").bad.sum()),
        "channel_recordings": alpha.participant.map(bad.groupby("participant").size()),
        "alpha_change_db": alpha.posterior_change_db,
        "alpha_peak_hz": alpha.peak_hz,
        "blink_eog_change_db": alpha.participant.map(blinks.set_index("participant").vertical_eog_change_db),
        "blink_largest_channel": alpha.participant.map(blinks.set_index("participant").largest_increase_channel),
        "above_100uv_rest_percent": alpha.participant.map(percent["reference"]),
        "above_100uv_trials_percent": alpha.participant.map(percent["trials"]),
    })
    return table


def signed(value: float) -> str:
    """Number with its sign and one decimal, with a typographic minus."""
    return f"{value:+.1f}".replace("-", "−")


def markdown(table: pd.DataFrame) -> str:
    header = ("| Participant | Bad channels (of 196) | Alpha change (dB) | Alpha peak (Hz) | Blink change, vEOG (dB) "
              "| Blink maximum | > 100 µV at rest (%) | > 100 µV in trials (%) |")
    lines = [header, "|---|---|---|---|---|---|---|---|"]
    for row in table.itertuples(index=False):
        lines.append(f"| sub-{row.participant} | {row.bad_channel_recordings} | {signed(row.alpha_change_db)} | "
                     f"{row.alpha_peak_hz:.1f} | {signed(row.blink_eog_change_db)} | {row.blink_largest_channel} | "
                     f"{row.above_100uv_rest_percent:.1f} | {row.above_100uv_trials_percent:.1f} |")
    lines.append(f"| Median | {table.bad_channel_recordings.median():.0f} | {signed(table.alpha_change_db.median())} | "
                 f"{table.alpha_peak_hz.median():.1f} | {signed(table.blink_eog_change_db.median())} | – | "
                 f"{table.above_100uv_rest_percent.median():.1f} | {table.above_100uv_trials_percent.median():.1f} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=shared.DEFAULT_OUT, help="folder of the tables")
    args = parser.parse_args(argv)
    table = build(args.out)
    table.to_csv(args.out / "table_eeg.csv", index=False)
    text = markdown(table)
    (args.out / "table_eeg.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
