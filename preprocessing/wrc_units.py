"""Explicit WRC BDF calibration from the official archive's EEG unit table.

Some WRC BDF headers use ``n/a`` physical units.  The same official archive's
``task-motorimagery_channels.tsv`` explicitly declares EEG channels in uV.
Conversion additionally requires the reader's actual per-channel SI factors;
no missing factor is guessed, and unrelated datasets cannot use this override.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def wrc_unit_table(source_file):
    source = Path(source_file)
    parts = source.as_posix().lower()
    if "sourcedata" not in parts or not any(group in parts for group in ("2c dataset", "3c dataset")):
        raise ValueError("WRC unit override is limited to the official sourcedata/cohort tree")
    for base in list(source.parents)[:10]:
        candidate = base / "task-motorimagery_channels.tsv"
        if candidate.is_file():
            with candidate.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            if not rows or not {"name", "type", "units"}.issubset(rows[0]):
                raise ValueError("Official WRC channel table has unknown schema")
            entries = {}
            for row in rows:
                name = row["name"].strip().upper()
                if name in entries:
                    raise ValueError("Duplicate electrode in WRC channel table")
                entries[name] = {key: str(value).strip() for key, value in row.items()}
            return entries
    raise ValueError("Official same-root WRC task-motorimagery_channels.tsv absent; units cannot be inferred")


def wrc_to_microvolts(data_mne, source_file, channel_names, reader_si_factors):
    """Convert calibrated MNE values using verified original reader SI factors.

    ``reader_si_factors`` must correspond exactly to the selected EEG rows and
    be read from MNE's actual EDF/BDF header interpretation.  A factor of 1 for
    an unknown BDF unit means values remain in physical uV numbers, so they are
    retained.  A factor of 1e-6 means MNE already made volts, so multiply 1e6.
    """
    entries = wrc_unit_table(source_file)
    data = np.asarray(data_mne, dtype=np.float64)
    names = [str(name).strip() for name in channel_names]
    factors = np.asarray(reader_si_factors, dtype=np.float64)
    if data.ndim != 2 or len(names) != data.shape[0] or factors.shape != (len(names),):
        raise ValueError("WRC selected rows, names and reader SI factors do not match")
    if not np.isfinite(factors).all() or np.any(factors <= 0):
        raise ValueError("WRC reader SI factors must be explicitly known positive finite values")
    for name, factor in zip(names, factors):
        entry = entries.get(name.upper())
        if entry is None or entry["type"].upper() != "EEG":
            raise ValueError("No official EEG-unit declaration for WRC electrode %s" % name)
        unit = entry["units"].lower().replace("µ", "u").replace("μ", "u")
        if unit != "uv":
            raise ValueError("WRC table does not explicitly declare uV for %s: %r" % (name, entry["units"]))
    return data / factors[:, None]
