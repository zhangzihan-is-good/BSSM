from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


def normalize_trial(x: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return x
    if mode == "scale_100uV":
        return (x - x.mean(axis=-1, keepdims=True)) / 100.0
    raise ValueError("Unsupported normalization mode %r" % mode)


@dataclass(frozen=True)
class PretrainSegment:
    path: str
    recording_uid: str
    dataset: str
    corpus: int
    subject: str
    split: str
    start: int
    length: int
    channels: Tuple[str, ...]
    channel_ids: Tuple[int, ...]
    n_samples: int = 0


def read_channel_vocab(root: str) -> List[str]:
    vocabulary = json.loads((Path(root) / "channel_vocab.json").read_text(encoding="utf-8-sig"))
    if (not isinstance(vocabulary, list) or not vocabulary
            or any(not isinstance(name, str) or not name for name in vocabulary)
            or len(set(vocabulary)) != len(vocabulary)):
        raise ValueError("channel_vocab.json must be a nonempty list of unique channel names")
    return vocabulary


def read_pretrain_data(root: str, corpora: Sequence[int] = (1, 2)) -> Tuple[List[PretrainSegment], List[str]]:
    """Read recording/segment metadata, leaving signal arrays memory mapped on demand."""
    directory = Path(root).resolve()
    vocabulary = read_channel_vocab(str(directory))
    segments: List[PretrainSegment] = []
    subject_splits: Dict[Tuple[str, str], set] = {}
    expected = ("tuab", "tusz", "tueg", "emobrain", "seed", "bi2015a", "trujillo", "siena",
                "chisco", "grasp", "eegmmi", "kaya2018", "shu", "dreyer2023", "wrc2019", "bciciv1")
    missing = [name for name in expected if any(not (directory / "pretrain" / name / file).is_file()
               for file in ("recordings.csv", "segments.csv"))]
    if missing:
        raise ValueError("Pretraining requires every dataset; missing metadata for: " + ", ".join(missing))
    for dataset_dir in (directory / "pretrain" / name for name in sorted(expected)):
        with (dataset_dir / "recordings.csv").open(encoding="utf-8-sig", newline="") as handle:
            recordings = list(csv.DictReader(handle))
        if not recordings:
            raise ValueError("Dataset has no recordings: " + dataset_dir.name)
        lookup = {}
        for row in recordings:
            uid = row["recording_uid"]
            if uid in lookup:
                raise ValueError("Duplicate recording_uid: %s" % uid)
            lookup[uid] = row
        intervals: Dict[str, List[Tuple[int, int]]] = {}
        with (dataset_dir / "segments.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ValueError("Dataset has no retained segments: " + dataset_dir.name)
        for row in rows:
            recording = lookup[row["recording_uid"]]
            corpus = int(recording["corpus"])
            if corpus not in corpora:
                continue
            uid = row["recording_uid"]
            names = tuple(recording["channel_names"].split(";"))
            ids = tuple(int(value) for value in recording["channel_ids"].split(";"))
            if (len(names) != int(recording["n_channels"]) or len(ids) != len(names)
                    or len(set(ids)) != len(ids)
                    or any(i < 0 or i >= len(vocabulary) or vocabulary[i] != name for i, name in zip(ids, names))):
                raise ValueError("Global channel vocabulary mismatch for %s" % uid)
            if recording["dataset_id"] != dataset_dir.name:
                raise ValueError("dataset_id must match its dataset directory")
            start, length = int(row["start"]), int(row["length"])
            if start < 0 or length != 1000 or start + length > int(recording["n_samples"]):
                raise ValueError("Pretraining segments must be in-bounds 1000-sample windows")
            if row["split"] not in {"train", "val"}:
                raise ValueError("Pretraining split must be train or val")
            if Path(uid).name != uid or uid in {".", ".."}:
                raise ValueError("recording_uid must be a filename stem")
            intervals.setdefault(uid, []).append((start, start + length))
            subject_splits.setdefault((dataset_dir.name, recording["subject_id"]), set()).add(row["split"])
            segments.append(PretrainSegment(str(dataset_dir / "recordings" / (uid + ".npy")),
                uid, dataset_dir.name, corpus, recording["subject_id"], row["split"], start, length, names, ids,
                int(recording["n_samples"])))
        for uid, spans in intervals.items():
            ordered = sorted(spans)
            if any(right[0] < left[1] for left, right in zip(ordered, ordered[1:])):
                raise ValueError("Overlapping pretraining segments in %s" % uid)
    if any(len(values) > 1 for values in subject_splits.values()):
        raise ValueError("Pretraining train/val must be subject-disjoint within each dataset")
    if not segments:
        raise ValueError("No pretraining segments found for corpora %r" % (tuple(corpora),))
    return segments, vocabulary
