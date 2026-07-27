from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


REQUIRED_COLUMNS = {
    "path",
    "label",
    "subject",
    "session",
    "dataset",
    "sampling_rate",
    "channels",
}

IMPLEMENTATION_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = IMPLEMENTATION_ROOT / "dataset"

STANDARD_1020 = (
    "FP1", "FPZ", "FP2",
    "AF9", "AF7", "AF5", "AF3", "AF1", "AFZ", "AF2", "AF4", "AF6", "AF8", "AF10",
    "F9", "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8", "F10",
    "FT9", "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8", "FT10",
    "T9", "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "T8", "T10",
    "TP9", "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8", "TP10",
    "P9", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8", "P10",
    "PO9", "PO7", "PO5", "PO3", "PO1", "POZ", "PO2", "PO4", "PO6", "PO8", "PO10",
    "O1", "OZ", "O2", "O9", "CB1", "CB2",
    "IZ", "O10", "T3", "T5", "T4", "T6", "M1", "M2", "A1", "A2",
    "CFC1", "CFC2", "CFC3", "CFC4", "CFC5", "CFC6", "CFC7", "CFC8",
    "CCP1", "CCP2", "CCP3", "CCP4", "CCP5", "CCP6", "CCP7", "CCP8",
    "T1", "T2", "FTT9H", "TTP7H", "TPP9H", "FTT10H", "TPP8H", "TPP10H",
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
)


def resolve_dataset_root(dataset_root: Optional[str] = None) -> Path:
    root = DEFAULT_DATASET_ROOT if dataset_root is None else Path(dataset_root)
    return root.expanduser().resolve()


def resolve_manifest_path(path: str, dataset_root: Optional[str] = None) -> Path:
    source = Path(path).expanduser()
    if source.is_absolute():
        return source.resolve()
    return (resolve_dataset_root(dataset_root) / source).resolve()


def normalize_channel_name(name: str) -> str:
    return name.strip().upper().replace(" ", "").replace("_", "").replace("−", "-")


def channel_names_to_ids(channels: Sequence[str]) -> torch.Tensor:
    lookup = {normalize_channel_name(name): index for index, name in enumerate(STANDARD_1020)}
    identifiers = []
    for name in channels:
        normalized = normalize_channel_name(name)
        if normalized not in lookup:
            raise ValueError(
                "Channel %r is not in LaBraM's standard_1020 list; add an "
                "explicit verified mapping before training." % name
            )
        identifiers.append(lookup[normalized])
    return torch.tensor(identifiers, dtype=torch.long)


def infer_channel_sides(channels: Sequence[str]) -> torch.Tensor:
    sides = []
    for name in channels:
        normalized = normalize_channel_name(name)
        if "-" in normalized:
            sides.append(0.5)
            continue
        if normalized.endswith("Z"):
            sides.append(0.5)
            continue
        digits = "".join(character for character in normalized if character.isdigit())
        if not digits:
            sides.append(0.5)
        else:
            sides.append(0.0 if int(digits) % 2 else 1.0)
    return torch.tensor(sides, dtype=torch.float32)


@dataclass(frozen=True)
class TrialRecord:
    path: str
    label: int
    subject: str
    session: str
    dataset: str
    sampling_rate: float
    channels: Tuple[str, ...]


def read_manifest(
    path: str,
    dataset_root: Optional[str] = None,
) -> List[TrialRecord]:
    root = resolve_dataset_root(dataset_root)
    manifest = resolve_manifest_path(path, dataset_root)
    rows: List[TrialRecord] = []
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError("Manifest is missing columns: %s" % sorted(missing))
        for line_number, row in enumerate(reader, start=2):
            trial_path = Path(row["path"])
            if not trial_path.is_absolute():
                trial_path = (root / trial_path).resolve()
                try:
                    trial_path.relative_to(root)
                except ValueError as exc:
                    raise ValueError(
                        "Relative trial path escapes dataset root at manifest line %d"
                        % line_number
                    ) from exc
            channels = tuple(x.strip() for x in row["channels"].split(";") if x.strip())
            if not channels:
                raise ValueError("No channels at manifest line %d" % line_number)
            rows.append(
                TrialRecord(
                    path=str(trial_path),
                    label=int(row["label"]),
                    subject=str(row["subject"]),
                    session=str(row["session"]),
                    dataset=str(row["dataset"]),
                    sampling_rate=float(row["sampling_rate"]),
                    channels=channels,
                )
            )
    if not rows:
        raise ValueError("Manifest contains no trials")
    return rows


def _load_trial(path: str, array_key: str = "x") -> np.ndarray:
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".npy":
        array = np.load(source, allow_pickle=False)
    elif suffix == ".npz":
        with np.load(source, allow_pickle=False) as archive:
            if array_key not in archive:
                raise KeyError("%s does not contain key %r" % (source, array_key))
            array = archive[array_key]
    elif suffix in {".pt", ".pth"}:
        obj = torch.load(source, map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            obj = obj[array_key]
        array = obj.detach().cpu().numpy() if torch.is_tensor(obj) else np.asarray(obj)
    elif suffix == ".mat":
        try:
            from scipy.io import loadmat
        except ImportError as exc:
            raise ImportError("scipy is required for .mat files") from exc
        payload = loadmat(source)
        if array_key not in payload:
            raise KeyError("%s does not contain key %r" % (source, array_key))
        array = payload[array_key]
    else:
        raise ValueError("Unsupported trial format: %s" % suffix)
    array = np.asarray(array, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError("%s must have shape [channels, time], got %r" % (source, array.shape))
    return array


def normalize_trial(x: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return x
    if mode != "trial_channel_zscore":
        raise ValueError("Unknown normalization mode %r" % mode)
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    return (x - mean) / np.maximum(std, 1e-6)


class ManifestEEGDataset(Dataset):
    def __init__(
        self,
        records: Sequence[TrialRecord],
        indices: Optional[Sequence[int]] = None,
        normalization: str = "trial_channel_zscore",
        array_key: str = "x",
    ) -> None:
        self.records = list(records)
        self.indices = list(range(len(records))) if indices is None else list(indices)
        self.normalization = normalization
        self.array_key = array_key

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> Dict[str, object]:
        index = self.indices[item]
        record = self.records[index]
        x = _load_trial(record.path, self.array_key)
        if x.shape[0] != len(record.channels):
            raise ValueError(
                "%s has %d channels but manifest lists %d"
                % (record.path, x.shape[0], len(record.channels))
            )
        if not np.isfinite(x).all():
            raise ValueError("%s contains NaN or Inf values" % record.path)
        x = normalize_trial(x, self.normalization)
        return {
            "x": torch.from_numpy(x),
            "label": torch.tensor(record.label, dtype=torch.long),
            "index": index,
            "subject": record.subject,
            "session": record.session,
            "dataset": record.dataset,
            "sampling_rate": record.sampling_rate,
            "channels": record.channels,
        }


def collate_trials(batch: Sequence[Dict[str, object]]) -> Dict[str, object]:
    shapes = {tuple(item["x"].shape) for item in batch}
    montages = {tuple(item["channels"]) for item in batch}
    sampling_rates = {float(item["sampling_rate"]) for item in batch}
    if len(shapes) != 1:
        raise ValueError("A minibatch must contain one EEG shape; got %r" % sorted(shapes))
    if len(montages) != 1:
        raise ValueError("A minibatch must contain one channel montage")
    if len(sampling_rates) != 1:
        raise ValueError("A minibatch must contain one sampling rate")
    return {
        "x": torch.stack([item["x"] for item in batch]),
        "label": torch.stack([item["label"] for item in batch]),
        "index": torch.tensor([int(item["index"]) for item in batch], dtype=torch.long),
        "subject": [str(item["subject"]) for item in batch],
        "session": [str(item["session"]) for item in batch],
        "dataset": [str(item["dataset"]) for item in batch],
        "sampling_rate": sampling_rates.pop(),
        "channels": montages.pop(),
    }


def inspect_manifest(
    path: str,
    array_key: str = "x",
    dataset_root: Optional[str] = None,
) -> Dict[str, object]:
    root = resolve_dataset_root(dataset_root)
    manifest = resolve_manifest_path(path, dataset_root)
    records = read_manifest(str(manifest), str(root))
    problems: List[str] = []
    shapes: Dict[str, int] = {}
    montages: Dict[str, int] = {}
    labels: Dict[int, int] = {}
    subjects = set()
    sessions = set()
    datasets = set()
    rates = set()
    for idx, record in enumerate(records):
        source = Path(record.path)
        if not source.exists():
            problems.append("missing file at row %d: %s" % (idx + 2, source))
            continue
        try:
            x = _load_trial(str(source), array_key)
        except Exception as exc:
            problems.append("cannot load row %d (%s): %s" % (idx + 2, source, exc))
            continue
        shape_key = "%dx%d" % x.shape
        shapes[shape_key] = shapes.get(shape_key, 0) + 1
        montage_key = ";".join(record.channels)
        montages[montage_key] = montages.get(montage_key, 0) + 1
        if x.shape[0] != len(record.channels):
            problems.append(
                "channel mismatch row %d: array=%d manifest=%d"
                % (idx + 2, x.shape[0], len(record.channels))
            )
        if not np.isfinite(x).all():
            problems.append("NaN/Inf at row %d" % (idx + 2))
        labels[record.label] = labels.get(record.label, 0) + 1
        subjects.add(record.subject)
        sessions.add(record.session)
        datasets.add(record.dataset)
        rates.add(record.sampling_rate)
    return {
        "dataset_root": str(root),
        "manifest": str(manifest),
        "n_trials": len(records),
        "n_subjects": len(subjects),
        "subjects": sorted(subjects),
        "sessions": sorted(sessions),
        "datasets": sorted(datasets),
        "sampling_rates": sorted(rates),
        "label_counts": labels,
        "shape_counts": shapes,
        "montage_counts": {"n_unique": len(montages), "counts": montages},
        "protocol_checks": {
            "sd10_possible": all(count >= 10 for count in labels.values()),
            "si_possible": len(sessions) >= 2,
            "loso_possible": len(subjects) >= 3,
        },
        "problems": problems,
        "status": "ok" if not problems else "failed",
    }


class SyntheticEEGDataset(Dataset):
    def __init__(
        self,
        n_trials: int,
        channels: int,
        timepoints: int,
        classes: int,
        sampling_rate: int,
        seed: int = 0,
    ) -> None:
        generator = torch.Generator().manual_seed(seed)
        time = torch.arange(timepoints, dtype=torch.float32) / sampling_rate
        trials = []
        labels = []
        for idx in range(n_trials):
            label = idx % classes
            base = 0.2 * torch.randn(channels, timepoints, generator=generator)
            frequency = 10.0 if label % 2 == 0 else 20.0
            side = slice(0, max(1, channels // 2)) if label < 2 else slice(channels // 2, channels)
            base[side] += 0.8 * torch.sin(2 * math.pi * frequency * time)
            trials.append(base)
            labels.append(label)
        self.x = torch.stack(trials)
        self.y = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int) -> Dict[str, object]:
        return {
            "x": self.x[index],
            "label": self.y[index],
            "index": index,
            "subject": "synthetic-%02d" % (index % 4),
            "session": str(index % 2 + 1),
            "dataset": "synthetic-smoke-only",
            "sampling_rate": 250.0,
            "channels": tuple("C%d" % i for i in range(self.x.shape[1])),
        }
