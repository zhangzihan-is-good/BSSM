from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from .data import TrialRecord


def _validation_split(indices: Sequence[int], labels: Sequence[int], seed: int) -> Dict[str, List[int]]:
    indices = np.asarray(indices, dtype=int)
    labels = np.asarray(labels, dtype=int)
    if len(indices) < 4 or len(np.unique(labels)) < 2:
        return {"train": indices.tolist(), "val": []}
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    try:
        train_local, val_local = next(splitter.split(indices, labels))
    except ValueError:
        return {"train": indices.tolist(), "val": []}
    return {"train": indices[train_local].tolist(), "val": indices[val_local].tolist()}


def make_sd10(records: Sequence[TrialRecord], seed: int = 0) -> List[Dict[str, object]]:
    folds: List[Dict[str, object]] = []
    subjects = sorted({r.subject for r in records})
    for subject in subjects:
        subject_indices = [
            i for i, record in enumerate(records)
            if record.subject == subject and str(record.session) == "1"
        ]
        labels = np.asarray([records[i].label for i in subject_indices])
        if len(subject_indices) < 10 or min(np.bincount(labels)) < 10:
            raise ValueError("Subject %s cannot support stratified 10-fold SD" % subject)
        splitter = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
        for fold_id, (train_local, test_local) in enumerate(
            splitter.split(np.asarray(subject_indices), labels)
        ):
            train_indices = np.asarray(subject_indices)[train_local]
            test_indices = np.asarray(subject_indices)[test_local]
            val = _validation_split(
                train_indices,
                [records[i].label for i in train_indices],
                seed + fold_id,
            )
            folds.append(
                {
                    "id": "%s_sd_fold%02d" % (subject, fold_id),
                    "subject": subject,
                    "protocol": "sd10",
                    "train": val["train"],
                    "val": val["val"],
                    "test": test_indices.tolist(),
                }
            )
    return folds


def make_si(records: Sequence[TrialRecord], seed: int = 0) -> List[Dict[str, object]]:
    folds: List[Dict[str, object]] = []
    for subject in sorted({r.subject for r in records}):
        train_indices = [
            i for i, record in enumerate(records)
            if record.subject == subject and str(record.session) == "1"
        ]
        test_indices = [
            i for i, record in enumerate(records)
            if record.subject == subject and str(record.session) == "2"
        ]
        if not train_indices or not test_indices:
            raise ValueError("Subject %s requires both Session 1 and Session 2" % subject)
        val = _validation_split(
            train_indices,
            [records[i].label for i in train_indices],
            seed,
        )
        folds.append(
            {
                "id": "%s_si" % subject,
                "subject": subject,
                "protocol": "si",
                "train": val["train"],
                "val": val["val"],
                "test": test_indices,
            }
        )
    return folds


def make_loso(records: Sequence[TrialRecord], seed: int = 0) -> List[Dict[str, object]]:
    subjects = sorted({r.subject for r in records})
    if len(subjects) < 3:
        raise ValueError("LOSO requires at least three subjects for train/val/test separation")
    folds: List[Dict[str, object]] = []
    for held_out_idx, test_subject in enumerate(subjects):
        remaining = [s for s in subjects if s != test_subject]
        val_subject = remaining[held_out_idx % len(remaining)]
        train_subjects = [s for s in remaining if s != val_subject]
        folds.append(
            {
                "id": "%s_loso" % test_subject,
                "subject": test_subject,
                "protocol": "loso",
                "train_subjects": train_subjects,
                "val_subjects": [val_subject],
                "test_subjects": [test_subject],
                "train": [i for i, r in enumerate(records) if r.subject in train_subjects],
                "val": [i for i, r in enumerate(records) if r.subject == val_subject],
                "test": [i for i, r in enumerate(records) if r.subject == test_subject],
            }
        )
    return folds


def make_cross_dataset(
    records: Sequence[TrialRecord],
    seed: int = 0,
) -> List[Dict[str, object]]:
    datasets = sorted({r.dataset for r in records})
    if len(datasets) < 2:
        raise ValueError("Cross-dataset evaluation requires at least two datasets")
    folds: List[Dict[str, object]] = []
    for fold_index, test_dataset in enumerate(datasets):
        source_datasets = [name for name in datasets if name != test_dataset]
        source_subjects = sorted(
            {
                (r.dataset, r.subject)
                for r in records
                if r.dataset in source_datasets
            }
        )
        if len(source_subjects) < 2:
            raise ValueError(
                "Cross-dataset evaluation requires at least two source subjects"
            )
        rng = np.random.default_rng(seed + fold_index)
        val_dataset, val_subject = source_subjects[
            int(rng.integers(0, len(source_subjects)))
        ]
        train = [
            i
            for i, record in enumerate(records)
            if record.dataset in source_datasets
            and (record.dataset, record.subject) != (val_dataset, val_subject)
        ]
        val = [
            i
            for i, record in enumerate(records)
            if (record.dataset, record.subject) == (val_dataset, val_subject)
        ]
        test = [
            i
            for i, record in enumerate(records)
            if record.dataset == test_dataset
        ]
        if not train or not val or not test:
            raise ValueError("Cross-dataset fold %s is empty" % test_dataset)
        folds.append(
            {
                "id": "%s_cross_dataset" % test_dataset,
                "protocol": "cross_dataset",
                "target_dataset": test_dataset,
                "train_datasets": source_datasets,
                "val_subjects": ["%s:%s" % (val_dataset, val_subject)],
                "train": train,
                "val": val,
                "test": test,
            }
        )
    return folds


def make_splits(records: Sequence[TrialRecord], protocol: str, seed: int = 0) -> Dict[str, object]:
    if protocol == "sd10":
        folds = make_sd10(records, seed)
    elif protocol == "si":
        folds = make_si(records, seed)
    elif protocol == "loso":
        folds = make_loso(records, seed)
    elif protocol == "cross_dataset":
        folds = make_cross_dataset(records, seed)
    else:
        raise ValueError("Unknown protocol %r" % protocol)
    payload: Dict[str, object] = {
        "protocol": protocol,
        "seed": seed,
        "n_records": len(records),
        "folds": folds,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def save_splits(payload: Dict[str, object], path: str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_splits(path: str) -> Dict[str, object]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
