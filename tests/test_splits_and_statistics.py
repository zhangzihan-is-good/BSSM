from pathlib import Path

import numpy as np
import pandas as pd

from bssm.analysis import run_statistics, sd_si_difference_in_differences
from bssm.data import DEFAULT_DATASET_ROOT, TrialRecord, read_manifest
from bssm.splits import make_cross_dataset, make_loso, make_si


def make_records():
    records = []
    for subject in ("S1", "S2", "S3", "S4"):
        for session in ("1", "2"):
            for trial in range(8):
                records.append(
                    TrialRecord(
                        path="/not/read/%s_%s_%d.npy" % (subject, session, trial),
                        label=trial % 2,
                        subject=subject,
                        session=session,
                        dataset="demo",
                        sampling_rate=250.0,
                        channels=("C3", "C4"),
                    )
                )
    return records


def test_si_and_loso_are_subject_disjoint():
    records = make_records()
    for fold in make_si(records):
        assert set(fold["train"]).isdisjoint(fold["test"])
    for fold in make_loso(records):
        train_subjects = {records[i].subject for i in fold["train"]}
        val_subjects = {records[i].subject for i in fold["val"]}
        test_subjects = {records[i].subject for i in fold["test"]}
        assert train_subjects.isdisjoint(val_subjects)
        assert train_subjects.isdisjoint(test_subjects)
        assert val_subjects.isdisjoint(test_subjects)


def test_statistics_use_paired_subjects(tmp_path: Path):
    rows = []
    for subject_index in range(8):
        for seed in (0, 1):
            rows.extend(
                [
                    {
                        "model": "BSSM",
                        "dataset": "demo",
                        "protocol": "si",
                        "subject": "S%d" % subject_index,
                        "seed": seed,
                        "accuracy": 0.80 + subject_index * 0.005,
                        "macro_f1": 0.79 + subject_index * 0.005,
                    },
                    {
                        "model": "LaBraM",
                        "dataset": "demo",
                        "protocol": "si",
                        "subject": "S%d" % subject_index,
                        "seed": seed,
                        "accuracy": 0.77 + subject_index * 0.005,
                        "macro_f1": 0.76 + subject_index * 0.005,
                    },
                ]
            )
    source = tmp_path / "metrics.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    result = run_statistics(str(source), "BSSM", str(tmp_path / "stats"), seed=5)
    assert len(result) == 2
    assert set(result["n_subjects"]) == {8}
    assert np.all(result["mean_paired_difference"] > 0)
    assert (tmp_path / "stats" / "paired_statistics.csv").exists()


def test_manifest_paths_resolve_from_dataset_root(tmp_path: Path):
    dataset_root = tmp_path / "dataset"
    trial_dir = dataset_root / "processed" / "demo"
    trial_dir.mkdir(parents=True)
    trial = trial_dir / "trial.npy"
    np.save(trial, np.zeros((2, 16), dtype=np.float32))
    manifest = dataset_root / "manifests" / "demo.csv"
    manifest.parent.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "path": "processed/demo/trial.npy",
                "label": 0,
                "subject": "S1",
                "session": "1",
                "dataset": "demo",
                "sampling_rate": 250,
                "channels": "C3;C4",
            }
        ]
    ).to_csv(manifest, index=False)
    records = read_manifest("manifests/demo.csv", str(dataset_root))
    assert Path(records[0].path) == trial.resolve()


def test_cross_dataset_holds_out_entire_dataset():
    records = []
    for dataset in ("A", "B", "C"):
        for subject in ("S1", "S2"):
            for trial in range(4):
                records.append(
                    TrialRecord(
                        path="/not/read/%s_%s_%d.npy"
                        % (dataset, subject, trial),
                        label=trial % 2,
                        subject=subject,
                        session="1",
                        dataset=dataset,
                        sampling_rate=250.0,
                        channels=("C3", "C4"),
                    )
                )
    for fold in make_cross_dataset(records, seed=4):
        train_datasets = {records[i].dataset for i in fold["train"]}
        val_datasets = {records[i].dataset for i in fold["val"]}
        test_datasets = {records[i].dataset for i in fold["test"]}
        assert test_datasets == {fold["target_dataset"]}
        assert fold["target_dataset"] not in train_datasets
        assert fold["target_dataset"] not in val_datasets


def test_default_dataset_root_and_sd_si_estimand():
    implementation_root = Path(__file__).resolve().parents[1]
    assert DEFAULT_DATASET_ROOT == implementation_root / "dataset"
    rows = []
    for subject in ("S1", "S2", "S3", "S4"):
        for model in ("BSSM", "LaBraM"):
            for protocol in ("sd10", "si"):
                value = 0.85
                if protocol == "si":
                    value -= 0.05 if model == "BSSM" else 0.10
                rows.append(
                    {
                        "model": model,
                        "dataset": "demo",
                        "protocol": protocol,
                        "subject": subject,
                        "seed": 0,
                        "accuracy": value,
                        "macro_f1": value,
                    }
                )
    result = sd_si_difference_in_differences(
        pd.DataFrame(rows),
        "BSSM",
        "LaBraM",
        "accuracy",
        seed=0,
    )
    assert len(result) == 1
    assert result[0]["status"] == "ok"
    assert np.isclose(result[0]["mean_paired_difference"], -0.05)
