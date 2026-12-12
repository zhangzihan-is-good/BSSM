"""BCI IV-2a preprocessing, with shared OpenBMI label helpers.

Raw inputs are read without modification. CPU workers write subject/session
shards and assemble the complete dataset in the original trial order.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from core import process_signal


BCIC_CHANNELS = "FZ FC3 FC1 FCZ FC2 FC4 C5 C3 C1 CZ C2 C4 C6 CP3 CP1 CPZ CP2 CP4 P1 PZ P2 POZ".split()
OPENBMI_CHANNELS = "FC5 FC3 FC1 FC2 FC4 FC6 C5 C3 C1 CZ C2 C4 C6 CP5 CP3 CP1 CPZ CP2 CP4 CP6".split()
LABEL_NAMES = {"bcic2a": ["left_hand", "right_hand", "both_feet", "tongue"], "openbmi": ["left_hand", "right_hand"]}
TRIAL_FIELDS = "index subject_id session run trial_in_session label label_name cue_onset_sample".split()
PARAMETERS = {"sfreq": 250, "unit": "uV", "tmin": -.5, "tmax_exclusive": 4.5,
              "cue_index_zero_based": 125, "n_samples": 1250, "reject_artifact_trials": False,
              "storage_dtype": "float32", "normalization": "none", "version": 1}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(tmp, path)


def write_npy(path, array):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    os.replace(tmp, path)


def source_identity(paths):
    return [{"path": str(p), "size": Path(p).stat().st_size, "mtime_ns": Path(p).stat().st_mtime_ns}
            for p in paths]


def progress(dataset, completed, total, started):
    elapsed = time.monotonic() - started
    eta = elapsed * max(0, total - completed) / completed if completed else 0.0
    print('%s: %d/%d files, ETA %.2f h' % (dataset, completed, total, eta / 3600), flush=True)


def completed_outputs(destination, shape, names, ids, rows, shard_paths):
    """Reuse only when shape, rows, IDs and every signal byte match the shards."""
    paths = [destination / name for name in ('epochs.npy', 'trials.csv', 'channels.json')]
    if not all(path.is_file() for path in paths):
        return False
    array = np.load(paths[0], mmap_mode='r', allow_pickle=False)
    if array.shape != shape or array.dtype != np.float32:
        raise ValueError('Existing assembled EEG shape or dtype differs from the expected dataset')
    with paths[1].open(encoding='utf-8', newline='') as stream:
        saved_rows = list(csv.DictReader(stream))
    expected_rows = [{field: str(row[field]) for field in TRIAL_FIELDS} for row in rows]
    if saved_rows != expected_rows:
        raise ValueError('Existing assembled trial rows differ from the source shards')
    if json.loads(paths[2].read_text(encoding='utf-8')) != {'channel_names': names, 'channel_ids': ids}:
        raise ValueError('Existing assembled channel names or IDs differ from the vocabulary')
    offset = 0
    for path in shard_paths:
        shard = np.load(path, mmap_mode='r', allow_pickle=False)
        stop = offset + len(shard)
        if shard.dtype != array.dtype or shard.shape[1:] != array.shape[1:] or stop > len(array):
            raise ValueError('Source shard shape or dtype differs from the assembled dataset')
        if not np.array_equal(array[offset:stop].view(np.uint8), shard.view(np.uint8)):
            return False
        offset = stop
    if offset != len(array):
        raise ValueError('Source shards do not cover the assembled dataset exactly')
    return True


def extract_epochs(signal, cue_samples):
    """Extract exactly [cue-125:cue+1125], without baseline or rejection."""
    signal = np.asarray(signal)
    output = np.empty((len(cue_samples), signal.shape[0], 1250), dtype=np.float32)
    for index, cue in enumerate(cue_samples):
        start = int(cue) - 125
        if start < 0 or start + 1250 > signal.shape[1]:
            raise ValueError(f"Cue {cue} lacks complete [-.5,4.5) s context")
        output[index] = signal[:, start:start + 1250]
        # Equality checks the actual stored samples, rather than only metadata.
        if not np.array_equal(output[index, :, 125], signal[:, int(cue)], equal_nan=True):
            raise AssertionError("Cue sample did not land at epoch index 125")
    return output


def openbmi_labels(run):
    """Derive semantic labels from per-trial names, checking numeric metadata."""
    names = [str(x).strip().lower() for x in np.asarray(run["y_class"]).reshape(-1)]
    if set(names) != {"left", "right"}:
        raise ValueError(f"Unrecognized OpenBMI class names: {set(names)}")
    y = np.array([0 if x == "left" else 1 for x in names], dtype=int)
    decimals = np.asarray(run["y_dec"]).reshape(-1).astype(int)
    declared = {int(row[0]): str(row[1]).strip().lower() for row in np.asarray(run["class"])}
    if any(declared.get(int(code)) != name for code, name in zip(decimals, names)):
        raise ValueError("OpenBMI y_dec/class/y_class disagree")
    logic = np.asarray(run["y_logic"])
    if logic.shape != (2, len(y)) or not np.array_equal(np.argmax(logic, axis=0) + 1, decimals):
        raise ValueError("OpenBMI y_logic disagrees with y_dec")
    if Counter(y) != {0: 50, 1: 50}:
        raise ValueError(f"Expected 50+50 per run, got {Counter(y)}")
    return y


def _read_bcic2a(path, label_path, subject, session):
    import mne
    raw = mne.io.read_raw_gdf(str(path), preload=True, verbose="ERROR")
    sfreq = float(raw.info["sfreq"])
    if sfreq != 250 or len(raw.ch_names) != 25:
        raise ValueError(f"Unexpected BCI2a header: {sfreq}, {raw.ch_names}")
    source_names = raw.ch_names.copy()
    selected = raw.get_data(picks=np.arange(22)) * 1e6  # MNE uses SI volts.
    # GDF run separators are sentinel digital minima rather than EEG. Decode
    # only exact full-channel sentinel stretches; never remove any trial.
    edf = raw._raw_extras[0]
    digital_min = np.asarray(edf.get("digital_min", []))[:22]
    physical_min = np.asarray(edf.get("physical_min", []))[:22]
    sentinel_count = 0
    if physical_min.size == 22:
        # MNE data already converted to volts, while physical_min is header µV.
        sentinel = np.all(np.isclose(selected, physical_min[:, None], rtol=0, atol=1e-6), axis=0)
        sentinel_count = int(sentinel.sum())
        selected[:, sentinel] = np.nan
    events = []
    run_starts = []
    for annotation in raw.annotations:
        try:
            code = int(annotation["description"])
        except ValueError:
            continue
        sample = int(np.rint(annotation["onset"] * sfreq))
        if code == 32766:
            run_starts.append(sample)
        if (session == 1 and code in (769, 770, 771, 772)) or (session == 2 and code == 783):
            events.append((sample, code))
    if len(events) != 288:
        raise ValueError(f"BCI2a {path.name}: expected 288 cues, got {len(events)}")
    if session == 1:
        labels = np.array([code - 769 for _, code in events])
    else:
        labels = np.asarray(loadmat(label_path, simplify_cells=True)["classlabel"]).reshape(-1).astype(int) - 1
    if len(labels) != 288 or Counter(labels) != {0: 72, 1: 72, 2: 72, 3: 72}:
        raise ValueError(f"BCI2a labels mismatch: {Counter(labels)}")
    data = process_signal(selected, sfreq, 50)
    cues = [event[0] for event in events]
    epochs = extract_epochs(data, cues)
    rows = []
    first_cue = cues[0]
    # EOG calibration has a run marker; behavioral runs are the last six.
    task_runs = [x for x in run_starts if x <= cues[-1]][-6:]
    if len(task_runs) != 6 or task_runs[0] > first_cue:
        raise ValueError(f"BCI2a run markers unexpected: {run_starts}")
    for i, (cue, label) in enumerate(zip(cues, labels)):
        run_index = int(np.searchsorted(task_runs, cue, side="right"))
        rows.append({"subject_id": subject, "session": session, "run": run_index,
                     "trial_in_session": i + 1, "label": int(label),
                     "label_name": LABEL_NAMES["bcic2a"][label], "cue_onset_sample": int(cue)})
    if Counter(row["run"] for row in rows) != {i: 48 for i in range(1, 7)}:
        raise ValueError("BCI2a task-run assignment does not give six runs of 48")
    return epochs, rows


def _one_file(job):
    dataset, source, labels, subject, session, shard_dir = job
    source, shard_dir = Path(source), Path(shard_dir)
    identity = source_identity([source] + ([Path(labels)] if labels else []))
    name = f"s{subject}_session{session}"
    meta_path, data_path = shard_dir / f"{name}.json", shard_dir / f"{name}.npy"
    expected = 288
    channels = 22
    if meta_path.exists() and data_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        array = np.load(data_path, mmap_mode="r", allow_pickle=False)
        if (meta.get("source_identity") == identity and meta.get("parameters") == PARAMETERS and
                array.shape == (expected, channels, 1250) and array.dtype == np.float32):
            return {"subject": subject, "session": session, "meta": str(meta_path), "data": str(data_path)}
    array, rows = _read_bcic2a(source, labels, subject, session)
    if array.shape != (expected, channels, 1250):
        raise ValueError(f"Unexpected shard shape {array.shape}")
    nonfinite = int(np.count_nonzero(~np.all(np.isfinite(array), axis=(1, 2))))
    meta = {"dataset": dataset, "subject_id": subject, "session": session, "source_identity": identity,
            "parameters": PARAMETERS, "trials": rows, "nonfinite_trials": nonfinite}
    write_npy(data_path, array)
    atomic_json(meta_path, meta)
    return {"subject": subject, "session": session, "meta": str(meta_path), "data": str(data_path)}


def discover_jobs(dataset, raw_root, root, source_root):
    raw_root, root, source_root = Path(raw_root), Path(root), Path(source_root)
    shard_dir = root / "downstream" / dataset / "_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    available = defaultdict(list)
    for p in source_root.rglob("*.gdf"):
        available[p.name].append(p)
    for subject in range(1, 10):
        for session, suffix in ((1, "T"), (2, "E")):
            name = f"A{subject:02d}{suffix}.gdf"
            paths = available[name]
            if len(paths) != 1:
                raise ValueError(f"Expected unique {name}, found {paths}")
            labels = raw_root / "bcic2a" / "E_labels" / f"A{subject:02d}E.mat" if session == 2 else None
            if labels is not None and not labels.is_file():
                raise FileNotFoundError(labels)
            jobs.append((dataset, str(paths[0]), str(labels) if labels else None, f"{subject:02d}", session, str(shard_dir)))
    return jobs


def assemble(dataset, root, results):
    root = Path(root)
    destination = root / "downstream" / dataset
    names = BCIC_CHANNELS
    vocab = json.loads((root / "channel_vocab.json").read_text(encoding="utf-8"))
    ids = [vocab.index(ch) for ch in names]
    results = sorted(results, key=lambda item: (int(item["subject"]), int(item["session"])))
    total = len(results) * 288
    all_rows = []
    index, nonfinite = 0, 0
    for result in results:
        meta = json.loads(Path(result["meta"]).read_text(encoding="utf-8"))
        for row in meta["trials"]:
            all_rows.append({"index": index, **row})
            index += 1
        nonfinite += meta["nonfinite_trials"]
    counts = Counter((row["subject_id"], row["session"], row["label"]) for row in all_rows)
    passed = len(counts) == 9 * 2 * 4 and set(counts.values()) == {72}
    if not passed or nonfinite:
        raise ValueError(f"Downstream validation failed: counts={passed}, nonfinite_trials={nonfinite}")
    shape = (total, len(names), 1250)
    if completed_outputs(destination, shape, names, ids, all_rows, [item["data"] for item in results]):
        print('bcic2a: assembled outputs already complete', flush=True)
        return {"n_trials": total}
    path = destination / "epochs.npy"
    temporary = path.with_name(path.name + ".tmp")
    array = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=shape)
    index = 0
    for result in results:
        shard = np.load(result["data"], mmap_mode="r", allow_pickle=False)
        array[index:index + len(shard)] = shard
        index += len(shard)
    array.flush()
    del array
    os.replace(temporary, path)
    csv_tmp = destination / "trials.csv.tmp"
    with csv_tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=TRIAL_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)
    os.replace(csv_tmp, destination / "trials.csv")
    atomic_json(destination / "channels.json", {"channel_names": names, "channel_ids": ids})
    return {"n_trials": total}


def run(dataset, raw_root, root, source_root, workers=4):
    if not 1 <= workers <= 47:
        raise ValueError("workers must be in [1,47], plus one coordinator, at most 48 processes")
    jobs = discover_jobs(dataset, raw_root, root, source_root)
    results = []
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_one_file, job) for job in jobs]
        for future in as_completed(futures):
            results.append(future.result())
            if len(results) % workers == 0 or len(results) == len(jobs):
                progress(dataset, len(results), len(jobs), started)
    return assemble(dataset, root, results)
