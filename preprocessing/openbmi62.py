"""62-channel OpenBMI preprocessing entry point.

There is deliberately no performance/sanity evaluation entry point.  A session
run writes only subject/session shards; --assemble requires all 108 shards and
retains the original subject -> session -> run -> trial global row order.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.io import loadmat

import downstream as shared


CHANNELS = """FP1 FP2 F7 F3 FZ F4 F8 FC5 FC1 FC2 FC6 T7 C3 CZ C4 T8
TP9 CP5 CP1 CP2 CP6 TP10 P7 P3 PZ P4 P8 PO9 O1 OZ O2 PO10
FC3 FC4 C5 C1 C2 C6 CP3 CPZ CP4 P1 P2 POZ FT9 FTT9H TTP7H
TP7 TPP9H FT10 FTT10H TPP8H TP8 TPP10H F9 F10 AF7 AF3 AF4 AF8 PO3 PO4""".split()
ADDED_CHANNELS = ["TPP9H", "TPP10H"]
PARAMETERS = dict(shared.PARAMETERS, version="openbmi62_v1",
                  channel_names=CHANNELS, performance_evaluation=False)


def prepare_vocabulary(old_vocab, root):
    """Write only the specified append-only vocabulary into the new data root."""
    root, old_vocab = Path(root).resolve(), Path(old_vocab).resolve()
    if root == old_vocab.parent:
        raise ValueError("62-channel output must use a new root; old data is read-only")
    previous = json.loads(old_vocab.read_text(encoding="utf-8-sig"))
    if (not isinstance(previous, list) or len(previous) != 137
            or len(set(previous)) != 137 or any(x in previous for x in ADDED_CHANNELS)):
        raise ValueError("Expected the original unique 137-entry vocabulary")
    vocabulary = previous + ADDED_CHANNELS
    if not set(CHANNELS).issubset(vocabulary):
        raise ValueError("The append-only vocabulary does not cover the 62-channel montage")
    target = root / "channel_vocab.json"
    if target.exists():
        if json.loads(target.read_text(encoding="utf-8-sig")) != vocabulary:
            raise ValueError("Existing vocabulary differs from the prescribed 139 electrode IDs")
        return vocabulary
    # Match the electrode-migration vocabulary bytes, including the newline.
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_bytes((json.dumps(vocabulary, indent=2) + "\n").encode("utf-8"))
    os.replace(temporary, target)
    return vocabulary


def select_channels(source_channels):
    """Require, and retain, the raw published montage's exact original order."""
    names = [str(x).upper() for x in np.asarray(source_channels).reshape(-1)]
    if names != CHANNELS:
        raise ValueError("OpenBMI raw channel order differs from the prescribed 62-channel montage")
    return list(range(62)), names


def read_openbmi62(path, subject, session):
    # Signal processing, event/label parsing and cue conversion are the same as
    # the shared downstream reader, using the complete published montage.
    output, rows = [], []
    for run_number, variable in enumerate(("EEG_MI_train", "EEG_MI_test"), start=1):
        mat = loadmat(path, variable_names=[variable], simplify_cells=True)
        run = mat[variable]
        picks, channels = select_channels(run["chan"])
        sfreq = float(run["fs"])
        if sfreq != 1000:
            raise ValueError(f"OpenBMI expected 1000 Hz, got {sfreq}")
        raw = np.asarray(run["x"])
        if raw.ndim != 2 or raw.shape[1] != 62:
            raise ValueError("OpenBMI x shape mismatch")
        labels = shared.openbmi_labels(run)
        onsets = np.asarray(run["t"]).reshape(-1).astype(np.int64)
        smt = np.asarray(run["smt"])
        if smt.shape != (4000, 100, 62) or len(onsets) != 100:
            raise ValueError(f"OpenBMI run shape mismatch: {smt.shape}")
        alignment_max = 0.0
        for i, onset in enumerate(onsets):
            delta = np.max(np.abs(smt[:, i, picks] - raw[onset:onset + 4000, picks]))
            alignment_max = max(alignment_max, float(delta))
        if alignment_max > 1e-5:
            raise ValueError(f"OpenBMI t/smt continuous alignment mismatch {alignment_max}")
        selected = np.asarray(raw[:, picks].T, dtype=np.float64)
        data = shared.process_signal(selected, sfreq, 60)
        cues = np.rint(onsets * 250 / sfreq).astype(np.int64)
        output.append(shared.extract_epochs(data, cues))
        for i, (cue, label) in enumerate(zip(cues, labels)):
            rows.append({"subject_id": subject, "session": session, "run": run_number,
                         "trial_in_session": (run_number - 1) * 100 + i + 1,
                         "label": int(label), "label_name": shared.LABEL_NAMES["openbmi"][label],
                         "cue_onset_sample": int(cue)})
        del mat, run, raw, selected, data, smt
    return np.concatenate(output), rows


def one_file(job):
    source, subject, session, shard_dir = job
    source, shard_dir = Path(source), Path(shard_dir)
    identity = shared.source_identity([source])
    name = f"s{subject}_session{session}"
    meta_path, data_path = shard_dir / f"{name}.json", shard_dir / f"{name}.npy"
    if meta_path.exists() or data_path.exists():
        if not (meta_path.exists() and data_path.exists()):
            raise ValueError(f"Incomplete existing shard: {name}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        array = np.load(data_path, mmap_mode="r", allow_pickle=False)
        if (meta.get("source_identity") != identity or meta.get("parameters") != PARAMETERS or
                array.shape != (200, 62, 1250) or array.dtype != np.float32):
            raise ValueError(f"Existing shard identity/shape mismatch: {name}")
        return
    array, rows = read_openbmi62(source, subject, session)
    if array.shape != (200, 62, 1250) or array.dtype != np.float32:
        raise ValueError(f"Unexpected 62-channel shard shape/dtype: {array.shape}/{array.dtype}")
    nonfinite = int(np.count_nonzero(~np.all(np.isfinite(array), axis=(1, 2))))
    if nonfinite:
        raise ValueError(f"Nonfinite trials in new shard: {name}")
    meta = {"dataset": "openbmi", "subject_id": subject, "session": session,
            "source_identity": identity, "parameters": PARAMETERS, "trials": rows,
            "nonfinite_trials": nonfinite}
    shared.write_npy(data_path, array)
    shared.atomic_json(meta_path, meta)


def discover_jobs(raw_root, root, sessions=(1, 2)):
    if not sessions or len(set(sessions)) != len(sessions) or not set(sessions).issubset({1, 2}):
        raise ValueError("sessions must be a unique nonempty selection of 1 and/or 2")
    shard_dir = Path(root) / "downstream" / "openbmi" / "_shards"
    jobs = []
    for session in sessions:
        for subject in range(1, 55):
            path = Path(raw_root) / "openbmi" / f"session{session}" / f"s{subject}" / f"sess{session:02d}_subj{subject:02d}_EEG_MI.mat"
            if not path.is_file():
                raise FileNotFoundError(path)
            jobs.append((str(path), f"{subject:02d}", session, str(shard_dir)))
    shard_dir.mkdir(parents=True, exist_ok=True)
    return jobs


def assemble(root):
    """Combine all sessions once; partial S1 data is never compactly renumbered."""
    root = Path(root)
    destination = root / "downstream" / "openbmi"
    vocab = json.loads((root / "channel_vocab.json").read_text(encoding="utf-8-sig"))
    if len(vocab) != 139 or vocab[-2:] != ADDED_CHANNELS:
        raise ValueError("Expected append-only 139-entry vocabulary")
    results = []
    for subject in range(1, 55):
        for session in (1, 2):
            name = f"s{subject:02d}_session{session}"
            meta_path = destination / "_shards" / f"{name}.json"
            data_path = destination / "_shards" / f"{name}.npy"
            if not meta_path.is_file() or not data_path.is_file():
                raise ValueError(f"All 108 shards are required before global assembly: missing {name}")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (meta.get("parameters") != PARAMETERS or meta.get("subject_id") != f"{subject:02d}"
                    or meta.get("session") != session or len(meta.get("trials", [])) != 200
                    or meta.get("nonfinite_trials") != 0
                    or meta.get("source_identity") != shared.source_identity([Path(x["path"]) for x in meta.get("source_identity", [])])):
                raise ValueError(f"Shard metadata/identity mismatch: {name}")
            shard = np.load(data_path, mmap_mode="r", allow_pickle=False)
            if shard.shape != (200, 62, 1250) or shard.dtype != np.float32:
                raise ValueError(f"Shard shape/dtype mismatch: {name}")
            results.append((meta, data_path))
    rows = []
    index = 0
    for meta, data_path in results:
        for row in meta["trials"]:
            rows.append({"index": index, **row})
            index += 1
    counts = Counter((row["subject_id"], row["session"], row["label"]) for row in rows)
    if len(counts) != 216 or set(counts.values()) != {100}:
        raise ValueError("Per-subject/session/class trial counts differ from 100")
    ids = [vocab.index(name) for name in CHANNELS]
    if shared.completed_outputs(destination, (21600, 62, 1250), CHANNELS, ids, rows, [path for _, path in results]):
        print('openbmi: assembled outputs already complete', flush=True)
        return {"n_trials": 21600}
    tmp = destination / "epochs.npy.tmp"
    array = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(21600, 62, 1250))
    index = 0
    for meta, data_path in results:
        shard = np.load(data_path, mmap_mode="r", allow_pickle=False)
        array[index:index + 200] = shard
        index += 200
    array.flush()
    del array
    os.replace(tmp, destination / "epochs.npy")
    temporary = destination / "trials.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=shared.TRIAL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, destination / "trials.csv")
    shared.atomic_json(destination / "channels.json", {"channel_names": CHANNELS,
                       "channel_ids": ids})
    counts = Counter((r["subject_id"], r["session"], r["label"]) for r in rows)
    if len(counts) != 216 or set(counts.values()) != {100}:
        raise ValueError("Per-subject/session/class trial counts differ from 100")
    return {"n_trials": 21600}


def run(raw_root, root, old_vocab, sessions=(1, 2), workers=4, do_assemble=False):
    if not 1 <= workers <= 47:
        raise ValueError("workers must be in [1,47]")
    prepare_vocabulary(old_vocab, root)
    jobs = discover_jobs(raw_root, root, sessions)
    started = time.monotonic()
    completed = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(one_file, job) for job in jobs]):
            future.result()
            completed += 1
            if completed % workers == 0 or completed == len(jobs):
                shared.progress('openbmi', completed, len(jobs), started)
    return assemble(root) if do_assemble else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--old-vocab", required=True)
    parser.add_argument("--sessions", type=int, nargs="+", choices=[1, 2], default=[1, 2])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--assemble", action="store_true")
    args = parser.parse_args()
    run(args.raw_root, args.root, args.old_vocab, tuple(args.sessions), args.workers, args.assemble)


if __name__ == "__main__":
    main()
