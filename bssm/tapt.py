"""Unlabeled task-adaptive pretraining with guarded signal membership."""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from .data import PretrainSegment, normalize_trial, read_channel_vocab
from .finetune import fit_euclidean_alignment, make_splits
from .migration import OPENBMI62
from .signal_processing import process_signal
from .train import CropDataset

_MEMBERSHIP = {}

@dataclass(frozen=True)
class TaptSegment(PretrainSegment):
    trial_index: int = -1
    session: int = 1
    guard_digest: str = ""


def _metadata_dataset(root, dataset_id):
    from .finetune import DownstreamDataset
    directory = Path(root) / "downstream" / dataset_id
    vocabulary = read_channel_vocab(str(root))
    channels = json.loads((directory / "channels.json").read_text(encoding="utf-8-sig"))
    names, ids = channels["channel_names"], channels["channel_ids"]
    if not isinstance(names, list) or not names or len(names) != len(set(names)):
        raise ValueError("TAPT requires unique ordered downstream channels")
    if any(name not in vocabulary for name in names):
        raise ValueError("TAPT channel is absent from global vocabulary")
    expected_ids = tuple(vocabulary.index(name) for name in names)
    if ids is not None and tuple(ids) != expected_ids:
        raise ValueError("TAPT channel IDs disagree with global vocabulary")
    trials = pd.read_csv(directory / "trials.csv", dtype={"subject_id": str})
    required = {"index", "subject_id", "session", "label"}
    if not required.issubset(trials) or trials[list(required)].isnull().any().any():
        raise ValueError("TAPT trial metadata is incomplete")
    if not np.array_equal(trials["index"].to_numpy(), np.arange(len(trials))):
        raise ValueError("TAPT metadata row IDs must enumerate epochs.npy")
    if not set(trials["session"]).issubset({1, 2}):
        raise ValueError("TAPT sessions must be 1 or 2")
    return DownstreamDataset(Path(root), dataset_id, None, trials,
        tuple(names), expected_ids, tuple(vocabulary))


def tapt_sampling_config(records, config, downstream_mass=0.2):
    """Give downstream rows exactly 20% mass in every eligible context plan."""
    if downstream_mass != 0.2:
        raise ValueError("TAPT fixes downstream sampling mass at 20%")
    train = [record for record in records if record.split == "train"]
    downstream = [record for record in train if isinstance(record, TaptSegment)]
    ordinary = [record for record in train if not isinstance(record, TaptSegment)]
    if not downstream or not ordinary:
        raise ValueError("TAPT requires Corpus-2 and downstream training records")
    if any(record.length < config.pretrain_max_patches * config.patch_size for record in train):
        raise ValueError("TAPT mass must remain constant at every curriculum context")
    weights = dict(config.dataset_weights)
    ordinary_mass = sum(weights.get(record.dataset, 1.) for record in ordinary)
    if not math.isfinite(ordinary_mass) or ordinary_mass <= 0:
        raise ValueError("Corpus-2 must have positive finite sampling mass")
    per_trial = ordinary_mass * downstream_mass / (1 - downstream_mass) / len(downstream)
    for dataset_id in {record.dataset for record in downstream}:
        weights[dataset_id] = per_trial
    return replace(config, dataset_weights=weights)


def assert_tapt_record(record):
    """Reject invalid membership and identity before opening or slicing mmap."""
    if not isinstance(record, TaptSegment):
        raise ValueError("TAPT downstream reads require a TaptSegment")
    guard = _MEMBERSHIP.get(record.path)
    if guard is None or record.guard_digest != guard["digest"]:
        raise ValueError("TAPT read lacks its verified metadata guard")
    if record.session != 1 or record.trial_index in guard["session2"]:
        raise ValueError("TAPT cannot read Session 2")
    if record.trial_index in guard["forbidden"]:
        raise ValueError("TAPT cannot read any protocol's test row")
    if record.trial_index not in guard["allowed"]:
        raise ValueError("TAPT row is outside its allowed candidates")
    if guard["identities"][record.trial_index] != (record.subject, record.session):
        raise ValueError("TAPT row subject/session identity differs")
    if record.channel_ids != guard["channel_ids"] or record.channels != guard["channels"]:
        raise ValueError("TAPT row channels differ from verified metadata")
    if record.start != 125 or record.length != 1000 or record.n_samples != 1250:
        raise ValueError("TAPT must use cue-relative [0,4) seconds")
    if record.split != "train" or record.corpus != 2 or record.dataset != guard["dataset"]:
        raise ValueError("TAPT downstream rows may only enter stage-2 TAPT training")


class TaptDataset(CropDataset):
    """Guarded EEG pretraining reader; EA is restricted to allowed S1 rows.

    Corpus-2's ordinary pretraining recordings retain CropDataset's
    processing unchanged. Downstream signals use CAR, then subject EA, then
    crop normalization. EA fits on [0,4) s exactly as downstream fitting does.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.reference != "car":
            raise ValueError("TAPT EA requires CAR before alignment")
        self.downstream = [record for record in self.records if isinstance(record, TaptSegment)]
        for record in self.downstream:
            assert_tapt_record(record)
        self.guards = {record.path: _MEMBERSHIP[record.path] for record in self.downstream}
        distributed = dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if distributed else 0
        payload = [None]
        if rank == 0:
            try:
                payload[0] = {"matrices": self._fit_ea()}
            except Exception as error:
                if not distributed:
                    raise
                payload[0] = {"error": "%s: %s" % (type(error).__name__, error)}
        if distributed:
            dist.broadcast_object_list(payload, src=0)
        if "error" in payload[0]:
            raise ValueError("TAPT EA fit failed: " + payload[0]["error"])
        self.alignment_matrices = payload[0]["matrices"]

    def _read_full(self, record):
        # This check precedes both the mmap open and every physical signal slice.
        assert_tapt_record(record)
        if record.path not in self._arrays:
            array = np.load(record.path, mmap_mode="r", allow_pickle=False)
            guard = self.guards[record.path]
            if (array.dtype != np.float32 or array.ndim != 3
                    or array.shape != (guard["n_trials"], len(record.channels), 1250)):
                raise ValueError("TAPT epochs must be float32 [N,C,1250]")
            self._arrays[record.path] = array
        # Process all available samples before cropping, matching downstream EA.
        whole = np.array(self._arrays[record.path][record.trial_index], dtype=np.float32, copy=True)
        if not np.isfinite(whole).all():
            raise ValueError("TAPT contains nonfinite signal samples")
        processed = process_signal(whole, extra_bandpass=self.extra_bandpass,
                                   reference=self.reference, normalization="none")
        return np.array(processed[:, 125:1125], dtype=np.float32, copy=True)

    def _fit_ea(self):
        groups = {}
        for record in self.downstream:
            groups.setdefault((record.dataset, record.subject), []).append(record)
        matrices = {}
        for key, records in sorted(groups.items()):
            records = sorted(records, key=lambda record: record.trial_index)
            matrices[key] = fit_euclidean_alignment(self._read_full(record) for record in records)
        return matrices

    def __getitem__(self, request):
        index, offset, length, step, last = request
        record = self.records[index]
        if not isinstance(record, TaptSegment):
            return super().__getitem__(request)
        assert_tapt_record(record)
        if offset < 0 or length != 1000 or offset + length > 1000:
            raise ValueError("TAPT requires exactly five patches in [0,4) seconds")
        key = (record.path, record.trial_index)
        if key not in self._processed:
            whole = self._read_full(record)
            self._processed[key] = np.asarray(
                self.alignment_matrices[(record.dataset, record.subject)] @ whole, dtype=np.float32)
            if len(self._processed) > 16:
                self._processed.popitem(last=False)
        self._processed.move_to_end(key)
        x = np.array(self._processed[key][:, offset:offset + length], dtype=np.float32, copy=True)
        return {"x": torch.from_numpy(normalize_trial(x, self.normalization)),
            "channel_ids": record.channel_ids, "corpus": 2, "dataset": record.dataset,
            "step": step, "last": last}



def build_tapt_records(root):
    records = []
    for dataset_id, expected_count in (("bcic2a", 9), ("openbmi", 54)):
        dataset = _metadata_dataset(root, dataset_id)
        if len(dataset.channel_vocab) != 139:
            raise ValueError("TAPT requires the migrated 139-electrode vocabulary")
        if dataset_id == "openbmi" and dataset.channel_names != OPENBMI62:
            raise ValueError("TAPT requires all 62 OpenBMI channels in original order")
        chosen = sorted(set(dataset.trials["subject_id"]))
        if len(chosen) != expected_count:
            raise ValueError("TAPT requires all %d %s subjects" % (expected_count, dataset_id))
        datasets = {protocol: make_splits(dataset, protocol) for protocol in ("sd", "si")}
        forbidden = {int(i) for dataset in datasets.values() for fold in dataset["folds"]
                     for i in fold["test"]}
        session2 = set(np.flatnonzero(dataset.trials["session"].to_numpy() == 2).tolist())
        allowed = sorted(set(np.flatnonzero(dataset.trials["session"].to_numpy() == 1).tolist()) - forbidden)
        if not allowed or set(allowed) & (forbidden | session2):
            raise ValueError("TAPT has invalid eligible rows")
        per_subject = Counter(str(dataset.trials.iloc[i]["subject_id"]) for i in allowed)
        if dataset_id == "openbmi" and (len(allowed) != 9720 or set(per_subject.values()) != {180}):
            raise ValueError("OpenBMI TAPT must select exactly 54 x 180 = 9720 rows")
        path = str(Path(root) / "downstream" / dataset_id / "epochs.npy")
        payload = {"mode": "tapt", "allowed": allowed, "forbidden": sorted(forbidden),
            "session2": sorted(session2), "heldout_folds": [],
            "dataset_split_hashes": {key: value["sha256"] for key, value in datasets.items()}}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        _MEMBERSHIP[path] = {"digest": digest, "allowed": set(allowed),
            "forbidden": forbidden, "session2": session2, "heldout": set(),
            "n_trials": len(dataset.trials), "dataset": "tapt_" + dataset_id,
            "channel_ids": dataset.channel_ids, "channels": dataset.channel_names,
            "identities": {i: (str(dataset.trials.iloc[i]["subject_id"]),
                                int(dataset.trials.iloc[i]["session"])) for i in allowed}}
        for index in allowed:
            row = dataset.trials.iloc[index]
            record = TaptSegment(path, "%s_trial_%d" % (dataset_id, index), "tapt_" + dataset_id,
                2, str(row["subject_id"]), "train", 125, 1000, dataset.channel_names,
                dataset.channel_ids, 1250, index, int(row["session"]), digest)
            assert_tapt_record(record)
            records.append(record)
    return records
