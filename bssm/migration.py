"""Electrode append-only electrode vocabulary/checkpoint migration.

The established 137 electrode IDs remain intact. Only the two appended IDs
are initialized, using the three nearest existing standard_1005 positions.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .config import BSSMConfig


ADDED_CHANNELS = ("TPP9H", "TPP10H")
OPENBMI62 = tuple(("FP1 FP2 F7 F3 FZ F4 F8 FC5 FC1 FC2 FC6 T7 C3 CZ C4 T8 "
    "TP9 CP5 CP1 CP2 CP6 TP10 P7 P3 PZ P4 P8 PO9 O1 OZ O2 PO10 "
    "FC3 FC4 C5 C1 C2 C6 CP3 CPZ CP4 P1 P2 POZ FT9 FTT9H TTP7H "
    "TP7 TPP9H FT10 FTT10H TPP8H TP8 TPP10H F9 F10 AF7 AF3 AF4 AF8 PO3 PO4").split())
RULE = "MNE standard_1005 Cartesian Euclidean nearest 3 existing electrodes; arithmetic mean"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def standard_positions():
    import mne
    montage = mne.channels.make_standard_montage("standard_1005")
    return {name.upper(): np.asarray(value, dtype=np.float64)
            for name, value in montage.get_positions()["ch_pos"].items()}


def tensor_sha256(tensor):
    data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


def nearest_neighbors(vocabulary, positions=None):
    positions = standard_positions() if positions is None else positions
    if len(vocabulary) != 137 or len(set(vocabulary)) != 137 or any(
            channel in vocabulary for channel in ADDED_CHANNELS):
        raise ValueError("Electrode requires exactly the unchanged original 137-channel vocabulary")
    candidates = [name for name in vocabulary if name.upper() in positions]
    if len(candidates) < 3:
        raise ValueError("Fewer than three original electrodes have standard_1005 coordinates")
    result = {}
    for name in ADDED_CHANNELS:
        if name not in positions:
            raise ValueError("standard_1005 lacks required electrode " + name)
        ranked = sorted(((float(np.linalg.norm(positions[old.upper()] - positions[name])),
                          vocabulary.index(old), old) for old in candidates))
        result[name] = {"ids": [index for _, index, _ in ranked[:3]],
                        "names": [old for _, _, old in ranked[:3]],
                        "distances_m": [distance for distance, _, _ in ranked[:3]]}
    return result


def migrate_state(state, neighbors):
    """Extend every axis indexed by the original 137 electrode IDs.

    The current architectures contain only channel_embedding.weight. Detecting
    all 137-sized axes also prevents an unhandled future electrode table from
    silently remaining at the old capacity. Non-electrode tensors are copied
    exactly, and every original slice is checked byte for byte.
    """
    migrated, tables = {}, {}
    for key, tensor in state.items():
        if not torch.is_tensor(tensor):
            raise ValueError("Model state contains a non-tensor: " + key)
        axes = [axis for axis, width in enumerate(tensor.shape) if width == 137]
        value = tensor.clone()
        for axis in axes:
            rows = [value.index_select(axis, torch.tensor(neighbors[name]["ids"],
                    device=value.device)).mean(axis, keepdim=True) for name in ADDED_CHANNELS]
            value = torch.cat([value] + rows, dim=axis)
        original = value[tuple(slice(0, 137) if axis in axes else slice(None)
                               for axis in range(value.ndim))]
        if tensor_sha256(original) != tensor_sha256(tensor):
            raise ValueError("Original tensor values changed: " + key)
        migrated[key] = value
        if axes:
            tables[key] = {"axes": axes, "old_shape": list(tensor.shape),
                           "new_shape": list(value.shape), "old_values_bitwise_equal": True,
                           "old_values_sha256": tensor_sha256(tensor),
                           "new_original_slice_sha256": tensor_sha256(original)}
    if "channel_embedding.weight" not in tables:
        raise ValueError("Required electrode embedding table was not found")
    return migrated, tables


def migrate_checkpoint(checkpoint, vocabulary, neighbors, kind):
    if checkpoint.get("kind") != kind or checkpoint.get("channel_vocab") != vocabulary:
        raise ValueError("Source checkpoint kind or original vocabulary differs")
    config = BSSMConfig(**checkpoint["config"])
    if config.num_channels != 137:
        raise ValueError("Source checkpoint capacity is not 137")
    state, tables = migrate_state(checkpoint["model"], neighbors)
    output = dict(checkpoint)
    output["model"] = state
    output["config"] = {**checkpoint["config"], "num_channels": 139}
    output["channel_vocab"] = vocabulary + list(ADDED_CHANNELS)
    output["electrode_migration"] = {"version": 1, "rule": RULE,
        "old_vocab_size": 137, "new_vocab_size": 139, "neighbors": neighbors,
        "original_rows_bitwise_equal": True, "tables": tables,
        "initialization_only": True}
    return output, tables


def migrate(vocab_path, tokenizer_path, init_path, output):
    output = Path(output)
    if output.exists():
        raise ValueError("Migration output must be a new directory")
    vocabulary = json.loads(Path(vocab_path).read_text(encoding="utf-8-sig"))
    neighbors = nearest_neighbors(vocabulary)
    output.mkdir(parents=True)
    receipt = {"version": 1, "rule": RULE, "source_sha_verified": True,
        "source_expected_sha256": sha256(init_path),
        "original_137_ids_unchanged": True, "neighbors": neighbors,
        "sources": {}, "outputs": {}}
    for label, source, filename, kind in (("tokenizer", tokenizer_path, "tokenizer139.pt", "tokenizer"),
                                          ("stage2", init_path, "stage2_139.pt", "stage2")):
        checkpoint = torch.load(source, map_location="cpu", weights_only=False)
        migrated, tables = migrate_checkpoint(checkpoint, vocabulary, neighbors, kind)
        target = output / filename
        torch.save(migrated, target)
        receipt["sources"][label] = {"path": str(Path(source).resolve()), "sha256": sha256(source)}
        receipt["outputs"][label] = {"path": str(target.resolve()), "sha256": sha256(target),
            "tables": tables, "old_rows_bitwise_equal": True}
        del checkpoint, migrated
    target = output / "channel_vocab.json"
    target.write_bytes((json.dumps(vocabulary + list(ADDED_CHANNELS), indent=2) + "\n").encode("utf-8"))
    receipt["sources"]["vocab"] = {"path": str(Path(vocab_path).resolve()), "sha256": sha256(vocab_path)}
    receipt["outputs"]["vocab"] = {"path": str(target.resolve()), "sha256": sha256(target)}
    receipt_path = output / "migration_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    verify_migration_receipt(receipt_path)
    return receipt


def verify_migration_receipt(receipt_path, tokenizer_path=None, init_path=None, vocab_path=None):
    receipt = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    if (receipt.get("version") != 1 or receipt.get("rule") != RULE
            or receipt.get("source_expected_sha256") != receipt["sources"]["stage2"]["sha256"]
            or receipt.get("source_sha_verified") is not True
            or receipt.get("original_137_ids_unchanged") is not True):
        raise ValueError("Invalid Electrode migration receipt")
    overrides = {"tokenizer": tokenizer_path, "stage2": init_path, "vocab": vocab_path}
    for label, item in receipt["sources"].items():
        if sha256(item["path"]) != item["sha256"]:
            raise ValueError("Migration source SHA mismatch: " + label)
    if receipt["sources"]["stage2"]["sha256"] != receipt["source_expected_sha256"]:
        raise ValueError("Source source SHA mismatch")
    for label, item in receipt["outputs"].items():
        supplied = overrides[label]
        if sha256(supplied or item["path"]) != item["sha256"]:
            raise ValueError("Migration output SHA mismatch: " + label)
    original_vocab = json.loads(Path(receipt["sources"]["vocab"]["path"]).read_text(encoding="utf-8-sig"))
    migrated_vocab = json.loads(Path(receipt["outputs"]["vocab"]["path"]).read_text(encoding="utf-8-sig"))
    if migrated_vocab != original_vocab + list(ADDED_CHANNELS):
        raise ValueError("Migrated vocabulary is not append-only")
    if receipt["neighbors"] != nearest_neighbors(original_vocab):
        raise ValueError("Migration neighbors disagree with standard_1005")
    for label, kind in (("tokenizer", "tokenizer"), ("stage2", "stage2")):
        original = torch.load(receipt["sources"][label]["path"], map_location="cpu", weights_only=False)
        expected, tables = migrate_checkpoint(original, original_vocab, receipt["neighbors"], kind)
        current = torch.load(receipt["outputs"][label]["path"], map_location="cpu", weights_only=False)
        if (current["config"] != expected["config"] or current["channel_vocab"] != migrated_vocab
                or set(current["model"]) != set(expected["model"])
                or current.get("electrode_migration") != expected["electrode_migration"]
                or receipt["outputs"][label].get("tables") != tables):
            raise ValueError("Migrated checkpoint metadata differs: " + label)
        for name, value in expected["model"].items():
            if tensor_sha256(value) != tensor_sha256(current["model"][name]):
                raise ValueError("Migrated checkpoint tensor differs: " + label + "/" + name)
        del original, expected, current
    return receipt




