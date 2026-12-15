"""BSAM fine-tuning and subject-wise evaluation."""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch import nn

from .config import BSSMConfig, save_resolved_config
from .data import normalize_trial, read_channel_vocab
from .runtime import _autocast, load_backbone_state, set_seed
from .model import BSSM
from .signal_processing import process_signal, signal_processing_signature


def apply_ft_augmentation(batch: torch.Tensor, config: BSSMConfig) -> torch.Tensor:
    """Augment a training batch [trial, channel, time], without changing its source.

    The caller invokes this only for training. Keeping all options disabled is
    an exact no-op and consumes no random numbers, preserving prior runs.
    """
    if config.ft_aug_noise_std == 0 and config.ft_aug_channel_dropout == 0:
        return batch
    if batch.ndim != 3 or not batch.is_floating_point():
        raise ValueError("Fine-tuning augmentation requires floating [B,C,T] data")
    output = batch
    trial_std = batch.std(dim=(1, 2), keepdim=True, unbiased=False)
    if config.ft_aug_noise_std:
        output = output + torch.randn_like(output) * trial_std * config.ft_aug_noise_std
    if config.ft_aug_channel_dropout:
        keep = torch.rand((len(batch), batch.shape[1], 1), device=batch.device) >= config.ft_aug_channel_dropout
        output = output * keep.to(batch.dtype)
    return output


@dataclass
class DownstreamDataset:
    root: Path
    dataset_id: str
    epochs: np.ndarray
    trials: pd.DataFrame
    channel_names: Tuple[str, ...]
    channel_ids: Tuple[int, ...]
    channel_vocab: Tuple[str, ...]
    alignment_matrices: Optional[dict] = None


def load_downstream(root: str, dataset_id: str) -> DownstreamDataset:
    """Read cue-relative [-.5,4.5) s arrays, validating identity and row order."""
    if dataset_id not in {"bcic2a", "openbmi"}:
        raise ValueError("dataset_id must be bcic2a or openbmi")
    root_path = Path(root).resolve()
    directory = root_path / "downstream" / dataset_id
    vocab = read_channel_vocab(str(root_path))
    channels = json.loads((directory / "channels.json").read_text(encoding="utf-8-sig"))
    if not isinstance(channels, dict):
        raise ValueError("channels.json must contain channel_names and channel_ids")
    names = channels["channel_names"]
    ids = channels["channel_ids"]
    if (not isinstance(names, list) or not names or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("channels.json must contain unique ordered channel names")
    if any(name not in vocab for name in names):
        raise ValueError("Downstream channel is absent from global channel vocabulary")
    expected_ids = [vocab.index(name) for name in names]
    if ids is not None and ids != expected_ids:
        raise ValueError("channels.json channel_ids disagree with global vocabulary")
    epochs = np.load(directory / "epochs.npy", mmap_mode="r", allow_pickle=False)
    if epochs.ndim != 3 or not len(epochs) or epochs.shape[1:] != (len(names), 1250) or epochs.dtype != np.float32:
        raise ValueError("epochs.npy must be float32 [N,C,1250] at 250 Hz")
    trials = pd.read_csv(directory / "trials.csv", dtype={"subject_id": str})
    required = {"index", "subject_id", "session", "run", "trial_in_session", "label", "label_name", "cue_onset_sample"}
    if not required.issubset(trials.columns):
        raise ValueError("trials.csv missing columns: %s" % sorted(required - set(trials.columns)))
    if len(trials) != len(epochs) or not np.array_equal(trials["index"], np.arange(len(epochs))):
        raise ValueError("trials.csv index must enumerate epochs.npy rows in order")
    if trials[list(required)].isnull().any().any():
        raise ValueError("trials.csv contains missing required values")
    if not set(trials["session"]).issubset({1, 2}) or not set(trials["label"]).issubset(range(4 if dataset_id == "bcic2a" else 2)):
        raise ValueError("Invalid downstream session or label")
    expected_classes = set(range(4 if dataset_id == "bcic2a" else 2))
    for (subject, session), part in trials.groupby(["subject_id", "session"]):
        if set(part["label"]) != expected_classes:
            raise ValueError("Subject %s Session %s must contain all %d benchmark classes" %
                             (subject, session, len(expected_classes)))
    return DownstreamDataset(root_path, dataset_id, epochs, trials, tuple(names), tuple(expected_ids), tuple(vocab))


def _stratified_parts(indices: np.ndarray, labels: np.ndarray, fraction: float,
                      seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
    try:
        first, second = next(splitter.split(indices, labels[indices]))
    except ValueError as error:
        raise ValueError("Insufficient trials for the requested stratified holdout; no fallback split is allowed") from error
    return indices[first], indices[second]


def make_splits(dataset: DownstreamDataset, protocol: str,
                seed: int = 0, subject: Optional[str] = None) -> Dict[str, object]:
    """SD uses Session 1 80/10/10; SI uses Session 1 80/20 and Session 2 test."""
    protocol = protocol.lower()
    if protocol not in {"sd", "si"}:
        raise ValueError("protocol must be sd or si")
    if (not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_))
            or seed < 0 or seed > 2 ** 32 - 1):
        raise ValueError("seed must be an integer in [0, 2**32-1]")
    labels = dataset.trials["label"].to_numpy(dtype=np.int64)
    subjects = dataset.trials["subject_id"].to_numpy()
    sessions = dataset.trials["session"].to_numpy()
    selected_subjects = sorted(set(subjects)) if subject is None else [str(subject)]
    if set(selected_subjects) - set(subjects):
        raise ValueError("Unknown subject")
    splits = []
    for subject in selected_subjects:
        first = np.flatnonzero((subjects == subject) & (sessions == 1))
        if protocol == "si":
            train, holdout = _stratified_parts(first, labels, 0.2)
            val = holdout
            test = np.flatnonzero((subjects == subject) & (sessions == 2))
        else:
            train, holdout = _stratified_parts(first, labels, 0.2, int(seed))
            val, test = _stratified_parts(holdout, labels, 0.5, int(seed))
        if any(not len(part) for part in (train, val, test)):
            raise ValueError("Subject %s has an empty partition" % subject)
        if set(labels[train]) != set(labels[first]) or set(labels[val]) != set(labels[first]):
            raise ValueError("Stratified partitions must retain all Session 1 classes")
        splits.append({"id": "%s_%s" % (subject, protocol), "subject": str(subject), "protocol": protocol,
                       "train": sorted(train.tolist()), "val": sorted(val.tolist()), "test": sorted(test.tolist())})
    payload = {"dataset": dataset.dataset_id, "protocol": protocol,
               "split_seed": int(seed) if protocol == "sd" else 0,
               "n_records": len(dataset.trials), "folds": splits}
    payload["sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return payload


def fit_euclidean_alignment(trials, keep_scale: bool = True,
                            relative_threshold: float = 1e-7) -> np.ndarray:
    """Fit a rank-aware inverse square root of mean trial covariance.

    ``trials`` yields only the permitted fitting signals, each shaped [C,T].
    Accumulating one covariance at a time avoids materializing all trials or
    bypassing guarded epoch reads. CAR's null space remains exactly zero.
    ``keep_scale=False`` exposes the whitening transform for verification;
    the default multiplies it by sqrt(trace(R) / C), as used in evaluation.
    """
    if not math.isfinite(relative_threshold) or not 0 < relative_threshold < 1:
        raise ValueError("relative_threshold must lie strictly between zero and one")
    covariance, count = None, 0
    for trial in trials:
        values = np.asarray(trial, dtype=np.float64)
        if (values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 2
                or not np.isfinite(values).all()):
            raise ValueError("Alignment fitting requires finite [C,T] trials with T >= 2")
        centered = values - values.mean(axis=1, keepdims=True)
        current = centered @ centered.T / (values.shape[1] - 1)
        if covariance is None:
            covariance = np.zeros_like(current)
        if current.shape != covariance.shape:
            raise ValueError("Alignment fitting trials must have the same channel count")
        covariance += current
        count += 1
    if not count:
        raise ValueError("Alignment fitting requires at least one trial")
    covariance /= count
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    maximum = max(float(eigenvalues[-1]), 0.0)
    retained = eigenvalues > maximum * relative_threshold
    inverse_root = np.zeros_like(eigenvalues)
    inverse_root[retained] = 1.0 / np.sqrt(eigenvalues[retained])
    transform = (eigenvectors * inverse_root) @ eigenvectors.T
    if keep_scale:
        transform *= math.sqrt(max(float(np.trace(covariance)), 0.0) / covariance.shape[0])
    return transform


class GuardedEpochs:
    """Enforce the permitted trial rows and cache processed epochs."""
    def __init__(self, array, allowed):
        self.array, self.allowed = array, set(map(int, allowed))
        self.processed = OrderedDict()

    @property
    def shape(self):
        return self.array.shape

    def assert_allowed(self, indices):
        if set(map(int, indices)) - self.allowed:
            raise AssertionError("Attempted to read a trial outside the permitted rows")

    def __getitem__(self, index):
        self.assert_allowed([index])
        return self.array[int(index)]


def _guarded(dataset, indices):
    return replace(dataset, epochs=GuardedEpochs(dataset.epochs, indices))


def _validate_window(offset: float, seconds: float) -> Tuple[int, int]:
    if not math.isfinite(offset) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Window offset/duration must be finite and duration positive")
    start, length = int(round(offset * 250)), int(round(seconds * 250))
    if start < 0 or start + length > 1000:
        raise ValueError("Model input must remain inside cue-relative [0,4) seconds")
    return 125 + start, length


def crop_window(epoch: np.ndarray, offset: float, seconds: float = 4.0) -> np.ndarray:
    """Padding may condition filtering, but only cue [0,4) can enter a model."""
    start, length = _validate_window(offset, seconds)
    if epoch.shape[-1] != 1250:
        raise ValueError("Downstream epoch must cover exactly [-0.5,4.5) seconds")
    return np.asarray(epoch[..., start:start + length], dtype=np.float32).copy()


def _views(config: BSSMConfig) -> List[Tuple[float, float]]:
    result = [(float(offset), float(scale)) for offset in config.tta_offsets for scale in config.tta_amplitude_scales]
    if not result or len(set(result)) != len(result):
        raise ValueError("TTA views must be nonempty and distinct")
    for offset, scale in result:
        _validate_window(offset, config.crop_seconds)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("TTA amplitude scales must be finite and positive")
    return result


def _processed_epoch(dataset: DownstreamDataset, index: int, config: BSSMConfig) -> np.ndarray:
    epochs = dataset.epochs
    cache_key = (int(index), json.dumps(signal_processing_signature(config), sort_keys=True),
                 id(dataset.alignment_matrices) if dataset.alignment_matrices is not None else None)
    if isinstance(epochs, GuardedEpochs):
        epochs.assert_allowed([index])
        if cache_key in epochs.processed:
            epochs.processed.move_to_end(cache_key)
            return epochs.processed[cache_key]
    # Apply signal processing to all 1250 samples, then crop and normalize.
    result = process_signal(epochs[int(index)], sampling_rate=config.sampling_rate,
                            extra_bandpass=config.extra_bandpass, reference=config.reference, normalization="none")
    if dataset.alignment_matrices is not None:
        trial = dataset.trials.iloc[int(index)]
        matrix = dataset.alignment_matrices[(str(trial.subject_id), int(trial.session))]
        result = np.asarray(matrix @ result, dtype=np.float32)
    if isinstance(epochs, GuardedEpochs):
        epochs.processed[cache_key] = result
        if len(epochs.processed) > 256:
            epochs.processed.popitem(last=False)
    return result


def _window_batch(dataset: DownstreamDataset, indices: Sequence[int], config: BSSMConfig,
                  device: torch.device, offset: float = 0.0, scale: float = 1.0,
                  rng: Optional[np.random.Generator] = None, seconds: Optional[float] = None,
                  sr=None) -> torch.Tensor:
    duration = config.window_seconds if seconds is None else seconds
    values = []
    for index in indices:
        actual_offset = offset
        if rng is not None:
            duration = config.crop_seconds
            actual_offset = float(rng.uniform(0, config.window_seconds - duration))
        source = (_processed_epoch(dataset, int(index), config) if sr is None else sr(int(index)))
        window = crop_window(source, actual_offset, duration)
        values.append(normalize_trial(window, config.normalization) * scale)
    return torch.from_numpy(np.stack(values)).to(device)


def _pooled(model: BSSM, x: torch.Tensor, channel_ids: torch.Tensor, config: BSSMConfig):
    result = model.forward_features(x, channel_ids=channel_ids)
    hidden = result["hidden"]
    channels, patches = x.shape[1], result["patches"].shape[2]
    grid = hidden.reshape(len(hidden), channels, patches, -1)
    pooled = grid.mean(2).reshape(len(hidden), -1)
    return pooled, result


def _feature_width(dataset: DownstreamDataset, config: BSSMConfig) -> int:
    return config.embed_dim * len(dataset.channel_ids)


def _validate_checkpoint_vocab(checkpoint_path: str, dataset: DownstreamDataset) -> Dict[str, object]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    if not isinstance(checkpoint, dict) or "channel_vocab" not in checkpoint:
        raise ValueError("Checkpoint channel_vocab metadata is required")
    if checkpoint["channel_vocab"] != list(dataset.channel_vocab):
        raise ValueError("Backbone checkpoint channel vocabulary ordering differs from channel_vocab.json")
    return {"checkpoint_channel_vocab_verified": True}


def _scores(labels: np.ndarray, prediction: np.ndarray, classes: int) -> Dict[str, float]:
    return {"accuracy": float(accuracy_score(labels, prediction)),
            "macro_f1": float(f1_score(labels, prediction, labels=list(range(classes)), average="macro", zero_division=0))}


def layerwise_parameter_groups(model: BSSM, head: nn.Linear, config: BSSMConfig) -> List[Dict[str, object]]:
    groups, depth = {}, len(model.blocks)
    for name, parameter in model.named_parameters():
        if name.startswith(("classifier.", "token_head.")):
            parameter.requires_grad_(False)
            continue
        parameter.requires_grad_(True)
        if name.startswith("spatial_adapter."):
            group = groups.setdefault(("spatial", config.ft_weight_decay), {"params": [],
                "lr": config.ft_learning_rate * config.ft_spatial_adapter_lr_scale,
                "base_lr": config.ft_learning_rate * config.ft_spatial_adapter_lr_scale,
                "weight_decay": config.ft_weight_decay, "layer_id": "spatial"})
            group["params"].append(parameter)
            continue
        if name.startswith("power_embedding."):
            decay = 0.0 if name.endswith("bias") else config.ft_weight_decay
            key = ("power", decay)
            if key not in groups:
                groups[key] = {"params": [],
                    "lr": config.ft_learning_rate * config.ft_power_embedding_lr_scale,
                    "base_lr": config.ft_learning_rate * config.ft_power_embedding_lr_scale,
                    "weight_decay": decay, "layer_id": "power"}
            groups[key]["params"].append(parameter)
            continue
        layer = int(name.split(".")[1]) + 1 if name.startswith("blocks.") else depth + 1 if name.startswith("norm.") else 0
        multiplier = config.ft_layer_decay ** (depth + 1 - layer)
        decay = 0.0 if parameter.ndim <= 1 or name.endswith("bias") else config.ft_weight_decay
        group = groups.setdefault((layer, decay), {"params": [], "lr": config.ft_learning_rate * multiplier,
                    "base_lr": config.ft_learning_rate * multiplier, "weight_decay": decay, "layer_id": layer})
        group["params"].append(parameter)
    groups[(depth + 2, config.ft_weight_decay)] = {"params": list(head.parameters()), "lr": config.ft_learning_rate,
        "base_lr": config.ft_learning_rate, "weight_decay": config.ft_weight_decay, "layer_id": depth + 2}
    return list(groups.values())


def _new_network(dataset, config, checkpoint, device):
    _validate_checkpoint_vocab(checkpoint, dataset)
    model = BSSM(replace(config, drop_path=config.ft_drop_path)).to(device)
    load_backbone_state(model, checkpoint)
    head = nn.Linear(_feature_width(dataset, config), config.num_classes).to(device)
    from .features import attach_spatial_adapter, attach_power_embedding
    attach_spatial_adapter(model, len(dataset.channel_ids), device)
    attach_power_embedding(model, device)
    return model, head


@torch.no_grad()
def _network_probabilities(model, head, dataset, indices, config, device, offset, seconds, scale=1.0):
    model.eval()
    head.eval()
    ids = torch.tensor(dataset.channel_ids, device=device)
    batches = []
    for start in range(0, len(indices), config.ft_batch_size):
        x = _window_batch(dataset, indices[start:start + config.ft_batch_size], config, device, offset, scale, seconds=seconds)
        with _autocast(config, device):
            pooled, _ = _pooled(model, x, ids, config)
            logits = head(pooled)
        batches.append(logits.float().softmax(-1).cpu().numpy())
    return np.concatenate(batches)


def _network_views(model, head, dataset, indices, config, device):
    single = _network_probabilities(model, head, dataset, indices, config, device, 0, config.window_seconds)
    tta = np.stack([_network_probabilities(model, head, dataset, indices, config, device, offset, config.crop_seconds, scale)
                    for offset, scale in _views(config)])
    averaged = tta.mean(0)
    return {"single": (single.argmax(-1), single), "tta_mean": (averaged.argmax(-1), averaged)}


def train_network(dataset, train_indices, config, checkpoint, device):
    """Initialize from the backbone and train the fixed cropped refit budget."""
    set_seed(config.seed)
    model, head = _new_network(dataset, config, checkpoint, device)
    groups = layerwise_parameter_groups(model, head, config)
    optimizer = torch.optim.AdamW(groups, betas=tuple(config.adam_betas))
    ids = torch.tensor(dataset.channel_ids, device=device)
    labels = dataset.trials["label"].to_numpy(dtype=np.int64)
    rng = np.random.default_rng(config.seed)
    train_indices = np.asarray(train_indices, dtype=np.int64)
    epochs = config.ft_epochs
    steps_per_epoch = math.ceil(len(train_indices) / config.ft_batch_size)
    total_steps, warmup = steps_per_epoch * epochs, steps_per_epoch * config.ft_warmup_epochs
    update = 0
    from .features import SameClassSegmentRecombination
    train_data = _guarded(dataset, train_indices)
    sr = SameClassSegmentRecombination(train_data, train_indices, config)
    started = time.monotonic()
    for epoch in range(epochs):
        model.train()
        head.train()
        order = rng.permutation(train_indices)
        for start in range(0, len(order), config.ft_batch_size):
            chosen = order[start:start + config.ft_batch_size]
            x = _window_batch(train_data, chosen, config, device, rng=rng, sr=sr)
            if config.ft_aug_noise_std or config.ft_aug_channel_dropout:
                x = apply_ft_augmentation(x, config)
            y = torch.tensor(labels[chosen], device=device)
            multiplier = ((update + 1) / warmup if warmup and update < warmup else
                          0.5 * (1 + math.cos(math.pi * (update - warmup) / max(1, total_steps - warmup))))
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * multiplier
                if (epoch < config.ft_warmup_frozen_epochs
                        and group["layer_id"] not in ("spatial", "power", len(model.blocks) + 2)):
                    group["lr"] = 0.0
            optimizer.zero_grad(set_to_none=True)
            with _autocast(config, device):
                pooled, result = _pooled(model, x, ids, config)
                loss = nn.functional.cross_entropy(head(pooled), y, label_smoothing=config.ft_label_smoothing)
                loss = loss + config.lambda_balance * result["balance_loss"]
            loss.backward()
            nn.utils.clip_grad_norm_([p for group in groups for p in group["params"]], config.ft_gradient_clip)
            optimizer.step()
            update += 1
        elapsed = time.monotonic() - started
        eta = elapsed * (epochs - epoch - 1) / (epoch + 1)
        print("Fine-tuning seed %d: epoch %d/%d, elapsed %.1f s, ETA %.1f s" %
              (config.seed, epoch + 1, epochs, elapsed, eta), flush=True)
    del optimizer
    return model, head


def _save_frame(frame: pd.DataFrame, output: Path, stem: str):
    frame.to_csv(output / (stem + ".csv"), index=False)
    (output / (stem + ".json")).write_text(frame.to_json(orient="records", indent=2), encoding="utf-8")


def run_finetune(root: str, dataset_id: str, config: BSSMConfig, backbone_checkpoint: str,
                 output_dir: str, device: torch.device, *, protocol: str, subject: str) -> pd.DataFrame:
    """Fit train+validation once, then evaluate one subject with single/mean TTA."""
    if (not isinstance(config.downstream_seeds, (list, tuple)) or len(config.downstream_seeds) != 1
            or not isinstance(config.downstream_seeds[0], int) or isinstance(config.downstream_seeds[0], bool)
            or config.downstream_seeds[0] not in range(4)):
        raise ValueError("downstream_seeds must contain one integer from 0, 1, 2, 3")
    seed = config.downstream_seeds[0]
    dataset = load_downstream(root, dataset_id)
    config = replace(config, num_channels=len(dataset.channel_vocab))
    if config.sampling_rate != 250 or config.patch_size != 200 or config.window_seconds != 4.0:
        raise ValueError("Evaluation requires 250 Hz, 200-sample patches and a 4-second window")
    if config.num_classes != (4 if dataset_id == "bcic2a" else 2):
        raise ValueError("The class count does not match the dataset")
    _views(config)
    payload = make_splits(dataset, protocol, config.sd_split_seed, subject)
    split = payload["folds"][0]
    train_val = sorted(set(split["train"] + split["val"]))
    train_data = _guarded(dataset, train_val)
    # SD refit estimates its matrix from train+validation. SI retains the
    # original train-only Session 1 matrix even though it fits on all Session 1.
    alignment_indices = train_val if protocol == "sd" else split["train"]
    matrix = fit_euclidean_alignment(
        crop_window(_processed_epoch(train_data, index, config), 0, config.window_seconds)
        for index in alignment_indices)
    matrices = {(str(subject), 1): matrix}
    train_data = replace(train_data, alignment_matrices=matrices)
    test_data = _guarded(dataset, split["test"])
    test_matrices = dict(matrices)
    if protocol == "si":
        test_matrices[(str(subject), 2)] = fit_euclidean_alignment(
            crop_window(_processed_epoch(test_data, index, config), 0, config.window_seconds)
            for index in split["test"])
    test_data = replace(test_data, alignment_matrices=test_matrices)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_resolved_config(config, str(output / "resolved_config.json"))
    (output / "split.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    training_config = replace(config, seed=seed)
    model, head = train_network(train_data, train_val, training_config, backbone_checkpoint, device)
    predictions = _network_views(model, head, test_data, split["test"], training_config, device)
    labels = dataset.trials["label"].to_numpy(dtype=np.int64)
    rows, prediction_rows = [], []
    for inference, (prediction, probabilities) in predictions.items():
        rows.append({"dataset": dataset_id, "protocol": protocol, "subject": str(subject),
            "seed": seed, "mode": "full_finetune", "training_mode": "cropped",
            "inference": inference, "evaluation_set": "test", "refit": True,
            **_scores(labels[split["test"]], prediction, config.num_classes),
            "n_trials": len(split["test"]), "selected_epoch": config.ft_epochs})
        for index, truth, predicted, probability in zip(split["test"], labels[split["test"]], prediction, probabilities):
            prediction_rows.append({"trial_index": index, "label": int(truth), "prediction": int(predicted),
                "inference": inference, "refit": True,
                **{"prob_%d" % i: float(value) for i, value in enumerate(probability)}})
    frame = pd.DataFrame(rows)
    _save_frame(frame, output, "metrics")
    _save_frame(pd.DataFrame(prediction_rows), output, "predictions")
    return frame
