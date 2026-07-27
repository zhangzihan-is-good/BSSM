from __future__ import annotations

import json
import math
import random
from copy import deepcopy
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from .config import BSSMConfig, save_resolved_config
from .data import (
    ManifestEEGDataset,
    TrialRecord,
    channel_names_to_ids,
    collate_trials,
    infer_channel_sides,
)
from .model import (
    BSSM,
    WaveletVQTokenizer,
    masked_token_loss,
    patchify,
    random_mask,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def make_loader(
    records: Sequence[TrialRecord],
    indices: Sequence[int],
    config: BSSMConfig,
    shuffle: bool,
    workers: int = 0,
) -> DataLoader:
    dataset = ManifestEEGDataset(
        records,
        indices,
        normalization=config.normalization,
    )
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=workers,
        collate_fn=collate_trials,
        pin_memory=torch.cuda.is_available(),
    )


def _subject_disjoint_indices(
    records: Sequence[TrialRecord],
    seed: int,
    validation_fraction: float = 0.1,
) -> Tuple[List[int], List[int]]:
    subjects = sorted({record.subject for record in records})
    if len(subjects) < 2:
        split = max(1, int(len(records) * (1 - validation_fraction)))
        return list(range(split)), list(range(split, len(records)))
    generator = np.random.default_rng(seed)
    generator.shuffle(subjects)
    n_val = max(1, int(round(len(subjects) * validation_fraction)))
    val_subjects = set(subjects[:n_val])
    train = [i for i, record in enumerate(records) if record.subject not in val_subjects]
    val = [i for i, record in enumerate(records) if record.subject in val_subjects]
    return train, val


def _checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    score: float,
    config: BSSMConfig,
) -> Dict[str, object]:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "score": score,
        "config": config.to_dict(),
    }


def _set_cosine_learning_rate(
    optimizer: torch.optim.Optimizer,
    base_rate: float,
    epoch: int,
    epochs: int,
    warmup_epochs: int,
) -> float:
    if warmup_epochs > 0 and epoch < warmup_epochs:
        rate = base_rate * float(epoch + 1) / float(warmup_epochs)
    else:
        denominator = max(1, epochs - warmup_epochs)
        progress = float(epoch - warmup_epochs) / float(denominator)
        progress = min(1.0, max(0.0, progress))
        rate = 0.5 * base_rate * (1.0 + math.cos(math.pi * progress))
    for group in optimizer.param_groups:
        group["lr"] = rate
    return rate


def load_model_state(model: torch.nn.Module, path: str, strict: bool = True) -> Dict[str, object]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    missing, unexpected = model.load_state_dict(state, strict=strict)
    return {
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
        "checkpoint": checkpoint,
    }


def train_tokenizer(
    records: Sequence[TrialRecord],
    config: BSSMConfig,
    output_dir: str,
    device: torch.device,
    workers: int = 0,
) -> Path:
    set_seed(config.seed)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_resolved_config(config, str(output / "resolved_config.json"))
    train_indices, val_indices = _subject_disjoint_indices(records, config.seed)
    train_loader = make_loader(records, train_indices, config, True, workers)
    val_loader = make_loader(records, val_indices, config, False, workers)

    model = WaveletVQTokenizer(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    history: List[Dict[str, float]] = []
    best = float("inf")
    best_path = output / "best.pt"
    patience = 0
    for epoch in range(config.epochs):
        learning_rate = _set_cosine_learning_rate(
            optimizer,
            config.learning_rate,
            epoch,
            config.epochs,
            config.warmup_epochs,
        )
        model.train()
        train_losses = []
        for batch in train_loader:
            x = batch["x"].to(device, non_blocking=True)
            patches = patchify(x, config.patch_size)
            result = model(patches)
            optimizer.zero_grad(set_to_none=True)
            result["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            train_losses.append(float(result["loss"].detach().cpu()))

        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                x = batch["x"].to(device, non_blocking=True)
                result = model(patchify(x, config.patch_size))
                val_losses.append(float(result["loss"].cpu()))
        val_loss = float(np.mean(val_losses)) if val_losses else float(np.mean(train_losses))
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": val_loss,
            "learning_rate": learning_rate,
        }
        history.append(row)
        if val_loss < best:
            best = val_loss
            patience = 0
            torch.save(_checkpoint(model, optimizer, epoch, -val_loss, config), best_path)
        else:
            patience += 1
            if patience >= config.early_stopping_patience:
                break
    pd.DataFrame(history).to_csv(output / "history.csv", index=False)
    return best_path


def pretrain_backbone(
    records: Sequence[TrialRecord],
    config: BSSMConfig,
    tokenizer_path: str,
    output_dir: str,
    device: torch.device,
    workers: int = 0,
) -> Path:
    set_seed(config.seed)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_resolved_config(config, str(output / "resolved_config.json"))
    train_indices, val_indices = _subject_disjoint_indices(records, config.seed)
    train_loader = make_loader(records, train_indices, config, True, workers)
    val_loader = make_loader(records, val_indices, config, False, workers)

    tokenizer = WaveletVQTokenizer(config).to(device)
    load_model_state(tokenizer, tokenizer_path)
    tokenizer.eval()
    for parameter in tokenizer.parameters():
        parameter.requires_grad = False

    model = BSSM(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    best = float("inf")
    patience = 0
    best_path = output / "best.pt"
    history: List[Dict[str, float]] = []

    def run_epoch(loader: Iterable[Dict[str, object]], training: bool) -> float:
        model.train(training)
        losses = []
        for batch in loader:
            x = batch["x"].to(device, non_blocking=True)
            channel_ids = channel_names_to_ids(batch["channels"]).to(device)
            channel_sides = infer_channel_sides(batch["channels"]).to(device)
            patches = patchify(x, config.patch_size)
            with torch.no_grad():
                target_codes = tokenizer.encode_indices(patches).reshape(x.shape[0], -1)
            mask = random_mask(
                x.shape[0],
                target_codes.shape[1],
                config.mask_ratio,
                x.device,
            )
            with torch.set_grad_enabled(training):
                first = model.forward_pretrain(
                    x,
                    mask,
                    channel_ids=channel_ids,
                    channel_sides=channel_sides,
                )
                second = model.forward_pretrain(
                    x,
                    ~mask,
                    channel_ids=channel_ids,
                    channel_sides=channel_sides,
                )
                token_loss = masked_token_loss(
                    first["token_logits"],
                    target_codes,
                    mask,
                ) + masked_token_loss(
                    second["token_logits"],
                    target_codes,
                    ~mask,
                )
                auxiliary = (
                    config.lambda_phys
                    * (first["physiology_loss"] + second["physiology_loss"])
                    + config.lambda_balance
                    * (first["balance_loss"] + second["balance_loss"])
                )
                loss = token_loss + auxiliary
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    optimizer.step()
            losses.append(float(loss.detach().cpu()))
        return float(np.mean(losses)) if losses else float("nan")

    for epoch in range(config.epochs):
        learning_rate = _set_cosine_learning_rate(
            optimizer,
            config.learning_rate,
            epoch,
            config.epochs,
            config.warmup_epochs,
        )
        train_loss = run_epoch(train_loader, True)
        with torch.no_grad():
            val_loss = run_epoch(val_loader, False)
        if np.isnan(val_loss):
            val_loss = train_loss
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "learning_rate": learning_rate,
            }
        )
        if val_loss < best:
            best = val_loss
            patience = 0
            torch.save(_checkpoint(model, optimizer, epoch, -val_loss, config), best_path)
        else:
            patience += 1
            if patience >= config.early_stopping_patience:
                break
    pd.DataFrame(history).to_csv(output / "history.csv", index=False)
    return best_path


@torch.no_grad()
def evaluate_classifier(
    model: BSSM,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    model.eval()
    true: List[int] = []
    predicted: List[int] = []
    probabilities: List[np.ndarray] = []
    metadata: List[Dict[str, object]] = []
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        channel_ids = channel_names_to_ids(batch["channels"]).to(device)
        channel_sides = infer_channel_sides(batch["channels"]).to(device)
        output = model(
            x,
            channel_ids=channel_ids,
            channel_sides=channel_sides,
        )
        probs = output["logits"].softmax(dim=-1).cpu().numpy()
        pred = probs.argmax(axis=-1)
        y = batch["label"].numpy()
        true.extend(y.tolist())
        predicted.extend(pred.tolist())
        probabilities.extend(probs)
        for index in range(len(y)):
            metadata.append(
                {
                    "trial_index": int(batch["index"][index]),
                    "subject": batch["subject"][index],
                    "session": batch["session"][index],
                    "dataset": batch["dataset"][index],
                }
            )
    metrics = {
        "accuracy": float(accuracy_score(true, predicted)),
        "macro_f1": float(f1_score(true, predicted, average="macro")),
        "n_trials": len(true),
    }
    rows = []
    for meta, y, pred, prob in zip(metadata, true, predicted, probabilities):
        row = dict(meta)
        row.update({"label": y, "prediction": pred})
        row.update({"prob_%d" % i: float(value) for i, value in enumerate(prob)})
        rows.append(row)
    return metrics, pd.DataFrame(rows)


def finetune_fold(
    records: Sequence[TrialRecord],
    split: Dict[str, object],
    config: BSSMConfig,
    output_dir: str,
    device: torch.device,
    mode: str,
    backbone_path: Optional[str],
    workers: int = 0,
) -> Dict[str, object]:
    if mode != "from_scratch" and not backbone_path:
        raise ValueError("%s requires --backbone" % mode)
    set_seed(config.seed)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train_loader = make_loader(records, split["train"], config, True, workers)
    val_loader = make_loader(records, split["val"], config, False, workers)
    test_loader = make_loader(records, split["test"], config, False, workers)

    model = BSSM(config)
    if backbone_path and mode != "from_scratch":
        report = load_model_state(model, backbone_path, strict=False)
        (output / "load_report.json").write_text(
            json.dumps(
                {
                    "missing_keys": report["missing_keys"],
                    "unexpected_keys": report["unexpected_keys"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    model.set_finetune_mode(mode)
    model.to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    best_score = -float("inf")
    patience = 0
    best_state = None
    history: List[Dict[str, float]] = []
    for epoch in range(config.epochs):
        learning_rate = _set_cosine_learning_rate(
            optimizer,
            config.learning_rate,
            epoch,
            config.epochs,
            config.warmup_epochs,
        )
        model.train()
        losses = []
        for batch in train_loader:
            x = batch["x"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            channel_ids = channel_names_to_ids(batch["channels"]).to(device)
            channel_sides = infer_channel_sides(batch["channels"]).to(device)
            output = model(
                x,
                channel_ids=channel_ids,
                channel_sides=channel_sides,
            )
            classification_loss = F.cross_entropy(output["logits"], y)
            loss = (
                classification_loss
                + config.lambda_phys * output["physiology_loss"]
                + config.lambda_balance * output["balance_loss"]
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                3.0,
            )
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        val_metrics, _ = evaluate_classifier(model, val_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "learning_rate": learning_rate,
            }
        )
        score = val_metrics["macro_f1"]
        if score > best_score:
            best_score = score
            patience = 0
            best_state = deepcopy(model.state_dict())
        else:
            patience += 1
            if patience >= config.early_stopping_patience:
                break
    if best_state is None:
        best_state = deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    torch.save(
        {
            "model": best_state,
            "config": config.to_dict(),
            "split": split,
            "mode": mode,
        },
        output / "best.pt",
    )
    pd.DataFrame(history).to_csv(output / "history.csv", index=False)
    metrics, predictions = evaluate_classifier(model, test_loader, device)
    predictions["fold"] = split["id"]
    predictions["protocol"] = split["protocol"]
    predictions["seed"] = config.seed
    predictions.to_csv(output / "predictions.csv", index=False)
    metrics.update(
        {
            "fold": split["id"],
            "subject": split.get("subject", split["id"]),
            "protocol": split["protocol"],
            "seed": config.seed,
            "mode": mode,
            "total_parameters": model.total_parameters,
            "trainable_parameters": model.trainable_parameters,
            "ssm_backend": next(
                (
                    block.backend
                    for block_type, block in zip(model.block_types, model.blocks)
                    if block_type == "ssm"
                ),
                "none",
            ),
        }
    )
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    return metrics


def finetune_all_folds(
    records: Sequence[TrialRecord],
    split_payload: Dict[str, object],
    config: BSSMConfig,
    output_dir: str,
    device: torch.device,
    mode: str,
    backbone_path: Optional[str],
    model_name: str = "BSSM",
    workers: int = 0,
) -> pd.DataFrame:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_resolved_config(config, str(output / "resolved_config.json"))
    metrics = []
    for split in split_payload["folds"]:
        fold_output = output / str(split["id"])
        row = finetune_fold(
            records,
            split,
            config,
            str(fold_output),
            device,
            mode,
            backbone_path,
            workers,
        )
        row["model"] = model_name
        metrics.append(row)
    frame = pd.DataFrame(metrics)
    frame.to_csv(output / "subject_metrics.csv", index=False)
    return frame


@torch.no_grad()
def export_routing_records(
    model: BSSM,
    loader: DataLoader,
    device: torch.device,
    output_path: str,
) -> pd.DataFrame:
    model.eval()
    rows: List[Dict[str, object]] = []
    anchor_names = model.anchor_builder.ANCHOR_NAMES
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        channel_ids = channel_names_to_ids(batch["channels"]).to(device)
        channel_sides = infer_channel_sides(batch["channels"]).to(device)
        output = model(
            x,
            return_routing=True,
            channel_ids=channel_ids,
            channel_sides=channel_sides,
        )
        patches = output["patches"]
        _, channels, windows, _ = patches.shape
        anchors = output["physiology"]["anchor_target"].argmax(dim=-1).cpu()
        mu = output["physiology"]["mu_power"].cpu()
        beta = output["physiology"]["beta_power"].cpu()
        for layer_index, metadata in enumerate(output["routing"]):
            probabilities = metadata["router_probabilities"].cpu()
            selected = probabilities.argmax(dim=-1)
            for batch_index in range(x.shape[0]):
                for channel_index in range(channels):
                    for window_index in range(windows):
                        token_index = channel_index * windows + window_index
                        expert = int(selected[batch_index, token_index])
                        row = {
                            "trial_index": int(batch["index"][batch_index]),
                            "subject": batch["subject"][batch_index],
                            "session": batch["session"][batch_index],
                            "dataset": batch["dataset"][batch_index],
                            "layer": layer_index,
                            "channel_index": channel_index,
                            "channel": batch["channels"][channel_index],
                            "window": window_index,
                            "anchor": anchor_names[
                                int(anchors[batch_index, channel_index, window_index])
                            ],
                            "expert": expert,
                            "mu_power": float(
                                mu[batch_index, channel_index, window_index]
                            ),
                            "beta_power": float(
                                beta[batch_index, channel_index, window_index]
                            ),
                        }
                        for expert_index, probability in enumerate(
                            probabilities[batch_index, token_index]
                        ):
                            row["expert_%d_probability" % expert_index] = float(
                                probability
                            )
                        rows.append(row)
    frame = pd.DataFrame(rows)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    return frame
