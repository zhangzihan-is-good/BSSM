from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn.functional as F


def montage_reduction(x: torch.Tensor, drop_fraction: float) -> torch.Tensor:
    if not 0 <= drop_fraction < 1:
        raise ValueError("drop_fraction must be in [0, 1)")
    channels = x.shape[-2]
    keep = max(1, int(round(channels * (1.0 - drop_fraction))))
    indices = torch.linspace(
        0,
        channels - 1,
        steps=keep,
        device=x.device,
    ).round().long().unique()
    mask = torch.zeros(channels, device=x.device, dtype=x.dtype)
    mask[indices] = 1
    return x * mask.view(*([1] * (x.ndim - 2)), channels, 1)


def temporal_crop(
    x: torch.Tensor,
    crop_fraction: float,
    patch_size: int,
) -> torch.Tensor:
    if not 0 <= crop_fraction < 1:
        raise ValueError("crop_fraction must be in [0, 1)")
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    timepoints = x.shape[-1]
    kept = max(patch_size, int(timepoints * (1.0 - crop_fraction)))
    kept = max(patch_size, (kept // patch_size) * patch_size)
    kept = min(timepoints, kept)
    start = (timepoints - kept) // 2
    return x[..., start : start + kept]


def additive_noise(
    x: torch.Tensor,
    relative_sigma: float,
    seed: int,
) -> torch.Tensor:
    if relative_sigma < 0:
        raise ValueError("relative_sigma must be non-negative")
    generator = torch.Generator(device=x.device)
    generator.manual_seed(seed)
    scale = x.std(dim=-1, keepdim=True).clamp_min(1e-6)
    noise = torch.randn(
        x.shape,
        dtype=x.dtype,
        device=x.device,
        generator=generator,
    )
    return x + relative_sigma * scale * noise


def apply_stress(
    x: torch.Tensor,
    mode: str,
    severity: float,
    patch_size: int,
    seed: int = 0,
) -> torch.Tensor:
    if mode == "clean":
        return x
    if mode == "montage_reduction":
        return montage_reduction(x, severity)
    if mode == "temporal_crop":
        return temporal_crop(x, severity, patch_size)
    if mode == "additive_noise":
        return additive_noise(x, severity, seed)
    raise ValueError("Unknown stress mode %r" % mode)


def calibration_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    bins: int = 15,
) -> Dict[str, float]:
    if logits.ndim != 2:
        raise ValueError("logits must have shape [trials, classes]")
    probabilities = logits.softmax(dim=1)
    confidence, prediction = probabilities.max(dim=1)
    correct = prediction.eq(targets).float()
    one_hot = F.one_hot(targets, num_classes=logits.shape[1]).float()
    brier = (probabilities - one_hot).square().sum(dim=1).mean()
    nll = F.cross_entropy(logits, targets)
    ece = torch.zeros((), device=logits.device)
    boundaries = torch.linspace(0, 1, bins + 1, device=logits.device)
    for index in range(bins):
        lower = boundaries[index]
        upper = boundaries[index + 1]
        selected = confidence.gt(lower) & confidence.le(upper)
        if selected.any():
            ece = ece + selected.float().mean() * (
                correct[selected].mean() - confidence[selected].mean()
            ).abs()
    return {
        "nll": float(nll.detach().cpu()),
        "brier": float(brier.detach().cpu()),
        "ece": float(ece.detach().cpu()),
    }


def robustness_plan(seed: int = 0) -> Dict[str, object]:
    conditions: List[Dict[str, object]] = [
        {"id": "clean", "mode": "clean", "severity": 0.0}
    ]
    grids = {
        "montage_reduction": [0.25, 0.50, 0.75],
        "temporal_crop": [0.10, 0.25, 0.50],
        "additive_noise": [0.05, 0.10, 0.20],
    }
    for mode, severities in grids.items():
        for severity in severities:
            conditions.append(
                {
                    "id": "%s_%0.2f" % (mode, severity),
                    "mode": mode,
                    "severity": severity,
                }
            )
    return {
        "seed": seed,
        "stress_conditions": conditions,
        "metrics": ["accuracy", "macro_f1", "nll", "brier", "ece"],
        "cross_dataset": {
            "split_protocol": "cross_dataset",
            "selection": "source-dataset validation only",
            "test_policy": "one entire dataset held out",
        },
    }
