"""Seed, autocast and backbone-loading helpers."""
from __future__ import annotations

import json
import random
from contextlib import nullcontext
from typing import ContextManager, Dict

import numpy as np
import torch
from .config import BSSMConfig
from .model import BSSM

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _autocast(config: BSSMConfig, device: torch.device) -> ContextManager[None]:
    if device.type != "cuda":
        return nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16)

def load_backbone_state(model: BSSM, path: str) -> Dict[str, object]:
    """Ignore classifier and token heads while requiring every backbone tensor to match exactly."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    if not isinstance(state, dict):
        raise ValueError("Backbone checkpoint must contain a model state dictionary")
    prefixes = ("classifier.", "token_head.")
    filtered = {key: value for key, value in state.items() if not key.startswith(prefixes)}
    expected = {key: value for key, value in model.state_dict().items() if not key.startswith(prefixes)}
    missing = sorted(set(expected) - set(filtered))
    unexpected = sorted(set(filtered) - set(expected))
    mismatched = sorted(
        key for key in set(filtered) & set(expected)
        if not torch.is_tensor(filtered[key]) or filtered[key].shape != expected[key].shape
    )
    report = {
        "skipped_keys": sorted(key for key in state if key.startswith(prefixes)),
        "missing_keys": missing, "unexpected_keys": unexpected,
        "shape_mismatches": mismatched,
    }
    if missing or unexpected or mismatched:
        raise ValueError("Backbone checkpoint mismatch: %s" % json.dumps(report, sort_keys=True))
    model.load_state_dict(filtered, strict=False)
    return report
