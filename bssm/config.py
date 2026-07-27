from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class BSSMConfig:
    seed: int = 0
    sampling_rate: int = 250
    patch_size: int = 200
    num_channels: int = 22
    num_classes: int = 4
    embed_dim: int = 200
    depth: int = 12
    num_heads: int = 10
    mlp_ratio: float = 4.0
    block_pattern: List[str] = None
    num_experts: int = 8
    top_k: int = 2
    codebook_size: int = 8192
    code_dim: int = 64
    dwt_levels: int = 4
    wavelet: str = "db4"
    mask_ratio: float = 0.5
    lambda_vq: float = 1.0
    lambda_phys: float = 0.1
    lambda_balance: float = 0.01
    dropout: float = 0.1
    batch_size: int = 32
    epochs: int = 50
    learning_rate: float = 5e-4
    weight_decay: float = 0.05
    warmup_epochs: int = 5
    early_stopping_patience: int = 10
    left_channel_indices: List[int] = None
    right_channel_indices: List[int] = None
    normalization: str = "trial_channel_zscore"

    def __post_init__(self) -> None:
        if self.block_pattern is None:
            self.block_pattern = ["ssm", "ssm", "attn", "moe"]
        if self.left_channel_indices is None:
            self.left_channel_indices = []
        if self.right_channel_indices is None:
            self.right_channel_indices = []
        if not self.wavelet:
            raise ValueError("wavelet must be a valid PyWavelets wavelet name")
        if self.embed_dim % self.num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        if not 0.0 < self.mask_ratio < 1.0:
            raise ValueError("mask_ratio must be between 0 and 1")
        if not 1 <= self.top_k <= self.num_experts:
            raise ValueError("top_k must be in [1, num_experts]")
        valid = {"ssm", "attn", "moe"}
        unknown = set(self.block_pattern) - valid
        if unknown:
            raise ValueError("Unknown block types: %s" % sorted(unknown))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_config(path: str) -> BSSMConfig:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return BSSMConfig(**payload)


def save_resolved_config(config: BSSMConfig, path: str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(config.to_dict(), indent=2, sort_keys=True),
        encoding="utf-8",
    )
