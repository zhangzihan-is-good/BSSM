from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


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
    mlp_size: Optional[int] = None
    conv_channels: List[int] = None
    conv_kernels: List[int] = None
    conv_strides: List[int] = None
    conv_paddings: List[int] = None
    conv_groups: int = 4
    max_patches: int = 64
    drop_path: float = 0.1
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    block_pattern: List[str] = None
    num_experts: int = 8
    top_k: int = 2
    codebook_size: int = 8192
    code_dim: int = 64
    tok_embed_dim: int = 256
    tok_encoder_layers: int = 6
    tok_decoder_layers: int = 3
    tok_num_heads: int = 8
    tok_mlp_ratio: float = 4.0
    vq_beta: float = 0.25
    dead_code_patience: int = 100
    dwt_levels: int = 4
    wavelet: str = "db4"
    ssm_backend: str = "mamba_ssm"
    token_order: str = "channel_major"
    mask_ratio: float = 0.5
    mask_strategy: str = "random"
    symmetric_mask: bool = True
    lambda_vq: float = 1.0
    lambda_balance: float = 0.01
    dropout: float = 0.1
    weight_decay: float = 0.05
    ft_batch_size: int = 32
    ft_epochs: int = 100
    ft_learning_rate: float = 1e-3
    ft_weight_decay: float = 0.01
    ft_warmup_epochs: int = 5
    micro_batch_size: Optional[int] = None
    tokenizer_micro_batch_size: Optional[int] = None
    token_budget: int = 4096
    effective_batch_size: int = 512
    dataset_weights: Dict[str, float] = None
    curriculum_boundaries: List[float] = None
    curriculum_patches: List[int] = None
    tokenizer_max_steps: int = 100000
    tokenizer_warmup_steps: int = 10000
    tokenizer_learning_rate: float = 5e-4
    stage1_max_steps: int = 100000
    stage1_warmup_steps: int = 10000
    stage1_learning_rate: float = 5e-4
    stage2_max_steps: int = 50000
    stage2_warmup_steps: int = 5000
    stage2_learning_rate: float = 5e-4
    adam_betas: List[float] = None
    gradient_clip: float = 3.0
    eval_every_steps: int = 1000
    validation_per_dataset: int = 64
    extra_bandpass: Optional[List[float]] = None
    reference: str = "none"
    pretrain_max_patches: int = 5
    downstream_seeds: List[int] = None
    window_seconds: float = 4.0
    tta_offsets: List[float] = None
    tta_amplitude_scales: List[float] = None
    ft_layer_decay: float = 0.75
    ft_drop_path: float = 0.1
    ft_label_smoothing: float = 0.0
    ft_gradient_clip: float = 3.0
    ft_power_embedding_lr_scale: float = 10.0
    ft_aug_sr_prob: float = 0.0
    ft_aug_sr_segments: int = 8
    ft_aug_noise_std: float = 0.0
    ft_aug_channel_dropout: float = 0.0
    ft_spatial_adapter_lr_scale: float = 10.0
    ft_warmup_frozen_epochs: int = 0
    downstream_patch_stride: Optional[int] = None
    sd_split_seed: int = 0
    crop_seconds: float = 3.2
    normalization: str = "scale_100uV"

    def __post_init__(self) -> None:
        if self.block_pattern is None:
            self.block_pattern = ["mamba", "mamba", "mamba", "moe_attn"]
        defaults = {
            "conv_channels": [16, 16, 16],
            "conv_kernels": [15, 3, 3],
            "conv_strides": [8, 1, 1],
            "conv_paddings": [7, 1, 1],
            "dataset_weights": {},
            "curriculum_boundaries": [0.2, 0.4, 0.6, 1.0],
            "curriculum_patches": [2, 3, 4, 5],
            "adam_betas": [0.9, 0.98],
            "downstream_seeds": [0],
            "tta_offsets": [0.0, 0.2, 0.4, 0.6, 0.8],
            "tta_amplitude_scales": [1.0],
        }
        for key, value in defaults.items():
            if getattr(self, key) is None:
                setattr(self, key, value.copy())


        fixed = {'wavelet': 'db4', 'token_order': 'channel_major', 'mask_strategy': 'random', 'normalization': 'scale_100uV', 'extra_bandpass': None, 'downstream_patch_stride': None}
        for name, expected in fixed.items():
            if getattr(self, name) != expected:
                raise ValueError("%s=%r is not supported in this release; requires %r" % (name, getattr(self, name), expected))

        def integer(value: object, minimum: int = 1) -> bool:
            return isinstance(value, int) and not isinstance(value, bool) and value >= minimum

        def finite(value: object, minimum: Optional[float] = None, strict: bool = False) -> bool:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                return False
            return minimum is None or (value > minimum if strict else value >= minimum)

        if not finite(self.ft_power_embedding_lr_scale, 0.0, strict=True):
            raise ValueError("ft_power_embedding_lr_scale must be finite and positive")
        if not finite(self.ft_aug_sr_prob, 0.0) or self.ft_aug_sr_prob > 1:
            raise ValueError("ft_aug_sr_prob must be finite and in [0,1]")
        if not integer(self.ft_aug_sr_segments, 2) or 1000 % self.ft_aug_sr_segments:
            raise ValueError("ft_aug_sr_segments must be an integer >=2 dividing 1000")
        if not finite(self.ft_aug_noise_std, 0.0):
            raise ValueError("ft_aug_noise_std must be finite and nonnegative")
        if not finite(self.ft_aug_channel_dropout, 0.0) or self.ft_aug_channel_dropout > 1:
            raise ValueError("ft_aug_channel_dropout must be finite and in [0,1]")
        if not finite(self.ft_spatial_adapter_lr_scale, 0.0, strict=True):
            raise ValueError("ft_spatial_adapter_lr_scale must be finite and positive")
        if not integer(self.ft_warmup_frozen_epochs, 0):
            raise ValueError("ft_warmup_frozen_epochs must be a nonnegative integer")
        if self.downstream_patch_stride is not None and (
                not integer(self.downstream_patch_stride) or self.downstream_patch_stride > self.patch_size
                or self.patch_size % self.downstream_patch_stride):
            raise ValueError("downstream_patch_stride must be a positive integer dividing patch_size")

        positive_integers = ("eval_every_steps", "validation_per_dataset", "conv_groups", "max_patches", "d_state", "d_conv", "expand", "tok_embed_dim", "tok_num_heads", "token_budget", "effective_batch_size", "tokenizer_max_steps", "stage1_max_steps", "stage2_max_steps", "pretrain_max_patches")
        for name in positive_integers:
            if not integer(getattr(self, name)):
                raise ValueError("%s must be a positive integer" % name)
        for name in ("tok_encoder_layers", "tok_decoder_layers", "dead_code_patience",
                     "tokenizer_warmup_steps", "stage1_warmup_steps", "stage2_warmup_steps"):
            if not integer(getattr(self, name), 0):
                raise ValueError("%s must be a nonnegative integer" % name)
        if self.mlp_size is not None and not integer(self.mlp_size):
            raise ValueError("mlp_size must be a positive integer or None")
        for name in ("conv_channels", "conv_kernels", "conv_strides", "conv_paddings"):
            values = getattr(self, name)
            if not isinstance(values, (list, tuple)) or any(not integer(value, 0 if name == "conv_paddings" else 1) for value in values):
                raise ValueError("%s must contain valid integers" % name)
        for name in ("tokenizer_learning_rate", "stage1_learning_rate", "stage2_learning_rate", "vq_beta"):
            if not finite(getattr(self, name), 0.0):
                raise ValueError("%s must be finite and nonnegative" % name)
        for name in ("gradient_clip", "ft_gradient_clip", "tok_mlp_ratio"):
            if not finite(getattr(self, name), 0.0, strict=True):
                raise ValueError("%s must be finite and positive" % name)
        if not isinstance(self.dataset_weights, dict) or any(
            not isinstance(key, str) or not finite(value, 0.0)
            for key, value in self.dataset_weights.items()
        ):
            raise ValueError("dataset_weights must map dataset names to finite nonnegative weights")
        for name in ("curriculum_boundaries", "curriculum_patches", "adam_betas", "tta_offsets", "tta_amplitude_scales"):
            if not isinstance(getattr(self, name), (list, tuple)) or not getattr(self, name):
                raise ValueError("%s must be a nonempty sequence" % name)
        if any(not finite(value, 0.0, strict=True) or value > 1.0 for value in self.curriculum_boundaries):
            raise ValueError("curriculum boundaries must be finite values in (0,1]")
        if any(not integer(value) for value in self.curriculum_patches) or any(a > b for a, b in zip(self.curriculum_patches, self.curriculum_patches[1:])):
            raise ValueError("curriculum_patches must contain nondecreasing positive integers")
        if any(not finite(value) for values in (self.adam_betas, self.tta_offsets) for value in values):
            raise ValueError("adam_betas and tta_offsets must contain finite values")
        if any(not finite(value, 0.0, strict=True) for values in (self.tta_amplitude_scales,) for value in values):
            raise ValueError("amplitude scales must be finite and positive")
        for name in ("window_seconds", "ft_layer_decay"):
            if not finite(getattr(self, name), 0.0, strict=True):
                raise ValueError("%s must be finite and positive" % name)
        if not integer(self.sd_split_seed, 0):
            raise ValueError("sd_split_seed must be a nonnegative integer")
        if not 1 <= self.pretrain_max_patches <= min(10, self.max_patches):
            raise ValueError("pretrain_max_patches must be in [1,min(10,max_patches)]")
        if self.extra_bandpass is not None and (
            not isinstance(self.extra_bandpass, (list, tuple)) or len(self.extra_bandpass) != 2
            or any(not finite(value, 0.0, strict=True) for value in self.extra_bandpass)
            or not self.extra_bandpass[0] < self.extra_bandpass[1] < self.sampling_rate / 2
        ):
            raise ValueError("extra_bandpass must be [low,high] within (0,Nyquist), or None")
        if not finite(self.crop_seconds, 0.0, strict=True) or self.crop_seconds > 4.0:
            raise ValueError("crop_seconds must be finite and in (0,4]")
        if not self.wavelet:
            raise ValueError("wavelet must be a valid PyWavelets wavelet name")
        choices = {
            "ssm_backend": {"mamba_ssm", "reference"},
            "reference": {"none", "car"},
        }
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError("%s must be one of %s" % (name, sorted(allowed)))
        for name in ("ft_batch_size", "ft_epochs"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError("%s must be a positive integer" % name)
        for name in ("micro_batch_size", "tokenizer_micro_batch_size"):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
            ):
                raise ValueError("%s must be a positive integer or None" % name)
        if (
            not isinstance(self.ft_warmup_epochs, int)
            or isinstance(self.ft_warmup_epochs, bool)
            or self.ft_warmup_epochs < 0
        ):
            raise ValueError("ft_warmup_epochs must be a nonnegative integer")
        for name in ("ft_learning_rate", "ft_weight_decay"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError("%s must be finite and nonnegative" % name)
        if self.embed_dim % self.num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        if not 0.0 < self.mask_ratio < 1.0:
            raise ValueError("mask_ratio must be between 0 and 1")
        if not 1 <= self.top_k <= self.num_experts:
            raise ValueError("top_k must be in [1, num_experts]")
        valid = {"attn", "mamba", "moe_attn"}
        unknown = set(self.block_pattern) - valid
        if unknown:
            raise ValueError("Unknown block types: %s" % sorted(unknown))
        if not self.block_pattern or self.depth < 1:
            raise ValueError("depth and block_pattern must be nonempty")
        if not (len(self.conv_channels) == len(self.conv_kernels) == len(self.conv_strides) == len(self.conv_paddings) == 3):
            raise ValueError("Primary Encoder requires three convolution blocks")
        if any(v <= 0 for values in (self.conv_channels, self.conv_kernels, self.conv_strides) for v in values):
            raise ValueError("convolution channels, kernels and strides must be positive")
        if any(v < 0 for v in self.conv_paddings):
            raise ValueError("convolution padding must be nonnegative")
        if self.conv_groups < 1 or any(v % self.conv_groups for v in self.conv_channels):
            raise ValueError("conv_groups must divide every convolution output width")
        if self.tok_embed_dim % self.tok_num_heads:
            raise ValueError("tok_embed_dim must be divisible by tok_num_heads")
        for name in ("max_patches", "d_state", "d_conv", "expand", "tok_embed_dim", "tok_num_heads", "token_budget", "effective_batch_size", "tokenizer_max_steps", "stage1_max_steps", "stage2_max_steps"):
            if getattr(self, name) <= 0:
                raise ValueError("%s must be positive" % name)
        for name in ("tok_encoder_layers", "tok_decoder_layers", "dead_code_patience", "tokenizer_warmup_steps", "stage1_warmup_steps", "stage2_warmup_steps"):
            if getattr(self, name) < 0:
                raise ValueError("%s must be nonnegative" % name)
        if not 0 <= self.drop_path < 1 or not 0 <= self.ft_drop_path < 1:
            raise ValueError("drop path must be in [0, 1)")
        if len(self.curriculum_boundaries) != len(self.curriculum_patches) or not self.curriculum_boundaries or self.curriculum_boundaries[-1] != 1.0 or any(a >= b for a, b in zip([0.0] + list(self.curriculum_boundaries[:-1]), self.curriculum_boundaries)):
            raise ValueError("curriculum boundaries must increase to 1 and match patch lengths")
        if any(v < 1 or v > self.max_patches for v in self.curriculum_patches):
            raise ValueError("curriculum patch lengths exceed temporal embedding capacity")
        if len(self.adam_betas) != 2 or any(not 0 <= v < 1 for v in self.adam_betas):
            raise ValueError("adam_betas must contain two values in [0,1)")
        if not self.tta_offsets or not self.tta_amplitude_scales or any(v <= 0 for v in self.tta_amplitude_scales):
            raise ValueError("TTA grids must be nonempty and amplitude scales positive")

    @property
    def effective_tokenizer_micro_batch_size(self) -> Optional[int]:
        return self.micro_batch_size if self.tokenizer_micro_batch_size is None else self.tokenizer_micro_batch_size

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)




def save_resolved_config(config: BSSMConfig, path: str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(config.to_dict(), indent=2, sort_keys=True),
        encoding="utf-8",
    )
