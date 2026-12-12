"""Spatial adaptation, wavelet power and training-trial recombination."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

class ResidualSpatialAdapter(nn.Module):
    """A zero-initialized channel transform ``x + A x`` without RNG use."""

    def __init__(self, channels: int):
        super().__init__()
        if not isinstance(channels, int) or isinstance(channels, bool) or channels < 1:
            raise ValueError("Spatial adapter channels must be a positive integer")
        self.A = nn.Parameter(torch.zeros(channels, channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.A.shape[0]:
            raise ValueError("Spatial adapter requires [batch, configured channels, time]")
        return x + torch.matmul(self.A, x)


def attach_spatial_adapter(model, channels: int, device=None):
    """Attach after loading the unchanged pretrained backbone state dictionary."""
    if hasattr(model, "spatial_adapter"):
        raise ValueError("Spatial adapter has already been attached")
    model.spatial_adapter = ResidualSpatialAdapter(channels).to(device)
    return model


class ZeroLinear(nn.Linear):
    """Linear with no random initialization, including inside nn.Linear.__init__."""
    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class WaveletPowerEmbedding(nn.Module):
    """D1-D4 log power; BN defaults are eps=1e-5, momentum=0.1."""
    def __init__(self, embed_dim: int):
        super().__init__()
        from .model import DB4DWT
        self.dwt = DB4DWT(levels=4, wavelet="db4")
        self.bn = nn.BatchNorm1d(4, affine=False, eps=1e-5, momentum=0.1)
        self.projection = ZeroLinear(4, embed_dim)

    def raw_power(self, patches):
        from .model import WaveletVQTokenizer
        with torch.autocast(device_type=patches.device.type, enabled=False):
            return WaveletVQTokenizer.raw_power_target(self.dwt(patches.float()))

    def forward(self, patches):
        with torch.autocast(device_type=patches.device.type, enabled=False):
            power = self.raw_power(patches)
            normalized = self.bn(power.reshape(-1, 4))
            return self.projection(normalized).reshape(*patches.shape[:-1], -1)


def attach_power_embedding(model, device=None):
    """Create only after pretrained backbone loading; consumes no CPU/CUDA RNG."""
    if hasattr(model, "power_embedding"):
        raise ValueError("Power embedding has already been attached")
    model.power_embedding = WaveletPowerEmbedding(model.config.embed_dim).to(device).train(model.training)
    return model


class SameClassSegmentRecombination:
    """Read donors only through GuardedEpochs, restricted to this fit's rows."""
    def __init__(self, dataset, train_indices, config, stream=92011):
        from .finetune import GuardedEpochs
        if not isinstance(dataset.epochs, GuardedEpochs):
            raise ValueError("S&R requires GuardedEpochs")
        self.dataset, self.config = dataset, config
        self.allowed = set(map(int, train_indices))
        dataset.epochs.assert_allowed(self.allowed)
        if not self.allowed or set(dataset.trials.iloc[sorted(self.allowed)].session) != {1}:
            raise ValueError("S&R training donors must be nonempty Session 1 rows")
        self.rng = np.random.default_rng(np.random.SeedSequence([config.seed, stream]))
        self.pools = {}
        for index in sorted(self.allowed):
            row = dataset.trials.iloc[index]
            key = (str(row.subject_id), int(row.session), int(row.label))
            self.pools.setdefault(key, []).append(index)
        self.last_donors = []

    def __call__(self, index):
        from .finetune import _processed_epoch
        if index not in self.allowed:
            raise AssertionError("S&R target is outside current train_indices")
        source = _processed_epoch(self.dataset, index, self.config)
        self.last_donors = []
        if self.rng.random() >= self.config.ft_aug_sr_prob:
            return source
        row = self.dataset.trials.iloc[index]
        pool = self.pools[(str(row.subject_id), int(row.session), int(row.label))]
        result = source.copy()
        segment = 1000 // self.config.ft_aug_sr_segments
        for number in range(self.config.ft_aug_sr_segments):
            donor = int(self.rng.choice(pool))
            # The cue occurs at sample 125; every channel uses the same donor
            # and the same absolute temporal interval within [0,4) seconds.
            first = 125 + number * segment
            result[:, first:first + segment] = _processed_epoch(
                self.dataset, donor, self.config)[:, first:first + segment]
            self.last_donors.append(donor)
        return result
