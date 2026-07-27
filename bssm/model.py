from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import BSSMConfig


class DB4DWT(nn.Module):
    def __init__(self, levels: int = 4, wavelet: str = "db4") -> None:
        super().__init__()
        self.levels = levels
        self.wavelet = wavelet
        if wavelet == "db4":
            low_values = [
                -0.010597401785069032,
                0.0328830116668852,
                0.030841381835560764,
                -0.18703481171909309,
                -0.027983769416859854,
                0.6308807679298587,
                0.7148465705529154,
                0.2303778133088964,
            ]
            high_values = [
                -0.2303778133088964,
                0.7148465705529154,
                -0.6308807679298587,
                -0.027983769416859854,
                0.18703481171909309,
                0.030841381835560764,
                -0.0328830116668852,
                -0.010597401785069032,
            ]
        else:
            try:
                import pywt
            except ImportError as exc:
                raise ImportError(
                    "PyWavelets is required for wavelet %r sensitivity runs" % wavelet
                ) from exc
            basis = pywt.Wavelet(wavelet)
            low_values = basis.dec_lo
            high_values = basis.dec_hi
        low = torch.tensor(low_values, dtype=torch.float32)
        high = torch.tensor(high_values, dtype=torch.float32)
        self.register_buffer("low_filter", low.flip(0).view(1, 1, -1))
        self.register_buffer("high_filter", high.flip(0).view(1, 1, -1))

    def forward(self, x: torch.Tensor, normalize: bool = True) -> List[torch.Tensor]:
        original_shape = x.shape[:-1]
        current = x.reshape(-1, 1, x.shape[-1])
        details: List[torch.Tensor] = []
        padding = self.low_filter.shape[-1] - 2
        for _ in range(self.levels):
            if current.shape[-1] < self.low_filter.shape[-1]:
                raise ValueError("Signal is too short for %d DWT levels" % self.levels)
            padded = F.pad(current, (padding, padding), mode="reflect")
            detail = F.conv1d(padded, self.high_filter, stride=2)
            current = F.conv1d(padded, self.low_filter, stride=2)
            detail = detail.reshape(*original_shape, detail.shape[-1])
            if normalize:
                mean = detail.mean(dim=-1, keepdim=True)
                std = detail.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
                detail = (detail - mean) / std
            details.append(detail)
        return details

    def target(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat(self.forward(x, normalize=True), dim=-1)


class VectorQuantizer(nn.Module):
    def __init__(self, size: int, dim: int, commitment: float = 0.25) -> None:
        super().__init__()
        self.size = size
        self.dim = dim
        self.commitment = commitment
        self.embedding = nn.Embedding(size, dim)
        nn.init.normal_(self.embedding.weight, std=0.02)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_norm = F.normalize(z, dim=-1)
        code_norm = F.normalize(self.embedding.weight, dim=-1)
        distance = (
            z_norm.pow(2).sum(dim=-1, keepdim=True)
            - 2 * z_norm @ code_norm.t()
            + code_norm.pow(2).sum(dim=-1).unsqueeze(0)
        )
        indices = distance.argmin(dim=-1)
        quantized = self.embedding(indices)
        codebook_loss = F.mse_loss(quantized, z.detach())
        commitment_loss = F.mse_loss(z, quantized.detach())
        loss = codebook_loss + self.commitment * commitment_loss
        quantized_st = z + (quantized - z).detach()
        return quantized_st, indices, loss


class WaveletVQTokenizer(nn.Module):
    def __init__(self, config: BSSMConfig) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.lambda_vq = config.lambda_vq
        self.dwt = DB4DWT(config.dwt_levels, config.wavelet)
        hidden = max(32, config.code_dim * 2)
        self.encoder = nn.Sequential(
            nn.Conv1d(1, hidden // 2, kernel_size=7, stride=2, padding=3),
            nn.GroupNorm(4, hidden // 2),
            nn.GELU(),
            nn.Conv1d(hidden // 2, hidden, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(4, hidden),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(hidden, config.code_dim),
        )
        self.quantizer = VectorQuantizer(config.codebook_size, config.code_dim)
        with torch.no_grad():
            target_dim = self.dwt.target(torch.zeros(1, config.patch_size)).shape[-1]
        self.target_dim = int(target_dim)
        self.decoder = nn.Sequential(
            nn.Linear(config.code_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.target_dim),
        )

    def _flatten(self, patches: torch.Tensor) -> Tuple[torch.Tensor, torch.Size]:
        if patches.shape[-1] != self.patch_size:
            raise ValueError(
                "Tokenizer expects patch size %d, got %d"
                % (self.patch_size, patches.shape[-1])
            )
        leading = patches.shape[:-1]
        flat = patches.reshape(-1, self.patch_size)
        return flat, leading

    def encode(self, patches: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat, leading = self._flatten(patches)
        z = self.encoder(flat.unsqueeze(1))
        quantized, indices, vq_loss = self.quantizer(z)
        return (
            quantized.reshape(*leading, -1),
            indices.reshape(*leading),
            vq_loss,
        )

    @torch.no_grad()
    def encode_indices(self, patches: torch.Tensor) -> torch.Tensor:
        _, indices, _ = self.encode(patches)
        return indices

    def forward(self, patches: torch.Tensor) -> Dict[str, torch.Tensor]:
        flat, leading = self._flatten(patches)
        z = self.encoder(flat.unsqueeze(1))
        quantized, indices, vq_loss = self.quantizer(z)
        prediction = self.decoder(quantized)
        target = self.dwt.target(flat)
        reconstruction_loss = F.mse_loss(prediction, target)
        total = reconstruction_loss + self.lambda_vq * vq_loss
        return {
            "loss": total,
            "reconstruction_loss": reconstruction_loss,
            "vq_loss": vq_loss,
            "indices": indices.reshape(*leading),
            "quantized": quantized.reshape(*leading, -1),
            "target": target.reshape(*leading, -1),
            "prediction": prediction.reshape(*leading, -1),
        }


def patchify(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    if x.ndim != 3:
        raise ValueError("EEG input must have shape [batch, channels, time]")
    if x.shape[-1] < patch_size:
        raise ValueError("EEG trial is shorter than one patch")
    usable = (x.shape[-1] // patch_size) * patch_size
    return x[..., :usable].unfold(-1, patch_size, patch_size).contiguous()


class TemporalPatchEncoder(nn.Module):
    def __init__(self, patch_size: int, dim: int) -> None:
        super().__init__()
        hidden = max(16, dim // 4)
        self.network = nn.Sequential(
            nn.Conv1d(1, hidden, kernel_size=15, stride=4, padding=7),
            nn.GroupNorm(4, hidden),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(4, hidden),
            nn.GELU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            flattened = self.network(torch.zeros(1, 1, patch_size)).shape[-1]
        self.projection = nn.Linear(flattened, dim)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        leading = patches.shape[:-1]
        flat = patches.reshape(-1, 1, patches.shape[-1])
        encoded = self.projection(self.network(flat))
        return encoded.reshape(*leading, -1)


class FeedForward(nn.Module):
    def __init__(self, dim: int, ratio: float, dropout: float) -> None:
        super().__init__()
        hidden = int(dim * ratio)
        self.network = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class ReferenceSelectiveSSM(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.input_projection = nn.Linear(dim, dim * 3)
        self.state_projection = nn.Linear(dim, dim)
        self.output_projection = nn.Linear(dim, dim)
        self.log_decay = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, gate, delta = self.input_projection(x).chunk(3, dim=-1)
        batch, length, dim = x.shape
        state = x.new_zeros(batch, dim)
        outputs = []
        base_decay = F.softplus(self.log_decay).unsqueeze(0)
        for step in range(length):
            dt = F.softplus(delta[:, step])
            decay = torch.exp(-dt * base_decay)
            proposal = torch.tanh(self.state_projection(u[:, step]))
            state = decay * state + (1.0 - decay) * proposal
            outputs.append(state * torch.sigmoid(gate[:, step]) + u[:, step])
        return self.output_projection(torch.stack(outputs, dim=1))


class SelectiveSSMBlock(nn.Module):
    def __init__(self, dim: int, ratio: float, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        try:
            from mamba_ssm import Mamba

            self.core = Mamba(d_model=dim, d_state=16, d_conv=4, expand=2)
            self.backend = "mamba_ssm"
        except ImportError:
            self.core = ReferenceSelectiveSSM(dim)
            self.backend = "reference_selective_ssm"
        self.ffn = FeedForward(dim, ratio, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.core(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class AttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ratio: float, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(
            dim,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn = FeedForward(dim, ratio, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = self.norm1(x)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            need_weights=False,
        )
        x = x + attended
        return x + self.ffn(self.norm2(x))


class PhysiologyAnchorBuilder(nn.Module):
    ANCHOR_NAMES = ("left_mu", "right_mu", "left_beta", "right_beta")

    def __init__(
        self,
        sampling_rate: float,
        num_experts: int,
        left_channel_indices: Sequence[int],
        right_channel_indices: Sequence[int],
    ) -> None:
        super().__init__()
        self.sampling_rate = float(sampling_rate)
        self.num_experts = int(num_experts)
        self.left_channel_indices = tuple(int(x) for x in left_channel_indices)
        self.right_channel_indices = tuple(int(x) for x in right_channel_indices)
        assignment = torch.arange(num_experts, dtype=torch.long) % 4
        self.register_buffer("expert_anchor_assignment", assignment)

    def _sides(
        self,
        channels: int,
        device: torch.device,
        supplied: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if supplied is not None:
            if supplied.numel() != channels:
                raise ValueError("channel_sides length does not match EEG channels")
            return supplied.to(device=device, dtype=torch.float32)
        side = torch.full((channels,), 0.5, device=device)
        valid_left = [i for i in self.left_channel_indices if i < channels]
        valid_right = [i for i in self.right_channel_indices if i < channels]
        if valid_left:
            side[torch.tensor(valid_left, device=device)] = 0.0
        if valid_right:
            side[torch.tensor(valid_right, device=device)] = 1.0
        return side

    def forward(
        self,
        patches: torch.Tensor,
        channel_sides: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        window = torch.hann_window(
            patches.shape[-1],
            dtype=patches.dtype,
            device=patches.device,
        )
        spectrum = torch.fft.rfft(patches * window, dim=-1)
        power = spectrum.abs().pow(2)
        frequency = torch.fft.rfftfreq(
            patches.shape[-1],
            d=1.0 / self.sampling_rate,
            device=patches.device,
        )
        mu_mask = (frequency >= 8.0) & (frequency < 13.0)
        beta_mask = (frequency >= 13.0) & (frequency <= 30.0)
        if not mu_mask.any() or not beta_mask.any():
            raise ValueError("Patch/sampling-rate combination cannot resolve mu and beta bands")
        mu = power[..., mu_mask].mean(dim=-1).clamp_min(1e-8)
        beta = power[..., beta_mask].mean(dim=-1).clamp_min(1e-8)
        band = torch.stack([mu, beta], dim=-1)
        band = band / band.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        sides = self._sides(patches.shape[1], patches.device, channel_sides)
        left_weight = torch.where(sides == 0.0, 1.0, torch.where(sides == 1.0, 0.0, 0.5))
        right_weight = 1.0 - left_weight
        left_weight = left_weight.view(1, -1, 1)
        right_weight = right_weight.view(1, -1, 1)
        anchors = torch.stack(
            [
                left_weight * band[..., 0],
                right_weight * band[..., 0],
                left_weight * band[..., 1],
                right_weight * band[..., 1],
            ],
            dim=-1,
        )
        anchors = anchors / anchors.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        counts = torch.bincount(
            self.expert_anchor_assignment,
            minlength=4,
        ).clamp_min(1)
        expert_target = anchors[..., self.expert_anchor_assignment]
        expert_target = expert_target / counts[self.expert_anchor_assignment]
        expert_target = expert_target / expert_target.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return {
            "anchor_target": anchors,
            "expert_target": expert_target,
            "mu_power": mu,
            "beta_power": beta,
            "channel_side": sides,
        }


class TopKSparseMoE(nn.Module):
    def __init__(
        self,
        dim: int,
        ratio: float,
        num_experts: int,
        top_k: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(dim, num_experts)
        self.experts = nn.ModuleList(
            [FeedForward(dim, ratio, dropout) for _ in range(num_experts)]
        )

    def forward(
        self,
        x: torch.Tensor,
        physiology_target: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        logits = self.router(x)
        probabilities = logits.softmax(dim=-1)
        top_values, top_indices = probabilities.topk(self.top_k, dim=-1)
        sparse_weights = torch.zeros_like(probabilities).scatter(
            -1,
            top_indices,
            top_values,
        )
        sparse_weights = sparse_weights / sparse_weights.sum(
            dim=-1,
            keepdim=True,
        ).clamp_min(1e-8)
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=-2)
        output = (expert_outputs * sparse_weights.unsqueeze(-1)).sum(dim=-2)

        importance = probabilities.mean(dim=(0, 1))
        load = (sparse_weights > 0).float().mean(dim=(0, 1))
        balance_loss = self.num_experts * torch.sum(importance * load)
        if physiology_target is None:
            physiology_loss = x.new_zeros(())
        else:
            physiology_loss = F.kl_div(
                probabilities.clamp_min(1e-8).log(),
                physiology_target.detach(),
                reduction="batchmean",
            ) / x.shape[1]
        return output, {
            "router_logits": logits,
            "router_probabilities": probabilities,
            "top_indices": top_indices,
            "top_weights": top_values,
            "balance_loss": balance_loss,
            "physiology_loss": physiology_loss,
        }


class MoEBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        ratio: float,
        num_experts: int,
        top_k: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.moe = TopKSparseMoE(dim, ratio, num_experts, top_k, dropout)

    def forward(
        self,
        x: torch.Tensor,
        physiology_target: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        output, metadata = self.moe(self.norm(x), physiology_target)
        return x + output, metadata


class BSSM(nn.Module):
    def __init__(self, config: BSSMConfig) -> None:
        super().__init__()
        self.config = config
        self.patch_encoder = TemporalPatchEncoder(config.patch_size, config.embed_dim)
        self.channel_embedding = nn.Embedding(config.num_channels, config.embed_dim)
        self.time_embedding = nn.Parameter(torch.zeros(1, 64, config.embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, config.embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.embed_dim))
        self.anchor_builder = PhysiologyAnchorBuilder(
            config.sampling_rate,
            config.num_experts,
            config.left_channel_indices,
            config.right_channel_indices,
        )

        schedule = [
            config.block_pattern[i % len(config.block_pattern)]
            for i in range(config.depth)
        ]
        self.block_types = schedule
        blocks: List[nn.Module] = []
        for block_type in schedule:
            if block_type == "ssm":
                blocks.append(
                    SelectiveSSMBlock(
                        config.embed_dim,
                        config.mlp_ratio,
                        config.dropout,
                    )
                )
            elif block_type == "attn":
                blocks.append(
                    AttentionBlock(
                        config.embed_dim,
                        config.num_heads,
                        config.mlp_ratio,
                        config.dropout,
                    )
                )
            else:
                blocks.append(
                    MoEBlock(
                        config.embed_dim,
                        config.mlp_ratio,
                        config.num_experts,
                        config.top_k,
                        config.dropout,
                    )
                )
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.LayerNorm(config.embed_dim)
        self.classifier = nn.Linear(config.embed_dim, config.num_classes)
        self.token_head = nn.Linear(config.embed_dim, config.codebook_size)
        nn.init.normal_(self.time_embedding, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)

    def _embed(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        channel_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        patches = patchify(x, self.config.patch_size)
        batch, channels, windows, _ = patches.shape
        if channels > self.config.num_channels:
            raise ValueError(
                "Model configured for at most %d channels, got %d"
                % (self.config.num_channels, channels)
            )
        if windows > self.time_embedding.shape[1]:
            raise ValueError("Increase time_embedding capacity for %d patches" % windows)
        embedded = self.patch_encoder(patches)
        if channel_ids is None:
            channel_ids = torch.arange(channels, device=x.device)
        else:
            channel_ids = channel_ids.to(device=x.device, dtype=torch.long)
            if channel_ids.numel() != channels:
                raise ValueError("channel_ids length does not match EEG channels")
            if int(channel_ids.max()) >= self.config.num_channels:
                raise ValueError("channel id exceeds configured embedding capacity")
        channel_pos = self.channel_embedding(channel_ids).view(1, channels, 1, -1)
        time_pos = self.time_embedding[:, :windows].view(1, 1, windows, -1)
        embedded = embedded + channel_pos + time_pos
        tokens = embedded.reshape(batch, channels * windows, -1)
        if mask is not None:
            if mask.shape != tokens.shape[:2]:
                raise ValueError("Mask shape does not match patch tokens")
            tokens = torch.where(mask.unsqueeze(-1), self.mask_token, tokens)
        return tokens, patches

    def forward_features(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_routing: bool = False,
        channel_ids: Optional[torch.Tensor] = None,
        channel_sides: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        tokens, patches = self._embed(x, mask, channel_ids)
        physiology = self.anchor_builder(patches, channel_sides)
        physiology_target = physiology["expert_target"].reshape(
            tokens.shape[0],
            tokens.shape[1],
            -1,
        )
        routing: List[Dict[str, torch.Tensor]] = []
        balance_losses: List[torch.Tensor] = []
        physiology_losses: List[torch.Tensor] = []
        hidden = tokens
        for block_type, block in zip(self.block_types, self.blocks):
            if block_type == "moe":
                hidden, metadata = block(hidden, physiology_target)
                balance_losses.append(metadata["balance_loss"])
                physiology_losses.append(metadata["physiology_loss"])
                if return_routing:
                    routing.append(metadata)
            else:
                hidden = block(hidden)
        hidden = self.norm(hidden)
        zero = hidden.new_zeros(())
        return {
            "hidden": hidden,
            "patches": patches,
            "physiology": physiology,
            "routing": routing,
            "balance_loss": torch.stack(balance_losses).mean() if balance_losses else zero,
            "physiology_loss": (
                torch.stack(physiology_losses).mean() if physiology_losses else zero
            ),
        }

    def forward(
        self,
        x: torch.Tensor,
        return_routing: bool = False,
        channel_ids: Optional[torch.Tensor] = None,
        channel_sides: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        features = self.forward_features(
            x,
            return_routing=return_routing,
            channel_ids=channel_ids,
            channel_sides=channel_sides,
        )
        pooled = features["hidden"].mean(dim=1)
        features["logits"] = self.classifier(pooled)
        return features

    def forward_pretrain(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        return_routing: bool = False,
        channel_ids: Optional[torch.Tensor] = None,
        channel_sides: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        features = self.forward_features(
            x,
            mask=mask,
            return_routing=return_routing,
            channel_ids=channel_ids,
            channel_sides=channel_sides,
        )
        features["token_logits"] = self.token_head(features["hidden"])
        return features

    def set_finetune_mode(self, mode: str) -> None:
        if mode not in {"linear_probe", "full_finetune", "from_scratch"}:
            raise ValueError("Unknown finetune mode %r" % mode)
        for parameter in self.parameters():
            parameter.requires_grad = mode != "linear_probe"
        for parameter in self.classifier.parameters():
            parameter.requires_grad = True

    @property
    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @property
    def total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def random_mask(
    batch: int,
    length: int,
    ratio: float,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    noise = torch.rand(batch, length, device=device, generator=generator)
    count = max(1, min(length - 1, int(round(length * ratio))))
    order = noise.argsort(dim=1)
    mask = torch.zeros(batch, length, dtype=torch.bool, device=device)
    mask.scatter_(1, order[:, -count:], True)
    return mask


def masked_token_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    if not mask.any():
        raise ValueError("Masked-token loss received an empty mask")
    return F.cross_entropy(logits[mask], targets[mask])
