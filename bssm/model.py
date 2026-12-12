from __future__ import annotations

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
        low = torch.tensor(low_values, dtype=torch.float32)
        high = torch.tensor(high_values, dtype=torch.float32)
        self.register_buffer("low_filter", low.flip(0).view(1, 1, -1))
        self.register_buffer("high_filter", high.flip(0).view(1, 1, -1))

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        original_shape = x.shape[:-1]
        current = x.reshape(-1, 1, x.shape[-1])
        details: List[torch.Tensor] = []
        padding = self.low_filter.shape[-1] - 2
        for _ in range(self.levels):
            if current.shape[-1] < self.low_filter.shape[-1]:
                raise ValueError("Signal is too short for %d DWT levels" % self.levels)
            # CUDA reflection padding launches one grid slice per batch row;
            # large flattened patch batches can exceed its 65535-slice limit.
            # Rows are independent, so chunking preserves values and gradients.
            if current.is_cuda and current.shape[0] > 65535:
                padded = torch.cat([
                    F.pad(chunk, (padding, padding), mode="reflect")
                    for chunk in current.split(65535, dim=0)
                ], dim=0)
            else:
                padded = F.pad(current, (padding, padding), mode="reflect")
            detail = F.conv1d(padded, self.high_filter, stride=2)
            current = F.conv1d(padded, self.low_filter, stride=2)
            detail = detail.reshape(*original_shape, detail.shape[-1])
            details.append(detail)
        return details



class VectorQuantizer(nn.Module):
    """Cosine nearest-neighbour VQ with normalized codebook/commitment terms."""

    def __init__(self, size: int, dim: int, commitment: float = 0.25, dead_code_patience: int = 100) -> None:
        super().__init__()
        self.size = size
        self.dim = dim
        self.commitment = commitment
        self.dead_code_patience = dead_code_patience
        self.embedding = nn.Embedding(size, dim)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.register_buffer("unused_steps", torch.zeros(size, dtype=torch.long))
        self.register_buffer("usage_counts", torch.zeros(size, dtype=torch.long))
        self.register_buffer("utilization", torch.tensor(0.0))
        self.register_buffer("perplexity", torch.tensor(0.0))

    @torch.no_grad()
    def _restart_dead_codes(self, z: torch.Tensor) -> None:
        if not self.training or self.dead_code_patience <= 0:
            return
        dead = self.unused_steps >= self.dead_code_patience
        if not bool(dead.any()):
            return
        candidates = F.normalize(z.detach().reshape(-1, self.dim).float(), dim=-1)
        replacement = candidates[torch.randint(candidates.shape[0], (int(dead.sum()),), device=z.device)]
        # Rank zero chooses replacements; every DDP replica keeps the same book.
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.broadcast(replacement, src=0)
        self.embedding.weight[dead] = replacement.to(self.embedding.weight.dtype)
        self.unused_steps[dead] = 0

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._restart_dead_codes(z)
        with torch.autocast(device_type=z.device.type, enabled=False):
            z_norm = F.normalize(z.float(), dim=-1)
            code_norm = F.normalize(self.embedding.weight.float(), dim=-1)
            indices = (z_norm @ code_norm.t()).argmax(dim=-1)
            quantized = F.embedding(indices, code_norm)
            codebook_loss = (quantized - z_norm.detach()).square().sum(-1).mean()
            commitment_loss = (z_norm - quantized.detach()).square().sum(-1).mean()
            loss = codebook_loss + self.commitment * commitment_loss
            # Forward is l2(q); the decoder's derivative w.r.t. p is identity,
            # as in the manuscript straight-through equation.
            quantized_st = quantized.detach() + (z.float() - z.float().detach())
        with torch.no_grad():
            counts = torch.bincount(indices.reshape(-1), minlength=self.size)
            if self.training and torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(counts)
            probabilities = counts.float() / counts.sum().clamp_min(1)
            if self.training:
                self.utilization.copy_((counts > 0).float().mean())
                self.perplexity.copy_((-probabilities * probabilities.clamp_min(1e-12).log()).sum().exp())
                self.usage_counts.add_(counts)
                self.unused_steps.add_(1)
                self.unused_steps[counts > 0] = 0
        return quantized_st, indices, loss


class WaveletVQTokenizer(nn.Module):
    def __init__(self, config: BSSMConfig) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.config = config
        self.lambda_vq = config.lambda_vq
        self.dwt = DB4DWT(config.dwt_levels, config.wavelet)
        hidden = config.tok_embed_dim
        self.encoder = TemporalPatchEncoder(config.patch_size, hidden, config)
        self.channel_embedding = nn.Embedding(config.num_channels, hidden)
        self.time_embedding = nn.Parameter(torch.empty(1, config.max_patches, hidden))
        nn.init.normal_(self.time_embedding, std=0.02)
        self.encoder_transformer = nn.ModuleList([
            AttentionBlock(hidden, config.tok_num_heads, config.tok_mlp_ratio, config.dropout)
            for _ in range(config.tok_encoder_layers)
        ])
        self.encoder_norm = nn.LayerNorm(hidden)
        self.to_code = nn.Linear(hidden, config.code_dim)
        self.quantizer = VectorQuantizer(config.codebook_size, config.code_dim, config.vq_beta, config.dead_code_patience)
        with torch.no_grad():
            components = self.raw_target_components(torch.zeros(1, config.patch_size))
        self.target_dim = sum(component.shape[-1] for component in components)
        self.register_buffer("target_mean", torch.zeros(len(components)))
        self.register_buffer("target_std", torch.ones(len(components)))
        self.register_buffer("statistics_fitted", torch.tensor(False))
        self.decoder_input = nn.Linear(config.code_dim, hidden)
        self.decoder = nn.ModuleList([
            AttentionBlock(hidden, config.tok_num_heads, config.tok_mlp_ratio, config.dropout)
            for _ in range(config.tok_decoder_layers)
        ])
        self.decoder_norm = nn.LayerNorm(hidden)
        self.output_head = nn.Linear(hidden, self.target_dim)

    @torch.no_grad()
    def raw_target_components(self, patches: torch.Tensor) -> List[torch.Tensor]:
        """Return unnormalized, float32 targets, even inside CUDA autocast."""
        with torch.autocast(device_type=patches.device.type, enabled=False):
            patches = patches.detach().float()
            return self.dwt(patches)


    def _normalize_components(self, components: List[torch.Tensor]) -> torch.Tensor:
        components = [
            (component - component.mean(dim=-1, keepdim=True))
            / component.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
            for component in components
        ]
        return torch.cat(components, dim=-1)

    @staticmethod
    def raw_power_target(components: List[torch.Tensor]) -> torch.Tensor:
        """One log-power target per unnormalized wavelet/target component."""
        return torch.stack(
            [component.square().mean(dim=-1).add(1e-8).log() for component in components],
            dim=-1,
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

    def _encoded_sequence(self, patches: torch.Tensor, channel_ids: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Size, Tuple[int, int]]:
        _, leading = self._flatten(patches)
        grid = patches
        _, channels, windows, _ = grid.shape
        if windows > self.config.max_patches:
            raise ValueError("Tokenizer temporal embedding capacity exceeded")
        ids = _channel_ids(channel_ids, channels, self.config.num_channels, grid.device)
        encoded = self.encoder(grid)
        encoded = encoded + self.channel_embedding(ids).view(1, channels, 1, -1)
        encoded = encoded + self.time_embedding[:, :windows].view(1, 1, windows, -1)
        sequence = flatten_token_grid(encoded, self.config.token_order)
        for block in self.encoder_transformer:
            sequence = block(sequence)
        return self.to_code(self.encoder_norm(sequence)), leading, (channels, windows)

    def _restore_grid(self, sequence: torch.Tensor, leading: torch.Size, shape: Tuple[int, int]) -> torch.Tensor:
        channels, windows = shape
        tail = sequence.shape[2:]
        grid = sequence.reshape(sequence.shape[0], channels, windows, *tail)
        return grid.reshape(*leading, *tail)


    @torch.no_grad()
    def encode_indices(self, patches: torch.Tensor, channel_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        z, leading, grid_shape = self._encoded_sequence(patches, channel_ids)
        _, indices, _ = self.quantizer(z)
        return self._restore_grid(indices, leading, grid_shape)

    def forward(self, patches: torch.Tensor, channel_ids: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        flat, leading = self._flatten(patches)
        z, _, grid_shape = self._encoded_sequence(patches, channel_ids)
        quantized, _, vq_loss = self.quantizer(z)
        decoded = self.decoder_input(quantized)
        for block in self.decoder:
            decoded = block(decoded)
        prediction = self._restore_grid(self.output_head(self.decoder_norm(decoded)), leading, grid_shape).reshape(flat.shape[0], -1)
        components = self.raw_target_components(flat)
        target = self._normalize_components(components)
        reconstruction_loss = F.mse_loss(prediction, target)
        total = reconstruction_loss + self.lambda_vq * vq_loss
        return {
            "loss": total, "reconstruction_loss": reconstruction_loss,
            "vq_loss": vq_loss, "power_loss": prediction.new_zeros(()),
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


def downstream_patchify(x: torch.Tensor, patch_size: int,
                        stride: Optional[int] = None) -> torch.Tensor:
    """Extract downstream patches; preserve the historical nonoverlap path."""
    if stride is None:
        return patchify(x, patch_size)
    raise ValueError("Only the reported nonoverlap patches are supported")




def flatten_token_grid(grid: torch.Tensor, token_order: str) -> torch.Tensor:
    """Flatten a [batch, channel, time, ...] grid in the configured scan order."""
    if grid.ndim < 3:
        raise ValueError("Token grid must have batch, channel, and time dimensions")
    if token_order != "channel_major":
        raise ValueError("Unknown token order %r" % token_order)
    return grid.reshape(grid.shape[0], grid.shape[1] * grid.shape[2], *grid.shape[3:])


def temporal_encoder_spec(config: Optional[BSSMConfig], dim: int) -> Tuple[List[int], List[int], List[int], List[int], int]:
    """Resolve the reported temporal convolution stack."""
    return config.conv_channels, config.conv_kernels, config.conv_strides, config.conv_paddings, config.conv_groups


class TemporalPatchEncoder(nn.Module):
    def __init__(self, patch_size: int, dim: int, config: Optional[BSSMConfig] = None) -> None:
        super().__init__()
        channels, kernels, strides, paddings, groups = temporal_encoder_spec(config, dim)
        layers: List[nn.Module] = []
        in_channels, length = 1, patch_size
        for width, kernel, stride, padding in zip(channels, kernels, strides, paddings):
            layers.extend([
                nn.Conv1d(in_channels, width, kernel, stride=stride, padding=padding),
                nn.GroupNorm(groups, width), nn.GELU(),
            ])
            length = (length + 2 * padding - kernel) // stride + 1
            if length < 1:
                raise ValueError("Convolution schedule collapses temporal patch length")
            in_channels = width
        layers.append(nn.Flatten())
        self.network = nn.Sequential(*layers)
        self.projection = nn.Linear(channels[-1] * length, dim)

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


class DropPath(nn.Module):
    """Drop a residual branch per sample, scaling surviving branches."""

    def __init__(self, probability: float = 0.0) -> None:
        super().__init__()
        self.probability = float(probability)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.probability == 0.0:
            return x
        keep = 1.0 - self.probability
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep)
        return x * mask / keep


def _channel_ids(ids: Optional[torch.Tensor], channels: int, capacity: int, device: torch.device) -> torch.Tensor:
    if ids is None:
        return torch.arange(channels, device=device)
    ids = torch.as_tensor(ids, dtype=torch.long, device=device)
    if ids.ndim != 1 or ids.numel() != channels:
        raise ValueError("channel_ids length does not match EEG channels")
    if bool((ids < 0).any()) or bool((ids >= capacity).any()):
        raise ValueError("channel id exceeds configured embedding capacity")
    return ids






class AttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ratio: float, dropout: float, drop_path: float = 0.0) -> None:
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
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = self.norm1(x)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            need_weights=False,
        )
        x = x + self.drop_path(attended)
        return x + self.drop_path(self.ffn(self.norm2(x)))







class ReferenceMambaCore(nn.Module):
    """Unfused Mamba-v1 selective scan for explicit CPU verification only."""

    def __init__(self, dim: int, d_state: int = 16, d_conv: int = 4, expand: int = 2) -> None:
        super().__init__()
        import math

        self.inner = dim * expand
        self.d_state = d_state
        self.dt_rank = math.ceil(dim / 16)
        self.in_proj = nn.Linear(dim, self.inner * 2, bias=False)
        self.conv1d = nn.Conv1d(self.inner, self.inner, d_conv, padding=d_conv - 1, groups=self.inner)
        self.x_proj = nn.Linear(self.inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.inner)
        nn.init.uniform_(self.dt_proj.weight, -self.dt_rank ** -0.5, self.dt_rank ** -0.5)
        dt = torch.exp(torch.rand(self.inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.arange(1, d_state + 1).float().log().repeat(self.inner, 1))
        self.D = nn.Parameter(torch.ones(self.inner))
        self.out_proj = nn.Linear(self.inner, dim, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x, gate = self.in_proj(tokens).chunk(2, dim=-1)
        x = F.silu(self.conv1d(x.transpose(1, 2))[..., :tokens.shape[1]].transpose(1, 2))
        dt, b, c = self.x_proj(x).split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))
        a = -self.A_log.float().exp()
        state = x.new_zeros(x.shape[0], self.inner, self.d_state, dtype=torch.float32)
        outputs = []
        for index in range(x.shape[1]):
            delta = dt[:, index].float()
            state = torch.exp(delta.unsqueeze(-1) * a) * state + delta.unsqueeze(-1) * b[:, index].float().unsqueeze(1) * x[:, index].float().unsqueeze(-1)
            y = (state * c[:, index].float().unsqueeze(1)).sum(-1) + self.D.float() * x[:, index].float()
            outputs.append(y)
        mixed = torch.stack(outputs, dim=1).to(x.dtype) * F.silu(gate)
        return self.out_proj(mixed)



class MambaBlock(nn.Module):
    """The reported Mamba mixer, with a state-compatible CPU backend."""

    def __init__(self, dim: int, config: BSSMConfig, drop_path: float = 0.0,
                 ratio: Optional[float] = None) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.backend = config.ssm_backend
        self.drop_path = DropPath(drop_path)
        def mixer() -> nn.Module:
            if self.backend == "reference":
                return ReferenceMambaCore(dim, config.d_state, config.d_conv, config.expand)
            try:
                from mamba_ssm import Mamba
            except (ImportError, OSError) as exc:
                raise ImportError("mamba_ssm requires CUDA; choose ssm_backend='reference' for CPU checks") from exc
            return Mamba(d_model=dim, d_state=config.d_state, d_conv=config.d_conv, expand=config.expand, use_fast_path=True)

        self.core = mixer()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.backend == "mamba_ssm" and not x.is_cuda:
            raise RuntimeError("Production mamba_ssm backend requires CUDA tensors")
        normalized = self.norm1(x)
        mixed = self.core(normalized)
        x = x + self.drop_path(mixed)
        return x


class CheckpointAnchors(nn.Module):
    """Retain the released backbone's registered anchor-assignment buffer."""
    def __init__(self, num_experts: int) -> None:
        super().__init__()
        assignment = torch.arange(num_experts, dtype=torch.long) % 4
        self.register_buffer("expert_anchor_assignment", assignment)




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
        # Dispatch only the selected tokens to each expert; do not evaluate E
        # complete [batch, token, dim] tensors as in the dense implementation.
        flat = x.reshape(-1, x.shape[-1])
        flat_weights = sparse_weights.reshape(-1, self.num_experts)
        output = torch.zeros_like(flat)
        for expert_index, expert in enumerate(self.experts):
            selected = torch.nonzero(flat_weights[:, expert_index] > 0, as_tuple=True)[0]
            if selected.numel() == 0:
                continue
            values = expert(flat.index_select(0, selected))
            weights = flat_weights.index_select(0, selected)[:, expert_index].unsqueeze(-1)
            output = output.index_add(0, selected, (values * weights).to(output.dtype))
        output = output.reshape_as(x)

        importance = probabilities.mean(dim=(0, 1))
        load = (sparse_weights > 0).float().mean(dim=(0, 1))
        load = load / self.top_k
        balance_loss = self.num_experts * torch.sum(importance * load)
        return output, {
            "router_logits": logits,
            "router_probabilities": probabilities,
            "top_indices": top_indices,
            "top_weights": top_values,
            "balance_loss": balance_loss,
        }




class MoEAttentionBlock(nn.Module):
    """Pre-LN self-attention followed by a sparse expert FFN."""

    def __init__(self, dim: int, heads: int, ratio: float, config: BSSMConfig, drop_path: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=config.dropout, batch_first=True)
        self.moe = TopKSparseMoE(dim, ratio, config.num_experts, config.top_k, config.dropout)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        normalized = self.norm1(x)
        attended = self.attention(normalized, normalized, normalized, need_weights=False)[0]
        x = x + self.drop_path(attended)
        output, metadata = self.moe(self.norm2(x))
        return x + self.drop_path(output), metadata




class BSSM(nn.Module):
    def __init__(self, config: BSSMConfig) -> None:
        super().__init__()
        self.config = config
        self.patch_encoder = TemporalPatchEncoder(config.patch_size, config.embed_dim, config)
        self.channel_embedding = nn.Embedding(config.num_channels, config.embed_dim)
        self.time_embedding = nn.Parameter(torch.zeros(1, config.max_patches, config.embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, config.embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.embed_dim))
        self.anchor_builder = CheckpointAnchors(config.num_experts)

        schedule = [
            config.block_pattern[i % len(config.block_pattern)]
            for i in range(config.depth)
        ]
        self.block_types = schedule
        blocks: List[nn.Module] = []
        for index, block_type in enumerate(schedule):
            width = config.mlp_size or int(config.embed_dim * config.mlp_ratio)
            ratio = width / config.embed_dim
            probability = config.drop_path * index / max(config.depth - 1, 1)
            if block_type == "mamba":
                blocks.append(MambaBlock(config.embed_dim, config, probability, ratio=ratio))
            elif block_type == "moe_attn":
                blocks.append(MoEAttentionBlock(config.embed_dim, config.num_heads, ratio, config, probability))
            elif block_type == "attn":
                blocks.append(
                    AttentionBlock(
                        config.embed_dim,
                        config.num_heads,
                        ratio,
                        config.dropout,
                        probability,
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
        if hasattr(self, "spatial_adapter"):
            x = self.spatial_adapter(x)
        patches = downstream_patchify(x, self.config.patch_size, self.config.downstream_patch_stride)
        batch, channels, windows, _ = patches.shape
        if channels > self.config.num_channels:
            raise ValueError(
                "Model configured for at most %d channels, got %d"
                % (self.config.num_channels, channels)
            )
        embedded = self.patch_encoder(patches)
        if hasattr(self, "power_embedding"):
            embedded = embedded + self.power_embedding(patches).to(embedded.dtype)
        channel_ids = _channel_ids(channel_ids, channels, self.config.num_channels, x.device)
        channel_pos = self.channel_embedding(channel_ids).view(1, channels, 1, -1)
        time_pos = self._temporal_positions(windows).view(1, 1, windows, -1)
        embedded = embedded + channel_pos + time_pos
        tokens = flatten_token_grid(embedded, self.config.token_order)
        if mask is not None:
            if mask.shape != tokens.shape[:2]:
                raise ValueError("Mask shape does not match patch tokens")
            tokens = torch.where(mask.unsqueeze(-1), self.mask_token, tokens)
        return tokens, patches

    def _temporal_positions(self, windows: int) -> torch.Tensor:
        stride = self.config.downstream_patch_stride
        if stride is None or stride == self.config.patch_size:
            if windows > self.time_embedding.shape[1]:
                raise ValueError("Increase time_embedding capacity for %d patches" % windows)
            # Keep the original slice, with no interpolation arithmetic.
            return self.time_embedding[:, :windows]
        raise ValueError("Only the reported temporal positions are supported")

    def forward_features(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        channel_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        tokens, patches = self._embed(x, mask, channel_ids)
        balance_losses: List[torch.Tensor] = []
        hidden = tokens
        for block_type, block in zip(self.block_types, self.blocks):
            if block_type == "moe_attn":
                hidden, metadata = block(hidden)
                balance_losses.append(metadata["balance_loss"])
            else:
                hidden = block(hidden)
        hidden = self.norm(hidden)
        zero = hidden.new_zeros(())
        return {
            "hidden": hidden,
            "patches": patches,
            "balance_loss": torch.stack(balance_losses).mean() if balance_losses else zero,
        }


    def forward(self, x: torch.Tensor, channel_ids: Optional[torch.Tensor] = None) -> Dict[str, object]:
        features = self.forward_features(x, channel_ids=channel_ids)
        pooled = features["hidden"].mean(dim=1)
        features["logits"] = self.classifier(pooled)
        return features


    def forward_pretrain(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        channel_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        features = self.forward_features(
            x,
            mask=mask,
            channel_ids=channel_ids,
        )
        features["token_logits"] = self.token_head(features["hidden"])
        return features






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


def make_mask(
    batch: int,
    channels: int,
    windows: int,
    ratio: float,
    device: torch.device,
    strategy: str = "random",
    token_order: str = "channel_major",
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Create a token mask, respecting complete time blocks or channels."""
    if channels < 1 or windows < 1:
        raise ValueError("Mask requires at least one channel and one time patch")
    if not 0.0 < ratio < 1.0:
        raise ValueError("Mask ratio must be between 0 and 1")
    if strategy == "random":
        return random_mask(batch, channels * windows, ratio, device, generator)
    raise ValueError("Only random masking is supported")


def masked_token_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    if not mask.any():
        raise ValueError("Masked-token loss received an empty mask")
    return F.cross_entropy(logits[mask], targets[mask])
