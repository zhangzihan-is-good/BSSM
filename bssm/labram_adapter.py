from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn as nn


class LaBraMAdapter(nn.Module):
    def __init__(
        self,
        repository: str,
        checkpoint: str,
        num_classes: int,
        model_name: str = "labram_base_patch200_200",
    ) -> None:
        super().__init__()
        repository_path = Path(repository).resolve()
        if not (repository_path / "modeling_finetune.py").exists():
            raise FileNotFoundError("Invalid LaBraM repository: %s" % repository_path)
        if str(repository_path) not in sys.path:
            sys.path.insert(0, str(repository_path))
        try:
            import modeling_finetune
            from timm.models import create_model
        except ImportError as exc:
            raise ImportError(
                "Official LaBraM requires timm==0.4.12 and einops. "
                "Install implementation/requirements.txt in a dedicated environment."
            ) from exc
        self.model = create_model(
            model_name,
            pretrained=False,
            num_classes=num_classes,
        )
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
        self.model.load_state_dict(state, strict=False)

    def forward(
        self,
        x: torch.Tensor,
        input_channels: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("LaBraM adapter expects [batch, channels, time]")
        if x.shape[-1] % 200:
            raise ValueError("Official LaBraM expects a time length divisible by 200")
        reshaped = x.reshape(x.shape[0], x.shape[1], -1, 200)
        return self.model(reshaped, input_chans=input_channels)
