"""Atomic final checkpoints and validation RNG state."""
from pathlib import Path
from typing import Dict
import random
import numpy as np
import torch

def save_checkpoint(payload: Dict[str, object], destination: Path) -> None:
    temporary = destination.with_name(destination.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)


def capture_rng_state() -> Dict[str, object]:
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }



def restore_rng_state(state: Dict[str, object]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"]:
        if not torch.cuda.is_available() or len(state["torch_cuda"]) != torch.cuda.device_count():
            raise ValueError("RNG restore requires the same CUDA device count as its checkpoint")
        torch.cuda.set_rng_state_all(state["torch_cuda"])

