"""Shared read-time signal processing for pretraining and downstream epochs.

Filter/reference the complete available signal before cropping. Normalize the
model crop separately, so trial normalization keeps its established meaning.
Stored microvolt recordings are never modified.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .data import normalize_trial


def process_signal(x: np.ndarray, sampling_rate: float = 250,
                   extra_bandpass: Optional[Sequence[float]] = None,
                   reference: str = "none", normalization: str = "none") -> np.ndarray:
    values = np.array(x, dtype=np.float32, copy=True)
    if values.ndim < 2 or not np.isfinite(values).all():
        raise ValueError("Signal must be finite with trailing [channels,time] dimensions")
    if reference not in {"none", "car"}:
        raise ValueError("reference must be none or car")
    if extra_bandpass is not None:
        raise ValueError("The reported configuration uses no additional bandpass")
    if reference == "car":
        values -= values.mean(axis=-2, keepdims=True)
    return np.asarray(normalize_trial(values, normalization), dtype=np.float32)


def signal_processing_signature(config) -> dict:
    """Stable, explicit input signature for caches and tokenizer reuse decisions."""
    return {"version": 1, "sampling_rate": config.sampling_rate,
            "extra_bandpass": config.extra_bandpass, "filter": "butterworth4_sosfiltfilt",
            "reference": config.reference, "normalization": config.normalization}
