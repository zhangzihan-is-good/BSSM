"""Shared CPU signal processing for continuous EEG.

Adapters supply continuous EEG in microvolts, with channels on axis zero.
No normalization or artifact-dependent scaling is performed here.
"""
from __future__ import annotations

import json
import math
import os
import re
from fractions import Fraction
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy import ndimage, signal

TARGET_SFREQ = 250
SEGMENT_LENGTH = 1000

# Conservative fallback for readers without MNE. If MNE is installed, its full
# standard_1005 montage is used alongside the fixed standard labels.
_STANDARD_NAMES = set("""
FP1 FPZ FP2 AF9 AF7 AF5 AF3 AF1 AFZ AF2 AF4 AF6 AF8 AF10
F9 F7 F5 F3 F1 FZ F2 F4 F6 F8 F10
FT9 FT7 FC5 FC3 FC1 FCZ FC2 FC4 FC6 FT8 FT10
T9 T7 C5 C3 C1 CZ C2 C4 C6 T8 T10
TP9 TP7 CP5 CP3 CP1 CPZ CP2 CP4 CP6 TP8 TP10
P9 P7 P5 P3 P1 PZ P2 P4 P6 P8 P10
PO9 PO7 PO5 PO3 PO1 POZ PO2 PO4 PO6 PO8 PO10 O1 OZ O2 IZ
""".split())
_LEGACY_ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
_NON_EEG = re.compile(r"EOG|EMG|ECG|EKG|PHOTIC|STIM|TRIG|STATUS|MARK|RESP|PULSE|IBI|GSR|EDA|ACC|GYRO", re.I)


def standard_channel_names() -> set:
    """Return canonical upper-case 10-05 labels without downloading anything."""
    names = set(_STANDARD_NAMES)
    try:
        import mne
        names.update(x.upper() for x in mne.channels.make_standard_montage("standard_1005").ch_names)
    except (ImportError, OSError):
        pass
    return names


def normalize_channel_name(name: str) -> str:
    """Normalize a referential electrode label; retain bipolar labels as unknown."""
    value = str(name).strip().upper().replace("\u00a0", " ")
    value = re.sub(r"^EEG[\s:_-]+", "", value)
    value = re.sub(r"[\s_-]+(?:REF|LE|AR|AVG|AVE)$", "", value)
    value = re.sub(r"\s+", "", value)
    return _LEGACY_ALIASES.get(value, value)


def select_channels(names: Sequence[str]):
    """Return source indices and canonical names for identifiable EEG channels."""
    allowed = standard_channel_names()
    indices, kept = [], []
    for index, original in enumerate(names):
        original = str(original)
        canonical = normalize_channel_name(original)
        if (_NON_EEG.search(original) or
                canonical in {"A1", "A2", "M1", "M2", "REF", "REFERENCE", "GND", "GROUND"} or
                canonical not in allowed):
            continue
        if canonical in kept:
            raise ValueError("Duplicate canonical EEG channel %s; adapter must resolve it explicitly" % canonical)
        indices.append(index)
        kept.append(canonical)
    if not kept:
        raise ValueError("No unambiguously mapped EEG channels")
    return indices, kept


def _runs(mask):
    padded = np.concatenate(([False], np.asarray(mask, dtype=bool), [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return zip(edges[::2], edges[1::2])


def _notch_frequencies(line_freq):
    if float(line_freq) not in (50.0, 60.0):
        raise ValueError("line_freq must be established as 50 or 60 Hz")
    # The preprocessing recipe gives 100 Hz as a 50 Hz harmonic example: include this endpoint.
    return [float(x) for x in np.arange(float(line_freq), 100.0 + 1e-9, float(line_freq))]


def process_signal(data_uv, sfreq: float, line_freq: float):
    """Resample, zero-phase bandpass, and notch a continuous EEG recording.

    Non-finite input is never made valid. For resampling, its invalid support is
    expanded by the complete default FIR support; zero-phase IIR filtering then
    operates separately on each finite run. Runs too short for filter padding
    are marked invalid and recorded. Output is float32 and remains unnormalized.
    """
    data = np.asarray(data_uv, dtype=np.float64)
    if data.ndim != 2 or not all(data.shape):
        raise ValueError("Expected nonempty EEG [channels, samples]")
    sfreq = float(sfreq)
    if not np.isfinite(sfreq) or sfreq <= 0:
        raise ValueError("Invalid sampling frequency")
    notches = _notch_frequencies(line_freq)
    ratio = Fraction(TARGET_SFREQ / sfreq).limit_denominator(100000)
    if abs(float(ratio) - TARGET_SFREQ / sfreq) > 1e-10:
        raise ValueError("Sampling frequency cannot be represented accurately for resample_poly")
    up, down = ratio.numerator, ratio.denominator
    invalid_input = ~np.isfinite(data)
    if up == down:
        resampled = data.copy()
        invalid = invalid_input.copy()
        radius = 0
    else:
        resampled = signal.resample_poly(np.where(invalid_input, 0.0, data), up, down, axis=-1)
        # SciPy's default FIR half length is 10*max(up,down), in upsampled units.
        radius = int(math.ceil(10 * max(up, down) / up)) + 1
        if invalid_input.any():
            expanded = ndimage.maximum_filter1d(invalid_input.astype(np.uint8), size=2 * radius + 1,
                                                axis=-1, mode="constant", cval=0).astype(bool)
            positions = np.minimum((np.arange(resampled.shape[-1], dtype=np.int64) * down) // up, data.shape[-1] - 1)
            invalid = expanded[:, positions]
        else:
            invalid = np.zeros(resampled.shape, dtype=bool)
    sos = signal.butter(4, [0.5, 100.0], btype="bandpass", fs=TARGET_SFREQ, output="sos")
    for frequency in notches:
        b, a = signal.iirnotch(frequency, Q=30.0, fs=TARGET_SFREQ)
        sos = np.concatenate((sos, signal.tf2sos(b, a)), axis=0)
    padlen = 3 * (2 * len(sos) + 1 - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum()))
    output = np.full(resampled.shape, np.nan, dtype=np.float64)
    if not invalid.any() and resampled.shape[-1] > padlen:
        output[:] = signal.sosfiltfilt(sos, resampled, axis=-1, padlen=padlen)
    else:
        for channel in range(resampled.shape[0]):
            for start, end in _runs(~invalid[channel]):
                if end - start > padlen:
                    output[channel, start:end] = signal.sosfiltfilt(sos, resampled[channel, start:end], padlen=padlen)
    return output.astype(np.float32)


def segment_starts(data):
    """Select nonoverlapping 4 s windows with the fixed signal-quality rules."""
    data = np.asarray(data)
    if data.ndim != 2 or data.shape[0] == 0:
        raise ValueError("Expected EEG [channels, samples]")
    accepted = []
    candidates = data.shape[-1] // SEGMENT_LENGTH
    for number in range(candidates):
        start = number * SEGMENT_LENGTH
        chunk = data[:, start:start + SEGMENT_LENGTH]
        finite = np.isfinite(chunk).all()
        excessive_amplitude = np.any(np.abs(chunk[np.isfinite(chunk)]) > 800.0)
        # An invalid channel's standard deviation remains NaN.
        with np.errstate(invalid="ignore", over="ignore"):
            flat_fraction = float(np.mean(np.std(chunk.astype(np.float64), axis=1) < 0.5))
        if finite and not excessive_amplitude and not flat_fraction > 0.5:
            accepted.append(int(start))
    return accepted


def write_json_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.%s" % os.getpid())
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    os.replace(str(temporary), str(path))


def extend_vocabulary(path, channel_names):
    """Append the observed source-header union without changing existing IDs."""
    path = Path(path)
    wanted = {str(name) for name in channel_names}
    if any(name != name.upper() or not name for name in wanted):
        raise ValueError("Vocabulary requires nonempty uppercase channel labels")
    with path.open(encoding="utf-8") as handle:
        vocab = json.load(handle)
    if not isinstance(vocab, list) or len(vocab) != len(set(vocab)):
        raise ValueError("Invalid channel_vocab.json")
    missing = wanted - set(vocab)
    if missing:
        write_json_atomic(path, vocab + sorted(missing))


def save_pretrain_array(path, data):
    """Atomically store float16 uV, clipping only at the storage safety limit."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(data)
    temporary = path.with_name(path.name + ".tmp.%s" % os.getpid())
    with temporary.open("wb") as handle:
        # Inf must remain invalid: np.clip alone would silently turn it finite.
        safe = np.where(np.isfinite(array), np.clip(array, -60000.0, 60000.0), np.nan)
        np.save(handle, safe.astype(np.float16), allow_pickle=False)
    os.replace(str(temporary), str(path))
