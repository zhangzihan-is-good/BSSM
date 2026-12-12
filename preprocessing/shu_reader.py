"""Read-only EDF16 decoding when SHU stores blank auxiliary calibration fields.

No header is repaired or written.  Every retained EEG electrode must have its
own explicit physical unit and valid physical/digital calibration range.
Only eight independently inspected SHU files have an explicit one-electrode
exclusion rule.  Every other uncalibrated retained EEG electrode stops processing.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

try:
    from .core import select_channels
except ImportError:
    from core import select_channels


_INSPECTED_UNCALIBRATED_EEG = {
    "sub-006_ses-03_task_motorimagery_eeg.edf": "F3",
    "sub-006_ses-04_task_motorimagery_eeg.edf": "F3",
    "sub-015_ses-03_task_motorimagery_eeg.edf": "F3",
    "sub-022_ses-03_task_motorimagery_eeg.edf": "T6",
    "sub-022_ses-04_task_motorimagery_eeg.edf": "T6",
    "sub-024_ses-02_task_motorimagery_eeg.edf": "T6",
    "sub-024_ses-03_task_motorimagery_eeg.edf": "T6",
    "sub-025_ses-02_task_motorimagery_eeg.edf": "T6",
}


def _optional_number(text, integer=False):
    text = str(text).strip()
    if not text:
        return None
    try:
        value = int(text) if integer else float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def shu_file_header(path):
    """Read fixed EDF16 metadata while retaining missing numeric fields as None."""
    path = Path(path)
    with path.open("rb") as stream:
        fixed = stream.read(256)
        if len(fixed) != 256 or fixed[:8].strip() != b"0" or path.suffix.lower() != ".edf":
            raise ValueError("SHU fallback is restricted to standard little-endian EDF16")
        header_bytes = int(fixed[184:192].strip())
        n_records = int(fixed[236:244].strip())
        record_seconds = float(fixed[244:252].strip())
        n_channels = int(fixed[252:256].strip())
        if n_channels <= 0 or header_bytes < 256 + 256 * n_channels or not math.isfinite(record_seconds) or record_seconds <= 0:
            raise ValueError("Invalid EDF dimensions")
        reserved = fixed[192:236].decode("latin1").strip()
        if reserved.startswith("EDF+D"):
            raise ValueError("Discontinuous EDF needs explicit gap handling; no implicit concatenation")
        variable = stream.read(256 * n_channels)
    if len(variable) != 256 * n_channels:
        raise ValueError("Truncated EDF variable header")
    offset = 0
    def fields(width):
        nonlocal offset
        values = [variable[offset + i * width:offset + (i + 1) * width].decode("latin1").strip()
                  for i in range(n_channels)]
        offset += width * n_channels
        return values
    names = fields(16)
    transducers = fields(80)
    units = fields(8)
    physical_min_raw, physical_max_raw = fields(8), fields(8)
    digital_min_raw, digital_max_raw = fields(8), fields(8)
    prefilters = fields(80)
    samples_raw = fields(8)
    fields(32)
    samples_per_record = [_optional_number(value, integer=True) for value in samples_raw]
    if any(value is None or value <= 0 for value in samples_per_record):
        raise ValueError("EDF samples-per-record is missing/invalid; byte layout cannot be inferred safely")
    record_bytes = 2 * sum(samples_per_record)
    size = path.stat().st_size
    inferred = False
    if n_records < 0:
        if (size - header_bytes) % record_bytes:
            raise ValueError("Unknown EDF record count has partial record bytes")
        n_records = (size - header_bytes) // record_bytes
        inferred = True
    expected = header_bytes + n_records * record_bytes
    if n_records < 1 or size < expected:
        raise ValueError("Truncated/empty EDF waveform")
    rates = [count / record_seconds for count in samples_per_record]
    numeric = {"physical_min": [_optional_number(value) for value in physical_min_raw],
               "physical_max": [_optional_number(value) for value in physical_max_raw],
               "digital_min": [_optional_number(value, integer=True) for value in digital_min_raw],
               "digital_max": [_optional_number(value, integer=True) for value in digital_max_raw]}
    result = {"channel_names": names, "n_channels": n_channels, "units": units,
            **numeric,
            "samples_per_record": samples_per_record, "sampling_rates": rates,
            "record_seconds": record_seconds, "n_records": n_records,
            "duration_seconds": n_records * record_seconds, "sfreq": max(rates),
            "n_samples": int(n_records * max(samples_per_record)),
            "header_bytes": header_bytes, "expected_bytes": expected, "data_bytes": size,
            "size_matches_header": size == expected, "truncated": False,
            "record_count_inferred": inferred, "transducers": transducers, "prefilters": prefilters,
            "reserved": reserved, "unit": "header_per_channel"}
    selected = _calibrated_channel_selection(result, path)
    result["usable_eeg_names"] = [names[index] for index in selected[0]]
    return result


def _uv_factor(unit):
    key = str(unit).lower().replace("µ", "u").replace("μ", "u").strip()
    factors = {"uv": 1.0, "v": 1e6, "mv": 1e3, "nv": 1e-3}
    return factors.get(key)


def _calibrated_channel_selection(header, source):
    indices, canonical = select_channels(header["channel_names"])
    retained_indices, retained_names, calibrations = [], [], []
    for index, name in zip(indices, canonical):
        missing = [field for field in ("physical_min", "physical_max", "digital_min", "digital_max")
                   if header[field][index] is None]
        factor = _uv_factor(header["units"][index])
        reason = None
        if missing:
            reason = "missing_or_invalid_physical_calibration"
        elif factor is None:
            reason = "unknown_physical_unit"
        elif not (-32768 <= header["digital_min"][index] < header["digital_max"][index] <= 32767):
            reason = "digital_range_invalid_for_edf16"
        elif header["physical_max"][index] <= header["physical_min"][index]:
            reason = "invalid_physical_range"
        if reason:
            allowed_name = _INSPECTED_UNCALIBRATED_EEG.get(Path(source).name.lower())
            allow_observed_drop = (reason == "missing_or_invalid_physical_calibration" and
                                   allowed_name == header["channel_names"][index].upper() and
                                   missing == ["physical_min", "physical_max"] and
                                   factor == 1.0 and header["digital_min"][index] == -32768 and
                                   header["digital_max"][index] == 32767)
            if allow_observed_drop:
                continue
            raise ValueError("SHU retained EEG calibration invalid: index=%s name=%s reason=%s missing=%s unit=%r" %
                             (index, name, reason, missing, header["units"][index]))
        retained_indices.append(index)
        retained_names.append(name)
        calibrations.append({"index": index,
                             "physical_min": header["physical_min"][index], "physical_max": header["physical_max"][index],
                             "digital_min": header["digital_min"][index], "digital_max": header["digital_max"][index],
                             "physical_to_uv_factor": factor})
    return retained_indices, retained_names, calibrations


def read_shu(spec):
    """Decode each calibrated EEG channel directly from immutable EDF16 bytes."""
    if spec.get("dataset_id") != "shu":
        raise ValueError("This source-specific fallback is only authorized for SHU")
    source = Path(spec["source_file"])
    header = shu_file_header(source)
    retained_indices, retained_names, calibrations = _calibrated_channel_selection(header, source)
    if not retained_indices:
        raise ValueError("No SHU EEG channel has complete explicitly declared physical calibration")
    rates = {header["sampling_rates"][index] for index in retained_indices}
    if len(rates) != 1:
        raise ValueError("Mixed retained EEG sampling rates require separate processing, not implicit interpolation")
    sfreq = next(iter(rates))
    offsets = np.cumsum([0] + header["samples_per_record"])
    digital = np.memmap(source, dtype="<i2", mode="r", offset=header["header_bytes"],
                        shape=(header["n_records"], int(offsets[-1])))
    try:
        rows = []
        for calibration in calibrations:
            index = calibration["index"]
            values = np.asarray(digital[:, offsets[index]:offsets[index + 1]], dtype=np.float64).reshape(-1)
            gain = ((calibration["physical_max"] - calibration["physical_min"]) /
                    (calibration["digital_max"] - calibration["digital_min"]))
            physical = (values - calibration["digital_min"]) * gain + calibration["physical_min"]
            rows.append(physical * calibration["physical_to_uv_factor"])
        data = np.stack(rows)
    finally:
        del digital
    return {"data_uv": data, "names": retained_names, "sfreq": float(sfreq)}
