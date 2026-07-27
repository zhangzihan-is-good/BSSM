from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Dict, List

import numpy as np

from .config import BSSMConfig
from .model import BSSM


def generate_sensitivity_configs(
    base: BSSMConfig,
    output_dir: str,
) -> List[Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    axes = {
        "mask_ratio": [0.25, 0.4, 0.5, 0.6, 0.75],
        "num_experts": [2, 4, 8, 16],
        "wavelet": ["db2", "db4", "db6", "sym4"],
        "lambda_phys": [0.0, 0.01, 0.1, 1.0],
        "block_pattern": [
            ["attn", "ssm"],
            ["attn", "ssm", "ssm"],
            ["attn", "ssm", "ssm", "ssm"],
            ["attn", "ssm", "ssm", "ssm", "ssm", "ssm", "ssm"],
        ],
    }
    paths: List[Path] = []
    for axis, values in axes.items():
        for value in values:
            payload = base.to_dict()
            payload[axis] = value
            if axis == "num_experts":
                payload["top_k"] = min(payload["top_k"], int(value))
            label = (
                "-".join(value)
                if isinstance(value, list)
                else str(value).replace(".", "p")
            )
            destination = output / ("%s_%s.json" % (axis, label))
            destination.write_text(
                json.dumps(payload, indent=2),
                encoding="utf-8",
            )
            paths.append(destination)
    (output / "README.txt").write_text(
        "Each file changes exactly one axis from the base configuration. "
        "Run every configuration with identical manifests, split JSON files, "
        "seeds, epoch budgets, and model-selection rules.\n",
        encoding="utf-8",
    )
    return paths


def generate_parameter_matched_ablations(
    base: BSSMConfig,
    output_dir: str,
) -> List[Dict[str, object]]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    target_parameters = BSSM(base).total_parameters
    variants = {
        "full": base.block_pattern,
        "without_ssm": [
            "attn" if item == "ssm" else item for item in base.block_pattern
        ],
        "without_attention": [
            "ssm" if item == "attn" else item for item in base.block_pattern
        ],
        "without_moe": [
            "attn" if item == "moe" else item for item in base.block_pattern
        ],
    }
    rows: List[Dict[str, object]] = []
    for name, pattern in variants.items():
        best = None
        ratios = [base.mlp_ratio] if name == "full" else np.arange(1.0, 10.01, 0.05)
        for ratio in ratios:
            payload = base.to_dict()
            payload["block_pattern"] = pattern
            payload["mlp_ratio"] = float(ratio)
            candidate = BSSMConfig(**payload)
            count = BSSM(candidate).total_parameters
            error = abs(count - target_parameters)
            if best is None or error < best["absolute_difference"]:
                best = {
                    "name": name,
                    "parameters": count,
                    "target_parameters": target_parameters,
                    "absolute_difference": error,
                    "relative_difference_percent": 100.0
                    * error
                    / target_parameters,
                    "mlp_ratio": float(ratio),
                    "config": candidate,
                }
        destination = output / ("%s.json" % name)
        destination.write_text(
            json.dumps(best["config"].to_dict(), indent=2),
            encoding="utf-8",
        )
        rows.append({key: value for key, value in best.items() if key != "config"})
    (output / "parameter_report.json").write_text(
        json.dumps(rows, indent=2),
        encoding="utf-8",
    )
    return rows
