from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .analysis import routing_specialization, run_statistics
from .config import load_config
from .data import (
    DEFAULT_DATASET_ROOT,
    SyntheticEEGDataset,
    collate_trials,
    inspect_manifest,
    read_manifest,
)
from .engine import (
    export_routing_records,
    finetune_all_folds,
    load_model_state,
    make_loader,
    pretrain_backbone,
    resolve_device,
    set_seed,
    train_tokenizer,
)
from .figures import create_manuscript_figures
from .model import BSSM, WaveletVQTokenizer, masked_token_loss, patchify, random_mask
from .robustness import robustness_plan
from .splits import load_splits, make_splits, save_splits
from .sweeps import (
    generate_parameter_matched_ablations,
    generate_sensitivity_configs,
)


def _common_config(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bssm.cli",
        description="Reconstructed BSSM experiment pipeline",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect = subparsers.add_parser("inspect-data")
    inspect.add_argument("--manifest", required=True)
    inspect.add_argument("--array-key", default="x")
    inspect.add_argument("--output")
    inspect.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))

    split = subparsers.add_parser("make-splits")
    split.add_argument("--manifest", required=True)
    split.add_argument(
        "--protocol",
        required=True,
        choices=["sd10", "si", "loso", "cross_dataset"],
    )
    split.add_argument("--seed", type=int, default=0)
    split.add_argument("--output", required=True)
    split.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))

    tokenizer = subparsers.add_parser("train-tokenizer")
    _common_config(tokenizer)
    tokenizer.add_argument("--manifest", required=True)
    tokenizer.add_argument("--output", required=True)

    pretrain = subparsers.add_parser("pretrain")
    _common_config(pretrain)
    pretrain.add_argument("--manifest", required=True)
    pretrain.add_argument("--tokenizer", required=True)
    pretrain.add_argument("--output", required=True)

    finetune = subparsers.add_parser("finetune")
    _common_config(finetune)
    finetune.add_argument("--manifest", required=True)
    finetune.add_argument("--splits", required=True)
    finetune.add_argument("--backbone")
    finetune.add_argument(
        "--mode",
        required=True,
        choices=["linear_probe", "full_finetune", "from_scratch"],
    )
    finetune.add_argument("--model-name", default="BSSM")
    finetune.add_argument("--output", required=True)

    statistics = subparsers.add_parser("statistics")
    statistics.add_argument("--metrics", required=True)
    statistics.add_argument("--reference", required=True)
    statistics.add_argument("--seed", type=int, default=0)
    statistics.add_argument("--output", required=True)

    figures = subparsers.add_parser("figures")
    figures.add_argument("--metrics", required=True)
    figures.add_argument("--reference", required=True)
    figures.add_argument("--routing")
    figures.add_argument("--output", required=True)

    interpret = subparsers.add_parser("interpret")
    _common_config(interpret)
    interpret.add_argument("--manifest", required=True)
    interpret.add_argument("--splits", required=True)
    interpret.add_argument("--fold", required=True)
    interpret.add_argument("--checkpoint", required=True)
    interpret.add_argument("--output", required=True)

    count = subparsers.add_parser("count-parameters")
    count.add_argument("--config", required=True)

    sweep = subparsers.add_parser("make-sensitivity-sweep")
    sweep.add_argument("--config", required=True)
    sweep.add_argument("--output", required=True)

    ablations = subparsers.add_parser("make-matched-ablations")
    ablations.add_argument("--config", required=True)
    ablations.add_argument("--output", required=True)

    robustness = subparsers.add_parser("make-robustness-plan")
    robustness.add_argument("--seed", type=int, default=0)
    robustness.add_argument("--output", required=True)

    smoke = subparsers.add_parser("smoke")
    smoke.add_argument("--config", required=True)
    smoke.add_argument("--device", default="auto")
    return parser


def run_smoke(config_path: str, device_name: str) -> dict:
    config = load_config(config_path)
    set_seed(config.seed)
    device = resolve_device(device_name)
    dataset = SyntheticEEGDataset(
        n_trials=8,
        channels=config.num_channels,
        timepoints=config.patch_size * 2,
        classes=config.num_classes,
        sampling_rate=config.sampling_rate,
        seed=config.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        collate_fn=collate_trials,
    )
    batch = next(iter(loader))
    x = batch["x"].to(device)
    y = batch["label"].to(device)

    tokenizer = WaveletVQTokenizer(config).to(device)
    patches = patchify(x, config.patch_size)
    tokenizer_result = tokenizer(patches)
    tokenizer_result["loss"].backward()
    tokenizer.zero_grad(set_to_none=True)

    model = BSSM(config).to(device)
    output = model(x, return_routing=True)
    supervised_loss = (
        F.cross_entropy(output["logits"], y)
        + config.lambda_phys * output["physiology_loss"]
        + config.lambda_balance * output["balance_loss"]
    )
    supervised_loss.backward()
    model.zero_grad(set_to_none=True)

    with torch.no_grad():
        target = tokenizer.encode_indices(patches).reshape(x.shape[0], -1)
    mask = random_mask(x.shape[0], target.shape[1], config.mask_ratio, device)
    pretrain = model.forward_pretrain(x, mask)
    pretrain_loss = masked_token_loss(pretrain["token_logits"], target, mask)
    pretrain_loss.backward()
    return {
        "status": "ok",
        "device": str(device),
        "x_shape": list(x.shape),
        "patch_shape": list(patches.shape),
        "tokenizer_target_dim": tokenizer.target_dim,
        "logits_shape": list(output["logits"].shape),
        "token_logits_shape": list(pretrain["token_logits"].shape),
        "routing_layers": len(output["routing"]),
        "total_parameters": model.total_parameters,
        "trainable_parameters": model.trainable_parameters,
        "ssm_backends": [
            block.backend
            for block_type, block in zip(model.block_types, model.blocks)
            if block_type == "ssm"
        ],
    }


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "inspect-data":
        report = inspect_manifest(
            args.manifest,
            args.array_key,
            args.dataset_root,
        )
        text = json.dumps(report, indent=2, ensure_ascii=False)
        if args.output:
            Path(args.output).write_text(text, encoding="utf-8")
        print(text)
        if report["status"] != "ok":
            raise SystemExit(2)
    elif args.command == "make-splits":
        payload = make_splits(
            read_manifest(args.manifest, args.dataset_root),
            args.protocol,
            args.seed,
        )
        save_splits(payload, args.output)
        print(json.dumps({"output": args.output, "sha256": payload["sha256"]}, indent=2))
    elif args.command == "train-tokenizer":
        config = load_config(args.config)
        path = train_tokenizer(
            read_manifest(args.manifest, args.dataset_root),
            config,
            args.output,
            resolve_device(args.device),
            args.workers,
        )
        print(path)
    elif args.command == "pretrain":
        config = load_config(args.config)
        path = pretrain_backbone(
            read_manifest(args.manifest, args.dataset_root),
            config,
            args.tokenizer,
            args.output,
            resolve_device(args.device),
            args.workers,
        )
        print(path)
    elif args.command == "finetune":
        frame = finetune_all_folds(
            read_manifest(args.manifest, args.dataset_root),
            load_splits(args.splits),
            load_config(args.config),
            args.output,
            resolve_device(args.device),
            args.mode,
            args.backbone,
            args.model_name,
            args.workers,
        )
        print(frame.to_string(index=False))
    elif args.command == "statistics":
        frame = run_statistics(
            args.metrics,
            args.reference,
            args.output,
            args.seed,
        )
        print(frame.to_string(index=False))
    elif args.command == "figures":
        create_manuscript_figures(
            args.metrics,
            args.reference,
            args.output,
            args.routing,
        )
        print(args.output)
    elif args.command == "interpret":
        config = load_config(args.config)
        records = read_manifest(args.manifest, args.dataset_root)
        split_payload = load_splits(args.splits)
        matches = [fold for fold in split_payload["folds"] if fold["id"] == args.fold]
        if len(matches) != 1:
            raise ValueError("Fold %r not found exactly once" % args.fold)
        loader = make_loader(
            records,
            matches[0]["test"],
            config,
            False,
            args.workers,
        )
        device = resolve_device(args.device)
        model = BSSM(config).to(device)
        load_model_state(model, args.checkpoint, strict=False)
        frame = export_routing_records(model, loader, device, args.output)
        specialization = routing_specialization(frame)
        summary_path = Path(args.output).with_suffix(".summary.json")
        summary_path.write_text(
            json.dumps(
                {
                    "n_records": specialization["n_records"],
                    "normalized_mutual_information": specialization[
                        "normalized_mutual_information"
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        specialization["conditional_matrix"].to_csv(
            Path(args.output).with_suffix(".matrix.csv")
        )
        print(summary_path)
    elif args.command == "count-parameters":
        model = BSSM(load_config(args.config))
        print(
            json.dumps(
                {
                    "total_parameters": model.total_parameters,
                    "trainable_parameters": model.trainable_parameters,
                    "block_types": model.block_types,
                },
                indent=2,
            )
        )
    elif args.command == "make-sensitivity-sweep":
        paths = generate_sensitivity_configs(
            load_config(args.config),
            args.output,
        )
        print(json.dumps([str(path) for path in paths], indent=2))
    elif args.command == "make-matched-ablations":
        report = generate_parameter_matched_ablations(
            load_config(args.config),
            args.output,
        )
        print(json.dumps(report, indent=2))
    elif args.command == "make-robustness-plan":
        report = robustness_plan(args.seed)
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(destination)
    elif args.command == "smoke":
        print(json.dumps(run_smoke(args.config, args.device), indent=2))


if __name__ == "__main__":
    main()
