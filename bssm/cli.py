"""BSAM pretraining, fine-tuning and evaluation."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
from statistics import mean, stdev

import torch

from .config import BSSMConfig
from .train import train_phase
from .migration import migrate, verify_migration_receipt
from .finetune import run_finetune

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "bsam.json"


def load_config(path=DEFAULT_CONFIG, stage="finetune", dataset=None,
                      subject=None, seed=0):
    """Resolve one phase of the single public BSAM recipe."""
    recipe = json.loads(Path(path).read_text(encoding="utf-8"))
    if recipe["schema_version"] != 1:
        raise ValueError("Unsupported BSAM recipe version")
    settings = dict(recipe["base"])
    settings.update(recipe["stages"][stage])
    if dataset is not None:
        settings.update(recipe["datasets"][dataset])
    if stage == "finetune":
        settings["downstream_seeds"] = [seed]
    settings["seed"] = 0
    return BSSMConfig(**settings)


def _raise_fd_limit():
    # TAPT keeps many protected data readers open.
    if os.name == "posix":
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        ceiling = 65536 if hard == resource.RLIM_INFINITY else min(65536, hard)
        if soft < ceiling:
            resource.setrlimit(resource.RLIMIT_NOFILE, (ceiling, hard))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    vocab = commands.add_parser("prepare-vocab", help="Write the original 137 electrode IDs")
    vocab.add_argument("--config", default=str(DEFAULT_CONFIG))
    vocab.add_argument("--output", required=True)

    downstream = commands.add_parser("preprocess-bcic2a", help="Prepare BCI IV 2a")
    downstream.add_argument("--raw", required=True)
    downstream.add_argument("--output", required=True)
    downstream.add_argument("--workers", type=int, default=4)

    training = commands.add_parser("pretrain", help="Train one fixed BSAM phase")
    training.add_argument("--stage", choices=("tokenizer", "stage1", "stage2", "tapt"), required=True)
    training.add_argument("--config", default=str(DEFAULT_CONFIG))
    training.add_argument("--dataset-root", required=True)
    training.add_argument("--output", required=True)
    training.add_argument("--tokenizer")
    training.add_argument("--init")
    training.add_argument("--migration-receipt")
    training.add_argument("--seed", type=int, choices=(0,), default=0)
    training.add_argument("--device", default="cuda")

    migration = commands.add_parser("migrate", help="Append the two OpenBMI electrodes")
    migration.add_argument("--vocab", required=True)
    migration.add_argument("--tokenizer", required=True)
    migration.add_argument("--init", required=True)
    migration.add_argument("--output", required=True)

    evaluation = commands.add_parser("finetune", help="Fine-tune and evaluate one subject and protocol")
    evaluation.add_argument("--config", default=str(DEFAULT_CONFIG))
    evaluation.add_argument("--dataset-root", required=True)
    evaluation.add_argument("--dataset", choices=("bcic2a", "openbmi"), required=True)
    evaluation.add_argument("--protocol", choices=("sd", "si"), required=True)
    evaluation.add_argument("--subject", required=True, help="Two-digit held-out subject, e.g. 01")
    evaluation.add_argument("--backbone", required=True)
    evaluation.add_argument("--output", required=True)
    evaluation.add_argument("--seed", type=int, choices=range(4), default=0)
    evaluation.add_argument("--device", default="cuda")
    summary = commands.add_parser("summarize", help="Report subject means and sample standard deviation across seeds")
    summary.add_argument("--results", required=True)
    args = parser.parse_args(argv)

    if args.command == "prepare-vocab":
        recipe = json.loads(Path(args.config).read_text(encoding="utf-8"))
        directory = Path(args.output)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "channel_vocab.json"
        vocabulary = recipe["channel_vocab"]["pretrain"]
        if path.exists() and json.loads(path.read_text()) != vocabulary:
            raise ValueError("Existing channel vocabulary differs from the original 137 IDs")
        path.write_text(json.dumps(vocabulary, indent=2) + "\n", encoding="utf-8")
    elif args.command == "preprocess-bcic2a":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "preprocessing"))
        from preprocessing import downstream as preprocessing_downstream
        preprocessing_downstream.run("bcic2a", args.raw, args.output,
            str(Path(args.raw) / "bcic2a"), workers=args.workers)
    elif args.command == "migrate":
        migrate(args.vocab, args.tokenizer, args.init, args.output)
    elif args.command == "pretrain":
        config = load_config(args.config, args.stage, seed=args.seed)
        recipe = json.loads(Path(args.config).read_text(encoding="utf-8"))
        runtime = recipe["runtime"]
        if int(os.environ.get("WORLD_SIZE", "1")) != runtime["world_size"][args.stage]:
            parser.error("Launch this phase with the rank count specified in the BSAM recipe")
        if args.stage == "tapt":
            _raise_fd_limit()
            if not all((args.tokenizer, args.init, args.migration_receipt)):
                parser.error("TAPT requires --tokenizer, --init and --migration-receipt")
            verify_migration_receipt(args.migration_receipt, args.tokenizer, args.init,
                                     str(Path(args.dataset_root) / "channel_vocab.json"))
            source = torch.load(args.init, map_location="cpu", weights_only=False, mmap=True)
            if source.get("kind") != "stage2" or not math.isclose(
                    config.stage2_learning_rate, source["config"]["stage2_learning_rate"] / 2,
                    rel_tol=1e-12):
                raise ValueError("TAPT requires a stage2 checkpoint and half its peak learning rate")
            del source
        train_phase(args.dataset_root, config, args.output, torch.device(args.device),
                       kind=args.stage, tokenizer_path=args.tokenizer, init=args.init,
                       workers=runtime["workers"][args.stage])
    elif args.command == "finetune":
        count = 9 if args.dataset == "bcic2a" else 54
        if args.subject not in ["%02d" % number for number in range(1, count + 1)]:
            parser.error("Subject is outside the dataset's public subject range")
        config = load_config(args.config, "finetune", args.dataset, args.subject, args.seed)
        run_finetune(args.dataset_root, args.dataset, config, args.backbone,
                     args.output, torch.device(args.device), protocol=args.protocol,
                     subject=args.subject)
    elif args.command == "summarize":
        results = []
        for dataset, count in (("bcic2a", 9), ("openbmi", 54)):
            for protocol in ("sd", "si"):
                directory = Path(args.results) / dataset / protocol
                seeds = [seed for seed in range(4) if any(
                    (directory / ("s%02d" % number) / ("seed%d" % seed) / "metrics.csv").exists()
                    for number in range(1, count + 1))]
                if not seeds:
                    raise ValueError("No seed results found in " + str(directory))
                by_inference = {name: [] for name in ("single", "tta_mean")}
                for seed in seeds:
                    values = {name: [] for name in by_inference}
                    for number in range(1, count + 1):
                        path = directory / ("s%02d" % number) / ("seed%d" % seed) / "metrics.csv"
                        with path.open(encoding="utf-8-sig", newline="") as handle:
                            rows = list(csv.DictReader(handle))
                        for inference in by_inference:
                            selected = [row for row in rows if row["evaluation_set"] == "test"
                                and row["refit"].lower() == "true" and row["inference"] == inference
                                and row["mode"] == "full_finetune" and row["training_mode"] == "cropped"
                                and int(row["seed"]) == seed]
                            if len(selected) != 1:
                                raise ValueError("Expected one refit %s row in %s" % (inference, path))
                            row = selected[0]
                            if row["dataset"] != dataset or row["protocol"] != protocol or int(row["subject"]) != number:
                                raise ValueError("Mismatched subject identity in " + str(path))
                            values[inference].append(row)
                    for inference, rows in values.items():
                        by_inference[inference].append({"seed": seed, "n_subjects": count,
                            **{metric: mean(float(row[metric]) for row in rows)
                               for metric in ("accuracy", "macro_f1")}})
                for inference, rows in by_inference.items():
                    results.append({"dataset": dataset, "protocol": protocol, "inference": inference,
                        "refit": True, "per_seed": rows, "n_seeds": len(rows),
                        "seed_mean": {metric: mean(row[metric] for row in rows)
                                      for metric in ("accuracy", "macro_f1")},
                        "seed_std": {metric: stdev(row[metric] for row in rows) if len(rows) > 1 else None
                                     for metric in ("accuracy", "macro_f1")}})
        print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
