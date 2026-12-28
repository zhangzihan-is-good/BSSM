"""Deterministic step-addressed pretraining with a final checkpoint."""
from __future__ import annotations
import math
import hashlib
import time
import os
from collections import OrderedDict, deque
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Optional, Sequence
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, Sampler
from .config import BSSMConfig
from .data import PretrainSegment, normalize_trial, read_pretrain_data
from .signal_processing import process_signal
from .model import BSSM, WaveletVQTokenizer, flatten_token_grid, make_mask, masked_token_loss, patchify
from .checkpoints import save_checkpoint, capture_rng_state, restore_rng_state

def curriculum_length(config: BSSMConfig, step: int, total_steps: int) -> int:
    progress = step / max(total_steps, 1)
    lengths = [min(length, config.pretrain_max_patches) for length in config.curriculum_patches]
    lengths[-1] = config.pretrain_max_patches
    for boundary, length in zip(config.curriculum_boundaries, lengths):
        if progress < boundary:
            return length
    return lengths[-1]


class PretrainingSampler(Sampler):
    """Deterministic update-index sampler; worker prefetch never advances saved state."""
    def __init__(self, records: Sequence[PretrainSegment], config: BSSMConfig,
                 total_steps: int, rank: int = 0, world_size: int = 1):
        self.records, self.config = list(records), config
        self.total_steps = total_steps
        self.rank, self.world_size = rank, world_size
        if config.effective_batch_size % world_size:
            raise ValueError("effective_batch_size must be divisible by WORLD_SIZE")
        self.groups = {}
        for index, record in enumerate(records):
            self.groups.setdefault((record.dataset, record.channel_ids), []).append(index)
        self.keys = sorted(self.groups)
        if not self.keys:
            raise ValueError("Training split has no segments")
        masses = np.array([len(self.groups[key]) * config.dataset_weights.get(key[0], 1.0)
                           for key in self.keys], dtype=np.float64)
        if not np.isfinite(masses).all() or (masses < 0).any() or masses.sum() <= 0:
            raise ValueError("dataset_weights must give positive finite total training mass")
        self.probabilities = masses / masses.sum()
        self._plans = {}

    def _eligible_plan(self, length):
        if length not in self._plans:
            groups = {key: [index for index in indices if self.records[index].length >= length]
                      for key, indices in self.groups.items()}
            keys = [key for key in self.keys if groups[key]]
            if not keys:
                raise ValueError("No valid adjacent segments can supply the requested curriculum context")
            masses = np.array([len(groups[key]) * self.config.dataset_weights.get(key[0], 1.0)
                               for key in keys], dtype=np.float64)
            if masses.sum() <= 0:
                raise ValueError("No positive-weight dataset supplies the requested curriculum context")
            self._plans[length] = (groups, keys, masses / masses.sum())
        return self._plans[length]

    def __iter__(self):
        local_size = self.config.effective_batch_size // self.world_size
        for step in range(self.total_steps):
            rng = np.random.default_rng(np.random.SeedSequence([self.config.seed, step, 318]))
            patches = curriculum_length(self.config, step, self.total_steps)
            length = patches * self.config.patch_size
            groups, keys, probabilities = self._eligible_plan(length)
            key = keys[int(rng.choice(len(keys), p=probabilities))]
            indices = rng.choice(groups[key], self.config.effective_batch_size, replace=True)
            starts = rng.integers(0, np.array([self.records[index].length - length + 1 for index in indices]))
            chosen = list(zip(indices, starts))[self.rank::self.world_size]
            tokens_per_trial = len(key[1]) * patches
            if tokens_per_trial > self.config.token_budget:
                raise ValueError("token_budget is lower than one trial's channel-by-patch token count")
            micro = self.config.token_budget // tokens_per_trial
            if self.config.micro_batch_size is not None:
                micro = min(micro, self.config.micro_batch_size)
            for start in range(0, local_size, micro):
                stop = min(local_size, start + micro)
                yield [(int(index), int(offset), length, step, stop == local_size)
                       for index, offset in chosen[start:stop]]


class CropDataset(Dataset):
    def __init__(self, records: Sequence[PretrainSegment], normalization: str,
                 extra_bandpass=None, reference="none"):
        self.records, self.normalization = list(records), normalization
        self.extra_bandpass, self.reference = extra_bandpass, reference
        self._arrays = OrderedDict()
        self._processed = OrderedDict()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, request):
        index, offset, length, step, last = request
        record = self.records[index]
        if record.path not in self._arrays:
            array = np.load(record.path, mmap_mode="r", allow_pickle=False)
            if array.dtype != np.float16 or array.ndim != 2 or array.shape[0] != len(record.channels):
                raise ValueError("Pretraining recordings must be float16 [C,T] arrays")
            if record.n_samples and array.shape[1] != record.n_samples:
                raise ValueError("Recording array length differs from recordings.csv")
            self._arrays[record.path] = array
            if len(self._arrays) > 16:
                self._arrays.popitem(last=False)
        self._arrays.move_to_end(record.path)
        array = self._arrays[record.path]
        if offset < 0 or length < 1 or offset + length > record.length:
            raise ValueError("Crop crosses its contiguous valid segment span")
        key = (record.path, record.start, record.length)
        if key not in self._processed:
            whole = np.array(array[:, record.start:record.start + record.length], dtype=np.float32, copy=True)
            self._processed[key] = process_signal(whole, extra_bandpass=self.extra_bandpass,
                                                   reference=self.reference, normalization="none")
            if len(self._processed) > 16:
                self._processed.popitem(last=False)
        self._processed.move_to_end(key)
        x = np.array(self._processed[key][:, offset:offset + length], dtype=np.float32, copy=True)
        if x.shape[-1] != length or not np.isfinite(x).all():
            raise ValueError("Invalid or non-finite dataset crop: %s" % record.path)
        return {"x": torch.from_numpy(normalize_trial(x, self.normalization)),
                "channel_ids": record.channel_ids, "corpus": record.corpus,
                "dataset": record.dataset,
                "step": step, "last": last}


def _collate(batch):
    return {"x": torch.stack([item["x"] for item in batch]),
            "channel_ids": torch.tensor(batch[0]["channel_ids"], dtype=torch.long),
            "corpus": batch[0]["corpus"], "dataset": batch[0]["dataset"],
            "step": batch[0]["step"], "last": batch[0]["last"]}


class _Objective(torch.nn.Module):
    def __init__(self, model, config, tokenizer=None):
        super().__init__()
        self.model, self.config, self.tokenizer = model, config, tokenizer

    def train(self, mode=True):
        super().train(mode)
        if self.tokenizer is not None:
            self.tokenizer.eval()
        return self

    def forward(self, x, channel_ids):
        patches = patchify(x, self.config.patch_size)
        if self.tokenizer is None:
            result = self.model(patches, channel_ids=channel_ids)
            self.last_metrics = {key: result[key].detach() for key in
                                 ("reconstruction_loss", "vq_loss", "power_loss")}
            if not self.training:
                # Accumulate sufficient statistics across all selected segments,
                # rather than averaging batch R² values with different variances.
                target = result["target"].detach().double()
                prediction = result["prediction"].detach().double()
                self.last_metrics.update(target_sum=target.sum(), target_sumsq=target.square().sum(),
                    target_count=target.new_tensor(target.numel()),
                    reconstruction_sse=(prediction - target).square().sum())
            return result["loss"]
        with torch.no_grad():
            target = flatten_token_grid(self.tokenizer.encode_indices(patches, channel_ids=channel_ids),
                                        self.config.token_order)
        mask = make_mask(len(x), patches.shape[1], patches.shape[2], self.config.mask_ratio,
                         x.device, strategy=self.config.mask_strategy, token_order=self.config.token_order)
        views = [mask, ~mask] if self.config.symmetric_mask else [mask]
        loss = x.new_zeros(())
        for view in views:
            result = self.model.forward_pretrain(x, view, channel_ids=channel_ids)
            loss = loss + masked_token_loss(result["token_logits"], target, view)
            loss = loss + self.config.lambda_balance * result["balance_loss"]
        return loss


def _balanced_validation_indices(records, config):
    """Sample each corpus/dataset independently, cycling subjects and recordings."""
    datasets = {}
    length = config.pretrain_max_patches * config.patch_size
    for index, record in enumerate(records):
        if record.length >= length:
            subjects = datasets.setdefault((record.corpus, record.dataset), {})
            subjects.setdefault(record.subject, {}).setdefault(record.recording_uid, []).append(index)
    missing = {(record.corpus, record.dataset) for record in records} - set(datasets)
    if missing:
        raise ValueError("Held-out datasets have no usable maximum-context segments: %s" % sorted(missing))
    selected = []
    for key, subjects in sorted(datasets.items()):
        digest = hashlib.sha256((str(key[0]) + ":" + key[1]).encode()).digest()
        rng = np.random.default_rng(np.random.SeedSequence([config.seed, 903, int.from_bytes(digest[:4], "little")]))
        subject_names = sorted(subjects)
        rng.shuffle(subject_names)
        rotations = {}
        for subject in subject_names:
            recording_names = sorted(subjects[subject])
            rng.shuffle(recording_names)
            rotations[subject] = deque()
            for recording in recording_names:
                indices = sorted(subjects[subject][recording],
                    key=lambda index: (records[index].start, records[index].length, records[index].path))
                rng.shuffle(indices)
                rotations[subject].append(deque(indices))
        active = deque(subject_names)
        chosen = []
        while active and len(chosen) < config.validation_per_dataset:
            subject = active.popleft()
            recordings = rotations[subject]
            indices = recordings.popleft()
            chosen.append(indices.popleft())
            if indices:
                recordings.append(indices)
            if recordings:
                active.append(subject)
        selected.extend(chosen)
    return selected



def _validation_batches(records, config, rank=0, world_size=1):
    groups = {}
    indices = (_balanced_validation_indices(records, config)
               if config.validation_per_dataset is not None else range(len(records)))
    for index in indices:
        record = records[index]
        if record.length >= config.pretrain_max_patches * config.patch_size:
            groups.setdefault((record.dataset, record.channel_ids, record.corpus), []).append(index)
    batches = []
    for key, indices in sorted(groups.items()):
        patches = config.pretrain_max_patches
        length = patches * config.patch_size
        tokens_per_trial = len(key[1]) * patches
        if tokens_per_trial > config.token_budget:
            raise ValueError("token_budget is lower than one validation trial's channel-by-patch token count")
        micro = config.token_budget // tokens_per_trial
        if config.micro_batch_size:
            micro = min(micro, config.micro_batch_size)
        for start in range(0, len(indices), micro):
            batches.append([(index, (records[index].length - length) // 2, length, 0, True)
                            for index in indices[start:start + micro]])
    return batches[rank::world_size]



@torch.no_grad()
def _validate(objective, records, config, device, rank, world_size, workers):
    objective.eval()
    rng = capture_rng_state()
    torch.manual_seed(config.seed + 901)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed + 901)
    keys = sorted({(record.corpus, record.dataset) for record in records})
    lookup = {key: index for index, key in enumerate(keys)}
    # loss, segments, three component losses, target sum/sumsq/count, SSE
    sums = torch.zeros(len(keys), 13, dtype=torch.float64, device=device)
    loader = DataLoader(CropDataset(records, config.normalization, config.extra_bandpass, config.reference),
        batch_sampler=_validation_batches(records, config, rank, world_size), collate_fn=_collate,
        num_workers=workers, generator=torch.Generator().manual_seed(config.seed + 902))
    for batch in loader:
        with _autocast(config, device):
            loss = objective(batch["x"].to(device), batch["channel_ids"].to(device))
        index, count = lookup[(batch["corpus"], batch["dataset"])], len(batch["x"])
        sums[index, 0] += loss.double() * count
        sums[index, 1] += count
        if objective.tokenizer is None:
            for column, name in enumerate(("reconstruction_loss", "vq_loss", "power_loss"), 2):
                sums[index, column] += objective.last_metrics[name].double() * count
            for column, name in enumerate(("target_sum", "target_sumsq", "target_count", "reconstruction_sse"), 5):
                sums[index, column] += objective.last_metrics[name]
    if world_size > 1:
        dist.all_reduce(sums)
    restore_rng_state(rng)
    if not sums[:, 1].sum():
        raise ValueError("No held-out validation segments")
    valid = sums[:, 1] > 0
    dataset_losses = sums[valid, 0] / sums[valid, 1]
    result = {"val_loss": float(dataset_losses.mean()),
              "val_loss_segment_weighted": float(sums[:, 0].sum() / sums[:, 1].sum())}
    reconstruction_r2 = []
    power_reconstruction_r2 = []
    for index, (corpus, dataset) in enumerate(keys):
        if not sums[index, 1]:
            continue
        result["dataset_%s_val_loss" % dataset] = float(sums[index, 0] / sums[index, 1])
        result["dataset_%s_val_segments" % dataset] = int(sums[index, 1])
        if objective.tokenizer is None:
            for column, name in enumerate(("reconstruction_loss", "vq_loss", "power_loss"), 2):
                result["dataset_%s_val_%s" % (dataset, name)] = float(sums[index, column] / sums[index, 1])
            target_sst = sums[index, 6] - sums[index, 5].square() / sums[index, 7]
            # Constant targets have no explained-variance denominator. Match the
            # usual finite convention: perfect reconstruction=1, otherwise=0.
            r2 = (1. - sums[index, 8] / target_sst if target_sst > 0
                  else sums.new_tensor(1. if sums[index, 8] == 0 else 0.))
            result["dataset_%s_val_reconstruction_r2" % dataset] = float(r2)
            reconstruction_r2.append(r2)
    if objective.tokenizer is None:
        for column, name in enumerate(("reconstruction_loss", "vq_loss", "power_loss"), 2):
            result["val_" + name] = float((sums[valid, column] / sums[valid, 1]).mean())
        result["val_reconstruction_r2"] = float(torch.stack(reconstruction_r2).mean())
    for corpus in (1, 2):
        selected = [index for index, key in enumerate(keys) if key[0] == corpus and valid[index]]
        if selected:
            values = sums[selected]
            result["corpus%d_val_loss" % corpus] = float((values[:, 0] / values[:, 1]).mean())
            result["corpus%d_val_loss_segment_weighted" % corpus] = float(values[:, 0].sum() / values[:, 1].sum())
    return result



def _autocast(config, device):
    if device.type != "cuda":
        return nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16)


def train_phase(root: str, config: BSSMConfig, output_dir: str, device: torch.device,
                kind: str = "tokenizer", tokenizer_path: Optional[str] = None,
                init: Optional[str] = None, workers: int = 0) -> Path:
    """Train one phase and save its final weights as last.pt."""
    if kind not in {"tokenizer", "stage1", "stage2", "tapt"}:
        raise ValueError("kind must be tokenizer, stage1, stage2 or tapt")
    if kind in {"stage2", "tapt"} and init is None:
        raise ValueError("stage2 and TAPT require an initialization checkpoint")
    corpora = (1, 2) if kind == "tokenizer" else (1,) if kind == "stage1" else (2,)
    records, vocabulary = read_pretrain_data(root, corpora)
    crop_dataset_class = CropDataset
    if kind == "tapt":
        from .tapt import build_tapt_records, TaptDataset, tapt_sampling_config
        if config.pretrain_max_patches * config.patch_size > 1000:
            raise ValueError("TAPT uses the downstream [0,4) second window")
        if workers:
            raise ValueError("TAPT requires workers=0")
        records = list(records) + build_tapt_records(root)
        config = tapt_sampling_config(records, config)
        crop_dataset_class = TaptDataset
    if config.sampling_rate != 250:
        raise ValueError("Pretraining requires sampling_rate=250")
    config = replace(config, num_channels=len(vocabulary),
        micro_batch_size=config.effective_tokenizer_micro_batch_size if kind == "tokenizer" else config.micro_batch_size)
    prefix = "stage2" if kind == "tapt" else kind
    total_steps = getattr(config, prefix + "_max_steps")
    warmup = getattr(config, prefix + "_warmup_steps")
    learning_rate = getattr(config, prefix + "_learning_rate")
    if warmup > total_steps:
        raise ValueError("Warmup cannot exceed the phase budget")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl")
    torch.manual_seed(config.seed + rank)
    np.random.seed(config.seed + rank)
    import random
    random.seed(config.seed + rank)
    train = [record for record in records if record.split == "train"]
    validation = [record for record in records if record.split == "val"]
    if {record.corpus for record in validation} != set(corpora):
        raise ValueError("Each selected corpus requires a held-out validation split")
    if {record.corpus for record in train} != set(corpora):
        raise ValueError("Each selected corpus requires training segments")
    max_samples = config.pretrain_max_patches * config.patch_size
    if {record.corpus for record in train if record.length >= max_samples} != set(corpora):
        raise ValueError("Each corpus requires training segments at the maximum context length")
    if {record.corpus for record in validation if record.length >= max_samples} != set(corpora):
        raise ValueError("Each corpus requires held-out segments at the maximum context length")
    output = Path(output_dir)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()
    tokenizer = None
    if kind != "tokenizer":
        if tokenizer_path is None:
            raise ValueError("Backbone pretraining requires a tokenizer checkpoint")
        checkpoint = torch.load(tokenizer_path, map_location="cpu", weights_only=False)
        if checkpoint["channel_vocab"] != vocabulary:
            raise ValueError("Tokenizer channel vocabulary differs")
        tok_config = BSSMConfig(**checkpoint["config"])
        if tok_config.num_channels != len(vocabulary):
            raise ValueError("Tokenizer vocabulary size differs")
        for field in ("patch_size", "codebook_size", "code_dim", "token_order", "normalization",
                      "extra_bandpass", "reference"):
            if getattr(tok_config, field) != getattr(config, field):
                raise ValueError("Tokenizer/backbone %s differs" % field)
        tokenizer = WaveletVQTokenizer(tok_config).to(device)
        tokenizer.load_state_dict(checkpoint["model"], strict=True)
        tokenizer.requires_grad_(False).eval()
        del checkpoint
    model = (WaveletVQTokenizer(config) if kind == "tokenizer" else BSSM(config)).to(device)
    initial_steps = initial_samples = 0
    if init:
        checkpoint = torch.load(init, map_location="cpu", weights_only=False)
        if checkpoint["channel_vocab"] != vocabulary:
            raise ValueError("Initialization channel vocabulary differs")
        if kind == "stage2" and checkpoint["kind"] != "stage1":
            raise ValueError("stage2 initialization must be a stage1 checkpoint")
        if kind == "tapt" and checkpoint["kind"] != "stage2":
            raise ValueError("TAPT initialization must be a stage2 checkpoint")
        model.load_state_dict(checkpoint["model"], strict=True)
        initial_steps = checkpoint["trained_steps"]
        initial_samples = checkpoint["seen_samples"]
        del checkpoint
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
        betas=tuple(config.adam_betas), weight_decay=config.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    objective = _Objective(model, config, tokenizer)
    wrapped = objective
    if world_size > 1:
        wrapped = DistributedDataParallel(objective, device_ids=[device.index],
            find_unused_parameters=True, broadcast_buffers=False)
    sampler = PretrainingSampler(train, config, total_steps, rank, world_size)
    training_dataset = crop_dataset_class(train, config.normalization, config.extra_bandpass, config.reference)
    loader = DataLoader(training_dataset, batch_sampler=sampler,
        collate_fn=_collate, num_workers=workers, pin_memory=True,
        generator=torch.Generator().manual_seed(config.seed + 783))
    optimizer.zero_grad(set_to_none=True)
    local_effective = config.effective_batch_size // world_size
    next_step = 0
    started = time.monotonic()
    for batch in loader:
        step = batch["step"]
        if warmup and step < warmup:
            multiplier = (step + 1) / warmup
        else:
            progress = (step - warmup) / max(1, total_steps - warmup - 1)
            multiplier = 0.5 * (1 + math.cos(math.pi * min(1., max(0., progress))))
        for group in optimizer.param_groups:
            group["lr"] = learning_rate * multiplier
        wrapped.train()
        sync = wrapped.no_sync() if world_size > 1 and not batch["last"] else nullcontext()
        weight = len(batch["x"]) / local_effective
        with sync:
            with _autocast(config, device):
                loss = wrapped(batch["x"].to(device, non_blocking=True), batch["channel_ids"].to(device))
                weighted = loss * weight
            scaler.scale(weighted).backward()
        if not batch["last"]:
            continue
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        next_step = step + 1
        if next_step % config.eval_every_steps == 0 or next_step == total_steps:
            metrics = _validate(objective, validation, config, device, rank, world_size, workers)
            if rank == 0:
                elapsed = time.monotonic() - started
                eta = elapsed * (total_steps - next_step) / next_step
                print("%s: step %d/%d, validation loss %.8g, elapsed %.1f s, ETA %.1f s" %
                      (kind, next_step, total_steps, metrics["val_loss"], elapsed, eta), flush=True)
    if next_step != total_steps:
        raise RuntimeError("Pretraining ended before its configured budget")
    target = output / "last.pt"
    if rank == 0:
        save_checkpoint({"model": model.state_dict(), "config": config.to_dict(), "kind": kind,
            "next_step": next_step, "stage_steps": next_step,
            "trained_steps": initial_steps + next_step,
            "seen_samples": initial_samples + next_step * config.effective_batch_size,
            "initial_steps": initial_steps, "initial_samples": initial_samples,
            "channel_vocab": vocabulary}, target)
    if world_size > 1:
        dist.barrier()
    return target
