# BSAM

This repository is the supplementary code for the paper "BSAM: Brain-State-Aware Model for EEG Motor Imagery Decoding".

Two model sizes are provided: BSAM-small (the default, `configs/bsam.json`) and BSAM-large (`configs/bsam_large.json`).

## Install

Use Linux, Python 3.10, NVIDIA CUDA 12.4 and PyTorch 2.6.0. The native Mamba backend needs CUDA for forward passes. Install the CUDA toolkit and a C++ compiler before the two extension packages.
The CPU backend is for checks only: set `config.ssm_backend = "reference"` before constructing the model and keep it on CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel ninja
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation causal-conv1d==1.5.2 mamba-ssm==2.2.6.post3
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m bssm.cli --help
```

## Download the raw data

Download from the owners below and extract under `raw/<dataset_id>/`, preserving original filenames, session directories and sidecars. Obtain any required access from the dataset provider. No datasets, cached signals or subject lists are distributed here.

| Dataset ID | Official source |
| --- | --- |
| `tuab`, `tusz`, `tueg` | [Temple University EEG corpora](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/) |
| `emobrain` | [eNTERFACE 2006, Project 7 database](https://enterface.net/results.html) |
| `seed` | [SJTU SEED](https://bcmi.sjtu.edu.cn/home/seed/) — original Chinese continuous CNT files |
| `bi2015a` | [Creator's Zenodo deposit](https://zenodo.org/records/3266930) |
| `trujillo` | [UT Austin Raw BDF Data, resting recordings](https://doi.org/10.18738/T8/EG0LJI) |
| `siena` | [PhysioNet Siena Scalp EEG v1.0.0](https://physionet.org/content/siena-scalp-eeg/1.0.0/) |
| `chisco` | [OpenNeuro ds005170 v1.1.2](https://openneuro.org/datasets/ds005170/versions/1.1.2) — imagine EDFs |
| `grasp` | [Creator's data descriptor and Figshare records](https://doi.org/10.1038/sdata.2014.47) — all 12 participants, 120 `HS_*.mat` continuous files |
| `eegmmi` | [PhysioNet EEG Motor Movement/Imagery v1.0.0](https://physionet.org/content/eegmmidb/1.0.0/) |
| `kaya2018` | [Creator's Figshare collection](https://doi.org/10.6084/m9.figshare.c.3917698.v1) |
| `shu` | [Creator's Figshare deposit](https://doi.org/10.6084/m9.figshare.19228725) |
| `dreyer2023` | [Creator's Zenodo deposit](https://doi.org/10.5281/zenodo.8089820) |
| `wrc2019` | [Creator's Figshare deposit v5](https://doi.org/10.25452/figshare.plus.22671172.v5) — keep `2C dataset`, `3C dataset` and sidecars |
| `bciciv1` | [BCI Competition IV dataset 1](https://www.bbci.de/competition/iv/#dataset1) |
| `bcic2a` | [BCI Competition IV dataset 2a](https://www.bbci.de/competition/iv/#dataset2a), [official evaluation labels](https://www.bbci.de/competition/iv/results/) |
| `openbmi` | [OpenBMI GigaDB deposit](https://gigadb.org/dataset/100542) |

Required raw paths: `raw/bcic2a/E_labels/A01E.mat` through `A09E.mat` alongside the GDF files; `raw/openbmi/session{1,2}/s{1..54}/sess{01,02}_subj{01..54}_EEG_MI.mat` with matching session/subject numbers.
Sources must match TUSZ **v2.0.3** (7,158 EDFs), the TUEG release with **68,178 referential candidates**, and the **2,993-EDF TUAB repack** used for the paper (its upstream version was not recorded).

## Preprocess

Run from the repository root. Preserve the initial 137 electrode IDs before scanning the data. The 139-electrode tree shares the pretraining arrays and adds the full 62-channel OpenBMI and BCI2a downstream datasets.

```bash
python -m bssm.cli prepare-vocab --output processed
python preprocessing/inventory.py --root processed --raw raw --workers 8
python preprocessing/plan_vocab.py --root processed
python preprocessing/run.py --root processed --raw raw --workers 8 --seed 20261128 --tueg-target-hours 700
python preprocessing/openbmi62.py --raw-root raw --root processed139 --old-vocab processed/channel_vocab.json --workers 4 --assemble
ln -s ../processed/pretrain processed139/pretrain
python -m bssm.cli preprocess-bcic2a --raw raw --output processed139 --workers 4
```

## Pretrain from scratch

For BSAM-small, the tokenizer used one GPU; stage 1, stage 2 and TAPT each used two ranks with effective batch 512. The first three phases use four data workers; TAPT uses zero. These settings are recorded in `configs/bsam.json`. Pretraining logs validation loss every 1,000 updates with RNG save/restore and writes only `last.pt`. Migration initializes only the two appended electrode rows by the original nearest-three-electrode interpolation. TAPT uses the original guarded session 1 membership and 20% downstream sampling mass.

```bash
python -m bssm.cli pretrain --stage tokenizer --dataset-root processed --output work/tokenizer --seed 0
torchrun --standalone --nproc_per_node=2 --module bssm.cli pretrain --stage stage1 --dataset-root processed --tokenizer work/tokenizer/last.pt --output work/stage1 --seed 0
torchrun --standalone --nproc_per_node=2 --module bssm.cli pretrain --stage stage2 --dataset-root processed --tokenizer work/tokenizer/last.pt --init work/stage1/last.pt --output work/stage2 --seed 0
python -m bssm.cli migrate --vocab processed/channel_vocab.json --tokenizer work/tokenizer/last.pt --init work/stage2/last.pt --output work/migration
torchrun --standalone --nproc_per_node=2 --module bssm.cli pretrain --stage tapt --dataset-root processed139 --tokenizer work/migration/tokenizer139.pt --init work/migration/stage2_139.pt --migration-receipt work/migration/migration_receipt.json --output work/tapt --seed 0
```

## Released weights and loading

Each asset is the exact final TAPT checkpoint used to fine-tune the corresponding reported model, with optimizer, scheduler, scaler and RNG state removed. The full model state is retained for strict loading, including the pretraining token head and classifier tensors; fine-tuning initializes its downstream head as in the original code.

Download BSAM-small from release `v1.1`:

```bash
mkdir -p checkpoints
curl -L --fail https://github.com/zhangzihan-is-good/BSSM/releases/download/v1.1/bsam-small-backbone.pt -o checkpoints/bsam-small-backbone.pt
echo '2a81854d4ebf5e8b73c2b83ef0266df57ea59ee14b2d8cce0ed19f4c89be30db  checkpoints/bsam-small-backbone.pt' | sha256sum -c -
```

Asset: `bsam-small-backbone.pt`, **171,586,590 bytes**, SHA256 `2a81854d4ebf5e8b73c2b83ef0266df57ea59ee14b2d8cce0ed19f4c89be30db`.

```python
import torch
from bssm import BSSM, BSSMConfig

checkpoint = torch.load("checkpoints/bsam-small-backbone.pt", map_location="cpu", weights_only=True)
config = BSSMConfig(**checkpoint["config"])
model = BSSM(config)
model.load_state_dict(checkpoint["model"], strict=True)
model = model.cuda().eval()
# checkpoint["channel_vocab"] maps channel names to embedding IDs.
```

## Fine-tune and evaluate

For BSAM-small, use the released asset, or set `BACKBONE=work/tapt/last.pt` after training from scratch. Each command trains one subject/protocol and evaluates the locked model. Each run evaluates the refitted model with a full-trial `single` view and all five crops for `tta_mean`. All four fine-tuning seeds use the same TAPT backbone; the global configuration seed stays 0.

```bash
BACKBONE=checkpoints/bsam-small-backbone.pt
for dataset in bcic2a openbmi; do
  count=9
  if [ "$dataset" = openbmi ]; then count=54; fi
  for protocol in sd si; do
    for number in $(seq 1 "$count"); do
      subject=$(printf '%02d' "$number")
      for seed in 0 1 2 3; do
        python -m bssm.cli finetune --dataset-root processed139 --dataset "$dataset" --protocol "$protocol" --subject "$subject" --seed "$seed" --backbone "$BACKBONE" --output "results/$dataset/$protocol/s$subject/seed$seed"
      done
    done
  done
done
python -m bssm.cli summarize --results results
```

Metrics are fractions. Summaries report each seed's unweighted subject mean (9 BCI2a or 54 OpenBMI subjects) for SD/SI and both views, then the mean and sample standard deviation (`ddof=1`) across the complete seeds present. Standard deviation is null for one seed.

## BSAM-large

BSAM-large reuses the shared tokenizer and was pretrained with the same stages on four GPUs, with settings in `configs/bsam_large.json`.

Download BSAM-large from release `v1.1`:

```bash
mkdir -p checkpoints
curl -L --fail https://github.com/zhangzihan-is-good/BSSM/releases/download/v1.1/bsam-large-backbone.pt -o checkpoints/bsam-large-backbone.pt
echo 'b19d9cf1b2233d6a782cc4fa15dc644a6e1fe95899235c141075f98c19c4776e  checkpoints/bsam-large-backbone.pt' | sha256sum -c -
```

Asset: `bsam-large-backbone.pt`, **1,331,869,884 bytes**, SHA256 `b19d9cf1b2233d6a782cc4fa15dc644a6e1fe95899235c141075f98c19c4776e`.

The paper reports seed 0 for BSAM-large. Fine-tuning uses the BSAM-small commands with `--config configs/bsam_large.json`, which also enables Gaussian-noise (0.05 times the trial standard deviation) and channel-dropout (probability 0.1) augmentation:

```bash
BACKBONE=checkpoints/bsam-large-backbone.pt
for dataset in bcic2a openbmi; do
  count=9
  if [ "$dataset" = openbmi ]; then count=54; fi
  for protocol in sd si; do
    for number in $(seq 1 "$count"); do
      subject=$(printf '%02d' "$number")
      python -m bssm.cli finetune --config configs/bsam_large.json --dataset-root processed139 --dataset "$dataset" --protocol "$protocol" --subject "$subject" --seed 0 --backbone "$BACKBONE" --output "results_large/$dataset/$protocol/s$subject/seed0"
    done
  done
done
python -m bssm.cli summarize --results results_large
```

Code is covered by [LICENSE](LICENSE); datasets must be obtained from their providers.
