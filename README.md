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

## Raw data

### Corpus-1 (general EEG pretraining)

- [TUAB](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/)
- [TUEP](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/)
- [TUSZ](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/)
- [TUSL](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/)
- [EmoBrain](https://enterface.net/results.html)
- [SEED](https://bcmi.sjtu.edu.cn/home/seed/)
- [SEED-IV](https://bcmi.sjtu.edu.cn/home/seed/seed-iv.html)
- [Inria P300/ErrP](https://www.kaggle.com/competitions/inria-bci-challenge/)
- [Brain Invaders (P300)](https://zenodo.org/records/3266930)
- [Resting State](https://doi.org/10.18738/T8/EG0LJI)
- [Siena Scalp EEG](https://physionet.org/content/siena-scalp-eeg/1.0.0/)
- [Chisco](https://openneuro.org/datasets/ds005170/versions/1.1.2)

### Corpus-2 (MI-focused pretraining)

- [Grasp-and-Lift (WAY-EEG-GAL)](https://doi.org/10.6084/m9.figshare.988376)
- [EEGMMI](https://physionet.org/content/eegmmidb/1.0.0/)
- [Large MI (Kaya et al.)](https://doi.org/10.6084/m9.figshare.c.3917698.v1)
- [Cross-session multi-day MI](https://doi.org/10.6084/m9.figshare.19228725)
- [BrainConquest MI](https://zenodo.org/records/8089820)
- [WRC 2019 MI](https://doi.org/10.25452/figshare.plus.22671172.v5)
- [BCI Competition IV-1](https://www.bbci.de/competition/iv/download/) (1000 Hz MATLAB files)

### Corpus-3 (downstream fine-tuning and evaluation)

- [BCI Competition IV-2a](https://www.bbci.de/competition/iv/download/) (GDF files) and [evaluation labels](https://www.bbci.de/competition/iv/results/)
- [OpenBMI](https://gigadb.org/dataset/100542) (MI subset)

## Pretrain from scratch

For BSAM-small, the tokenizer used one GPU; stage 1, stage 2 and TAPT each used two ranks with effective batch 512. The first three phases use four data workers; TAPT uses zero. These settings are recorded in `configs/bsam.json`. BSAM-large shares this tokenizer; its stage 1, stage 2 and TAPT used four ranks with the same effective batch, as recorded in `configs/bsam_large.json`. Pretraining logs validation loss every 1,000 updates with RNG save/restore and writes only `last.pt`. Migration initializes only the two appended electrode rows by the original nearest-three-electrode interpolation. TAPT uses the original guarded session 1 membership and 20% downstream sampling mass.

```bash
python -m bssm.cli pretrain --stage tokenizer --dataset-root processed --output work/tokenizer --seed 0
torchrun --standalone --nproc_per_node=2 --module bssm.cli pretrain --stage stage1 --dataset-root processed --tokenizer work/tokenizer/last.pt --output work/stage1 --seed 0
torchrun --standalone --nproc_per_node=2 --module bssm.cli pretrain --stage stage2 --dataset-root processed --tokenizer work/tokenizer/last.pt --init work/stage1/last.pt --output work/stage2 --seed 0
python -m bssm.cli migrate --vocab processed/channel_vocab.json --tokenizer work/tokenizer/last.pt --init work/stage2/last.pt --output work/migration
torchrun --standalone --nproc_per_node=2 --module bssm.cli pretrain --stage tapt --dataset-root processed139 --tokenizer work/migration/tokenizer139.pt --init work/migration/stage2_139.pt --migration-receipt work/migration/migration_receipt.json --output work/tapt --seed 0
```

## Released weights and loading

Release `v1.1` provides both TAPT backbones for one of the ten session-dependent (SD) folds. Each is the exact final TAPT checkpoint used to fine-tune the reported model, with optimizer, scheduler, scaler and RNG state removed. The full model state is retained for strict loading, including the pretraining token head and classifier tensors; fine-tuning initializes its downstream head as in the original code.

| Asset | Model | Bytes | SHA256 |
| --- | --- | --- | --- |
| `bsam-small-backbone.pt` | BSAM-small | 171,586,590 | `2a81854d4ebf5e8b73c2b83ef0266df57ea59ee14b2d8cce0ed19f4c89be30db` |
| `bsam-large-backbone.pt` | BSAM-large | 1,331,869,884 | `b19d9cf1b2233d6a782cc4fa15dc644a6e1fe95899235c141075f98c19c4776e` |

```bash
mkdir -p checkpoints
for model in small large; do
  curl -L --fail "https://github.com/zhangzihan-is-good/BSSM/releases/download/v1.1/bsam-$model-backbone.pt" -o "checkpoints/bsam-$model-backbone.pt"
done
sha256sum -c - <<'EOF'
2a81854d4ebf5e8b73c2b83ef0266df57ea59ee14b2d8cce0ed19f4c89be30db  checkpoints/bsam-small-backbone.pt
b19d9cf1b2233d6a782cc4fa15dc644a6e1fe95899235c141075f98c19c4776e  checkpoints/bsam-large-backbone.pt
EOF
```

Both assets load the same way:

```python
import torch
from bssm import BSSM, BSSMConfig

checkpoint = torch.load("checkpoints/bsam-small-backbone.pt", map_location="cpu", weights_only=True)  # or bsam-large-backbone.pt
config = BSSMConfig(**checkpoint["config"])
model = BSSM(config)
model.load_state_dict(checkpoint["model"], strict=True)
model = model.cuda().eval()
# checkpoint["channel_vocab"] maps channel names to embedding IDs.
```

## Fine-tune and evaluate

Use the released assets, or set `BACKBONE=work/tapt/last.pt` after training from scratch. Both models use training seed 0. We fine-tune a separate model for each subject and protocol over 50 epochs. The classifier and two adaptation modules train throughout. The backbone stays frozen for 10 epochs and trains jointly for the remaining 40. BSAM-large also uses Gaussian noise (0.05 times the trial standard deviation) and channel dropout (probability 0.1).

Each refitted model returns two predictions per trial. `single` uses the full 4-second trial. `tta_mean` averages the softmax probabilities from five 3.2-second crops.

```bash
MODEL=small  # or large
if [ "$MODEL" = small ]; then CONFIG=configs/bsam.json; else CONFIG=configs/bsam_large.json; fi
BACKBONE=checkpoints/bsam-$MODEL-backbone.pt
for dataset in bcic2a openbmi; do
  count=9
  if [ "$dataset" = openbmi ]; then count=54; fi
  for protocol in sd si; do
    for number in $(seq 1 "$count"); do
      subject=$(printf '%02d' "$number")
      python -m bssm.cli finetune --config "$CONFIG" --dataset-root processed139 --dataset "$dataset" --protocol "$protocol" --subject "$subject" --seed 0 --backbone "$BACKBONE" --output "results_$MODEL/$dataset/$protocol/s$subject/seed0"
    done
  done
done
python -m bssm.cli summarize --results "results_$MODEL"
```

Metrics are fractions. For each protocol and inference mode, the summary averages scores equally across subjects (9 for BCI2a and 54 for OpenBMI). The across-seed standard deviation is `null` for a single seed.

Code is covered by [LICENSE](LICENSE); datasets must be obtained from their providers.
