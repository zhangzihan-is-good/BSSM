import torch
import torch.nn.functional as F

from bssm.config import BSSMConfig
from bssm.model import (
    BSSM,
    WaveletVQTokenizer,
    masked_token_loss,
    patchify,
    random_mask,
)
from bssm.robustness import apply_stress, calibration_metrics, robustness_plan


def tiny_config() -> BSSMConfig:
    return BSSMConfig(
        seed=1,
        sampling_rate=250,
        patch_size=64,
        num_channels=6,
        num_classes=4,
        embed_dim=32,
        depth=4,
        num_heads=4,
        mlp_ratio=2.0,
        block_pattern=["ssm", "attn", "moe", "ssm"],
        num_experts=4,
        top_k=2,
        codebook_size=32,
        code_dim=16,
        dwt_levels=3,
        wavelet="db4",
        mask_ratio=0.5,
        dropout=0.0,
        left_channel_indices=[0, 1],
        right_channel_indices=[4, 5],
    )


def test_tokenizer_and_bssm_backward():
    config = tiny_config()
    x = torch.randn(3, config.num_channels, config.patch_size * 2)
    y = torch.tensor([0, 1, 2])
    patches = patchify(x, config.patch_size)

    tokenizer = WaveletVQTokenizer(config)
    tokenizer_output = tokenizer(patches)
    assert tokenizer_output["indices"].shape == patches.shape[:-1]
    assert torch.isfinite(tokenizer_output["loss"])
    tokenizer_output["loss"].backward()

    model = BSSM(config)
    output = model(x, return_routing=True)
    assert output["logits"].shape == (3, config.num_classes)
    assert len(output["routing"]) == 1
    loss = (
        F.cross_entropy(output["logits"], y)
        + config.lambda_phys * output["physiology_loss"]
        + config.lambda_balance * output["balance_loss"]
    )
    loss.backward()


def test_masked_pretraining_shapes():
    config = tiny_config()
    x = torch.randn(2, config.num_channels, config.patch_size * 2)
    tokenizer = WaveletVQTokenizer(config)
    patches = patchify(x, config.patch_size)
    with torch.no_grad():
        codes = tokenizer.encode_indices(patches).reshape(2, -1)
    model = BSSM(config)
    mask = random_mask(2, codes.shape[1], 0.5, x.device)
    output = model.forward_pretrain(x, mask)
    assert output["token_logits"].shape == (
        2,
        codes.shape[1],
        config.codebook_size,
    )
    loss = masked_token_loss(output["token_logits"], codes, mask)
    assert torch.isfinite(loss)
    loss.backward()


def test_parameter_count_and_linear_probe():
    model = BSSM(tiny_config())
    total = model.total_parameters
    model.set_finetune_mode("linear_probe")
    assert model.trainable_parameters == sum(
        parameter.numel() for parameter in model.classifier.parameters()
    )
    assert total > model.trainable_parameters > 0


def test_robustness_transforms_and_calibration():
    x = torch.arange(2 * 4 * 64, dtype=torch.float32).reshape(2, 4, 64)
    reduced = apply_stress(x, "montage_reduction", 0.5, 16)
    cropped = apply_stress(x, "temporal_crop", 0.25, 16)
    noisy = apply_stress(x, "additive_noise", 0.1, 16, seed=3)
    assert reduced.shape == x.shape
    assert cropped.shape == (2, 4, 48)
    assert noisy.shape == x.shape
    assert not torch.equal(noisy, x)
    metrics = calibration_metrics(
        torch.tensor([[3.0, 0.0], [0.0, 3.0]]),
        torch.tensor([0, 1]),
    )
    assert set(metrics) == {"nll", "brier", "ece"}
    assert len(robustness_plan()["stress_conditions"]) == 10
