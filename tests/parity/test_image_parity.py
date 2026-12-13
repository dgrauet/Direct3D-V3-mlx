"""Image preparation and the DINOv3 feature extractor against the reference (float32)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
transformers = pytest.importorskip("transformers")

import mlx.core as mx  # noqa: E402
from _reference import import_reference  # noqa: E402
from PIL import Image  # noqa: E402

from direct3d.models import image_encoder_mlx  # noqa: E402
from direct3d.utils.image_mlx import prepare_image  # noqa: E402

ref_image = import_reference("utils.image")
ref_encoder = import_reference("models.image_encoder")


def cutout(width, height, seed=0, empty=False):
    rng = np.random.default_rng(seed)
    rgba = rng.integers(0, 256, size=(height, width, 4), dtype=np.uint8)
    yy, xx = np.mgrid[:height, :width]
    inside = ((xx - width * 0.45) / (width * 0.3)) ** 2 + ((yy - height * 0.55) / (height * 0.35)) ** 2 < 1
    rgba[..., 3] = np.where(inside, rgba[..., 3] | 1, 0)
    if empty:
        rgba[..., 3] = 0
    return Image.fromarray(rgba, "RGBA")


@pytest.mark.parametrize("size, empty", [((300, 200), False), ((200, 333), False), ((257, 257), False), ((64, 48), True)])
def test_prepare_image(size, empty):
    image = cutout(*size, empty=empty)
    expected = ref_image.prepare_image(image).numpy()
    actual = np.array(prepare_image(image))
    assert expected.shape == actual.shape == (1, 3, 1536, 1536)
    assert np.array_equal(expected, actual)


@pytest.mark.parametrize("source, target", [(1536, 512), (1536, 1024), (300, 512), (700, 333), (96, 96 * 3)])
def test_interpolate_bicubic_antialias(source, target):
    image = np.random.default_rng(0).random((1, 3, source, source // 2 * 3), dtype=np.float32)
    expected = torch.nn.functional.interpolate(
        torch.from_numpy(image), size=(target, target), mode="bicubic", align_corners=False, antialias=True
    ).numpy()
    actual = np.array(image_encoder_mlx.interpolate(mx.array(image), (target, target)))
    assert np.abs(expected - actual).max() < 5e-6


@pytest.fixture(scope="module")
def tiny_dinov3(tmp_path_factory):
    """A small random DINOv3 with the options of ViT-H+/16 (gated SiLU MLP, no key bias, 4 registers)."""
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    config = DINOv3ViTConfig(
        hidden_size=64, num_hidden_layers=32, num_attention_heads=4, intermediate_size=128, patch_size=16,
        num_register_tokens=4, use_gated_mlp=True, hidden_act="silu", key_bias=False, layerscale_value=1.0,
    )
    torch.manual_seed(0)
    model = DINOv3ViTModel(config)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.1 + (1.0 if parameter.ndim == 1 else 0.0))
    path = tmp_path_factory.mktemp("dinov3")
    model.save_pretrained(path)
    return path


@pytest.mark.parametrize("image_size", [64, 96])
def test_dinov3_feature_extractor(tiny_dinov3, image_size):
    """Resize, normalization, rotary tables, the four tapped layers and their final norm."""
    pixels = np.random.default_rng(1).random((1, 3, 96, 96), dtype=np.float32)
    reference = ref_encoder.DINOv3FeatureExtractor(tiny_dinov3, dtype=torch.float32, local_files_only=True)
    with torch.inference_mode():
        expected = reference(torch.from_numpy(pixels), image_size).numpy()
    port = image_encoder_mlx.DINOv3FeatureExtractor(tiny_dinov3, dtype=mx.float32, local_files_only=True)
    actual = port(mx.array(pixels), image_size)
    assert actual.dtype == mx.float32
    assert expected.shape == actual.shape == (1, 5 + (image_size // 16) ** 2, 4 * 64)
    assert np.abs(expected - np.array(actual)).max() < 2e-4


def test_dinov3_features_stay_float32_with_half_precision_weights(tiny_dinov3):
    """Under autocast the reference's final LayerNorm returns float32 from bfloat16 tokens."""
    port = image_encoder_mlx.DINOv3FeatureExtractor(tiny_dinov3, dtype=mx.bfloat16, local_files_only=True)
    assert port.backbone.embeddings.patch_embeddings.weight.dtype == mx.bfloat16
    assert port(mx.random.uniform(shape=(1, 3, 64, 64)), 64).dtype == mx.float32
