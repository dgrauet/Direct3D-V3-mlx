import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from huggingface_hub import snapshot_download

# MLX: the DINOv3 ViT is the community port shipped in mlx-vlm (HF `DINOv3ViTModel` layout:
# embeddings, encoder.layer, norm). It stands for `transformers.DINOv3ViTModel` here.
from mlx_vlm.models.idol.conditioning import DINOv3, read_encoder_weights
from mlx_vlm.models.idol.layers import LayerNorm32

DINO_FEATURE_LAYERS = (4, 8, 16, 32)


def _aa_weights(input_size, output_size):
    """Index ranges and weights of torch's antialiased bicubic resize along one axis.

    Port of `_compute_index_ranges_weights` in ATen/native/UpSample.h for
    `F.interpolate(mode="bicubic", align_corners=False, antialias=True)`.
    """

    # torch evaluates the scale, the centers and the filter in float32 for a float32 image.
    f = np.float32

    def bicubic_filter(x, a=f(-0.5)):
        x = abs(x)
        if x < f(1.0):
            return ((a + f(2.0)) * x - (a + f(3.0))) * x * x + f(1.0)
        if x < f(2.0):
            return a * (((x - f(5.0)) * x + f(8.0)) * x - f(4.0))
        return f(0.0)

    interp_size = 4
    scale = f(input_size) / f(output_size)
    support = f(interp_size * 0.5) * scale if scale >= 1.0 else f(interp_size * 0.5)
    invscale = f(1.0) / scale if scale >= 1.0 else f(1.0)
    weights = np.zeros((output_size, input_size), dtype=np.float32)
    for i in range(output_size):
        center = scale * f(i + 0.5)
        xmin = max(int(center - support + f(0.5)), 0)
        xsize = min(int(center + support + f(0.5)), input_size) - xmin
        w = np.array(
            [bicubic_filter((f(j + xmin) - center + f(0.5)) * invscale) for j in range(xsize)], dtype=np.float32
        )
        total = w.sum(dtype=np.float32)
        if total != 0.0:
            w = w / total
        weights[i, xmin : xmin + xsize] = w
    return weights


def interpolate(image, size):
    """F.interpolate(image, size, mode="bicubic", align_corners=False, antialias=True), NCHW."""
    weights_h = mx.array(_aa_weights(image.shape[-2], size[0]))
    weights_w = mx.array(_aa_weights(image.shape[-1], size[1]))
    return mx.einsum("yh,bchw,xw->bcyx", weights_h, image, weights_w)


class DINOv3FeatureExtractor(nn.Module):
    """Extract the four DINOv3 block outputs used by the geometry checkpoints."""

    def __init__(self, model_name_or_path, *, dtype, local_files_only=False, subfolder="", revision=None):
        super().__init__()
        # MLX: `DINOv3ViTModel.from_pretrained` — the original safetensors checkpoint is read
        # directly; mlx-vlm's sanitize transposes the patch convolution to channels-last.
        path = Path(model_name_or_path).expanduser()
        if not path.is_dir():
            folder = f"{subfolder}/" if subfolder else ""
            path = Path(
                snapshot_download(
                    str(model_name_or_path),
                    allow_patterns=[f"{folder}config.json", f"{folder}*.safetensors"],
                    revision=revision,
                    local_files_only=local_files_only,
                )
            )
        if subfolder:
            path = path / subfolder
        self.config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        self.backbone = DINOv3(self.config)
        # MLX: the reference runs under torch.autocast, which evaluates every LayerNorm in float32.
        eps = self.config.get("layer_norm_eps", 1e-5)
        for layer in self.backbone.encoder.layer:
            layer.norm1 = LayerNorm32(self.config["hidden_size"], eps=eps)
            layer.norm2 = LayerNorm32(self.config["hidden_size"], eps=eps)
        self.backbone.load_weights(list(self.backbone.sanitize(read_encoder_weights(path)).items()))
        self.backbone.set_dtype(dtype)
        self.mean = (0.485, 0.456, 0.406)
        self.std = (0.229, 0.224, 0.225)
        self.eval()
        mx.eval(self.parameters())

    def normalize(self, image):
        mean = mx.array(self.mean, dtype=image.dtype).reshape(1, -1, 1, 1)
        std = mx.array(self.std, dtype=image.dtype).reshape(1, -1, 1, 1)
        return (image - mean) / std

    def rope_embeddings(self, pixel_values):
        """`DINOv3ViTRotaryEmbedding.forward` (eval mode) for an NHWC batch."""
        _, height, width, _ = pixel_values.shape
        patch_size = self.config.get("patch_size", 16)
        num_patches_h = height // patch_size
        num_patches_w = width // patch_size
        head_dim = self.config["hidden_size"] // self.config["num_attention_heads"]
        inv_freq = 1 / self.config.get("rope_theta", 100.0) ** mx.arange(0, 1, 4 / head_dim, dtype=mx.float32)

        coords_h = mx.arange(0.5, num_patches_h, dtype=mx.float32) / num_patches_h
        coords_w = mx.arange(0.5, num_patches_w, dtype=mx.float32) / num_patches_w
        patch_coords = mx.stack(mx.meshgrid(coords_h, coords_w, indexing="ij"), axis=-1).flatten(0, 1)
        patch_coords = 2.0 * patch_coords - 1.0

        angles = 2 * math.pi * patch_coords[:, :, None] * inv_freq[None, None, :]
        angles = angles.flatten(1, 2)
        angles = mx.tile(angles, (1, 2))

        cos = mx.cos(angles)
        sin = mx.sin(angles)

        dtype = pixel_values.dtype
        return cos.astype(dtype), sin.astype(dtype)

    def __call__(self, image: mx.array, image_size: int) -> mx.array:
        backbone = self.backbone
        weight = backbone.embeddings.patch_embeddings.weight
        image = image.astype(mx.float32)
        if tuple(image.shape[-2:]) != (image_size, image_size):
            image = interpolate(image, size=(image_size, image_size))
        image = self.normalize(image).astype(weight.dtype)
        # MLX: convolutions are channels-last.
        image = image.transpose(0, 2, 3, 1)
        tokens = backbone.embeddings(image)
        cos, sin = self.rope_embeddings(image)

        blocks = backbone.encoder.layer
        features = []
        for depth, block in enumerate(blocks, start=1):
            # MLX: the mlx-vlm layer takes its rotary tables as (sin, cos).
            tokens = block(tokens, (sin, cos))
            mx.eval(tokens)
            if depth in DINO_FEATURE_LAYERS:
                # MLX: under autocast `backbone.norm` returns float32, which is what the reference
                # concatenates.
                norm = backbone.norm
                features.append(
                    mx.fast.layer_norm(
                        tokens.astype(mx.float32), norm.weight.astype(mx.float32), norm.bias.astype(mx.float32), norm.eps
                    )
                )
        features = mx.concatenate(features, axis=-1)
        mx.eval(features)
        return features
