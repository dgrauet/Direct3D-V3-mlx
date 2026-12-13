import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten
from PIL import Image, ImageOps


class BackgroundRemover:
    """Foreground segmentation used for every reference image."""

    def __init__(self, local_files_only=False):
        # MLX: BiRefNet is the community port shipped in mlx-vlm. It reads the original
        # checkpoint of "ZhengPeng7/BiRefNet", the model the reference loads with
        # AutoModelForImageSegmentation(trust_remote_code=True).
        from huggingface_hub import hf_hub_download
        from mlx_vlm.models.idol.birefnet import BiRefNet

        path = hf_hub_download("ZhengPeng7/BiRefNet", "model.safetensors", local_files_only=local_files_only)
        self.model = BiRefNet()
        weights = self.model.sanitize(mx.load(path))
        # The checkpoint also holds the training-only supervision heads, which inference never runs.
        names = {name for name, _ in tree_flatten(self.model.parameters())}
        if names - weights.keys():
            raise ValueError(f"BiRefNet checkpoint misses {sorted(names - weights.keys())[:5]}")
        self.model.load_weights([(name, weights[name]) for name in names])
        self.model.eval()
        mx.eval(self.model.parameters())

    def transform(self, rgb):
        # torchvision Resize((1024, 1024)), ToTensor and Normalize on a PIL image.
        pixels = np.asarray(rgb.resize((1024, 1024), Image.BILINEAR), dtype=np.uint8).astype(np.float32) / 255
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        return mx.array((pixels - mean) / std)

    def __call__(self, image):
        if isinstance(image, Image.Image):
            rgb = image.convert("RGB")
        else:
            with Image.open(image) as source:
                rgb = source.convert("RGB")
        # MLX: channels-last batch.
        batch = self.transform(rgb)[None]
        # MLX: the reference runs this pass under torch.autocast(float16), a per-op mix of
        # float16 and float32 that MLX cannot reproduce; the model runs in float32 here.
        # The mlx-vlm model applies the final sigmoid itself.
        alpha = np.array(self.model(batch)[0, :, :, 0].astype(mx.float32))
        mx.clear_cache()
        # torchvision ToPILImage: mul(255).byte()
        mask = Image.fromarray((alpha * np.float32(255)).astype(np.uint8)).resize(rgb.size)
        rgb.putalpha(mask)
        return rgb


def prepare_image(image):
    """Composite an RGBA cutout into the tensor expected by the image encoder."""
    if not isinstance(image, Image.Image):
        with Image.open(image) as source:
            image = source.copy()
    if image.mode != "RGBA":
        raise ValueError("A background-removed image must be RGBA.")
    rgba = np.asarray(image)
    foreground = rgba[:, :, 3] > 0
    if foreground.mean() >= 0.001:
        rows, cols = np.where(foreground)
        rgba = rgba[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
    alpha = rgba[:, :, 3:] / 255.0
    rgb = (127 * (1 - alpha) + rgba[:, :, :3] * alpha).astype(np.uint8)
    # Preserve the channel order used after foreground compositing in the reference.
    image = Image.fromarray(rgb[:, :, ::-1])
    width, height = image.size
    side = max(width, height)
    left, top = (side - width) // 2, (side - height) // 2
    # MLX: torchvision's Pad, Resize and ToTensor on a PIL image, written with PIL and numpy.
    image = ImageOps.expand(image, border=(left, top, side - width - left, side - height - top), fill=(255, 255, 255))
    image = image.resize((1536, 1536), Image.BILINEAR)
    pixels = np.asarray(image, dtype=np.uint8).transpose(2, 0, 1).astype(np.float32) / 255
    return mx.array(pixels)[None]
