import json
import math
from os import PathLike, environ
from pathlib import Path

import mlx.core as mx
import numpy as np
import trimesh
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from PIL import Image

from .schedulers.x0_prediction_sampler_mlx import sample_x0
from .utils.image_mlx import BackgroundRemover, prepare_image
from .utils.mesh_mlx import export_mesh, load_coarse

RESOLUTIONS = (512, 1024, 1536)
# MLX: the converted weights (mlx-forge pack). The upstream repository layout
# ("wushuang98/Direct3D-V3-1.1", FP32 safetensors) loads as well.
DEFAULT_MODEL_ID = "dgrauet/direct3d-v3-1.1-mlx"
DEFAULT_MAX_TOKENS = 180_000
DEFAULT_TARGET_FACES = 4_000_000
# MLX: bound on the allocator's buffer cache. The windows of the sparse attention have many
# different sizes, so freed buffers are rarely reused. Measured at 512 (6 steps): process
# footprint 15.6 GB -> 14.3 GB, same time per step.
CACHE_LIMIT = 2 * 2**30


def _stage_overrides(value):
    if value is None:
        return {}
    if isinstance(value, dict):
        if any(stage not in RESOLUTIONS for stage in value):
            raise ValueError(f"Sampling overrides must use resolution keys from {RESOLUTIONS}.")
        return value
    return dict.fromkeys(RESOLUTIONS, value)


class Generator:
    """MLX: stands for `torch.Generator`; the draws are not those of torch for the same seed."""

    def manual_seed(self, seed):
        self.key = mx.random.key(seed)
        return self

    def randn(self, shape, dtype):
        self.key, key = mx.random.split(self.key)
        # Drawn in float32 and rounded, so that a seed gives the same noise in every dtype.
        return mx.random.normal(shape, dtype=mx.float32, key=key).astype(dtype)


class Direct3DV3Pipeline:
    """Generate a mesh from a reference image and aligned coarse geometry."""

    def __init__(
        self, repo, *, image_encoder, torch_dtype, revision, local_files_only, stages=RESOLUTIONS, checkpoint=None,
        low_ram=False,
    ):
        from .models.image_encoder_mlx import DINOv3FeatureExtractor

        local = Path(repo).expanduser()
        self.repo = local if local.is_dir() else str(repo)
        self._stages = stages
        # MLX: no counterpart in the reference. Streams the transformer blocks of every stage from the
        # disk and drops the background remover once it has run. The arithmetic is unchanged.
        self.low_ram = low_ram
        self.device = None
        self.revision = revision
        self.local_files_only = local_files_only
        try:
            config = self._read_config("config.json")
        except (FileNotFoundError, EntryNotFoundError):
            # Earlier releases load model_index.json directly.
            config = {}
        # MLX: an mlx-forge pack stores each stage as `<folder>.safetensors` + `<folder>_config.json`
        # at the root, and its generated config.json lists them under "stages".
        self._pack = "stages" in config
        index = self._read_config(config.get("model_index", "model_index.json"))
        if torch_dtype is None:
            dtype_name = index.get("inference_dtype", "float16")
            dtypes = {"float16": mx.float16, "bfloat16": mx.bfloat16}
            if dtype_name not in dtypes:
                raise ValueError(f"Unsupported inference_dtype in the model index: {dtype_name!r}")
            torch_dtype = dtypes[dtype_name]
        if torch_dtype not in (mx.float16, mx.bfloat16):
            raise ValueError("torch_dtype must be mx.float16 or mx.bfloat16.")
        self.dtype = torch_dtype
        encoder_options = (
            self._image_encoder_options(index)
            if image_encoder is None
            else {"model_name_or_path": image_encoder}
        )
        self._denoisers = {
            stage: self._load_stage(stage, index[f"shape_transformers_{stage}"], checkpoint) for stage in stages
        }
        self._encoder = DINOv3FeatureExtractor(
            **encoder_options, dtype=self.dtype, local_files_only=self.local_files_only
        )
        self._remover = None

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path=DEFAULT_MODEL_ID,
        *,
        image_encoder=None,
        torch_dtype=None,
        revision=None,
        local_files_only=False,
        low_ram=False,
    ):
        """Load from a Hugging Face model ID or a directory with per-stage safetensors."""
        # MLX: DIRECT3D_MLX_WEIGHTS_DIR points the default model at a local directory.
        if pretrained_model_name_or_path == DEFAULT_MODEL_ID:
            pretrained_model_name_or_path = environ.get("DIRECT3D_MLX_WEIGHTS_DIR") or DEFAULT_MODEL_ID
        return cls(
            pretrained_model_name_or_path,
            image_encoder=image_encoder,
            torch_dtype=torch_dtype,
            revision=revision,
            local_files_only=local_files_only,
            low_ram=low_ram,
        )

    @classmethod
    def from_single_file(
        cls,
        checkpoint,
        *,
        resolution,
        config_repo=None,
        image_encoder=None,
        torch_dtype=None,
        revision=None,
        local_files_only=False,
        low_ram=False,
    ):
        """Load a standalone stage to generate geometry at its native resolution."""
        path = Path(checkpoint).expanduser()
        if not path.is_file():
            raise FileNotFoundError(path)
        if resolution not in RESOLUTIONS:
            raise ValueError("resolution must be 512, 1024 or 1536.")
        if config_repo is None:
            root = path.parent.parent
            if (root / "model_index.json").is_file():
                config_repo = root
            else:
                config_repo = environ.get("DIRECT3D_MODEL") or environ.get("DIRECT3D_MLX_WEIGHTS_DIR") or DEFAULT_MODEL_ID
        return cls(
            config_repo,
            image_encoder=image_encoder,
            torch_dtype=torch_dtype,
            revision=revision,
            local_files_only=local_files_only,
            stages=(resolution,),
            checkpoint=path,
            low_ram=low_ram,
        )

    def _model_file(self, filename):
        if isinstance(self.repo, Path):
            return self.repo / filename
        return Path(
            hf_hub_download(self.repo, filename, revision=self.revision, local_files_only=self.local_files_only)
        )

    def _read_config(self, filename):
        return json.loads(self._model_file(filename).read_text(encoding="utf-8"))

    def _image_encoder_options(self, index):
        if "image_encoder" in index:
            model = index["image_encoder"]
        else:
            # Older model indexes store the encoder in a separate config.
            model = self._read_config(index["image_encoder_config"])["image_encoder"]["model_name_or_path"]

        if model.startswith("./"):
            if isinstance(self.repo, Path):
                return {"model_name_or_path": self.repo / model}
            return {"model_name_or_path": self.repo, "subfolder": model[2:], "revision": self.revision}
        return {"model_name_or_path": model}

    def _load_stage(self, resolution, folder, checkpoint):
        from .models.checkpoint_mlx import load_denoiser

        config = self._read_config(f"{folder}_config.json" if self._pack else f"{folder}/config.json")
        if config["resolution"] != resolution:
            raise ValueError(f"Expected the {resolution} stage config in {folder}.")
        path = checkpoint or self._model_file(f"{folder}.safetensors" if self._pack else f"{folder}/model.safetensors")
        return config, load_denoiser(
            path, config["denoiser"], self.dtype, allow_wrapped=checkpoint is not None, low_ram=self.low_ram
        )

    def to(self, device):
        """MLX: unified memory, there is no device to move to. Kept for call compatibility."""
        self.device = device
        return self

    @property
    def sampling_defaults(self):
        return {
            stage: (config["sampling"]["steps"], config["sampling"]["guidance_scale"])
            for stage, (config, _) in self._denoisers.items()
        }

    def remove_background(self, image):
        """Return the full-size RGBA foreground used for image conditioning."""
        if self._remover is None:
            self._remover = BackgroundRemover(self.local_files_only)
        return self._remover(image)

    def __call__(
        self,
        image: Image.Image | str | PathLike,
        coarse_mesh: trimesh.Trimesh | str | PathLike | None = None,
        *,
        resolution: int = 1024,
        num_inference_steps: int | dict[int, int] | None = None,
        guidance_scale: float | dict[int, float] | None = None,
        clamp_range: tuple[float, float] | None = None,
        seed: int = 2026,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        mc_threshold: float | None = None,
        target_faces: int | None = DEFAULT_TARGET_FACES,
        background_removed: bool = False,
        on_sampling_step=None,
        generator=None,
    ) -> trimesh.Trimesh:
        """Generate a mesh. on_sampling_step(stage, completed, total) reports diffusion progress.

        MLX: `generator` (an object with `randn(shape, dtype)`) replaces the seeded draws; the
        parity scripts use it to inject the reference's noise.
        """
        if coarse_mesh is None:
            raise ValueError("Provide a coarse mesh aligned with the reference image.")
        if resolution not in self._stages:
            raise ValueError(f"Available output resolutions for this pipeline: {self._stages}.")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer.")
        steps = _stage_overrides(num_inference_steps)
        guidance = _stage_overrides(guidance_scale)
        if any(type(n) is not int or n < 1 for n in steps.values()):
            raise ValueError("num_inference_steps must specify a positive integer for each stage.")
        if any(type(g) not in (int, float) or not math.isfinite(g) or g < 0 for g in guidance.values()):
            raise ValueError("guidance_scale must specify a finite nonnegative number for each stage.")
        if target_faces is not None and (not isinstance(target_faces, int) or target_faces < 10000):
            raise ValueError("target_faces must be an integer of at least 10000.")
        mesh = load_coarse(coarse_mesh)
        foreground = image if background_removed else self.remove_background(image)
        if self.low_ram:
            # MLX: the background remover is loaded again for the next image.
            self._remover = None
            mx.clear_cache()
        pixels = prepare_image(foreground)
        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int32)
        if generator is None:
            generator = Generator().manual_seed(seed)
        for stage in self._stages:
            if stage > resolution:
                break
            sampling = self._denoisers[stage][0]["sampling"].copy()
            if stage in steps:
                sampling["steps"] = steps[stage]
            if stage in guidance:
                sampling["guidance_scale"] = guidance[stage]
            if clamp_range is not None:
                sampling["clamp_range"] = clamp_range
            if on_sampling_step is not None:
                on_sampling_step(stage, 0, sampling["steps"])
            vertices, faces = self._generate_stage(
                vertices, faces, pixels, stage, sampling, generator, mc_threshold, max_tokens, on_sampling_step
            )
        return export_mesh(vertices, faces, target_faces)

    def _generate_stage(self, vertices, faces, pixels, stage, sampling, generator, threshold, max_tokens, on_sampling_step):
        from .utils.sparse_mc_mlx import sparse_mc_infer
        from .utils.voxelization_mlx import mesh_patches

        config, denoiser = self._denoisers[stage]
        patch_size = config["denoiser"]["patch_size"]
        mx.set_cache_limit(CACHE_LIMIT)
        # MLX: the mesh lives in numpy between the stages (marching cubes runs on the CPU).
        coords = mesh_patches(mx.array(vertices), mx.array(faces), stage, patch_size, max_tokens)
        context = self._encoder(pixels, config["image_size"])
        sdf = sample_x0(
            denoiser, mx.array(coords.astype(np.int32)), context, generator, patch_size=patch_size, resolution=stage,
            on_sampling_step=on_sampling_step, **sampling
        )
        if threshold is None:
            threshold = config["mc_threshold"]
        sdf = np.array(sdf.astype(mx.float32))
        # MLX: release the buffers of the sampling loop before the CPU meshing.
        mx.clear_cache()
        return sparse_mc_infer(sdf, coords[:, 1:], stage, patch_size, mc_threshold=threshold)
