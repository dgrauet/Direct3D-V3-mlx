"""Qwen-Image-2.1-Turbo editing for the normal-map step, over the community MLX port in mflux.

MLX: the reference calls diffusers' QwenImage21Pipeline. This file has no upstream counterpart:
it wraps mflux's port of that pipeline (`QwenImage21Edit`) and adds block streaming, which keeps
one transformer block in memory at a time.
"""

import gc
from importlib import metadata
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

# MLX: the reference loads "Qwen/Qwen-Image-2.1-Turbo" in bfloat16 (30 GB). The default here is an
# 8-bit pack of the same checkpoint saved by mflux, pinned to the revision that was tested.
DEFAULT_QWEN_MODEL_ID = "OsaurusAI/Qwen-Image-2.1-Turbo-mflux-8bit"
DEFAULT_QWEN_REVISION = "b03f3e21956b3f492f59f16299ec901c237bbc4e"
# Block streaming reads the checkpoint with mflux's own loader, which is not a public interface.
MFLUX_VERSION = "0.24.0"
# Freed block weights go to the allocator's buffer cache; the next block reuses them from there.
CACHE_LIMIT = 2 * 2**30


def _import_mflux():
    try:
        installed = metadata.version("mflux")
    except metadata.PackageNotFoundError:
        installed = None
    if installed != MFLUX_VERSION:
        raise SystemExit(
            f"The Qwen-Image normal-map step requires mflux {MFLUX_VERSION} (found {installed}). Run "
            f"'pip install mflux=={MFLUX_VERSION}', or pass --no-enhance to use the original image."
        )
    from mflux.models.common.config import ModelConfig
    from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit

    return QwenImage21Edit, ModelConfig


def resolve_model(model):
    """Return the local directory of a Qwen-Image-2.1-Turbo checkpoint."""
    if Path(model).is_dir():
        return Path(model)
    from huggingface_hub import snapshot_download
    from mflux.models.qwen21.weights.qwen_image21_weight_definition import QwenImage21WeightDefinition

    return Path(
        snapshot_download(
            model,
            revision=DEFAULT_QWEN_REVISION if model == DEFAULT_QWEN_MODEL_ID else None,
            allow_patterns=QwenImage21WeightDefinition.get_download_patterns(),
        )
    )


class TransformerBlockStreamer:
    """Keep one transformer block of a `QwenImage21Transformer` in memory at a time.

    mflux leaves the parameters lazy: a block's weights are read from the checkpoint when its
    forward pass first needs them, and then stay in memory. Here each block is given new lazy
    arrays as soon as its output is evaluated, so its weights are released and read again from
    the disk at the next denoising step. The arithmetic is unchanged.
    """

    def __init__(self, transformer, root):
        from mflux.models.qwen21.weights.qwen_image21_weight_definition import QwenImage21WeightDefinition

        self.transformer = transformer
        self.root = Path(root)
        self.component = next(c for c in QwenImage21WeightDefinition.get_components() if c.name == "transformer")
        self._pending = {}
        # Packing the projections of a block concatenates and evaluates its weights up front.
        transformer.use_packed_projections = False
        self._check()
        for index, block in enumerate(transformer.transformer_blocks):
            block.forward_reference = self._streamed(index, block, block.forward_reference)

    def _lazy_weights(self):
        """Read the transformer checkpoint as mflux does, without evaluating it, split by block."""
        from mflux.models.common.weights.loading.weight_loader import WeightLoader
        from mflux.models.qwen21.qwen21_initializer import Qwen21Initializer

        weights = WeightLoader.load_single_local(self.component, self.root)
        supplied = dict(tree_flatten(weights.components[self.component.name]))
        supplied = Qwen21Initializer._widen_floats(supplied, self.component.precision)
        supplied = Qwen21Initializer._normalize_transformer_weights(supplied)
        blocks = {index: [] for index in range(len(self.transformer.transformer_blocks))}
        for key, value in supplied.items():
            head, _, tail = key.partition(".")
            if head == "transformer_blocks":
                index, _, name = tail.partition(".")
                blocks[int(index)].append((name, value))
        return blocks

    def _check(self):
        # The stored tensors must be the block's parameters as they run. That is not the case when
        # mflux quantizes a full-precision checkpoint while loading it, or after a LoRA is baked in.
        stored = self._lazy_weights()
        for index, block in enumerate(self.transformer.transformer_blocks):
            expected = {name: (value.shape, value.dtype) for name, value in tree_flatten(block.parameters())}
            found = {name: (value.shape, value.dtype) for name, value in stored[index]}
            if expected != found:
                differing = sorted(name for name in expected.keys() | found.keys() if expected.get(name) != found.get(name))
                raise ValueError(
                    f"Block streaming needs a checkpoint stored as it runs; transformer block {index} "
                    f"differs from {self.root} on {differing[:5]}."
                )

    def _release(self, index, block):
        if index not in self._pending:
            self._pending = self._lazy_weights()
        block.update(tree_unflatten(self._pending.pop(index)))

    def _streamed(self, index, block, forward_reference):
        def forward(*args, **kwargs):
            x, stored = forward_reference(*args, **kwargs)
            # The output and the cached keys and values must not keep the weights in their graph.
            mx.eval(x, *(stored or ()))
            self._release(index, block)
            return x, stored

        return forward


class TextEncoderRelease:
    """mflux callback: drop the text encoder once the prompt is encoded, before the denoising loop."""

    def __init__(self, model):
        self.model = model

    def call_before_loop(self, seed, prompt, latents, config, **kwargs):
        self.model.text_encoder = None
        gc.collect()
        mx.clear_cache()


class QwenImage21Editor:
    """Edit an image with Qwen-Image-2.1-Turbo at the settings of the reference's diffusers call.

    `low_ram` loads the model again for every image, drops the text encoder after the prompt is
    encoded and streams the transformer blocks from the disk. The image is the same; a step reads
    the transformer weights again instead of keeping them in memory.
    """

    def __init__(self, model=DEFAULT_QWEN_MODEL_ID, low_ram=False):
        self._edit_class, self._model_config = _import_mflux()
        self.root = resolve_model(model)
        self.low_ram = low_ram
        self._model = None if low_ram else self._load()

    def _load(self):
        model = self._edit_class(model_config=self._model_config.qwen_image_21_turbo(), model_path=str(self.root))
        if self.low_ram:
            mx.set_cache_limit(CACHE_LIMIT)
            TransformerBlockStreamer(model.transformer, self.root)
            model.callbacks.register(TextEncoderRelease(model))
        return model

    def __call__(self, image, prompt, width, height, seed):
        model = self._model or self._load()
        # Steps, sigmas and guidance are mflux's defaults for the Turbo checkpoint: the eight sigma
        # nodes of its scheduler config and no classifier-free guidance, as in the diffusers call.
        result = model.generate_image(seed=seed, prompt=prompt, image_paths=[image], width=width, height=height)
        image = result.image
        if self.low_ram:
            del model, result
            gc.collect()
            mx.clear_cache()
        return image
