from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

from .sparse_dit_mlx import SparseDiT


def _state_dict_keys(model):
    """Map the reference state_dict names to the MLX parameter paths."""
    # MLX: nn.Sequential keeps its modules under `.layers`; torch names them `seq.0`, `seq.1`.
    return {name.replace(".layers.", "."): name for name, _ in tree_flatten(model.parameters())}


def load_denoiser(path, config, dtype, *, allow_wrapped=False):
    model = SparseDiT(**config)
    keys = _state_dict_keys(model)
    # MLX: mx.load maps the file lazily; the upstream FP32 checkpoint and the mlx-forge pack
    # share the same tensor names and Linear layout, so both load here.
    archive = mx.load(str(path))
    names = set(archive.keys())
    prefix = ""
    if names != keys.keys():
        # MLX: an mlx-forge pack prefixes every tensor with its component name (the file stem).
        prefixes = (f"{Path(path).stem}.",)
        prefixes += ("", "model.", "model.model.") if allow_wrapped else ()
        for candidate in prefixes:
            if all(candidate + key in names for key in keys):
                prefix = candidate
                break
        else:
            raise ValueError(f"Checkpoint {path} does not match the configured SparseDiT parameters.")
    tensors = [(name, archive[prefix + key].astype(dtype)) for key, name in keys.items()]
    model.load_weights(tensors, strict=True)
    model.eval()
    mx.eval(model.parameters())
    return model
