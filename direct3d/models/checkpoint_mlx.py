from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from .sparse_dit_mlx import SparseDiT


def _state_dict_keys(model):
    """Map the reference state_dict names to the MLX parameter paths."""
    # MLX: nn.Sequential keeps its modules under `.layers`; torch names them `seq.0`, `seq.1`.
    return {name.replace(".layers.", "."): name for name, _ in tree_flatten(model.parameters())}


class BlockStreamer:
    """MLX: low-RAM mode, no counterpart in the reference. Keeps the weights of one block in memory.

    `mx.load` maps a checkpoint lazily: a tensor is read when a forward pass first needs it, and then
    stays in memory. `release` gives a block new lazy arrays once its output is evaluated, so its
    weights are freed and read again from the disk at the next forward. The arithmetic is unchanged.
    """

    def __init__(self, blocks, read):
        self.blocks = blocks
        # `read()` maps the checkpoint again: {block index: [(parameter path in the block, array)]}.
        self.read = read
        self._pending = {}

    def release(self, index):
        if index not in self._pending:
            self._pending = self.read()
        self.blocks[index].update(tree_unflatten(self._pending.pop(index)))


def load_denoiser(path, config, dtype, *, allow_wrapped=False, low_ram=False):
    """MLX: `low_ram` streams the transformer blocks from the disk, see BlockStreamer."""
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
    if low_ram:

        def read():
            tensors = mx.load(str(path))
            blocks = {index: [] for index in range(len(model.blocks))}
            for key, name in keys.items():
                head, _, tail = name.partition(".")
                if head == "blocks":
                    index, _, inner = tail.partition(".")
                    blocks[int(index)].append((inner, tensors[prefix + key].astype(dtype)))
            return blocks

        model._streamer = BlockStreamer(model.blocks, read)
        mx.eval({name: value for name, value in model.parameters().items() if name != "blocks"})
    else:
        mx.eval(model.parameters())
    return model
