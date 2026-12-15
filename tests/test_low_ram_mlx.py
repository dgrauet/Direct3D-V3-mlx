"""Low-RAM mode: the transformer blocks are streamed from the checkpoint and the output does not change."""

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from direct3d.models.checkpoint_mlx import _state_dict_keys, load_denoiser
from direct3d.models.sparse_dit_mlx import SparseDiT

CONFIG = dict(
    in_channels=1, hidden_size=64, context_dim=48, depth=4, num_heads=2, patch_size=2, decoder_hidden_size=4,
    num_decoder_blocks=2, window_size=4, shift_window=2, time_factor=1000.0, qk_norm=True, qkv_bias=False,
)


def checkpoint(tmp_path):
    """A random denoiser saved under the reference's tensor names, behind the prefix of an mlx-forge pack."""
    mx.random.seed(0)
    model = SparseDiT(**CONFIG)
    parameters = dict(tree_flatten(model.parameters()))
    path = tmp_path / "shape_transformers_512.safetensors"
    mx.save_safetensors(
        str(path), {f"{path.stem}.{key}": parameters[name] for key, name in _state_dict_keys(model).items()}
    )
    return path


def forwards(model):
    rng = np.random.default_rng(0)
    points = np.unique(rng.integers(0, 8, size=(240, 3)), axis=0)[:60]
    coords = mx.array(np.concatenate([np.zeros((len(points), 1), dtype=np.int64), points], axis=1).astype(np.int32))
    x = mx.array(rng.standard_normal((len(points), 8)).astype(np.float32))
    cond = mx.array(rng.standard_normal((1, 7, 48)).astype(np.float32))
    return [
        np.array(model(x, coords, [slice(0, len(points))], mx.array([t]), cond).astype(mx.float32)) for t in (0.2, 0.7)
    ]


def test_streamed_blocks_give_the_same_output(tmp_path):
    path = checkpoint(tmp_path)
    expected = forwards(load_denoiser(path, CONFIG, mx.bfloat16))
    streamed = load_denoiser(path, CONFIG, mx.bfloat16, low_ram=True)
    for reference, output in zip(expected, forwards(streamed)):
        np.testing.assert_array_equal(output, reference)


def test_blocks_are_released_after_use(tmp_path):
    path = checkpoint(tmp_path)
    resident = load_denoiser(path, CONFIG, mx.bfloat16)
    streamed = load_denoiser(path, CONFIG, mx.bfloat16, low_ram=True)
    # The old arrays are kept alive, so that a new array cannot take the identity of a freed one.
    before = [dict(tree_flatten(block.parameters())) for block in streamed.blocks]
    forwards(streamed)
    for index, (block, old) in enumerate(zip(streamed.blocks, before)):
        parameters = dict(tree_flatten(block.parameters()))
        assert all(parameters[name] is not value for name, value in old.items())
        # The new arrays hold what the resident model holds, in the same dtype.
        for name, value in tree_flatten(resident.blocks[index].parameters()):
            assert parameters[name].dtype == value.dtype
            assert mx.array_equal(parameters[name], value)
