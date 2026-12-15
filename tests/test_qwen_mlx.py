"""Block streaming of the Qwen-Image transformer (`direct3d/utils/qwen_mlx.py`).

Runs on a small random transformer saved in mflux's layout; skipped without mflux.
"""

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from mlx.utils import tree_flatten

pytest.importorskip("mflux")

from mflux.models.qwen21.model.qwen21_transformer.qwen21_layout import QwenImage21Layout  # noqa: E402
from mflux.models.qwen21.model.qwen21_transformer.qwen_image21_transformer import QwenImage21Transformer  # noqa: E402

from direct3d.utils.qwen_mlx import MFLUX_VERSION, TransformerBlockStreamer  # noqa: E402

CONFIG = {
    "in_channels": 8,
    "out_channels": 8,
    "num_layers": 3,
    "attention_head_dim": 16,
    "num_attention_heads": 2,
    "context_in_dim": 12,
    "mlp_ratio": 3,
    "axes_dims_rope": (4, 6, 6),
}


def build(tmp_path):
    """A transformer with evaluated weights, and a second one reading the same weights lazily."""
    mx.random.seed(0)
    resident = QwenImage21Transformer(CONFIG)
    mx.eval(resident.parameters())
    (tmp_path / "transformer").mkdir()
    mx.save_safetensors(
        str(tmp_path / "transformer" / "0.safetensors"),
        dict(tree_flatten(resident.parameters())),
        metadata={"mflux_version": MFLUX_VERSION, "quantization_level": "None"},
    )
    streamed = QwenImage21Transformer(CONFIG)
    streamed.load_weights(str(tmp_path / "transformer" / "0.safetensors"))
    return resident, streamed


def inputs():
    rng = np.random.default_rng(0)
    # Two text tokens, one 4x4 reference image (four slots of four tokens), two text tokens.
    slots = mx.array([False, False, True, True, True, True, False, False])
    layout = QwenImage21Layout.create(slots, [(1, 4, 4), (1, 4, 4)], CONFIG["axes_dims_rope"])
    hidden_states = mx.array(rng.standard_normal((1, 32, 8)).astype(np.float32))
    encoder_hidden_states = mx.array(rng.standard_normal((1, 8, 12)).astype(np.float32))
    return hidden_states, encoder_hidden_states, layout


def denoise(transformer):
    """The pass that fills the key/value cache, then a pass that reads it."""
    hidden_states, encoder_hidden_states, layout = inputs()
    cache = []
    outputs = []
    with transformer.inference_projections():
        for sigma in (1.0, 0.5):
            outputs.append(transformer(hidden_states, encoder_hidden_states, mx.array([sigma]), layout, cache))
            mx.eval(outputs[-1])
    return outputs


def test_streamed_blocks_give_the_same_output(tmp_path):
    resident, streamed = build(tmp_path)
    expected = denoise(resident)
    TransformerBlockStreamer(streamed, tmp_path)
    for reference, output in zip(expected, denoise(streamed)):
        # use_packed_projections is off when streaming: one matmul for q, k, v becomes three.
        np.testing.assert_allclose(np.array(output), np.array(reference), rtol=0, atol=1e-5)


def test_blocks_are_released_after_use(tmp_path):
    _, streamed = build(tmp_path)
    TransformerBlockStreamer(streamed, tmp_path)
    # The old arrays are kept alive, so that a new array cannot take the identity of a freed one.
    before = [dict(tree_flatten(block.parameters())) for block in streamed.transformer_blocks]
    denoise(streamed)
    for block, old in zip(streamed.transformer_blocks, before):
        parameters = dict(tree_flatten(block.parameters()))
        assert all(parameters[name] is not value for name, value in old.items())
    # The new arrays read the same checkpoint.
    stored = mx.load(str(tmp_path / "transformer" / "0.safetensors"))
    for index, block in enumerate(streamed.transformer_blocks):
        for name, value in tree_flatten(block.parameters()):
            assert mx.array_equal(value, stored[f"transformer_blocks.{index}.{name}"])


def test_checkpoint_not_stored_as_it_runs_is_refused(tmp_path):
    _, streamed = build(tmp_path)
    nn.quantize(streamed, group_size=32, bits=8, class_predicate=lambda path, module: path.endswith("attn.to_q"))
    with pytest.raises(ValueError, match="stored as it runs"):
        TransformerBlockStreamer(streamed, tmp_path)
