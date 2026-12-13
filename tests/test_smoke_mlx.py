"""Shape, dtype and determinism checks that need neither weights nor PyTorch."""

import mlx.core as mx
import numpy as np
import pytest

from direct3d.models.sparse_atten_mlx import calc_window_partition
from direct3d.models.sparse_dit_mlx import SparseDiT
from direct3d.pipeline_mlx import Generator
from direct3d.schedulers.x0_prediction_sampler_mlx import _linspace, sample_x0

CONFIG = dict(
    in_channels=1, hidden_size=64, context_dim=48, depth=4, num_heads=2, patch_size=2, decoder_hidden_size=4,
    num_decoder_blocks=2, window_size=4, shift_window=2, time_factor=1000.0, qk_norm=True, qkv_bias=False,
)


def sparse_coords(n, grid=8, seed=0):
    rng = np.random.default_rng(seed)
    points = np.unique(rng.integers(0, grid, size=(4 * n, 3)), axis=0)[:n]
    return mx.array(np.concatenate([np.zeros((len(points), 1), dtype=np.int64), points], axis=1).astype(np.int32))


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_denoiser_runs_in_the_weight_dtype(dtype):
    """The image tokens arrive in float32; nothing downstream may be promoted to float32."""
    model = SparseDiT(**CONFIG)
    model.set_dtype(dtype)
    coords = sparse_coords(60)
    x = mx.random.normal((len(coords), 8))
    cond = mx.random.normal((1, 7, 48))
    out = model(x, coords, [slice(0, len(coords))], mx.array([0.5]), cond)
    assert out.dtype == dtype
    assert out.shape == (len(coords), 8)
    assert float(mx.abs(out).max()) <= 1.0


def test_window_partition_is_a_permutation():
    coords = sparse_coords(200, grid=16)
    for shift in (0, 2):
        fwd, bwd, seq_lens = calc_window_partition(coords, 4, shift)
        assert sum(seq_lens) == len(coords)
        assert np.array_equal(np.array(fwd)[np.array(bwd)], np.arange(len(coords)))


def test_sampler_is_deterministic_and_keeps_the_dtype():
    model = SparseDiT(**CONFIG)
    model.set_dtype(mx.bfloat16)
    coords = sparse_coords(40)
    cond = mx.random.normal((1, 5, 48))
    options = dict(patch_size=2, steps=3, guidance_scale=4.0, cfg_interval=(0.1, 0.9))
    a = sample_x0(model, coords, cond, Generator().manual_seed(7), **options)
    b = sample_x0(model, coords, cond, Generator().manual_seed(7), **options)
    c = sample_x0(model, coords, cond, Generator().manual_seed(8), **options)
    assert a.dtype == mx.bfloat16
    assert mx.array_equal(a, b)
    assert not mx.array_equal(a, c)


def test_linspace_endpoints():
    values = _linspace(0.0, 1.0, 16)
    assert values[0] == 0.0 and values[-1] == 1.0 and all(type(v) is np.float32 for v in values)
