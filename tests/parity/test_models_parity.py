"""SparseDiT, its blocks and the sampler against the reference classes (random weights, float32)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import mlx.core as mx  # noqa: E402
from _reference import import_reference  # noqa: E402

from direct3d.models.checkpoint_mlx import _state_dict_keys  # noqa: E402
from direct3d.models.sparse_dit_mlx import SparseDiT  # noqa: E402
from direct3d.schedulers.x0_prediction_sampler_mlx import _linspace, sample_x0  # noqa: E402

ref_dit = import_reference("models.sparse_dit")
ref_atten = import_reference("models.sparse_atten")
ref_sampler = import_reference("schedulers.x0_prediction_sampler")

BASE = dict(
    in_channels=1, context_dim=40, patch_size=2, decoder_hidden_size=4, num_decoder_blocks=2, window_size=4,
    shift_window=2, time_factor=1000.0, qk_norm=True, qkv_bias=False,
)
CONFIGS = {
    # head_dim 48: the rotary phases fill the head exactly, as in the released checkpoints (head_dim 96).
    "release-like": dict(BASE, hidden_size=96, depth=5, num_heads=2),
    # head_dim 32: 3 * (16 // 3) < 16, the rotary phases are padded.
    "padded-rope": dict(BASE, hidden_size=64, depth=4, num_heads=2),
    "qkv-bias-no-qk-norm": dict(BASE, hidden_size=96, depth=3, num_heads=2, qk_norm=False, qkv_bias=True),
    "camera-head": dict(BASE, hidden_size=96, depth=3, num_heads=2, cam_channels=6),
}


def build(config, seed=0, scale=0.2):
    torch.manual_seed(seed)
    reference = ref_dit.SparseDiT(**config).eval()
    with torch.no_grad():
        for parameter in reference.parameters():
            # Away from the default init so that norms, gates and biases all matter.
            parameter.copy_(torch.randn_like(parameter) * scale + (1.0 if parameter.ndim == 1 else 0.0))
    port = SparseDiT(**config)
    keys = _state_dict_keys(port)
    state = reference.state_dict()
    assert set(keys) == set(state), "the port's parameters are not the reference state_dict"
    port.load_weights([(keys[name], mx.array(value.numpy())) for name, value in state.items()], strict=True)
    port.eval()
    return reference, port


def inputs(config, n, grid=8, seed=0, context=9):
    rng = np.random.default_rng(seed)
    points = np.unique(rng.integers(0, grid, size=(4 * n, 3)), axis=0)[:n]
    coords = np.concatenate([np.zeros((len(points), 1), dtype=np.int64), points], axis=1).astype(np.int32)
    x = rng.standard_normal((len(coords), config["patch_size"] ** 3)).astype(np.float32)
    cond = rng.standard_normal((1, context, config["context_dim"])).astype(np.float32)
    return coords, x, cond


@pytest.mark.parametrize("name", CONFIGS)
def test_sparse_dit(name):
    config = CONFIGS[name]
    # Without the query/key norm the logits of random weights saturate the softmax, where a
    # rounding difference flips the winner; smaller weights keep that case well conditioned.
    reference, port = build(config, scale=0.2 if config["qk_norm"] else 0.03)
    coords, x, cond = inputs(config, 150)
    layout = [slice(0, len(coords))]
    camera = bool(config.get("cam_channels"))
    with torch.inference_mode():
        expected = reference(
            torch.from_numpy(x), torch.from_numpy(coords), layout, torch.tensor([0.35]), torch.from_numpy(cond),
            return_camera=camera,
        )
    actual = port(mx.array(x), mx.array(coords), layout, mx.array([0.35]), mx.array(cond), return_camera=camera)
    if not camera:
        expected, actual = (expected,), (actual,)
    for e, a in zip(expected, actual):
        e = e.numpy()
        assert np.abs(e).max() > 0.05
        assert np.abs(e - np.array(a)).max() < 1e-4


def test_equal_length_windows_branch():
    """Every window holds exactly `window_size` tokens: flash_attn_qkvpacked_func's branch."""
    config = CONFIGS["release-like"]
    reference, port = build(config)
    # Unshifted, x splits the tokens into two windows of 4; shifted by 2, y does.
    points = np.array([(x, y, 0) for x in (2, 3, 4, 5) for y in (0, 2)])
    coords = np.concatenate([np.zeros((len(points), 1), dtype=np.int64), points], axis=1).astype(np.int32)
    for shift in (0, 2):
        assert set(ref_atten.calc_window_partition(torch.from_numpy(coords), 4, shift)[2]) == {4}
    rng = np.random.default_rng(1)
    x = rng.standard_normal((len(coords), 8)).astype(np.float32)
    cond = rng.standard_normal((1, 5, config["context_dim"])).astype(np.float32)
    layout = [slice(0, len(coords))]
    with torch.inference_mode():
        expected = reference(torch.from_numpy(x), torch.from_numpy(coords), layout, torch.tensor([0.7]), torch.from_numpy(cond)).numpy()
    actual = np.array(port(mx.array(x), mx.array(coords), layout, mx.array([0.7]), mx.array(cond)))
    assert np.abs(expected - actual).max() < 1e-4


def test_query_blocks_match_single_call(monkeypatch):
    """Attention computed by blocks of query rows equals the single call."""
    import direct3d.models.sparse_atten_mlx as atten

    q, k, v = (mx.random.normal((n, 2, 16)) for n in (50, 30, 30))
    single = atten._scaled_dot_product_attention(q, k, v)
    monkeypatch.setattr(atten, "ATTENTION_BLOCK_ELEMENTS", 2 * 30 * 7)
    blocks = atten._scaled_dot_product_attention(q, k, v)
    assert float(mx.abs(single - blocks).max()) < 1e-6


@pytest.mark.parametrize("points", range(2, 60))
def test_linspace_is_torch_linspace(points):
    assert np.array_equal(torch.linspace(0.0, 1.0, points).numpy(), np.array(_linspace(0.0, 1.0, points)))


@pytest.mark.parametrize(
    "steps, guidance_scale, cfg_interval",
    [(4, 4.0, (0.1, 0.9)), (10, 4.0, (0.1, 0.9)), (5, 3.0, (0.0, 0.5)), (3, 1.0, (0.1, 0.9))],
)
def test_sample_x0(steps, guidance_scale, cfg_interval, monkeypatch):
    """Whole sampling loop with the same injected noise. 10 steps put t on both interval bounds."""
    config = CONFIGS["release-like"]
    reference, port = build(config)
    coords, _, cond = inputs(config, 80)
    rng = np.random.default_rng(3)
    noise = [rng.standard_normal((len(coords), 8)).astype(np.float32) for _ in range(steps + 1)]

    queue = list(noise)
    monkeypatch.setattr(torch, "randn", lambda shape, *, dtype, device, generator: torch.from_numpy(queue.pop(0)).to(dtype))
    options = dict(patch_size=2, steps=steps, guidance_scale=guidance_scale, cfg_interval=cfg_interval)
    expected = ref_sampler.sample_x0(reference, torch.from_numpy(coords), torch.from_numpy(cond), None, **options).numpy()

    class Injected:
        queue = list(noise)

        def randn(self, shape, dtype):
            return mx.array(self.queue.pop(0)).astype(dtype)

    actual = np.array(sample_x0(port, mx.array(coords), mx.array(cond), Injected(), **options))
    assert np.abs(expected).max() > 0.05
    assert np.abs(expected - actual).max() < 2e-4
