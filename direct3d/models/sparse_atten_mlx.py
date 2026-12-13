import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

# MLX: flash_attn has no MLX counterpart. The three flash_attn entry points used by the
# reference are computed with mx.fast.scaled_dot_product_attention, one sequence at a
# time, by blocks of query rows. Rows of an attention are independent, so the result is
# the same; the blocks bound the size of the score matrix held in unified memory.
ATTENTION_BLOCK_ELEMENTS = 2**28


def _scaled_dot_product_attention(q, k, v):
    """Attention of q [n, H, D] over k, v [m, H, D] with flash_attn's default scale."""
    num_heads, head_dim = q.shape[1], q.shape[2]
    scale = 1.0 / math.sqrt(head_dim)
    q = q.transpose(1, 0, 2)[None]
    k = k.transpose(1, 0, 2)[None]
    v = v.transpose(1, 0, 2)[None]
    rows = max(1, ATTENTION_BLOCK_ELEMENTS // (num_heads * k.shape[2]))
    if q.shape[2] <= rows:
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
    else:
        blocks = []
        for start in range(0, q.shape[2], rows):
            block = mx.fast.scaled_dot_product_attention(q[:, :, start : start + rows], k, v, scale=scale)
            # MLX: evaluate block by block so the score matrices are not all alive at once.
            mx.eval(block)
            blocks.append(block)
        out = mx.concatenate(blocks, axis=2)
    return out[0].transpose(1, 0, 2)


def sparse_scaled_dot_product_attention(q, kv, layout, layout_kv=None):
    q_seqlen = [layout[i].stop - layout[i].start for i in range(len(layout))]
    cu_seqlens_q = np.concatenate([[0], np.cumsum(q_seqlen)]).tolist()
    if layout_kv is None:
        kv_seqlen = [kv.shape[1]] * kv.shape[0]
        kv = kv.flatten(0, 1)
    else:
        kv_seqlen = [part.stop - part.start for part in layout_kv]
    cu_seqlens_kv = np.concatenate([[0], np.cumsum(kv_seqlen)]).tolist()
    # MLX: flash_attn.flash_attn_varlen_kvpacked_func, one sequence at a time.
    out = []
    for i in range(len(q_seqlen)):
        q_i = q[cu_seqlens_q[i] : cu_seqlens_q[i + 1]]
        kv_i = kv[cu_seqlens_kv[i] : cu_seqlens_kv[i + 1]]
        out.append(_scaled_dot_product_attention(q_i, kv_i[:, 0], kv_i[:, 1]))
    out = mx.concatenate(out, axis=0) if len(out) > 1 else out[0]
    return out.reshape(q.shape[0], -1)


def calc_window_partition(
    coords: mx.array, window_size: int | tuple[int, ...], shift_window: int | tuple[int, ...] = 0
) -> tuple[mx.array, mx.array, list[int]]:
    """Sort sparse tokens into shifted spatial windows and record the inverse permutation."""
    # MLX: index bookkeeping runs in numpy (no bincount in MLX); the permutations are returned as MLX arrays.
    coords = np.array(coords)
    DIM = coords.shape[1] - 1
    shift_window = (shift_window,) * DIM if isinstance(shift_window, int) else shift_window
    window_size = (window_size,) * DIM if isinstance(window_size, int) else window_size
    shifted_coords = coords.copy()
    shifted_coords[:, 1:] += np.array(shift_window, dtype=np.int32)[None]

    MAX_COORDS = shifted_coords[:, 1:].max(axis=0).tolist()
    NUM_WINDOWS = [math.ceil((mc + 1) / ws) for mc, ws in zip(MAX_COORDS, window_size)]
    OFFSET = np.cumprod(np.array([1] + NUM_WINDOWS[::-1])).tolist()[::-1]

    shifted_coords[:, 1:] //= np.array(window_size, dtype=np.int32)[None]
    shifted_indices = (shifted_coords * np.array(OFFSET, dtype=np.int32)[None]).sum(axis=1)
    # MLX: torch.argsort is not stable; the order of the tokens inside a window does not change the attention.
    fwd_indices = np.argsort(shifted_indices, kind="stable")
    bwd_indices = np.empty_like(fwd_indices)
    bwd_indices[fwd_indices] = np.arange(fwd_indices.shape[0])
    seq_lens = np.bincount(shifted_indices)
    mask = seq_lens != 0
    seq_lens = seq_lens[mask].tolist()
    return mx.array(fwd_indices.astype(np.int32)), mx.array(bwd_indices.astype(np.int32)), seq_lens


def sparse_windowed_scaled_dot_product_self_attention(qkv, window_size, partition):
    fwd_indices, bwd_indices, seq_lens = partition
    H = qkv.shape[2]
    C = qkv.shape[3]
    qkv_feats = qkv[fwd_indices]  # [M, 3, H, C]

    if all(seq_len == window_size for seq_len in seq_lens):
        B = len(seq_lens)
        N = window_size
        qkv_feats = qkv_feats.reshape(B, N, 3, H, C)
        # MLX: flash_attn.flash_attn_qkvpacked_func
        q, k, v = (qkv_feats[:, :, i].transpose(0, 2, 1, 3) for i in range(3))
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(C))
        out = out.transpose(0, 2, 1, 3)  # [B, N, H, C]
        out = out.reshape(B * N, H, C)  # [M, H, C]
    else:
        cu_seqlens = np.concatenate([[0], np.cumsum(seq_lens)]).tolist()
        # MLX: flash_attn.flash_attn_varlen_qkvpacked_func, one window at a time.
        out = []
        for i in range(len(seq_lens)):
            window = qkv_feats[cu_seqlens[i] : cu_seqlens[i + 1]]
            out.append(_scaled_dot_product_attention(window[:, 0], window[:, 1], window[:, 2]))
        out = mx.concatenate(out, axis=0) if len(out) > 1 else out[0]  # [M, H, C]

    out = out[bwd_indices]  # [T, H, C]

    return out


class SparseRotaryPositionEmbedder(nn.Module):
    def __init__(self, head_dim: int, dim: int = 3, rope_freq: tuple[float, float] = (1.0, 10000.0)):
        super().__init__()
        assert head_dim % 2 == 0, "Head dim must be divisible by 2"
        self.head_dim = head_dim
        self.dim = dim
        self.rope_freq = rope_freq
        self.freq_dim = head_dim // 2 // dim
        # MLX: kept as a numpy array so that it is not registered as a parameter.
        self.freqs = np.arange(self.freq_dim, dtype=np.float32) / self.freq_dim
        self.freqs = (rope_freq[0] / (rope_freq[1] ** (self.freqs))).astype(np.float32)

    def _get_phases(self, indices: mx.array) -> tuple[mx.array, mx.array]:
        freqs = mx.array(self.freqs)
        phases = mx.outer(indices.astype(mx.float32), freqs)
        # MLX: torch.polar(1, phases) is carried as its (real, imaginary) parts.
        phases = (mx.cos(phases), mx.sin(phases))
        return phases

    def _rotary_embedding(self, x: mx.array, phases: tuple[mx.array, mx.array]) -> mx.array:
        x_complex = x.astype(mx.float32).reshape(*x.shape[:-1], -1, 2)
        x_real, x_imag = x_complex[..., 0], x_complex[..., 1]
        real, imag = mx.expand_dims(phases[0], -2), mx.expand_dims(phases[1], -2)
        x_rotated = mx.stack([x_real * real - x_imag * imag, x_real * imag + x_imag * real], axis=-1)
        x_embed = x_rotated.reshape(*x_rotated.shape[:-2], -1).astype(x.dtype)
        return x_embed

    def __call__(self, q: mx.array, k: mx.array, indices: mx.array) -> tuple[mx.array, mx.array]:
        """
        Args:
            q (SparseTensor): [..., N, H, D] tensor of queries
            k (SparseTensor): [..., N, H, D] tensor of keys
        """

        real, imag = self._get_phases(indices.reshape(-1))
        phases = (real.reshape(*indices.shape[:-1], -1), imag.reshape(*indices.shape[:-1], -1))
        if phases[0].shape[-1] < self.head_dim // 2:
            padn = self.head_dim // 2 - phases[0].shape[-1]
            phases = (
                mx.concatenate([phases[0], mx.ones((*phases[0].shape[:-1], padn))], axis=-1),
                mx.concatenate([phases[1], mx.zeros((*phases[1].shape[:-1], padn))], axis=-1),
            )

        q_embed = self._rotary_embedding(q, phases)
        k_embed = self._rotary_embedding(k, phases)
        return q_embed, k_embed


class CrossAttention(nn.Module):
    def __init__(
        self,
        qdim,
        kdim,
        num_heads,
        qkv_bias=True,
        qk_norm=False,
        norm_layer=nn.LayerNorm,
    ):
        # MLX: norm_layer takes the reference's (dim, elementwise_affine=, eps=) signature;
        # SparseDiT always passes the classes of sparse_dit_mlx.
        super().__init__()
        self.qdim = qdim
        self.kdim = kdim
        self.num_heads = num_heads
        assert self.qdim % num_heads == 0, "self.qdim must be divisible by num_heads"
        self.head_dim = self.qdim // num_heads
        assert self.head_dim % 8 == 0 and self.head_dim <= 128, (
            "Only support head_dim <= 128 and divisible by 8"
        )

        self.to_q = nn.Linear(qdim, qdim, bias=qkv_bias)
        self.to_k = nn.Linear(kdim, qdim, bias=qkv_bias)
        self.to_v = nn.Linear(kdim, qdim, bias=qkv_bias)

        self.q_norm = (
            norm_layer(self.head_dim, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
        )
        self.k_norm = (
            norm_layer(self.head_dim, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
        )
        self.out_proj = nn.Linear(qdim, qdim, bias=True)

    def __call__(self, x, y, layout, layout_y=None):
        q = self.to_q(x)
        q = q.reshape(q.shape[0], self.num_heads, self.head_dim)  # [b, s1, h, d]

        k = self.to_k(y)
        k = k.reshape(*k.shape[:-1], self.num_heads, self.head_dim)
        v = self.to_v(y)
        v = v.reshape(*v.shape[:-1], self.num_heads, self.head_dim)
        q = self.q_norm(q)
        k = self.k_norm(k)

        kv = mx.stack([k, v], axis=-3)
        context = sparse_scaled_dot_product_attention(q, kv, layout, layout_y)

        context = context.reshape(x.shape[0], -1)
        out = self.out_proj(context)

        return out


class Attention(nn.Module):
    """Self-attention over regular and shifted windows, using half the heads for each."""

    def __init__(
        self,
        dim,
        num_heads,
        qkv_bias=True,
        qk_norm=False,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        assert self.dim % num_heads == 0, "dim should be divisible by num_heads"
        self.head_dim = self.dim // num_heads
        # This assertion is aligned with flash attention
        assert self.head_dim % 8 == 0 and self.head_dim <= 128, (
            "Only support head_dim <= 128 and divisible by 8"
        )

        self.to_q = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_k = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_v = nn.Linear(dim, dim, bias=qkv_bias)
        self.q_norm = (
            norm_layer(self.head_dim, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
        )
        self.k_norm = (
            norm_layer(self.head_dim, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
        )
        self.out_proj = nn.Linear(dim, dim)
        self.rope = SparseRotaryPositionEmbedder(head_dim=self.head_dim, dim=3)
        assert num_heads % 2 == 0, "Split-window attention requires an even number of heads"

    def __call__(self, x, index, window_size, window_cache):
        N = len(x)

        q = self.to_q(x)
        k = self.to_k(x)
        v = self.to_v(x)

        qkv = mx.concatenate((q, k, v), axis=-1)

        qkv = qkv.reshape(N, 3, self.num_heads, -1)

        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        q, k = self.rope(q, k, index[..., 1:])

        q = self.q_norm(q)
        k = self.k_norm(k)

        qkv = mx.stack([q, k, v], axis=1)

        half_heads = self.num_heads // 2
        cache0, cache1 = window_cache
        x0 = sparse_windowed_scaled_dot_product_self_attention(
            qkv[:, :, :half_heads],
            window_size,
            cache0,
        )
        x1 = sparse_windowed_scaled_dot_product_self_attention(
            qkv[:, :, half_heads:],
            window_size,
            cache1,
        )
        x = mx.concatenate([x0, x1], axis=1)
        x = x.reshape(x.shape[0], -1)
        x = self.out_proj(x)
        return x


class MLP(nn.Module):
    def __init__(self, *, width: int):
        super().__init__()
        self.width = width
        self.fc1 = nn.Linear(width, width * 4)
        self.fc2 = nn.Linear(width * 4, width)
        self.gelu = nn.GELU()

    def __call__(self, x):
        return self.fc2(self.gelu(self.fc1(x)))
