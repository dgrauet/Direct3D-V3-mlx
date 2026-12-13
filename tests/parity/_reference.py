"""Run the unmodified PyTorch reference on the CPU.

Upstream files are never edited. This module registers what the reference needs at import
time: a stand-in for flash_attn (a CUDA-only extension) built on torch's own
scaled_dot_product_attention, and nothing else. The reference classes then run as they are,
in float32 on the CPU.
"""

import importlib.machinery
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


BLOCK_BYTES = 2**31


def _attention(q, k, v):
    """q [n, H, D], k and v [m, H, D] -> [n, H, D], flash_attn's default 1/sqrt(D) scale.

    torch materializes the score matrix on the CPU; rows of an attention are independent, so
    large windows are computed by blocks of query rows.
    """
    q, k, v = q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None]
    rows = max(1, BLOCK_BYTES // (q.shape[1] * k.shape[2] * q.element_size()))
    out = torch.cat(
        [F.scaled_dot_product_attention(q[:, :, start : start + rows], k, v) for start in range(0, q.shape[2], rows)],
        dim=2,
    )
    return out[0].transpose(0, 1)


def flash_attn_varlen_kvpacked_func(q, kv, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv):
    out = []
    for i in range(len(cu_seqlens_q) - 1):
        q_i = q[cu_seqlens_q[i] : cu_seqlens_q[i + 1]]
        kv_i = kv[cu_seqlens_kv[i] : cu_seqlens_kv[i + 1]]
        out.append(_attention(q_i, kv_i[:, 0], kv_i[:, 1]))
    return torch.cat(out)


def flash_attn_qkvpacked_func(qkv):
    q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2)


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen):
    out = []
    for i in range(len(cu_seqlens) - 1):
        part = qkv[cu_seqlens[i] : cu_seqlens[i + 1]]
        out.append(_attention(part[:, 0], part[:, 1], part[:, 2]))
    return torch.cat(out)


def install_flash_attn():
    if "flash_attn" in sys.modules:
        return
    try:
        # transformers probes flash_attn when it is first imported; let it do so before the stand-in exists.
        import transformers.activations  # noqa: F401
    except ImportError:
        pass
    module = types.ModuleType("flash_attn")
    module.__spec__ = importlib.machinery.ModuleSpec("flash_attn", None)
    module.flash_attn_varlen_kvpacked_func = flash_attn_varlen_kvpacked_func
    module.flash_attn_qkvpacked_func = flash_attn_qkvpacked_func
    module.flash_attn_varlen_qkvpacked_func = flash_attn_varlen_qkvpacked_func
    sys.modules["flash_attn"] = module


def import_reference(name):
    """Import a module of the reference package, e.g. import_reference("models.sparse_dit")."""
    import importlib

    install_flash_attn()
    return importlib.import_module(f"direct3d.{name}")
