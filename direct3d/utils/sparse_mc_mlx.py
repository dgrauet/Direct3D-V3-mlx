import base64
import warnings

import numpy as np
from skimage.measure._marching_cubes_lewiner_luts import CASESCLASSIC

from .fill_holes_mlx import fill_holes_torch

# MLX: sparse marching cubes is index arithmetic on sorted keys (searchsorted, unique, nonzero),
# none of which MLX provides; it runs in numpy on the CPU.


def surface_cells(keys, sdf, resolution):
    # A cell is eligible only if all eight sparse samples exist and their signs differ.
    # Keep the classic marching cubes corner order when assembling the edge table.
    r = resolution
    offsets = np.array([0, 1, r + 1, r, r * r, r * r + 1, r * r + r + 1, r * r + r], dtype=keys.dtype)
    bits = 2 ** np.arange(8)
    cells, cases = [], []
    for start in range(0, len(keys), 131072):
        origins = keys[start : start + 131072]
        neighbors = origins[:, None] + offsets
        index = np.minimum(np.searchsorted(keys, neighbors), len(keys) - 1)
        case = ((sdf[index] < 0).astype(np.int64) * bits).sum(1)
        active = (case != 0) & (case != 255) & (keys[index] == neighbors).all(1)
        cells.append(index[active])
        cases.append(case[active])
    return np.concatenate(cells), np.concatenate(cases)


def get_mesh(sparse_sdf, keys, cubes, case_ids, voxel_size):
    if not len(cubes):
        raise ValueError("No surface crosses the requested marching cubes threshold.")
    shape, encoded = CASESCLASSIC
    table = np.frombuffer(base64.b64decode(encoded), dtype=np.int8).reshape(shape).copy()
    edges = np.array(
        [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]]
    )
    rows = table[case_ids]
    owners, slots = (rows >= 0).nonzero()
    ends = edges[rows[owners, slots].astype(np.int64)]
    ends = cubes[owners[:, None], ends]
    # Pack each undirected sample pair into one integer to deduplicate shared edges.
    n = len(keys)
    pair_keys = ends.min(axis=1) * n + ends.max(axis=1)
    unique, faces = np.unique(pair_keys, return_inverse=True)
    a, b = unique // n, unique % n

    def positions(indices):
        k = keys[indices]
        return np.stack((k // voxel_size**2, k // voxel_size % voxel_size, k % voxel_size), 1).astype(np.float32)

    t = sparse_sdf[a] / (sparse_sdf[a] - sparse_sdf[b])
    vertices = _lerp(positions(a), positions(b), t[:, None])
    return vertices / np.float32(voxel_size - 1) - np.float32(0.5), faces.reshape(-1, 3)


def _lerp(start, end, weight):
    """torch.lerp for float32 tensors."""
    diff = end - start
    return np.where(weight < np.float32(0.5), start + weight * diff, end - diff * (np.float32(1) - weight))


def sparse_mc_infer(latent_sdf, latent_index, voxel_size, patch_size, mc_threshold):
    if len(latent_index) == 0:
        raise ValueError("The sparse SDF is empty.")
    origins = latent_index.astype(np.int64) * patch_size
    i = np.arange(patch_size**3)
    offsets = (i // patch_size**2, i // patch_size % patch_size, i % patch_size)
    strides = (voxel_size**2, voxel_size, 1)
    base = sum(origins[:, axis] * stride for axis, stride in enumerate(strides))
    delta = sum(offset * stride for offset, stride in zip(offsets, strides))
    keys = base[:, None] + delta
    valid = np.ones_like(keys, dtype=bool)
    for axis, offset in enumerate(offsets):
        coord = origins[:, axis, None] + offset
        valid &= (coord >= 0) & (coord < voxel_size - 1)
    keys = keys[valid]
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    if not len(keys):
        raise ValueError("No SDF samples fall inside the voxel grid.")
    sdf = latent_sdf.reshape(valid.shape)[valid][order] - np.float32(mc_threshold)
    del valid, coord, order
    cubes, case_ids = surface_cells(keys, sdf, voxel_size)
    vertices, faces = get_mesh(sdf, keys, cubes, case_ids, voxel_size)
    del cubes, case_ids, sdf, keys
    try:
        # get_mesh normalizes the voxel grid to a unit cube at every resolution.
        faces = fill_holes_torch(vertices, faces, max_edge_length=0.30)
    except TypeError:
        warnings.warn(
            "Hole filling skipped. Rebuild third_party/fill_holes to enable the edge-length limit.",
            RuntimeWarning, stacklevel=2,
        )
    except RuntimeError as error:
        warnings.warn(f"Hole filling failed: {error}", RuntimeWarning, stacklevel=2)
    return vertices, faces
