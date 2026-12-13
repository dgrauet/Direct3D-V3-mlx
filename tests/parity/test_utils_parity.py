"""Voxelization, sparse marching cubes and hole filling against the reference.

The reference's CUDA extensions are the upstream sources compiled for the CPU
(see cuda_stand_ins.py); its Python code runs unmodified on top of them.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import mlx.core as mx  # noqa: E402
import trimesh  # noqa: E402

try:
    import cuda_stand_ins

    cudavoxelize, fillhole_cpp = cuda_stand_ins.install()
except Exception as error:  # no compiler
    pytest.skip(f"cannot build the CPU oracles: {error}", allow_module_level=True)

from _reference import import_reference  # noqa: E402

from direct3d.utils import fill_holes_mlx, sparse_mc_mlx, voxelization_mlx  # noqa: E402

ref_voxelization = import_reference("utils.voxelization")
ref_sparse_mc = import_reference("utils.sparse_mc")
ref_fill_holes = import_reference("utils.fill_holes")

metal = pytest.mark.skipif(not mx.metal.is_available(), reason="the voxelizer is a Metal kernel")


def shape(kind):
    if kind == "sphere":
        mesh = trimesh.creation.icosphere(subdivisions=3)
    elif kind == "torus":
        mesh = trimesh.creation.torus(1.0, 0.35, major_sections=48, minor_sections=24)
    else:
        # Thin, axis-aligned geometry: triangles lying exactly on voxel boundaries.
        mesh = trimesh.creation.box(extents=(1.0, 0.5, 0.25))
    return np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.int32)


@metal
@pytest.mark.parametrize("kind", ["sphere", "torus", "box"])
@pytest.mark.parametrize("dim", [32, 64])
def test_voxel_kernel(kind, dim):
    vertices, faces = shape(kind)
    vertices = vertices / np.abs(vertices).max() * 0.45
    expected = torch.zeros(dim**3, dtype=torch.bool)
    cudavoxelize.voxelize(torch.from_numpy(vertices).contiguous(), torch.from_numpy(faces).contiguous(), expected, len(faces), dim, 8.0)
    actual = np.asarray(voxelization_mlx.cudavoxelize_voxelize(mx.array(vertices), mx.array(faces), len(faces), dim, 8.0))
    assert expected.sum() > 0
    assert np.array_equal(expected.numpy(), actual.reshape(-1))


@metal
@pytest.mark.parametrize("kind, resolution, max_tokens", [("sphere", 64, 10**6), ("torus", 128, 10**6), ("torus", 64, 60), ("box", 64, 40)])
def test_mesh_patches(kind, resolution, max_tokens):
    """Normalization, dilation into patches and the rescaling loop that enforces max_tokens."""
    vertices, faces = shape(kind)
    expected = ref_voxelization.mesh_patches(torch.from_numpy(vertices), torch.from_numpy(faces), resolution, 8, max_tokens).numpy()
    actual = voxelization_mlx.mesh_patches(mx.array(vertices), mx.array(faces), resolution, 8, max_tokens)
    assert len(expected) <= max_tokens
    assert np.array_equal(expected, actual)


def sparse_sdf(resolution, patch_size, kind, seed=0):
    """SDF of a bumpy sphere on the patches around its surface, some knocked out to open holes."""
    rng = np.random.default_rng(seed)
    grid = resolution // patch_size
    index = np.stack(np.meshgrid(*[np.arange(grid)] * 3, indexing="ij"), -1).reshape(-1, 3)
    centers = (index + 0.5) * patch_size / (resolution - 1) - 0.5
    index = index[np.abs(np.linalg.norm(centers, axis=1) - 0.33) < 1.2 * patch_size / resolution]
    if kind != "closed":
        index = index[rng.random(len(index)) > 0.08]
    o = np.arange(patch_size)
    offsets = np.stack(np.meshgrid(o, o, o, indexing="ij"), -1).reshape(-1, 3)
    points = (index[:, None] * patch_size + offsets[None]) / (resolution - 1) - 0.5
    distance = np.linalg.norm(points, axis=-1) - 0.33 + 0.01 * np.sin(40 * points[..., 0]) * np.cos(31 * points[..., 1])
    sdf = np.clip(distance * 20, -1, 1).astype(np.float32)
    if kind == "noisy":
        sdf = np.clip(sdf + 0.15 * rng.standard_normal(sdf.shape).astype(np.float32), -1, 1)
    return sdf, index.astype(np.int64)


@pytest.mark.parametrize(
    "resolution, kind, threshold",
    [(64, "closed", 0.0), (128, "holes", 0.0), (128, "holes", 0.1), (128, "noisy", 0.0), (256, "holes", 0.0)],
)
def test_sparse_mc_infer(resolution, kind, threshold, capfd):
    sdf, index = sparse_sdf(resolution, 8, kind)
    expected_vertices, expected_faces = ref_sparse_mc.sparse_mc_infer(torch.from_numpy(sdf), torch.from_numpy(index), resolution, 8, threshold)
    vertices, faces = sparse_mc_mlx.sparse_mc_infer(sdf, index, resolution, 8, threshold)
    assert len(faces) > 1000
    assert np.array_equal(expected_faces.numpy(), faces)
    assert np.array_equal(expected_vertices.numpy(), vertices)


@pytest.mark.parametrize("max_edge_length", [None, 0.30, 0.05, 0.02, 0.0])
@pytest.mark.parametrize("kind", ["holes", "noisy"])
def test_fill_holes(kind, max_edge_length):
    """Hole filling alone, down to edge limits that reject loops and stop clipping midway."""
    sdf, index = sparse_sdf(128, 8, kind, seed=1)
    keys_sdf = sparse_mc_mlx  # the open mesh comes from the port's marching cubes (identical to the reference's)
    origins = index * 8
    i = np.arange(512)
    offsets = (i // 64, i // 8 % 8, i % 8)
    keys = sum(origins[:, a] * s for a, s in enumerate((128**2, 128, 1)))[:, None] + sum(o * s for o, s in zip(offsets, (128**2, 128, 1)))
    valid = np.ones_like(keys, dtype=bool)
    for a, o in enumerate(offsets):
        valid &= origins[:, a, None] + o < 127
    keys = keys[valid]
    order = np.argsort(keys, kind="stable")
    keys, values = keys[order], sdf.reshape(valid.shape)[valid][order]
    cubes, cases = keys_sdf.surface_cells(keys, values, 128)
    vertices, faces = keys_sdf.get_mesh(values, keys, cubes, cases, 128)
    options = {} if max_edge_length is None else {"max_edge_length": max_edge_length}
    expected = ref_fill_holes.fill_holes_torch(torch.from_numpy(vertices), torch.from_numpy(faces), **options).numpy()
    actual = fill_holes_mlx.fill_holes_torch(vertices, faces, **options)
    assert np.array_equal(expected, actual)
    if max_edge_length in (None, 0.30):
        assert len(actual) > len(faces)


def test_fill_holes_on_non_manifold_input():
    """Faces sharing an edge three times and faces with two boundary edges take the pruning branches."""
    rng = np.random.default_rng(5)
    mesh = trimesh.creation.icosphere(subdivisions=3)
    vertices = np.asarray(mesh.vertices, dtype=np.float32) * 0.4
    faces = np.asarray(mesh.faces, dtype=np.int64)
    faces = faces[rng.random(len(faces)) > 0.15]
    extra = np.stack([faces[:40, 0], faces[:40, 1], rng.integers(0, len(vertices), 40)], axis=1)
    faces = np.concatenate([faces, extra])
    for limit in (None, 0.5, 0.1):
        options = {} if limit is None else {"max_edge_length": limit}
        expected = ref_fill_holes.fill_holes_torch(torch.from_numpy(vertices), torch.from_numpy(faces), **options).numpy()
        actual = fill_holes_mlx.fill_holes_torch(vertices, faces, **options)
        assert np.array_equal(expected, actual)
