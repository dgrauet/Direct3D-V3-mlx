import math

import numpy as np

# MLX: this file runs on the CPU in numpy. It ports direct3d/utils/fill_holes.py and, below it,
# the `fillhole_cpp` CUDA extension (third_party/fill_holes/src) that it calls.


def build_boundary_loops1(boundary_edges):
    """third_party/fill_holes/src/fillhole.cpp: build_boundary_loops1."""
    edge_map = {}
    edge_stat = {}
    for v0, v1 in boundary_edges.tolist():
        edge_map.setdefault(v0, []).append(v1)
        edge_stat[v0] = 0
        edge_stat[v1] = 0
    visited = set()
    loops = []
    # std::map iterates its keys in increasing order.
    for start in sorted(edge_map):
        if start in visited:
            continue

        loop = []
        temp_visited = set()
        curr = start
        prev = -1
        visited.add(curr)
        loop.append(curr)
        temp_visited.add(curr)
        next_v = -1
        while True:
            neighbors = edge_map.get(curr, ())
            if not neighbors:
                break
            next_v = -1
            if len(neighbors) == 1 or prev == -1:
                next_v = neighbors[0]
            else:
                idx = edge_stat[curr] % 2
                next_v = neighbors[idx]

            if next_v == -1 or next_v in temp_visited:
                break
            loop.append(next_v)
            temp_visited.add(next_v)
            prev = curr
            curr = next_v
        if next_v != loop[0]:
            edge_stat[next_v] = edge_stat.get(next_v, 0) + 1
            continue
        if len(loop) >= 3:
            for v in loop:
                edge_stat[v] = edge_stat[v] + 1
                visited.add(v)
            loops.append(loop)

    return loops


def _dot(ax, ay, az, bx, by, bz):
    return ax * bx + ay * by + az * bz


def ear_clipping_batch_kernel(loop, vertices, vertices64, edges_keys, max_edge_length_sq):
    """third_party/fill_holes/src/fillhole_kernel.cu: one thread of ear_clipping_batch_kernel.

    Returns the triangles of the loop, or None when clipping stops before the loop is closed.
    All arithmetic is float32 like the kernel, except the edge-length test (double there too).
    """
    f = np.float32
    loop = np.asarray(loop, dtype=np.int64)
    limited = math.isfinite(max_edge_length_sq)

    def edge_within_limit(a, b):
        d = vertices64[a] - vertices64[b]
        return (d * d).sum(axis=-1) <= max_edge_length_sq

    if limited:
        if not edge_within_limit(loop, np.roll(loop, -1)).all():
            return None

    # compute_oriented_loop_normal
    v0 = vertices[loop]
    v1 = vertices[np.roll(loop, -1)]
    terms = np.stack(
        (
            v0[:, 1] * v1[:, 2] - v0[:, 2] * v1[:, 1],
            v0[:, 2] * v1[:, 0] - v0[:, 0] * v1[:, 2],
            v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0],
        ),
        axis=1,
    )
    # cumsum accumulates in order like the kernel's loop (np.sum is pairwise).
    normal = np.cumsum(terms, axis=0, dtype=np.float32)[-1]
    length = np.sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]) + f(1e-12)
    normal = normal / length

    tris = []
    while len(loop) > 2:
        i_prev = np.roll(loop, 1)
        i_curr = loop
        i_next = np.roll(loop, -1)
        # compute_angle_score_device1
        prev, curr, nxt = vertices[i_prev], vertices[i_curr], vertices[i_next]
        e1 = curr - prev
        e2 = nxt - curr
        len1 = np.sqrt(_dot(e1[:, 0], e1[:, 1], e1[:, 2], e1[:, 0], e1[:, 1], e1[:, 2])) + f(1e-8)
        len2 = np.sqrt(_dot(e2[:, 0], e2[:, 1], e2[:, 2], e2[:, 0], e2[:, 1], e2[:, 2])) + f(1e-8)
        dot = -_dot(e1[:, 0], e1[:, 1], e1[:, 2], e2[:, 0], e2[:, 1], e2[:, 2]) / (len1 * len2)
        dot = np.maximum(f(-1.0), np.minimum(f(1.0), dot))
        theta = np.arccos(dot)
        cross_x = e1[:, 1] * e2[:, 2] - e1[:, 2] * e2[:, 1]
        cross_y = e1[:, 2] * e2[:, 0] - e1[:, 0] * e2[:, 2]
        cross_z = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        orient = cross_x * normal[0] + cross_y * normal[1] + cross_z * normal[2]
        # `2.0f * M_PI - theta` is evaluated in double and stored as float.
        angle = np.where(orient < 0, (2.0 * math.pi - theta.astype(np.float64)).astype(np.float32), theta)
        # edge_exists
        key = (np.minimum(i_prev, i_next) << 32) | np.maximum(i_prev, i_next)
        position = np.minimum(np.searchsorted(edges_keys, key), len(edges_keys) - 1)
        angle = np.where(edges_keys[position] == key, angle + f(10.0), angle)
        # The two existing sides were checked earlier. Only the new diagonal needs a check.
        candidate = angle < f(1e9)
        if limited:
            candidate &= edge_within_limit(i_prev, i_next)
        if not candidate.any():
            return None
        # `angle < min_angle` keeps the first minimum.
        min_idx = int(np.argmin(np.where(candidate, angle, np.float32(np.inf))))

        tris.append((i_prev[min_idx], i_curr[min_idx], i_next[min_idx]))
        loop = np.delete(loop, min_idx)
    return tris


def fill_hole_cuda1(vertices, faces, boundary_edges, unique_edges, max_edge_length=math.inf):
    """third_party/fill_holes/src/fillhole.cpp: fill_hole_cuda1 and triangulate_loops_cuda."""
    if max_edge_length < 0.0:
        raise RuntimeError("max_edge_length must be nonnegative")
    loops = build_boundary_loops1(boundary_edges)
    if len(loops) == 0:
        return np.empty((0, 3), dtype=np.int32)
    u = unique_edges[:, 0].astype(np.int64)
    v = unique_edges[:, 1].astype(np.int64)
    edges_keys = np.sort((np.minimum(u, v) << 32) | np.maximum(u, v))

    vertices = np.ascontiguousarray(vertices, dtype=np.float32)
    vertices64 = vertices.astype(np.float64)
    tris = []
    kept = 0
    for loop in loops:
        # Discard every triangle from a loop if clipping stopped partway through it.
        loop_tris = ear_clipping_batch_kernel(loop, vertices, vertices64, edges_keys, max_edge_length * max_edge_length)
        if loop_tris is not None:
            kept += 1
            tris.extend(loop_tris)
    if math.isfinite(max_edge_length):
        print(f"Hole filling at max edge {max_edge_length:g}: kept {kept}/{len(loops)} complete loops")
    if kept == 0:
        return np.empty((0, 3), dtype=np.int32)
    return np.array(tris, dtype=np.int32).reshape(-1, 3)


def _group_edges(faces, num_vertices):
    # Keep directed edges for the boundary winding, group their undirected keys.
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    keys = edges.min(axis=1).astype(np.int64) * num_vertices + edges.max(axis=1)
    # MLX: scatter_reduce(amin) of the edge positions is the first occurrence of each key.
    unique, first, counts = np.unique(keys, return_index=True, return_counts=True)
    return edges, unique, counts, first


def fill_holes_torch(vertices, faces, *, max_edge_length=None):
    """Fill complete boundary loops whose triangle edges fit the limit in vertex units."""
    if not faces.size:
        return faces
    num_vertices = len(vertices)
    edges, unique, counts, first = _group_edges(faces, num_vertices)
    face_ids = first[counts == 1] % len(faces)
    ids, number = np.unique(face_ids, return_counts=True)
    keep = np.ones(len(faces), dtype=bool)
    keep[ids[number == 2]] = False
    # Edges were concatenated by side, so the owning face is the index modulo face count.
    keep[first[counts > 2] % len(faces)] = False
    if not keep.all():
        faces = faces[keep]
        if not len(faces):
            return faces
        edges, unique, counts, first = _group_edges(faces, num_vertices)

    boundary = first[counts == 1]
    if not len(boundary):
        return faces
    _, inverse, counts = np.unique(boundary % len(faces), return_inverse=True, return_counts=True)
    boundary_edges = edges[boundary[counts[inverse] < 3]][:, [1, 0]]
    if not len(boundary_edges):
        return faces
    unique_edges = np.stack((unique // num_vertices, unique % num_vertices), axis=1)
    options = {} if max_edge_length is None else {"max_edge_length": max_edge_length}
    filled = fill_hole_cuda1(
        vertices, faces.astype(np.int32), boundary_edges.astype(np.int32), unique_edges.astype(np.int32),
        **options,
    )
    if filled is None or not filled.size:
        return faces
    # Some builds return a sentinel triangle when no closed loop is found.
    if filled.shape == (1, 3) and (filled == -1).all():
        return faces
    low, high = filled.min(), filled.max()
    if low < 0 or high >= num_vertices:
        raise RuntimeError("Hole filling returned a face with an invalid vertex index.")
    return np.concatenate((faces, filled.astype(faces.dtype)))
