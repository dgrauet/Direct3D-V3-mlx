from itertools import product

import mlx.core as mx
import numpy as np

# MLX: port of third_party/voxelization/src/voxel_kernel.cu (the `cudavoxelize` CUDA extension)
# to a Metal kernel. Same structure, one thread per triangle; fminf/fmaxf/fabsf/floorf become
# Metal's fmin/fmax/fabs/floor and the double-precision literals of the CUDA source become
# float (Metal has no double; they only place the candidate box, the separating-axis test is
# float in both).
_HEADER = """
struct Point3D {
    float x, y, z;
};

struct Triangle {
    Point3D v0, v1, v2;
};
inline Point3D cross3(const Point3D v1, const Point3D v2) {
    Point3D result;
    result.x = v1.y * v2.z - v1.z * v2.y;
    result.y = v1.z * v2.x - v1.x * v2.z;
    result.z = v1.x * v2.y - v1.y * v2.x;
    return result;
}

// Compute the dot product of two vectors
inline float dot3(const Point3D v1, const Point3D v2) {
    return v1.x * v2.x + v1.y * v2.y + v1.z * v2.z;
}

// Subtract two 3D points (vector subtraction)
inline Point3D subtract(const Point3D p1, const Point3D p2) {
    Point3D result = {p1.x - p2.x, p1.y - p2.y, p1.z - p2.z};
    return result;
}
inline bool overlapIntervals(float min1, float max1, float min2, float max2) {
    return !(min1 > max2 || max1 < min2);
}

// Take the absolute value of each vector component.
inline Point3D absVec(const Point3D v) {
    Point3D result = {fabs(v.x), fabs(v.y), fabs(v.z)};
    return result;
}

// Check whether the triangle and cube projections overlap on this axis.
inline bool overlapOnAxis(const Point3D t0, const Point3D t1, const Point3D t2, const Point3D box_half, const Point3D axis) {
    // A zero vector cannot define a separating axis.
    if (axis.x == 0 && axis.y == 0 && axis.z == 0) return true;

    // Project the triangle vertices onto the axis to find the interval [min_proj, max_proj].
    float p0 = dot3(t0, axis);
    float p1 = dot3(t1, axis);
    float p2 = dot3(t2, axis);
    float min_proj = fmin(p0, fmin(p1, p2));
    float max_proj = fmax(p0, fmax(p1, p2));

    Point3D a = absVec(axis);
    float r = box_half.x * a.x + box_half.y * a.y + box_half.z * a.z;

    return overlapIntervals(min_proj, max_proj, -r, r);
}
inline bool triangleIntersectsCube(const Triangle tri, const Point3D cube_min, const int DIM) {
    Point3D box_center = {cube_min.x + 0.5f/(DIM-1), cube_min.y + 0.5f/(DIM-1), cube_min.z + 0.5f/(DIM-1)};
    Point3D box_half = {0.5f/(DIM-1), 0.5f/(DIM-1), 0.5f/(DIM-1)};

    // Express the triangle vertices relative to the cube center.
    Point3D tv0 = subtract(tri.v0, box_center);
    Point3D tv1 = subtract(tri.v1, box_center);
    Point3D tv2 = subtract(tri.v2, box_center);

    // Triangle edge vectors.
    Point3D e0 = subtract(tv1, tv0);
    Point3D e1 = subtract(tv2, tv1);
    Point3D e2 = subtract(tv0, tv2);

    // The 13 candidate separating axes.
    Point3D axes[13] = {
        // Three cube axes.
        {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
        // Triangle normal.
        cross3(e0, e1),
        // Nine cross products of triangle edges and cube axes.
        {0, -e0.z, e0.y}, {0, -e1.z, e1.y}, {0, -e2.z, e2.y},
        {e0.z, 0, -e0.x}, {e1.z, 0, -e1.x}, {e2.z, 0, -e2.x},
        {-e0.y, e0.x, 0}, {-e1.y, e1.x, 0}, {-e2.y, e2.x, 0}
    };

    // Check each candidate for separation.
    for (int i = 0; i < 13; ++i) {
        if (!overlapOnAxis(tv0, tv1, tv2, box_half, axes[i])) {
            return false; // This axis separates the triangle from the cube.
        }
    }

    return true; // Overlap on every axis implies intersection.
}
"""

_SOURCE = """
    const int DIM = params[0];
    const float threshold = float(params[1]);
    uint t = thread_position_in_grid.x;
    int f0 = faces[t * 3 + 0];
    int f1 = faces[t * 3 + 1];
    int f2 = faces[t * 3 + 2];
    Point3D v0 = {vertices[f0 * 3 + 0], vertices[f0 * 3 + 1], vertices[f0 * 3 + 2]};
    Point3D v1 = {vertices[f1 * 3 + 0], vertices[f1 * 3 + 1], vertices[f1 * 3 + 2]};
    Point3D v2 = {vertices[f2 * 3 + 0], vertices[f2 * 3 + 1], vertices[f2 * 3 + 2]};
    Triangle tri = {v0, v1, v2};

    // Compute the bounding box of the triangle
    float minX = fmin(fmin(tri.v0.x, tri.v1.x), tri.v2.x);
    float minY = fmin(fmin(tri.v0.y, tri.v1.y), tri.v2.y);
    float minZ = fmin(fmin(tri.v0.z, tri.v1.z), tri.v2.z);
    float maxX = fmax(fmax(tri.v0.x, tri.v1.x), tri.v2.x);
    float maxY = fmax(fmax(tri.v0.y, tri.v1.y), tri.v2.y);
    float maxZ = fmax(fmax(tri.v0.z, tri.v1.z), tri.v2.z);

    // Convert bounding box to grid coordinates
    int iMin = max(0, (int)floor((minX + 0.5f)  * (DIM-1)));
    int jMin = max(0, (int)floor((minY + 0.5f)  * (DIM-1)));
    int kMin = max(0, (int)floor((minZ + 0.5f)  * (DIM-1)));
    int iMax = min(DIM - 1, (int)floor((maxX + 0.5f)  * (DIM-1)));
    int jMax = min(DIM - 1, (int)floor((maxY + 0.5f)  * (DIM-1)));
    int kMax = min(DIM - 1, (int)floor((maxZ + 0.5f)  * (DIM-1)));

    int range = (int)(threshold + 1);

    // Make the bounding box larger than the original
    iMax = min(DIM - 1, iMax + range);
    iMin = max(0, iMin - range);
    jMax = min(DIM - 1, jMax + range);
    jMin = max(0, jMin - range);
    kMax = min(DIM - 1, kMax + range);
    kMin = max(0, kMin - range);

    // Update the valid grids within the bounding box
    for (int i = iMin; i <= iMax; ++i) {
        for (int j = jMin; j <= jMax; ++j) {
            for (int k = kMin; k <= kMax; ++k) {
                Point3D queryPoint = {(float)i/(DIM-1) - 0.5f, (float)j/(DIM-1) - 0.5f, (float)k/(DIM-1) - 0.5f};
                bool insect = triangleIntersectsCube(tri, queryPoint, DIM);
                if (insect) {
                    uint idx = uint(i) * uint(DIM) * uint(DIM) + uint(j) * uint(DIM) + uint(k);
                    voxel[idx] = insect;
                }
            }
        }
    }
"""

_kernel = None

def cudavoxelize_voxelize(vertices, faces, numTriangles, DIM, threshold):
    """`cudavoxelize.voxelize`: mark the voxels whose cube a triangle intersects.

    MLX: returns the (DIM, DIM, DIM) bool grid instead of filling a preallocated flat one.
    """
    global _kernel
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(
            name="compute_sdf_kernel",
            input_names=["vertices", "faces", "params"],
            output_names=["voxel"],
            header=_HEADER,
            source=_SOURCE,
        )
    params = mx.array([DIM, int(threshold)], dtype=mx.int32)
    voxel = _kernel(
        inputs=[vertices, faces, params],
        grid=(numTriangles, 1, 1),
        threadgroup=(256, 1, 1),
        # MLX: array dimensions are 32-bit, 1536**3 does not fit in one.
        output_shapes=[(DIM, DIM, DIM)],
        output_dtypes=[mx.bool_],
        init_value=0,
    )[0]
    mx.eval(voxel)
    return voxel


def voxelize(vertices, faces, dim, patch_size):
    vertices = vertices.astype(mx.float32) * 0.5
    faces = faces.astype(mx.int32)
    voxel = cudavoxelize_voxelize(vertices, faces, len(faces), dim, 8.0)
    # MLX: no nonzero in MLX; the occupancy reduction below runs in numpy on the evaluated grid.
    voxel = np.asarray(voxel)
    grid = dim // patch_size
    occupied = np.zeros(grid**3, dtype=bool)
    # Dilate each occupied voxel by one positive neighbor along each axis.
    # Accumulate directly in patch space so the full dilated voxel set is never materialized.
    for start in range(0, dim, 128):
        points = np.stack(np.nonzero(voxel[start : start + 128]), axis=1)
        points[:, 0] += start
        lo = points // patch_size
        hi = np.minimum(points + 1, dim - 1) // patch_size
        for x, y, z in product((lo, hi), repeat=3):
            occupied[(x[:, 0] * grid + y[:, 1]) * grid + z[:, 2]] = True
    coords = np.stack(np.nonzero(occupied.reshape(grid, grid, grid)), axis=1)
    return np.concatenate((np.zeros_like(coords[:, :1]), coords), axis=1)


def mesh_patches(vertices, faces, resolution, patch_size, max_tokens):
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    extent = (high - low).max()
    if extent <= 0:
        raise ValueError("The coarse mesh has zero extent.")
    centered = (vertices - (low + high) / 2) * (1.9 / extent)
    scale = 1.0
    while True:
        coords = voxelize(centered * scale, faces, dim=resolution, patch_size=patch_size)
        if not len(coords):
            raise ValueError(f"No occupied patches at resolution {resolution}.")
        if len(coords) <= max_tokens:
            return coords
        # Once the centered mesh fits inside the central voxel, further scaling cannot free patches.
        if scale < 1 / (resolution - 1):
            raise ValueError(f"At resolution {resolution} the mesh needs at least {len(coords)} tokens.")
        scale *= 0.99
