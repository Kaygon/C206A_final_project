"""Points on the surface of collision shapes.

Used where the sphere model is too coarse: the distance between two
shapes is measured between points spread over their surfaces.
No ROS, no robot commands. Metres.
"""
import numpy as np

from motion_planning.collision_checker import corners, stl_vertices

# The six faces of a box, as corner numbers of corners(-half, half).
QUADS = ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4),
         (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5))
_cache = {}


def stl_triangles(path, scale=(1., 1., 1.)):
    """In: STL file, scale per axis. Out: Mx3x3 triangle corners."""
    return stl_vertices(path).reshape(-1, 3, 3) * np.asarray(scale, float)


def box_triangles(half):
    """In: box half sizes. Out: 12x3x3 triangle corners, box at origin."""
    half = np.asarray(half, float)
    idx = [(q[0], q[i], q[i + 1]) for q in QUADS for i in (1, 2)]
    return corners(-half, half)[np.array(idx)]


def thin(points, cell):
    """In: Nx3 points, cell size. Out: one point per occupied cell."""
    key = np.floor(points / cell).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)
    return points[first]


def sample(triangles, spacing):
    """In: Mx3x3 triangles, spacing (m). Puts a regular grid of points on
    every triangle. Out: Nx3 points; every point of the surface is closer
    than `spacing` to one of them."""
    tri = np.asarray(triangles, float)
    edge = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).max(axis=1)
    n = np.maximum(np.ceil(edge / spacing), 1).astype(int)
    out = []
    for k in np.unique(n):
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing='ij')
        inside = i + j <= k
        i, j = i[inside], j[inside]
        w = np.stack([i, j, k - i - j], axis=1) / k
        group = tri[n == k]
        block = max(1, int(2e6 // len(w)))
        for s in range(0, len(group), block):
            p = np.einsum('gc,tcx->tgx', w, group[s:s + block])
            out.append(thin(p.reshape(-1, 3), spacing / 5))
    return thin(np.vstack(out), spacing / 5)


def surface(shape, spacing):
    """In: ('mesh', (path, scale)) or ('box', half sizes), spacing (m).
    Out: Nx3 surface points in the shape's own frame (kept in memory),
    or None for any other kind of shape."""
    key = (shape, spacing)
    if key not in _cache:
        kind, data = shape
        if kind == 'mesh':
            tri = stl_triangles(*data)
        elif kind == 'box':
            tri = box_triangles(data)
        else:
            return None
        _cache[key] = sample(tri, spacing)
    return _cache[key]
