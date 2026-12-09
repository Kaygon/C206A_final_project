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


class Field:
    """Distance from the corners of a regular grid to a fixed point set.

    Gives a quick lower bound of the distance from any point to the set.
    lo: position of corner (0, 0, 0). step: grid step (m). D: distances
    at the corners, never above the true ones, cut off at cap.
    """

    def __init__(self, lo, step, D, cap):
        self.lo, self.step = np.asarray(lo, float), float(step)
        self.D, self.cap = D, float(cap)

    @classmethod
    def build(cls, tree, lo, hi, step, cap):
        """In: search tree of the point set, box corners lo / hi, grid
        step, cut-off distance. Out: Field covering the box."""
        axes = [np.arange(lo[i], hi[i] + 2 * step, step) for i in range(3)]
        D = np.empty([len(a) for a in axes], np.float32)
        Y, Z = np.meshgrid(axes[1], axes[2], indexing='ij')
        for i, x in enumerate(axes[0]):
            G = np.c_[np.full(Y.size, x), Y.ravel(), Z.ravel()]
            d = tree.query(G, distance_upper_bound=cap, workers=-1)[0]
            D[i] = (np.minimum(d, cap) - 1e-6).reshape(Y.shape)
        return cls(lo, step, D, cap)

    def lower(self, X):
        """In: N x 3 points. Out: N values, each never above the true
        distance from that point to the point set (the distance cannot
        change faster than the point moves, so each of the 8 grid corners
        around a point gives a bound; the best one is kept)."""
        u = (X - self.lo) / self.step
        n = np.array(self.D.shape)
        outside = np.any((u < 0) | (u > n - 1), axis=1)
        i = np.clip(np.floor(u).astype(int), 0, n - 2)
        best = np.full(len(X), -np.inf)
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    k = i + (a, b, c)
                    far = np.linalg.norm((u - k) * self.step, axis=1)
                    best = np.maximum(
                        best, self.D[k[:, 0], k[:, 1], k[:, 2]] - far)
        best[outside] = -np.inf
        return best


def closest(tree, X, reach, field=None, block=256):
    """In: search tree of a point set, N x 3 points, cut-off distance,
    optional Field of the same point set. Out: the smallest distance
    from any point of X to the set, or reach if none is closer.
    The field only decides which points need the exact search: a point
    whose lower bound is not below the best distance found so far cannot
    change the result. The value is the same with or without a field."""
    if not len(X):
        return reach
    if field is None:
        return min(reach, tree.query(X, distance_upper_bound=reach)[0].min())
    low = field.lower(X)
    order = np.argsort(low)
    best = reach
    for start in range(0, len(X), block):
        part = order[start:start + block]
        if low[part[0]] >= best:
            break
        found = tree.query(X[part], distance_upper_bound=best)[0].min()
        best = min(best, found)
    return best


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
