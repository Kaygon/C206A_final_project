"""RRT-Connect in joint space. Numpy only; knows nothing about robots.

The caller gives is_free(q) -> bool. A path is a list of joint vectors;
consecutive vectors are joined by straight lines in joint space.
"""
import numpy as np


def edge_free(a, b, is_free, step):
    """In: two joint vectors, free test, largest joint change between
    tested points (rad). Tests points on the straight line from a to b,
    b included, a not included, coarse first so collisions show early.
    Out: True if every tested point is free."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(1, int(np.ceil(np.max(np.abs(b - a)) / step)))
    done = set()
    for stride in (16, 4, 1):
        for i in range(stride, n + 1, stride):
            if i in done:
                continue
            done.add(i)
            if not is_free(a + (b - a) * (i / n)):
                return False
    return True


def path_free(path, is_free, step):
    """In: path, free test, step (rad). Out: True if the first point and
    every straight segment are free."""
    if not is_free(np.asarray(path[0], float)):
        return False
    return all(edge_free(a, b, is_free, step)
               for a, b in zip(path[:-1], path[1:]))


class Tree:
    """Nodes with a parent each. In: root joint vector."""

    def __init__(self, root):
        self.q = [np.asarray(root, float)]
        self.parent = [-1]

    def nearest(self, x):
        """In: joint vector. Out: index of the closest node."""
        return int(np.argmin(np.linalg.norm(np.asarray(self.q) - x, axis=1)))

    def add(self, q, parent):
        """In: joint vector, parent index. Out: index of the new node."""
        self.q.append(q)
        self.parent.append(parent)
        return len(self.q) - 1

    def path(self, i):
        """In: node index. Out: list of joint vectors from node i to root."""
        out = []
        while i >= 0:
            out.append(self.q[i])
            i = self.parent[i]
        return out


def extend(tree, target, is_free, step, edge_step):
    """In: tree, joint vector to grow toward. Adds one node at most `step`
    away from the nearest node if the way there is free.
    Out: (new node index or None, True if the node is the target)."""
    i = tree.nearest(target)
    delta = target - tree.q[i]
    dist = float(np.linalg.norm(delta))
    reached = dist <= step
    new = target.copy() if reached else tree.q[i] + delta * (step / dist)
    if not edge_free(tree.q[i], new, is_free, edge_step):
        return None, False
    return tree.add(new, i), reached


def connect(tree, target, is_free, step, edge_step):
    """In: tree, joint vector. Extends again and again toward the target.
    Out: (last node added or None, True if the target was reached)."""
    last = None
    while True:
        i, reached = extend(tree, target, is_free, step, edge_step)
        if i is None:
            return last, False
        last = i
        if reached:
            return i, True


def rrt_connect(start, goal, is_free, lo, hi, rng, step=.2,
                edge_step=.005, max_iter=3000, log=None):
    """In: start and goal joint vectors (both already known free), free
    test, sampling box lo/hi, numpy random generator, growth step (rad),
    edge test step (rad), iteration budget.
    Grows one tree from each end until they meet.
    Out: list of joint vectors from start to goal, or None if the budget
    ran out (no path found, which is not a proof that none exists)."""
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    if edge_free(start, goal, is_free, edge_step):
        return [start, goal]
    a, b = Tree(start), Tree(goal)
    a_is_start = True
    for it in range(max_iter):
        if log and it and it % 100 == 0:
            log(f'  rrt: {it} iterations, {len(a.q) + len(b.q)} nodes')
        i, _ = extend(a, rng.uniform(lo, hi), is_free, step, edge_step)
        if i is not None:
            j, met = connect(b, a.q[i], is_free, step, edge_step)
            if met:
                path = a.path(i)[::-1] + b.path(j)[1:]
                return path if a_is_start else path[::-1]
        a, b = b, a
        a_is_start = not a_is_start
    return None


def shortcut(path, is_free, edge_step):
    """In: free path. From each point, jumps to the farthest later point
    that can be reached in a free straight line.
    Out: shorter path with the same first and last point."""
    out, i = [path[0]], 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not edge_free(path[i], path[j], is_free,
                                          edge_step):
            j -= 1
        out.append(path[j])
        i = j
    return out
