"""Timing for a joint path: stop at every waypoint, smooth in between.

Each straight segment is run from rest to rest with q = a + s(u)(b - a),
s(u) = 3u^2 - 2u^3 (the same curve the team uses for the pre-grasp move).
So the arm follows exactly the straight segments that were collision
checked. Peak velocity is 1.5 d / T, peak acceleration 6 d / T^2, where d
is the largest joint change of the segment and T its duration.
"""
import numpy as np

MIN_SEGMENT_S = .5
STRETCH = 1.05


def segment_time(a, b, velocity, acceleration):
    """In: two joint vectors, velocity cap (rad/s), acceleration cap
    (rad/s^2). Out: duration (s) that keeps both caps, with 5 % spare."""
    d = float(np.max(np.abs(np.asarray(b, float) - np.asarray(a, float))))
    t = max(MIN_SEGMENT_S, 1.5 * d / velocity, np.sqrt(6 * d / acceleration))
    return t * STRETCH


def durations(waypoints, velocity, acceleration):
    """In: N waypoints, caps. Out: array of N-1 segment durations (s)."""
    return np.array([segment_time(a, b, velocity, acceleration)
                     for a, b in zip(waypoints[:-1], waypoints[1:])])


class Curve:
    """Joint position as a function of time.

    In: N waypoints (N x 6), N-1 segment durations (s).
    Call with elapsed seconds; returns six joint angles (rad). Times before
    0 give the first waypoint, times after the end give the last one.
    """

    def __init__(self, waypoints, seg_durations):
        self.w = np.asarray(waypoints, float)
        self.d = np.asarray(seg_durations, float)
        if len(self.w) != len(self.d) + 1 or np.any(self.d <= 0):
            raise ValueError('need N waypoints and N-1 positive durations')
        self.ends = np.cumsum(self.d)
        self.duration = float(self.ends[-1])

    def __call__(self, t):
        t = float(np.clip(t, 0., self.duration))
        k = min(int(np.searchsorted(self.ends, t, side='right')),
                len(self.d) - 1)
        u = (t - (self.ends[k] - self.d[k])) / self.d[k]
        u = float(np.clip(u, 0., 1.))
        s = 3 * u * u - 2 * u ** 3
        return self.w[k] + s * (self.w[k + 1] - self.w[k])


def sample(waypoints, seg_durations, dt=.02):
    """In: waypoints, segment durations, sample period (s).
    Out: (time array, joint array M x 6, segment index per sample).
    Time starts at 0 and strictly increases; waypoints are hit exactly."""
    w = np.asarray(waypoints, float)
    times, qs, segs, t0 = [0.], [w[0]], [0], 0.
    for k, T in enumerate(seg_durations):
        n = max(2, int(np.ceil(T / dt)))
        u = np.linspace(0., 1., n + 1)[1:]
        s = 3 * u * u - 2 * u ** 3
        qs.extend(w[k] + s[:, None] * (w[k + 1] - w[k]))
        times.extend(t0 + u * T)
        segs.extend([k] * n)
        t0 += T
    return np.array(times), np.array(qs), np.array(segs)
