"""One-arm guards for the single-arm controllers (TrajectoryController, FollowController, jaw close/open).

This file was imported by Chaewon's controller commit (71853c3) but never committed; this is a stand-in with the
two functions the controllers call. Replace it with hers if she pushes the original.

require_alone(c): before a controller starts commanding, the OTHER arm must be standing still where it was
  frozen (fresh feedback, within 0.01 rad of c.frozen).
GapGuard(c, vmax).tick(): called every loop tick; every `every` ticks the two arms' collision boxes (URDF boxes,
  control.two_arms.ArmBoxes) are tested with the moving arm at its measured joints; raises if they come within
  `margin` of each other. It is not a check against the table, the engine, the frame or a person.
"""
import numpy as np

PREFIX = 'sb_shoulder45_bimanual_'
URDF = 'urdf/cell_robotiq.urdf'
_boxes = {}


def _real(c):
    """(moving arm, other arm) as real names: a controller built by arm_a_controller() has c.swapped set."""
    return ('arm_a', 'arm_b') if getattr(c, 'swapped', False) else ('arm_b', 'arm_a')


def _q(c, key, fresh=.3):
    """Measured joints of the controller's arm `key` ('arm_a' = the one it holds still, 'arm_b' = the one it moves)."""
    return c.arms[key].snapshot(fresh)


def require_alone(c):
    q = _q(c, 'arm_a')  # raises on missing / stale feedback
    ref, _ = c.reference('arm_a')
    err = float(np.max(np.abs(q - ref)))
    if err > .01:
        raise RuntimeError(f'The other arm is not standing still where it was ({err:.3f} rad off)')


class GapGuard:
    def __init__(self, c, vmax=.3, margin=.03, every=8, urdf=URDF):
        from control.two_arms import ArmBoxes  # here: two_arms imports the controllers that import this file
        if urdf not in _boxes:
            _boxes[urdf] = ArmBoxes(urdf, margin)
        self.c, self.boxes, self.every, self.n = c, _boxes[urdf], every, 0
        self.moving, self.other = _real(c)
        self.state = dict(getattr(c, 'frozen', {}) or {})

    def tick(self):
        self.n += 1
        if self.n % self.every:
            return
        st = dict(self.state)
        for real, key in ((self.moving, 'arm_b'), (self.other, 'arm_a')):
            for i, v in enumerate(_q(self.c, key)):
                st[f'{PREFIX}{real}_joint{i}'] = float(v)
        pairs = self.boxes.gap_pairs(st)
        if pairs:
            raise RuntimeError(f'Arms too close ({pairs[0][0]} / {pairs[0][1]})')
