"""Shared trajectory settings in SI units; not safety-rated hardware limits."""
from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET
import numpy as np

@dataclass(frozen=True)
class MotionLimits:
    velocity: float = .15
    acceleration: float = .30
    speed_scale: float = .5

    def __post_init__(self):
        if not all(math.isfinite(x) and x > 0 for x in self.values) or self.speed_scale > 1:
            raise ValueError('Positive finite velocity/acceleration and 0 < speed-scale <= 1 required')

    @property
    def values(self):
        return (self.velocity, self.acceleration, self.speed_scale)

    @property
    def execution_velocity(self):
        return self.velocity * self.speed_scale

    @property
    def execution_acceleration(self):
        return self.acceleration * self.speed_scale**2

    def check_urdf(self, urdf, names):
        joints = {j.get('name'): j for j in ET.parse(urdf).getroot().findall('joint')}
        caps = [float(joints[n].find('limit').get('velocity')) for n in names]
        if not all(math.isfinite(v) and v > 0 for v in caps) or self.velocity > min(caps):
            raise ValueError('Planning velocity exceeds URDF joint velocity limit')

    def check_export(self, f):
        stored = f['motion_limits'] if 'motion_limits' in f else np.array(MotionLimits().values)
        if stored.shape != (3,) or not np.array_equal(stored, self.values):
            raise ValueError('Motion settings differ from frozen trajectory; regenerate and review')
