"""The three infrared flame sensors: left, front and right.

Like the real modules, a sensor reads about 740-830 with no flame and less when it sees infrared light.
It only sees inside its field of view (about 60 degrees), and the light gets weaker with the square of
the distance. The Arduino averages 8 readings, so the noise here is the noise of that average.
"""

import math

from config import SENSOR_ANGLE

MIN_DISTANCE = 0.05  # metres; closer than this counts as this distance


def angle_difference(a, b):
    return math.atan2(math.sin(a - b), math.cos(a - b))


class FlameSensors:
    def __init__(self, ambient, half_fov, noise):
        self.ambient, self.half_fov, self.noise = ambient, half_fov, noise
        self.left = self.front = self.right = int(ambient)

    def one(self, car, offset, sources, rng):
        light = 0.0
        for sx, sy, strength in sources:
            dx, dy = sx - car.x, sy - car.y
            bearing = angle_difference(math.atan2(dy, dx), car.heading + offset)
            if abs(bearing) < self.half_fov:
                facing = math.cos(bearing / self.half_fov * math.pi / 2)  # 1 straight ahead, 0 at the edge
                light += strength * facing / max(math.hypot(dx, dy), MIN_DISTANCE) ** 2
        value = self.ambient - light + rng.normal(0, self.noise)
        return int(min(max(value, 0), 1023))

    def read(self, car, sources, rng):
        self.left = self.one(car, SENSOR_ANGLE, sources, rng)
        self.front = self.one(car, 0.0, sources, rng)
        self.right = self.one(car, -SENSOR_ANGLE, sources, rng)
