"""The free space where the car drives: four walls, one flame and sometimes a weak infrared source.

Coordinates are in metres with (0, 0) in the middle of the space.
"""

import math

from config import CAR_RADIUS, FLAME_START_GAP, FLAME_WALL_GAP


def draw(value, rng):
    """A (low, high) setting gives a random number in that range; a single number is used as it is."""
    return rng.uniform(*value) if isinstance(value, tuple) else value


class Arena:
    def __init__(self, settings, rng):
        self.width, self.height = draw(settings["arena"], rng), draw(settings["arena"], rng)
        self.flame = (0.0, 0.0)
        self.flame_gain = draw(settings["flame_gain"], rng)
        self.flicker = settings["flicker"]
        self.strength = self.flame_gain
        self.distractor = None  # (x, y, gain) of a source that is not a fire, on a wall
        if rng.random() < settings["distractor_chance"]:
            self.distractor = (*self.random_wall_point(rng), draw(settings["distractor_gain"], rng))

    def inside(self, x, y, margin):
        return abs(x) <= self.width / 2 - margin and abs(y) <= self.height / 2 - margin

    def clamp(self, x, y, margin=CAR_RADIUS):
        hx, hy = self.width / 2 - margin, self.height / 2 - margin
        return min(max(x, -hx), hx), min(max(y, -hy), hy)

    def random_point(self, rng, margin):
        return (
            rng.uniform(-self.width / 2 + margin, self.width / 2 - margin),
            rng.uniform(-self.height / 2 + margin, self.height / 2 - margin),
        )

    def random_wall_point(self, rng):
        side = rng.integers(4)
        x, y = self.random_point(rng, 0.0)
        if side < 2:
            return x, (1 if side else -1) * self.height / 2
        return (1 if side == 3 else -1) * self.width / 2, y

    def place_flame(self, car_xy, rng):
        """Put the flame at a random point, away from the walls and from the car."""
        point = self.random_point(rng, FLAME_WALL_GAP)
        for _ in range(99):  # at most 100 tries
            if math.dist(point, car_xy) >= FLAME_START_GAP:
                break
            point = self.random_point(rng, FLAME_WALL_GAP)
        self.flame = point

    def update(self, rng):
        """The flame flickers: its strength changes a little every step."""
        self.strength = self.flame_gain * max(0.5, 1 + self.flicker * rng.normal())

    def sources(self):
        """Infrared sources the sensors can see: (x, y, strength)."""
        found = [(*self.flame, self.strength)]
        if self.distractor:
            found.append(self.distractor)
        return found
