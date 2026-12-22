"""The car: two motor sides (differential drive). It drives forward or spins in place, like the real car."""

import math

from config import FORWARD_TIME, TURN_TIME


class Car:
    def __init__(self, x, y, heading, forward_speed, turn_speed, slip, drift):
        self.x, self.y, self.heading = x, y, heading
        self.forward_speed, self.turn_speed = forward_speed, turn_speed
        self.slip = slip  # random error of every movement
        self.drift = drift  # heading change of every forward step (one motor side is stronger)
        self.bumped = False  # True when the last forward step hit a wall

    def forward(self, arena, rng):
        """Drive forward for one step. A wall stops the car."""
        error = rng.uniform(1 - self.slip, 1 + self.slip)
        distance = self.forward_speed * FORWARD_TIME * error
        x = self.x + distance * math.cos(self.heading)
        y = self.y + distance * math.sin(self.heading)
        self.x, self.y = arena.clamp(x, y)
        self.bumped = (self.x, self.y) != (x, y)
        self.heading += self.drift * error

    def turn(self, left, rng):
        """Spin in place for one step: left is counter-clockwise."""
        error = rng.uniform(1 - self.slip, 1 + self.slip)
        angle = self.turn_speed * TURN_TIME * error
        self.heading += angle if left else -angle
        self.bumped = False
