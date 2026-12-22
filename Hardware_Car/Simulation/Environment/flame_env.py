"""Simulation of the flame-following car, as a Gymnasium environment (FlameCar-v0).

The car is put in a small free space (an empty part of a room or a hall) with one flame. It sees the
flame only through its three flame sensors, and learns to search for it, drive to it and stop there.
The state, the actions and the reward are computed like in Arduino/rl_car/rl_car.ino. Every episode
draws new car, sensor and space values (domain randomization), so the table also works on the real car.
"""

import math

import gymnasium as gym
from gymnasium import spaces

from config import (
    FRONT_FAR,
    FRONT_NEAR,
    GOAL_STEPS,
    MAX_EPISODE_STEPS,
    MIN_CHANGE,
    REWARD_ARRIVE,
    REWARD_CLOSER,
    REWARD_FARTHER,
    REWARD_LEAVE,
    REWARD_STAY,
    REWARD_STEP,
    REWARD_WAIT,
    SEARCH_PHASE_STEPS,
    SEARCH_PHASES,
    SIDE_FAR,
    SIDE_NEAR,
    TRAINING,
)
from Environment.arena import Arena, draw
from Environment.car import Car
from Environment.sensors import FlameSensors

FORWARD, RIGHT, LEFT, STOP = range(4)
ACTION_NAMES = ["Forward", "Right", "Left", "Stop"]
N_ACTIONS = 4
NO_FLAME = 26  # states 0-25: some sensor sees the flame; 26 and up: no sensor sees it
N_STATES = NO_FLAME + (SEARCH_PHASES if SEARCH_PHASES else 2)


def level(value, near, far):
    """0 = near, 1 = far, 2 = no flame."""
    return 0 if value < near else 1 if value <= far else 2


class FireEnv(gym.Env):
    metadata = {"render_modes": []}  # GUI/app.py draws the car

    def __init__(self, settings=None):
        self.settings = settings or TRAINING
        self.observation_space = spaces.Discrete(N_STATES)
        self.action_space = spaces.Discrete(N_ACTIONS)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng, s = self.np_random, self.settings
        self.arena = Arena(s, rng)
        x, y = self.arena.random_point(rng, 0.2)
        self.car = Car(
            x,
            y,
            rng.uniform(-math.pi, math.pi),
            draw(s["forward_speed"], rng),
            draw(s["turn_speed"], rng),
            draw(s["slip"], rng),
            draw(s["drift"], rng),
        )
        self.sensors = FlameSensors(draw(s["ambient"], rng), draw(s["half_fov"], rng), draw(s["noise"], rng))
        self.arena.place_flame((x, y), rng)
        self.last_turn = RIGHT
        self.goal_steps = self.lost_steps = self.steps = 0
        self.read_sensors()
        return self.state(), self.info()

    # ----- what the car knows (same as the Arduino) -----
    def read_sensors(self):
        self.sensors.read(self.car, self.arena.sources(), self.np_random)

    def state(self):
        s = self.sensors
        state = level(s.left, SIDE_NEAR, SIDE_FAR) * 9 + level(s.front, FRONT_NEAR, FRONT_FAR) * 3
        state += level(s.right, SIDE_NEAR, SIDE_FAR)
        if state < NO_FLAME:
            return state
        if SEARCH_PHASES:  # how long the car has been searching
            return NO_FLAME + self.lost_steps // SEARCH_PHASE_STEPS % SEARCH_PHASES
        return NO_FLAME + (self.last_turn == LEFT)  # which way it turned last

    def at_goal(self):
        return self.sensors.front < FRONT_NEAR

    def score(self):
        """Higher = the flame is closer and more in front of the car."""
        return (1023 - self.sensors.front) + (1023 - min(self.sensors.left, self.sensors.right)) // 4

    def reward(self, action, was_at_goal, score_before):
        if was_at_goal:
            return REWARD_STAY if action == STOP else REWARD_LEAVE
        if self.at_goal():
            return REWARD_ARRIVE
        if action == STOP:
            return REWARD_WAIT
        change = self.score() - score_before
        return REWARD_CLOSER if change > MIN_CHANGE else REWARD_FARTHER if change < -MIN_CHANGE else REWARD_STEP

    def info(self):
        s = self.sensors
        return {
            "left": s.left,
            "front": s.front,
            "right": s.right,
            "at_goal": self.at_goal(),
            "distance": math.dist((self.car.x, self.car.y), self.arena.flame),
        }

    # ----- one step -----
    def step(self, action):
        """Return (state, reward, terminated, truncated, info)."""
        rng = self.np_random
        was_at_goal, before = self.at_goal(), self.score()
        if action == FORWARD and not was_at_goal:  # like the Arduino: never drive into a close flame
            self.car.forward(self.arena, rng)
        elif action in (RIGHT, LEFT):
            self.last_turn = action
            self.car.turn(action == LEFT, rng)
        self.arena.update(rng)
        self.read_sensors()

        reward = self.reward(action, was_at_goal, before)
        self.steps += 1
        self.goal_steps += self.at_goal()
        sees_flame = self.state() < NO_FLAME
        self.lost_steps = 0 if sees_flame else self.lost_steps + 1
        # The task never ends by itself: on the real car a person moves the flame and the car goes on
        # learning. So episodes are truncated, never terminated.
        truncated = self.goal_steps >= GOAL_STEPS or self.steps >= MAX_EPISODE_STEPS
        return self.state(), float(reward), False, truncated, self.info()

    # ----- names the viewer uses -----
    @property
    def x(self):
        return self.car.x

    @property
    def y(self):
        return self.car.y

    @property
    def heading(self):
        return self.car.heading

    @property
    def left(self):
        return self.sensors.left

    @property
    def front(self):
        return self.sensors.front

    @property
    def right(self):
        return self.sensors.right

    @property
    def fx(self):
        return self.arena.flame[0]

    @fx.setter
    def fx(self, value):
        self.arena.flame = self.arena.clamp(value, self.arena.flame[1], 0.05)

    @property
    def fy(self):
        return self.arena.flame[1]

    @fy.setter
    def fy(self, value):
        self.arena.flame = self.arena.clamp(self.arena.flame[0], value, 0.05)


gym.register(id="FlameCar-v0", entry_point="Environment.flame_env:FireEnv")
