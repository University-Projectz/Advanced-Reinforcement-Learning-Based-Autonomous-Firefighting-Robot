"""All settings of the car simulation in one place.

The trained Q-table in models/ was made with these values, so change them only if you train again.
Values marked "Arduino" must match Arduino/rl_car/rl_car.ino.
"""

import math
from pathlib import Path

# ---------- Folders ----------
SIMULATION = Path(__file__).resolve().parent
MODELS = SIMULATION / "models"  # the trained Q-table
RESULTS = SIMULATION / "results"  # comparison table and learning curve
ARDUINO_SKETCH = SIMULATION.parent / "Arduino" / "rl_car"  # pretrained.h is written here
MODEL_FILE = "q_learning.npy"

# ---------- State and actions (Arduino) ----------
SIDE_NEAR, SIDE_FAR = 250, 650  # left and right sensors: below NEAR = near, above FAR = no flame
FRONT_NEAR, FRONT_FAR = 350, 650  # front sensor; below FRONT_NEAR the car is at the flame
MIN_CHANGE = 25  # smaller changes of the flame score count as noise
# When no sensor sees a flame the car searches. The state counts the steps without a flame in
# SEARCH_PHASES phases of SEARCH_PHASE_STEPS steps, so there are 26 + SEARCH_PHASES = 30 states.
# 0 phases gives the old design (28 states: the state only remembers the last turn).
SEARCH_PHASES = 4
SEARCH_PHASE_STEPS = 6

# ---------- The car ----------
SENSOR_ANGLE = math.radians(40)  # the side sensors point 40 degrees outwards
CAR_RADIUS = 0.10  # metres; the car stops when it touches a wall
FORWARD_TIME = 0.20  # seconds per forward step (Arduino FORWARD_MS)
TURN_TIME = 0.15  # seconds per turn step (Arduino TURN_MS)

# ---------- The space: an empty part of a room or a hall ----------
FLAME_WALL_GAP = 0.25  # the flame is at least this far from a wall ...
FLAME_START_GAP = 0.7  # ... and from the car at the start (metres)

# ---------- Domain randomization ----------
# Every episode draws each (low, high) value at random, so the table also works on the real car,
# whose exact numbers we do not know. A single number is used as it is.
TRAINING = {
    "arena": (1.5, 3.0),  # width and height of the free space, metres
    "flame_gain": (60, 160),  # flame strength: about 100 is seen at 1 m (candle to lighter)
    "flicker": 0.10,  # the flame strength changes by about 10% every step
    "ambient": (740, 830),  # reading with no flame (the real car reads 740-830)
    "noise": (4, 15),  # sensor noise, standard deviation
    "half_fov": (math.radians(25), math.radians(35)),  # each sensor sees about 60 degrees
    "forward_speed": (0.30, 0.50),  # metres per second
    "turn_speed": (2.5, 4.5),  # radians per second
    "slip": (0.05, 0.20),  # random error in every movement
    "drift": (-0.05, 0.05),  # one motor is a little stronger: the car turns this much per forward step
    "distractor_chance": 0.2,  # chance of a weak infrared source (sun, lamp) that is not a fire
    "distractor_gain": (20, 45),
}
TESTS = {
    "normal": {**TRAINING, "distractor_chance": 0.0},
    "hard": {
        **TRAINING,
        "flame_gain": (50, 90),
        "noise": (15, 30),
        "slip": (0.20, 0.35),
        "drift": (-0.10, 0.10),
        "distractor_chance": 1.0,
    },
}

# ---------- Episodes ----------
GOAL_STEPS = 4  # the episode ends after this many steps at the flame ...
MAX_EPISODE_STEPS = 300  # ... or after this many steps

# ---------- Rewards (Arduino getReward) ----------
REWARD_STAY = 50  # at the flame and stops
REWARD_LEAVE = -20  # at the flame and moves
REWARD_ARRIVE = 50  # reaches the flame
REWARD_WAIT = -5  # stops before reaching the flame
REWARD_CLOSER = 10  # the flame score went up
REWARD_FARTHER = -10  # the flame score went down
REWARD_STEP = -1  # no clear change

# ---------- Q-Learning ----------
ALPHA = 0.2  # learning rate (Arduino)
GAMMA = 0.9  # discount factor (Arduino)
EPSILON_START = 0.9  # random actions at the start (Arduino EPS_START)
EPSILON_MIN = 0.05  # ... and at the end (Arduino EPS_MIN)
EPSILON_DECAY = 0.998  # per step on the real car (Arduino EPS_DECAY)

# ---------- Training in the simulation ----------
TRAIN_STEPS = 150_000
EXPLORE_SHARE = 0.8  # epsilon reaches EPSILON_MIN after this share of the steps
ALPHA_END = 0.02  # the learning rate falls from ALPHA to this
SEEDS = range(5)  # Q-Learning is trained 5 times; seed 0 is saved
TEST_EPISODES = 300  # test episodes per agent and test
TEST_MAX_STEPS = 300
TEST_SEED = 1000
