"""FireRescue-v0: a firefighting robot inside a burning building (Gymnasium).

The robot leaves its station, searches four rooms for fires, puts them out with
a limited water tank, refills at the hydrant, and drives back to the station
before the battery is empty.
"""

import random

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from config import BATTERY, PEOPLE, REIGNITE, SIGHT_RANGE, SLIP, VARIED_BLOCKED_DOOR, VARIED_SLIP, VARIED_SMALL_TANK
from Environment.building import (
    CELL_ID,
    CORRIDOR,
    DOOR_SIGHT,
    DOORS,
    FIRE_CELLS,
    HYDRANT,
    MAX_WATER,
    MOVES,
    N_ACTIONS,
    SIDEWAYS,
    SIGHT,
    SPRAY,
    STATIONS,
)
from Environment.observations import BURNING, CLEAR, N_STATES, OBS_SIZE, UNKNOWN, table_state, vector_state
from Environment.rewards import REWARDS


class FireRescueEnv(gym.Env):
    """Options can be changed while an episode is running (the GUI does that).

    slip      chance that a move goes sideways (wet floor)
    people    number of people walking in the corridor
    sight     how many cells the robot can see through the smoke
    capacity  water tank size (1 or 2 sprays)
    battery   steps before the battery is empty
    reignite  chance per episode that a safe room catches fire later
    debris    doors blocked by debris
    varied    training mode: every episode may get a blocked door, a small tank or a wetter floor
    """

    metadata = {"render_modes": []}  # GUI/app.py draws the building

    def __init__(
        self,
        slip=SLIP,
        people=PEOPLE,
        sight=SIGHT_RANGE,
        capacity=MAX_WATER,
        battery=BATTERY,
        reignite=REIGNITE,
        debris=(),
        robots=1,
        observation="vector",
        varied=False,
        stations=None,
    ):
        self.slip, self.people, self.sight = slip, people, sight
        self.capacity, self.battery_max, self.reignite = capacity, battery, reignite
        self.debris, self.n_robots, self.observation = set(debris), robots, observation
        self.varied, self.stations = varied, stations or STATIONS[:robots]
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = (
            spaces.Discrete(N_STATES) if observation == "table" else spaces.Box(0.0, 1.0, (OBS_SIZE,), np.float32)
        )
        self.rng = random.Random()

    # ---------- start of an episode ----------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = random.Random(seed)
        rng = self.rng
        if self.varied:
            self.debris = {rng.choice(DOORS)} if rng.random() < VARIED_BLOCKED_DOOR else set()
            self.capacity = 1 if rng.random() < VARIED_SMALL_TANK else MAX_WATER
            self.slip = rng.choice(VARIED_SLIP)
        self.pos = list(self.stations)
        self.water = [self.capacity] * self.n_robots
        self.battery = self.battery_max
        self.fires = set(rng.sample(range(4), rng.choice((2, 3))))
        self.belief = [UNKNOWN] * 4  # shared by the robots (radio)
        self.known_block = 0  # 0 = no blocked door seen yet, else its number
        self.walkers = [[c, rng.randrange(4)] for c in rng.sample(CORRIDOR[6:], self.people)]
        self.alarm_at = rng.randint(15, 45) if rng.random() < self.reignite else None
        self.steps = 0
        self.done = self.success = False
        self.put_out = [0] * self.n_robots
        self.parked = [False] * self.n_robots
        self.events = [[] for _ in self.pos]
        self._look()
        return self._obs(), self._info()

    # ---------- what the robot knows ----------
    def _look(self):
        for p in self.pos:
            for room, distance in SIGHT[p]:
                if distance <= self.sight:
                    self.belief[room] = BURNING if room in self.fires else CLEAR
            for k, distance in DOOR_SIGHT[p]:
                if distance <= self.sight:
                    if DOORS[k - 1] in self.debris:
                        self.known_block = k
                    elif self.known_block == k:
                        self.known_block = 0

    def is_blocked(self, cell):
        return cell not in CELL_ID or cell in self.debris

    def _moving(self, i):
        return [w[0] for w in self.walkers] + [p for j, p in enumerate(self.pos) if j != i]

    def table_state(self, i=0):
        return table_state(self, i)

    def vector_state(self, i=0):
        return vector_state(self, i)

    def _obs(self, i=0):
        return self.table_state(i) if self.observation == "table" else self.vector_state(i)

    def _info(self):
        return {
            "success": self.success,
            "fires_left": len(self.fires),
            "events": [list(e) for e in self.events],
            "steps": self.steps,
        }

    # ---------- one step ----------
    def step(self, action):
        rewards = self.step_all([int(action)])
        return self._obs(), float(rewards[0]), self.done, False, self._info()

    def step_all(self, actions):
        """Move every robot once. Returns one reward per robot.

        When all fires are out, each robot parks at the station and is finished.
        """
        self.steps += 1
        self.battery -= 1
        self.events = [[] for _ in self.pos]
        self._move_people()
        working = [i for i in range(self.n_robots) if not self.parked[i]]
        for i in working:
            self._act(i, actions[i])
        if self.alarm_at is not None and self.steps >= self.alarm_at:
            self.alarm_at = None
            self.ignite()
        self._look()
        if not self.fires:
            for i in working:
                if self.pos[i] == self.stations[i]:
                    self.parked[i] = True
                    self.events[i].append("mission complete")
        if all(self.parked):
            self.done = self.success = True
        elif self.battery <= 0:
            self.done = True
            for i in working:
                if not self.parked[i]:
                    self.events[i].append("battery empty")
        return [
            REWARDS["step"] + sum(REWARDS[e] for e in self.events[i]) if i in working else 0
            for i in range(self.n_robots)
        ]

    def ignite(self):
        """A safe room catches fire; the alarm system tells the robot which one."""
        free = [r for r in range(4) if r not in self.fires and FIRE_CELLS[r] not in self._moving(-1)]
        if not free or any(self.parked):
            return None
        room = self.rng.choice(free)
        self.fires.add(room)
        self.belief[room] = BURNING
        return room

    def _act(self, i, action):
        events, (x, y) = self.events[i], self.pos[i]
        if action == SPRAY:
            near = [r for r in self.fires if abs(FIRE_CELLS[r][0] - x) + abs(FIRE_CELLS[r][1] - y) <= 1]
            if near and self.water[i] > 0:
                self.fires.discard(near[0])
                self.belief[near[0]] = CLEAR
                self.water[i] -= 1
                self.put_out[i] += 1
                events.append("fire out")
            else:
                self.water[i] = max(0, self.water[i] - 1)
                events.append("wasted spray")
            return
        if self.rng.random() < self.slip:
            action = self.rng.choice(SIDEWAYS[action])
        cell = (x + MOVES[action][0], y + MOVES[action][1])
        if self.is_blocked(cell):
            events.append("bump")
        elif cell in self._moving(i):
            events.append("person")
        elif any(FIRE_CELLS[r] == cell for r in self.fires):
            events.append("burn")
        else:
            self.pos[i] = cell
            if cell == HYDRANT and self.water[i] < self.capacity:
                self.water[i] = self.capacity
                events.append("refill")

    def _move_people(self):
        taken = set(self.pos)
        for w in self.walkers:
            if self.rng.random() < 0.4:
                continue
            if self.rng.random() < 0.2:
                w[1] = self.rng.randrange(4)
            (x, y), (dx, dy) = w[0], MOVES[w[1]]
            cell = (x + dx, y + dy)
            if cell in CORRIDOR and cell not in taken and all(cell != o[0] for o in self.walkers):
                w[0] = cell
            else:
                w[1] = self.rng.randrange(4)


gym.register(id="FireRescue-v0", entry_point="Environment.rescue_env:FireRescueEnv")
