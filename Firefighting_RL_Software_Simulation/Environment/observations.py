"""What the robot knows, given to the agents in two forms.

table_state:  one number, used as the row of the Q-table (Q-Learning, SARSA).
vector_state: 133 numbers, the input of the neural network (Double DQN).
"""

import numpy as np

from Environment.building import CELL_ID, DOORS, FREE, MAX_WATER, MOVES

UNKNOWN, BURNING, CLEAR = range(3)  # what the robot believes about a room
N_STATES = len(FREE) * 81 * (MAX_WATER + 1) * 5 * (len(DOORS) + 1)
OBS_SIZE = len(FREE) + 12 + (MAX_WATER + 1) + 1 + 25 + len(DOORS)


def table_state(env, i=0):
    """Discrete state: cell, belief about 4 rooms, water, moving obstacle next to me, blocked door."""
    x, y = env.pos[i]
    others, near = env._moving(i), 0
    for k, (dx, dy) in enumerate(MOVES):
        if (x + dx, y + dy) in others:
            near = k + 1
            break
    b = env.belief
    rooms = b[0] * 27 + b[1] * 9 + b[2] * 3 + b[3]
    s = ((CELL_ID[(x, y)] * 81 + rooms) * (MAX_WATER + 1) + env.water[i]) * 5 + near
    return s * (len(DOORS) + 1) + env.known_block


def vector_state(env, i=0):
    """Input of the neural network: the same facts plus battery and a 5x5 local map."""
    v = np.zeros(OBS_SIZE, np.float32)
    x, y = env.pos[i]
    v[CELL_ID[(x, y)]] = 1
    k = len(FREE)
    for room, b in enumerate(env.belief):
        v[k + room * 3 + b] = 1
    k += 12
    v[k + env.water[i]] = 1
    k += MAX_WATER + 1
    v[k] = max(0.0, env.battery / 130) if env.battery < 130 else 1.0
    k += 1
    others = env._moving(i)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            cell = (x + dx, y + dy)
            if cell in others:
                v[k] = 1.0
            elif env.is_blocked(cell):
                v[k] = 0.5
            k += 1
    if env.known_block:
        v[k + env.known_block - 1] = 1
    return v
