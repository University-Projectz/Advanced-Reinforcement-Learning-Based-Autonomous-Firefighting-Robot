"""A random agent, used as the baseline in the comparison."""

import numpy as np

from Environment.building import N_ACTIONS


class RandomAgent:
    name = "Random"

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def q_values(self, env, i=0):
        return self.rng.random(N_ACTIONS)
