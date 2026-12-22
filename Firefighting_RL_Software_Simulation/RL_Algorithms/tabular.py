"""Shared part of the two table agents (Q-Learning and SARSA)."""

import numpy as np

from config import EPSILON_END, GAMMA
from Environment.building import N_ACTIONS
from Environment.observations import N_STATES


class TableAgent:
    """Shared part of the two tabular agents."""

    kind = "table"

    def __init__(self, alpha=0.15, gamma=GAMMA, epsilon=1.0, eps_min=EPSILON_END, seed=None):
        self.alpha, self.gamma, self.epsilon, self.eps_min = alpha, gamma, epsilon, eps_min
        self.rng = np.random.default_rng(seed)
        self.q = np.zeros((N_STATES, N_ACTIONS), np.float32)

    def q_values(self, env, i=0):
        return self.q[env.table_state(i)]

    def save(self, path):
        np.savez_compressed(path, q=self.q)

    def load(self, path):
        self.q = np.load(path)["q"]
        return self
