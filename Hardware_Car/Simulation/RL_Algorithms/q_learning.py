"""Q-Learning with a states x 4 Q-table, the same algorithm the Arduino sketch runs on the car."""

import numpy as np

from config import ALPHA, EPSILON_DECAY, EPSILON_MIN, EPSILON_START, GAMMA
from Environment.flame_env import N_ACTIONS, N_STATES


class QLearning:
    """Off-policy: the target uses the best next action."""

    name = "Q-Learning"

    def __init__(
        self, alpha=ALPHA, gamma=GAMMA, epsilon=EPSILON_START, eps_min=EPSILON_MIN, eps_decay=EPSILON_DECAY, seed=None
    ):
        self.alpha, self.gamma = alpha, gamma
        self.epsilon, self.eps_min, self.eps_decay = epsilon, eps_min, eps_decay
        self.rng = np.random.default_rng(seed)
        self.q = np.zeros((N_STATES, N_ACTIONS))

    def best_action(self, state):
        return int(np.argmax(self.q[state]))

    def choose_action(self, state):
        """Epsilon-greedy."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTIONS))
        return self.best_action(state)

    def learn(self, s, a, reward, s2):
        target = reward + self.gamma * self.q[s2].max()
        self.q[s, a] += self.alpha * (target - self.q[s, a])

    def decay(self):
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)

    def save(self, path):
        np.save(path, self.q)

    def load(self, path):
        self.q = np.load(path)
        return self
