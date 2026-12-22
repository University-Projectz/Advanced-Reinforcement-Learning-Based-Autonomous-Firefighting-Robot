"""Double DQN written in NumPy."""

import numpy as np

from config import (
    DQN_BATCH,
    DQN_EPSILON_END,
    DQN_HIDDEN,
    DQN_LR,
    DQN_MEMORY,
    DQN_N_STEP,
    DQN_REWARD_SCALE,
    DQN_TARGET_EVERY,
    GAMMA,
)
from Environment.building import N_ACTIONS
from Environment.observations import OBS_SIZE


class DQN:
    """Double DQN: 2 hidden layers, replay memory, 5-step returns, target network, Adam, Huber loss."""

    name, file, kind = "Double DQN", "double_dqn.npz", "vector"
    SCALE = DQN_REWARD_SCALE  # rewards are scaled down for the network

    def __init__(
        self,
        hidden=DQN_HIDDEN,
        lr=DQN_LR,
        n_step=DQN_N_STEP,
        gamma=GAMMA,
        batch=DQN_BATCH,
        memory=DQN_MEMORY,
        target_every=DQN_TARGET_EVERY,
        epsilon=1.0,
        eps_min=DQN_EPSILON_END,
        seed=None,
    ):
        self.lr, self.gamma, self.batch, self.target_every = lr, gamma, batch, target_every
        self.epsilon, self.eps_min, self.n_step = epsilon, eps_min, n_step
        self.rng = rng = np.random.default_rng(seed)
        sizes = [OBS_SIZE, hidden, hidden, N_ACTIONS]
        self.net = []
        for a, b in zip(sizes, sizes[1:]):
            self.net += [(rng.normal(0, np.sqrt(2 / a), (a, b))).astype(np.float32), np.zeros(b, np.float32)]
        self.target = [p.copy() for p in self.net]
        self.m = [np.zeros_like(p) for p in self.net]
        self.v = [np.zeros_like(p) for p in self.net]
        self.size, self.memory, self.store, self.updates = 0, memory, None, 0

    @staticmethod
    def forward(p, x):
        h1 = np.maximum(0, x @ p[0] + p[1])
        h2 = np.maximum(0, h1 @ p[2] + p[3])
        return h1, h2, h2 @ p[4] + p[5]

    def q_values(self, env, i=0):
        return self.forward(self.net, env.vector_state(i))[2] / self.SCALE

    def remember(self, s, a, r, s2, keep):
        """r is the discounted sum of the next n rewards, s2 the state after
        them, keep the discount of its value (0 when the episode ended)."""
        if self.store is None:
            n = self.memory
            self.store = (
                np.zeros((n, OBS_SIZE), np.float32),
                np.zeros(n, np.int64),
                np.zeros(n, np.float32),
                np.zeros((n, OBS_SIZE), np.float32),
                np.ones(n, np.float32),
            )
        k = self.size % self.memory
        for column, value in zip(self.store, (s, a, r * self.SCALE, s2, keep)):
            column[k] = value
        self.size += 1

    def update(self):
        assert self.store is not None, "remember() fills the memory before the first update"
        pick = self.rng.integers(min(self.size, self.memory), size=self.batch)
        s, a, r, s2, keep = (c[pick] for c in self.store)
        rows = np.arange(self.batch)
        # Double DQN: the main network picks the next action, the target network values it.
        best = self.forward(self.net, s2)[2].argmax(1)
        goal = r + keep * self.forward(self.target, s2)[2][rows, best]
        h1, h2, q = self.forward(self.net, s)
        d3 = np.zeros_like(q)
        d3[rows, a] = np.clip(q[rows, a] - goal, -1, 1) / self.batch
        d2 = (d3 @ self.net[4].T) * (h2 > 0)
        d1 = (d2 @ self.net[2].T) * (h1 > 0)
        grads = [s.T @ d1, d1.sum(0), h1.T @ d2, d2.sum(0), h2.T @ d3, d3.sum(0)]
        self.updates += 1
        t = self.updates
        for p, g, m, v in zip(self.net, grads, self.m, self.v):
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            p -= self.lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
        if t % self.target_every == 0:
            self.target = [p.copy() for p in self.net]

    def save(self, path):
        np.savez_compressed(path, *self.net)

    def load(self, path):
        with np.load(path) as f:
            self.net = [f[k] for k in f.files]
        return self
