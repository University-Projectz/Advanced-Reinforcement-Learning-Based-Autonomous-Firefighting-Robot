"""Confidence-weighted vote between the trained agents."""

import numpy as np

from config import ENSEMBLE_TEMPERATURE as TEMPERATURE
from Environment.building import N_ACTIONS


def preferences(q):
    """Turn Q-values into percentages, so agents with different scales can be compared."""
    z = np.exp((q - q.max()) / TEMPERATURE)
    return z / z.sum()


class Ensemble:
    name = "Ensemble"

    def __init__(self, agents):
        self.agents = agents

    def explain(self, env, i=0):
        """Return (each agent's preferences, final score per action)."""
        each, score = [], np.zeros(N_ACTIONS)
        for agent in self.agents:
            p = preferences(agent.q_values(env, i))
            each.append(p)
            score += p  # how sure the agent is
            score[int(p.argmax())] += 1  # plus one full vote for its favorite
        return each, score / (2 * len(self.agents))

    def q_values(self, env, i=0):
        return self.explain(env, i)[1]
