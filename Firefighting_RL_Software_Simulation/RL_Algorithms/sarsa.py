"""SARSA: an on-policy table agent."""

from RL_Algorithms.tabular import TableAgent


class Sarsa(TableAgent):
    """On-policy: learns from the next action it will really take."""

    name, file = "SARSA", "sarsa.npz"

    def learn(self, s, a, reward, s2, a2, done):
        target = reward if done else reward + self.gamma * self.q[s2, a2]
        self.q[s, a] += self.alpha * (target - self.q[s, a])
