"""Q-Learning: an off-policy table agent."""

from RL_Algorithms.tabular import TableAgent


class QLearning(TableAgent):
    """Off-policy: learns from the best next action."""

    name, file = "Q-Learning", "q_learning.npz"

    def learn(self, s, a, reward, s2, a2, done):
        target = reward if done else reward + self.gamma * self.q[s2].max()
        self.q[s, a] += self.alpha * (target - self.q[s, a])
