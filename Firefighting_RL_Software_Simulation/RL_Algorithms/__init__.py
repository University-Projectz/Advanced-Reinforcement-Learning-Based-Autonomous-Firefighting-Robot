"""The RL algorithms, one file each, and the ensemble that combines them."""

from RL_Algorithms.double_dqn import DQN
from RL_Algorithms.ensemble import Ensemble, preferences
from RL_Algorithms.q_learning import QLearning
from RL_Algorithms.random_agent import RandomAgent
from RL_Algorithms.sarsa import Sarsa

ALGORITHMS = [QLearning, Sarsa, DQN]

__all__ = ["ALGORITHMS", "DQN", "Ensemble", "QLearning", "RandomAgent", "Sarsa", "preferences"]
