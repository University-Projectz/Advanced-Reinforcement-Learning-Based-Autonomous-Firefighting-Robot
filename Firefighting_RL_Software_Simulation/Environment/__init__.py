"""The firefighting building. Importing this package registers FireRescue-v0 with Gymnasium.

import gymnasium as gym
import Environment

env = gym.make("FireRescue-v0")
"""

from Environment.rescue_env import FireRescueEnv

__all__ = ["FireRescueEnv"]
