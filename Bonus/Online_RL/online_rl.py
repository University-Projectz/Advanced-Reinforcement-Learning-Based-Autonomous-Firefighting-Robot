"""Bonus: online RL. The trained Q-Learning agent keeps learning while the building changes.

Run:  python online_rl.py      (writes Bonus/results/online_rl/online_rl.csv and online_rl.png)
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Firefighting_RL_Software_Simulation"))

from config import BONUS_RESULTS, MODELS, ONLINE_ALPHA, ONLINE_CHANGE_AT, ONLINE_EPISODES, ONLINE_EPSILON
from Environment.building import N_ACTIONS
from Environment.rescue_env import FireRescueEnv
from Environment.rewards import CONDITIONS
from RL_Algorithms import QLearning


class OnlineAgent(QLearning):
    """Starts from the saved policy and updates it after every single step."""

    name = "Online Q-Learning"

    def __init__(self, epsilon=ONLINE_EPSILON, alpha=ONLINE_ALPHA, seed=None):
        super().__init__(alpha=alpha, epsilon=epsilon, seed=seed)
        self.load(MODELS / QLearning.file)

    def choose(self, env):
        if env.rng.random() < self.epsilon:
            return env.rng.randrange(N_ACTIONS)
        return int(self.q[env.table_state()].argmax())

    def act_and_learn(self, env):
        s, a = env.table_state(), self.choose(env)
        reward = env.step_all([a])[0]
        self.learn(s, a, reward, env.table_state(), None, env.done)
        return a, reward


def play(env, agent, learn):
    """One episode without drawing. Returns (success, total reward)."""
    env.reset()
    total = 0.0
    while not env.done:
        if learn:
            total += agent.act_and_learn(env)[1]
        else:
            total += env.step_all([int(agent.q_values(env).argmax())])[0]
    return env.success, total


def main(episodes=ONLINE_EPISODES, change_at=ONLINE_CHANGE_AT):
    import csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    online = OnlineAgent(seed=0)
    fixed = QLearning().load(MODELS / QLearning.file)
    envs = [FireRescueEnv(observation="table") for _ in range(2)]
    for env in envs:
        env.reset(seed=5)
    wins = np.zeros((2, episodes))
    for e in range(episodes):
        if e == change_at:  # the building changes, nothing restarts
            for env in envs:
                env.sight = CONDITIONS["Heavy smoke"]["sight"]
        wins[0, e] = play(envs[0], fixed, learn=False)[0]
        wins[1, e] = play(envs[1], online, learn=True)[0]

    block = 250
    table = 100 * wins.reshape(2, -1, block).mean(2)
    here = BONUS_RESULTS / "online_rl"
    here.mkdir(parents=True, exist_ok=True)
    with open(here / "online_rl.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episodes", "fixed_policy_success", "online_rl_success"])
        w.writerows([(i + 1) * block, *np.round(col, 1)] for i, col in enumerate(table.T))
    x = (np.arange(table.shape[1]) + 1) * block
    plt.figure(figsize=(8, 3.8))
    plt.plot(x, table[0], color="#8a94a0", label="Fixed policy")
    plt.plot(x, table[1], color="#e8662a", label="Online RL (keeps learning)")
    plt.axvline(change_at, color="#444", ls="--", lw=1)
    plt.text(change_at + 80, 60, "heavy smoke starts", fontsize=9)
    plt.ylim(0, 102)
    plt.xlabel("Episode")
    plt.ylabel("Success % (per 250 episodes)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(here / "online_rl.png", dpi=150)
    print(np.round(table, 1))


if __name__ == "__main__":
    main()
