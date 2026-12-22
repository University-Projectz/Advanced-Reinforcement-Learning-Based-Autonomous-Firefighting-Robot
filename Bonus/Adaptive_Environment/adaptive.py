"""Bonus: adaptive environment. The building gets harder when the robot does well, easier when it fails.

Run:  python adaptive.py       (writes Bonus/results/adaptive_environment/adaptive.csv and adaptive.png)
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Firefighting_RL_Software_Simulation"))

from config import ADAPTIVE_EPISODES, BONUS_RESULTS, LEVELS, MODELS
from config import LEVEL_DOWN as DOWN
from config import LEVEL_UP as UP
from config import LEVEL_WINDOW as WINDOW
from Environment.rescue_env import FireRescueEnv


class Difficulty:
    """After every 10 episodes: success >= 80% -> harder, success <= 50% -> easier."""

    def __init__(self, level=0):
        self.level, self.recent = level, []

    def settings(self):
        return LEVELS[self.level]

    def record(self, success):
        """Returns +1, 0 or -1: how the level changed."""
        self.recent.append(bool(success))
        if len(self.recent) < WINDOW:
            return 0
        rate, old = sum(self.recent) / WINDOW, self.level
        self.recent = []
        if rate >= UP:
            self.level = min(self.level + 1, len(LEVELS) - 1)
        elif rate <= DOWN:
            self.level = max(self.level - 1, 0)
        return self.level - old


def main(episodes=ADAPTIVE_EPISODES):
    import csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from RL_Algorithms import ALGORITHMS, Ensemble

    agent = Ensemble([cls().load(MODELS / cls.file) for cls in ALGORITHMS])

    def play(settings, seed):
        env = FireRescueEnv(observation="table", **settings)
        env.reset(seed=seed)
        while not env.done:
            env.step_all([int(agent.q_values(env).argmax())])
        return env.success

    difficulty, levels, wins = Difficulty(), [], []
    for e in range(episodes):
        levels.append(difficulty.level + 1)
        wins.append(play(difficulty.settings(), 20_000 + e))
        difficulty.record(wins[-1])
    fixed = [100 * np.mean([play(s, 30_000 + e) for e in range(200)]) for s in LEVELS]
    here = BONUS_RESULTS / "adaptive_environment"
    here.mkdir(parents=True, exist_ok=True)
    with open(here / "adaptive.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["level", "success_at_fixed_level", "episodes_spent_in_adaptive_run"])
        w.writerows((k + 1, round(fixed[k], 1), levels.count(k + 1)) for k in range(len(LEVELS)))
    _, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4), width_ratios=[2, 1])
    a.step(range(1, episodes + 1), levels, where="post", color="#e8662a")
    a.set(xlabel="Episode", ylabel="Difficulty level", yticks=range(1, 6), title="Adaptive run")
    b.bar(range(1, 6), fixed, color="#3b7dbd")
    b.set(xlabel="Fixed level", ylabel="Success %", ylim=(0, 102), title="Fixed difficulty")
    for ax in (a, b):
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(here / "adaptive.png", dpi=150)
    print("fixed", fixed, "time per level", [levels.count(k) for k in range(1, 6)], "success", np.mean(wins))


if __name__ == "__main__":
    main()
