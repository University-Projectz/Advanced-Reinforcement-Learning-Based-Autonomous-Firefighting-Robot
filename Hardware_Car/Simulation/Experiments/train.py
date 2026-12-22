"""Train Q-Learning, compare it with the Rule-based baseline, and save the model, table and graph.

Run:  python Hardware_Car/Simulation/Experiments/train.py
"""

import csv
import sys
from pathlib import Path
from typing import cast

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # Hardware_Car/Simulation

from config import (
    ALPHA,
    ALPHA_END,
    EPSILON_MIN,
    EPSILON_START,
    EXPLORE_SHARE,
    MODEL_FILE,
    MODELS,
    RESULTS,
    SEEDS,
    TEST_EPISODES,
    TEST_MAX_STEPS,
    TEST_SEED,
    TESTS,
    TRAIN_STEPS,
    TRAINING,
)
from Environment import FireEnv  # importing Environment also registers FlameCar-v0
from RL_Algorithms import QLearning, RuleBased


def train(seed, steps=TRAIN_STEPS):
    """Train one Q-table. Epsilon and alpha fall in straight lines, so every run explores the same amount."""
    env, agent = gym.make("FlameCar-v0", settings=TRAINING), QLearning(seed=seed)
    rewards = np.zeros(steps, np.float32)
    s, _ = env.reset(seed=seed)
    for step in range(steps):
        share = step / steps
        agent.epsilon = max(EPSILON_MIN, EPSILON_START + (EPSILON_MIN - EPSILON_START) * share / EXPLORE_SHARE)
        agent.alpha = ALPHA + (ALPHA_END - ALPHA) * share
        a = agent.choose_action(s)
        s2, r, terminated, truncated, _ = env.step(a)
        agent.learn(s, a, r, s2)
        rewards[step] = r
        s = s2
        if terminated or truncated:
            s, _ = env.reset()
    return agent, rewards


def evaluate(agent, test, seed=TEST_SEED):
    """Return (success %, average steps of the successful episodes). Every agent meets the same episodes."""
    env, steps = cast(FireEnv, gym.make("FlameCar-v0", settings=TESTS[test]).unwrapped), []
    for episode in range(TEST_EPISODES):
        s, _ = env.reset(seed=seed + episode)
        for k in range(TEST_MAX_STEPS + 1):
            if env.at_goal():
                steps.append(k)
                break
            s, *_ = env.step(agent.best_action(s))
    return 100 * len(steps) / TEST_EPISODES, float(np.mean(steps)) if steps else float("nan")


def main():
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    runs = [train(seed) for seed in SEEDS]
    trained = [agent for agent, _ in runs]
    curves = np.array([r for _, r in runs])
    trained[0].save(MODELS / MODEL_FILE)  # always seed 0, not the best one

    groups = {"Rule-based": [RuleBased()], "Q-Learning": trained}
    rows = []
    for name, agents in groups.items():
        row = [name]
        for test in TESTS:
            scores = np.array([evaluate(agent, test) for agent in agents])
            row += [round(scores[:, 0].mean(), 1), round(scores[:, 0].min(), 1), round(np.nanmean(scores[:, 1]), 1)]
        rows.append(row)
        print(row)
    with open(RESULTS / "comparison.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agent"] + [f"{t}_{c}" for t in TESTS for c in ("success_mean", "success_worst_run", "steps")])
        w.writerows(rows)

    plt.figure(figsize=(8, 4.2))
    window, color = 1000, "#2a6fbb"
    smooth = np.array([np.convolve(x, np.ones(window) / window, "valid") for x in curves])
    x = np.arange(window, TRAIN_STEPS + 1)
    plt.plot(x, smooth.mean(0), label="Q-Learning", color=color)
    plt.fill_between(x, smooth.min(0), smooth.max(0), color=color, alpha=0.12)
    plt.xlabel("Training step")
    plt.ylabel(f"Average reward (last {window} steps)")
    plt.title(f"Q-Learning learning curve: mean of {len(SEEDS)} runs, shaded from worst to best")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / "learning_curves.png", dpi=150)


if __name__ == "__main__":
    main()
