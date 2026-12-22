"""Test every agent on the same 300 starts, in the normal and in the modified building.

Run:  python Firefighting_RL_Software_Simulation/Experiments/evaluate.py
      (writes results/comparison.csv and the graphs)
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # Firefighting_RL_Software_Simulation

from config import EVAL_EPISODES, EVAL_SEED, MODELS, RESULTS, TRAINING_LOGS
from Environment.rescue_env import FireRescueEnv
from Environment.rewards import CONDITIONS
from RL_Algorithms import ALGORITHMS, Ensemble, RandomAgent

COLORS = {"Q-Learning": "#2a6fbb", "SARSA": "#8a5cc2", "Double DQN": "#2f9a6b", "Ensemble": "#e8662a"}


def evaluate(agent, condition):
    """Return average reward, success % and average steps."""
    env, rows = FireRescueEnv(observation="table", **CONDITIONS[condition]), []
    for e in range(EVAL_EPISODES):
        env.reset(seed=EVAL_SEED + e)
        total = 0.0
        while not env.done:
            total += env.step_all([int(agent.q_values(env).argmax())])[0]
        rows.append((total, 100 * env.success, env.steps))
    return np.mean(rows, axis=0)


def compare(agents):
    table = {}
    for agent in agents:
        for condition in CONDITIONS:
            table[agent.name, condition] = evaluate(agent, condition)
            print(f"{agent.name:12s} {condition:13s}", np.round(table[agent.name, condition], 1), flush=True)
    return table


def plot_training():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
    for ax, cls in zip(axes, ALGORITHMS):
        runs = [np.load(f)["reward"] for f in sorted(TRAINING_LOGS.glob(f"{cls.file[:-4]}_seed*.npz"))]
        window = len(runs[0]) // 50
        smooth = np.array([np.convolve(r, np.ones(window) / window, "valid") for r in runs])
        x = np.arange(window, len(runs[0]) + 1) / 1000
        ax.plot(x, smooth.mean(0), color=COLORS[cls.name])
        ax.fill_between(x, smooth.min(0), smooth.max(0), color=COLORS[cls.name], alpha=0.18, lw=0)
        ax.set(title=cls.name, xlabel="Training episodes (thousands)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Episode reward (moving average)")
    fig.tight_layout()
    fig.savefig(RESULTS / "learning_curves.png", dpi=150)


def plot_conditions(table):
    plt.figure(figsize=(10, 3.6))
    for k, (name, color) in enumerate(COLORS.items()):
        bars = plt.bar(
            np.arange(len(CONDITIONS)) + k * 0.2, [table[name, c][1] for c in CONDITIONS], 0.19, color=color, label=name
        )
        plt.bar_label(bars, fmt="%.0f", fontsize=7)
    plt.xticks(np.arange(len(CONDITIONS)) + 0.3, list(CONDITIONS))
    plt.ylabel("Success %")
    plt.ylim(0, 118)
    plt.legend(ncols=4, loc="upper center", fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS / "conditions.png", dpi=150)


def main():
    trained = [cls().load(MODELS / cls.file) for cls in ALGORITHMS]
    table = compare([RandomAgent(0), *trained, Ensemble(trained)])
    with open(RESULTS / "comparison.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agent", "condition", "average_reward", "success_rate", "average_steps"])
        w.writerows([*key, *np.round(v, 1)] for key, v in table.items())
    plot_training()
    plot_conditions(table)


if __name__ == "__main__":
    main()
