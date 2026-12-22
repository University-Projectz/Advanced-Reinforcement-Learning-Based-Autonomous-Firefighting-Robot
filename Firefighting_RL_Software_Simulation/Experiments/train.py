"""Train the three agents and save them in models.

Run:  python Firefighting_RL_Software_Simulation/Experiments/train.py [seed ...]   (not needed to run the GUI)
Seed 0 is saved; the other seeds are only for checking that training is stable.
"""

import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # Firefighting_RL_Software_Simulation

from config import (
    DQN_CHECK_EPISODES,
    DQN_CHECK_EVERY,
    DQN_CHECK_SEED,
    DQN_EPISODES,
    DQN_EPSILON_START,
    DQN_GUIDED_SHARE,
    DQN_LR_LATE,
    DQN_LR_LATE_AFTER,
    DQN_WARMUP,
    EPSILON_DECAY_SHARE,
    MODELS,
    OTHER_SEEDS,
    TABLE_ALPHA_END,
    TABLE_ALPHA_START,
    TABLE_EPISODES,
    TRAINING_LOGS,
)
from Environment.building import N_ACTIONS
from Environment.rescue_env import FireRescueEnv
from Environment.rewards import REWARDS
from RL_Algorithms import DQN, QLearning, Sarsa


def train_table(cls, seed, episodes=TABLE_EPISODES):
    agent, env = cls(seed=seed), FireRescueEnv(observation="table", varied=True)
    totals, wins = [], []
    s, _ = env.reset(seed=seed)
    rng = env.rng

    def choose(state):
        if rng.random() < agent.epsilon:
            return rng.randrange(N_ACTIONS)
        return int(agent.q[state].argmax())

    for episode in range(episodes):
        agent.epsilon = max(agent.eps_min, 1 - episode / (EPSILON_DECAY_SHARE * episodes))
        agent.alpha = max(TABLE_ALPHA_END, TABLE_ALPHA_START * (1 - episode / episodes))  # big steps first, small later
        if episode:
            s, _ = env.reset()
        a, total, done = choose(s), 0.0, False
        while not done:
            s2, r, done, _, _ = env.step(a)
            a2 = choose(s2)
            agent.learn(s, a, r, s2, a2, done)
            s, a, total = s2, a2, total + r
        totals.append(total)
        wins.append(env.success)
    return agent, totals, wins


def test_success(agent, episodes=DQN_CHECK_EPISODES):
    """Success rate without random actions. These seeds are not used in evaluate.py."""
    env, wins = FireRescueEnv(observation="table", varied=True), 0
    for e in range(episodes):
        env.reset(seed=DQN_CHECK_SEED + e)
        while not env.done:
            env.step_all([int(agent.q_values(env).argmax())])
        wins += env.success
    return wins / episodes


def train_dqn(seed, guide, episodes=DQN_EPISODES):
    """`guide` is the trained Q-Learning agent. It drives some of the early episodes, so the
    replay memory contains finished missions. Later the network drives alone."""
    agent, env = DQN(seed=seed), FireRescueEnv(varied=True)
    totals, wins, step, best, best_net = [], [], 0, -1.0, None
    s, _ = env.reset(seed=seed)
    for episode in range(episodes):
        agent.epsilon = max(agent.eps_min, DQN_EPSILON_START * (1 - episode / (DQN_GUIDED_SHARE * episodes)))
        guided = agent.rng.random() < 1 - episode / (DQN_GUIDED_SHARE * episodes)
        if episode > DQN_LR_LATE_AFTER * episodes:
            agent.lr = DQN_LR_LATE
        if episode:
            s, _ = env.reset()
        total, done, recent = 0.0, False, deque()
        while not done:
            if agent.rng.random() < agent.epsilon:
                a = int(agent.rng.integers(N_ACTIONS))
            elif guided:
                a = int(guide.q_values(env).argmax())
            else:
                a = int(agent.forward(agent.net, s)[2].argmax())
            s2, r, done, _, _ = env.step(a)
            total += r
            timeout = done and not env.success  # an empty battery is treated as a time limit,
            if timeout:  # not as a result of the last action
                r -= REWARDS["battery empty"]
            recent.append((s, a, r))
            while recent and (done or len(recent) == agent.n_step):
                g = sum(x[2] * agent.gamma**k for k, x in enumerate(recent))
                agent.remember(recent[0][0], recent[0][1], g, s2, 0.0 if env.success else agent.gamma ** len(recent))
                recent.popleft()
            step += 1
            if agent.size > DQN_WARMUP and step % 2 == 0:
                agent.update()
            s = s2
        totals.append(total)
        wins.append(env.success)
        if episode >= 0.5 * episodes and (episode + 1) % DQN_CHECK_EVERY == 0:  # keep the best network so far
            score = test_success(agent)
            print(f"  DQN seed {seed} episode {episode + 1}: {score:.0%}", flush=True)
            if score > best:
                best, best_net = score, [p.copy() for p in agent.net]
    if best_net is not None:
        agent.net = best_net
    return agent, totals, wins


def main():
    MODELS.mkdir(exist_ok=True)
    TRAINING_LOGS.mkdir(parents=True, exist_ok=True)
    for seed in [int(a) for a in sys.argv[1:]] or [0]:
        guide = None  # the trained Q-Learning agent, which guides Double DQN at the start
        for cls in (QLearning, Sarsa, DQN):
            start = time.time()
            agent, totals, wins = train_dqn(seed, guide) if cls is DQN else train_table(cls, seed)
            if cls is QLearning:
                guide = agent
            stem = cls.file[:-4]
            np.savez_compressed(
                TRAINING_LOGS / f"{stem}_seed{seed}.npz", reward=np.array(totals, np.float32), success=np.array(wins)
            )
            folder = MODELS if seed == 0 else OTHER_SEEDS
            folder.mkdir(parents=True, exist_ok=True)
            agent.save(folder / (cls.file if seed == 0 else f"{stem}_seed{seed}.npz"))
            n = len(wins) // 20
            print(
                f"{cls.name} seed {seed}: last 5% reward {np.mean(totals[-n:]):.1f}, "
                f"success {100 * np.mean(wins[-n:]):.1f}%, {time.time() - start:.0f} s",
                flush=True,
            )


if __name__ == "__main__":
    main()
