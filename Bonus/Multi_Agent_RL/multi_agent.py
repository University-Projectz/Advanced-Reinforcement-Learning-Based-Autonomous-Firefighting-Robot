"""Bonus: two cooperating robots (independent Q-learners).

Both robots work in the same building, share what they see by radio, and each
has its own Q-table and its own reward. The mission ends when all fires are out
and both robots are home. Each robot first learns alone from its own station,
then they learn together.

Run:  python multi_agent.py    (trains, saves Bonus/models/robot_1, robot_2
                                and Bonus/results/multi_agent_rl/multi_agent.csv)
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Firefighting_RL_Software_Simulation"))

from config import (
    BONUS_MODELS,
    BONUS_RESULTS,
    EPSILON_DECAY_SHARE,
    EPSILON_END,
    MODELS,
    TABLE_ALPHA_END,
    TABLE_ALPHA_START,
    TEAM_ALONE_EPISODES,
    TEAM_ALPHA_START,
    TEAM_EPISODES,
    TEAM_EPSILON_START,
    TEAM_TEST_EPISODES,
)
from Environment.building import N_ACTIONS, STATIONS
from Environment.rescue_env import FireRescueEnv
from RL_Algorithms import QLearning

FILES = ["robot_1.npz", "robot_2.npz"]


def load_team():
    return [QLearning().load(BONUS_MODELS / f) for f in FILES]


def learn_alone(station, episodes, seed):
    agent, env = QLearning(), FireRescueEnv(observation="table", stations=[station])
    env.reset(seed=seed)
    for e in range(episodes):
        agent.epsilon = max(EPSILON_END, 1 - e / (EPSILON_DECAY_SHARE * episodes))
        agent.alpha = max(TABLE_ALPHA_END, TABLE_ALPHA_START * (1 - e / episodes))
        env.reset()
        s = env.table_state()
        while not env.done:
            a = env.rng.randrange(N_ACTIONS) if env.rng.random() < agent.epsilon else int(agent.q[s].argmax())
            r = env.step_all([a])[0]
            s2 = env.table_state()
            agent.learn(s, a, r, s2, None, env.done)
            s = s2
    return agent


def train(episodes=TEAM_EPISODES, seed=0):
    import numpy as np

    team = [learn_alone(station, TEAM_ALONE_EPISODES, seed) for station in STATIONS]
    env = FireRescueEnv(robots=2, observation="table")
    env.reset(seed=seed)
    rng, wins = env.rng, []
    for e in range(episodes):
        epsilon = max(EPSILON_END, TEAM_EPSILON_START * (1 - e / (EPSILON_DECAY_SHARE * episodes)))
        for agent in team:
            agent.alpha = max(TABLE_ALPHA_END, TEAM_ALPHA_START * (1 - e / episodes))
        env.reset()
        states = [env.table_state(i) for i in (0, 1)]
        while not env.done:
            actions = [
                rng.randrange(N_ACTIONS) if rng.random() < epsilon else int(t.q[s].argmax())
                for t, s in zip(team, states)
            ]
            parked = list(env.parked)
            rewards = env.step_all(actions)
            new = [env.table_state(i) for i in (0, 1)]
            for i in (0, 1):
                if parked[i]:
                    continue
                team[i].learn(states[i], actions[i], rewards[i], new[i], None, env.done or env.parked[i])
            states = new
        wins.append(env.success)
    print("last 5% success while training:", 100 * np.mean(wins[-episodes // 20 :]))
    BONUS_MODELS.mkdir(parents=True, exist_ok=True)
    for agent, file in zip(team, FILES):
        agent.save(BONUS_MODELS / file)
    return team


def main(test=TEAM_TEST_EPISODES):
    import csv

    import numpy as np

    team = train()
    single = QLearning().load(MODELS / QLearning.file)
    rows = []
    for name, agents in (("One robot", [single]), ("Two robots", team)):
        env, wins, steps, fires = FireRescueEnv(robots=len(agents), observation="table"), [], [], []
        for e in range(test):
            env.reset(seed=40_000 + e)
            while not env.done:
                env.step_all([int(a.q_values(env, i).argmax()) for i, a in enumerate(agents)])
            wins.append(env.success)
            fires.append(env.put_out + [0] * (2 - len(agents)))
            if env.success:
                steps.append(env.steps)
        rows.append([name, round(100 * np.mean(wins), 1), round(np.mean(steps), 1), *np.round(np.mean(fires, 0), 2)])
        print(rows[-1])
    here = BONUS_RESULTS / "multi_agent_rl"
    here.mkdir(parents=True, exist_ok=True)
    with open(here / "multi_agent.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["team", "success", "steps_when_successful", "fires_by_robot_1", "fires_by_robot_2"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
