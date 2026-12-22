# Project structure

```
├── Firefighting_RL_Software_Simulation/
│   ├── config.py              all settings in one place
│   ├── Environment/
│   │   ├── building.py        map, rooms, fires, doors, actions
│   │   ├── observations.py    what the robot knows
│   │   ├── rewards.py         rewards and test conditions
│   │   └── rescue_env.py      the Gymnasium environment
│   ├── RL_Algorithms/
│   │   ├── q_learning.py
│   │   ├── sarsa.py
│   │   ├── double_dqn.py
│   │   ├── ensemble.py
│   │   ├── tabular.py         shared part of the two table agents
│   │   └── random_agent.py    baseline
│   ├── GUI/
│   │   ├── app.py             the window and controls
│   │   ├── scene.py           2D drawing
│   │   └── scene3d.py         3D drawing (OpenGL)
│   ├── Experiments/
│   │   ├── train.py           trains the three agents
│   │   └── evaluate.py        tests them and writes results/
│   ├── models/                saved agents used by the program
│   └── results/               tables, graphs
│       └── training/logs/     reward and success of every training episode
├── Bonus/
│   ├── Multi_Agent_RL/
│   ├── Online_RL/
│   ├── Adaptive_Environment/
│   ├── models/                saved agents of the bonus parts
│   └── results/               tables and graphs, one folder per bonus part
├── Hardware_Car/              the Arduino car: its code, simulation and results
├── docs/                      this documentation
├── mkdocs.yml
├── pyproject.toml             code style settings (ruff)
├── requirements.txt
└── conda-environment.yml
```

## How the parts work together

```
building.py ─┐
rewards.py ──┼─► rescue_env.py ─► train.py ─► models/
observations.py ┘                                 │
                                                  ▼
                              ensemble.py ◄── the three agents
                                   │
                                   ▼
                                 app.py
```

## Code style

The code is checked and formatted with [ruff](https://docs.astral.sh/ruff/). The settings are in `pyproject.toml`.
Run these before you share a change:

```bash
ruff check . --fix     # find mistakes and sort the imports
ruff format .          # format the code
```

## This documentation

```bash
mkdocs serve        # open http://127.0.0.1:8000
mkdocs build        # writes the site into site/
```
