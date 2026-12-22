# Getting started

Three steps to see the robot working. No training is needed: the trained models come with the project.

## 1. Download the project

```bash
git clone https://github.com/University-Projectz/Advanced-Reinforcement-Learning-Based-Autonomous-Firefighting-Robot.git
cd Advanced-Reinforcement-Learning-Based-Autonomous-Firefighting-Robot
```

## 2. Install

=== "Conda (recommended)"

    ```bash
    conda env create -f conda-environment.yml
    conda activate firefighting-robot
    ```

=== "pip"

    Python 3.13 is recommended.

    ```bash
    pip install -r requirements.txt
    ```

## 3. Run

```bash
python Firefighting_RL_Software_Simulation/GUI/app.py
```

![The program](assets/images/gui_single.png)

Press **Start** and watch the robot search the building.

To open the program of the real car:

```bash
python Hardware_Car/Simulation/GUI/app.py
```

## Other commands

| Command | What it does | Time |
|---|---|---|
| `python Firefighting_RL_Software_Simulation/Experiments/evaluate.py` | Tests every agent and rewrites the tables and graphs in `Firefighting_RL_Software_Simulation/results/` | a few minutes |
| `python Firefighting_RL_Software_Simulation/Experiments/train.py 0` | Trains the three agents again and replaces `Firefighting_RL_Software_Simulation/models/` | about 20 minutes |
| `python Bonus/Online_RL/online_rl.py` | Online learning against a fixed policy | about 1 minute |
| `python Bonus/Adaptive_Environment/adaptive.py` | Automatic difficulty against fixed difficulty | about 1 minute |
| `python Bonus/Multi_Agent_RL/multi_agent.py` | Trains and tests the two robots | about 5 minutes |

!!! note "Settings"
    Every number used in training and testing is in `Firefighting_RL_Software_Simulation/config.py`.
    The rewards are in `Firefighting_RL_Software_Simulation/Environment/rewards.py`.
