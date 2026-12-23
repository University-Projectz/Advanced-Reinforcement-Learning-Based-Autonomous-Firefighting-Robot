# Advanced RL-Based Autonomous Firefighting Robot

**A robot that learns, by itself, to find a fire and put it out.**

![The robot in the burning building](docs/assets/images/gui_3d.png)

It searches a burning building it cannot fully see, puts out the fires with limited water,
and returns to its station before the battery runs out. Nobody programmed the route:
it learned it with reinforcement learning. The same idea also runs on a real Arduino car.

https://github.com/user-attachments/assets/6c4e26fa-781f-4a27-8d73-d87bd334a009

*Watch it in full quality on [YouTube](https://youtu.be/ihOu6UpoRVM).*

**📖 Full documentation: [university-projectz.github.io/Advanced-Reinforcement-Learning-Based-Autonomous-Firefighting-Robot](https://university-projectz.github.io/Advanced-Reinforcement-Learning-Based-Autonomous-Firefighting-Robot/)**

## Highlights

- **Our own Gymnasium environment** (`FireRescue-v0`): smoke, moving people, a wet floor,
  blocked doors, limited water and a limited battery.
- **Three agents written from scratch in NumPy:** Q-Learning, SARSA and Double DQN.
- **An ensemble** that combines their decisions with a confidence-weighted vote.
- **A program** that shows every decision live, in 2D and 3D.
- **Bonus:** two cooperating robots, online RL and adaptive difficulty.
- **A real car:** trained in simulation, then loaded onto an Arduino.

## Results

Success over the same 300 test starts in the normal building, without random actions:

| Agent | Success | Average reward | Average steps |
|---|---|---|---|
| Random | 0% | −429.6 | 130.0 |
| Q-Learning | 100% | 149.8 | 69.5 |
| SARSA | 98.3% | 149.8 | 64.9 |
| Double DQN | 98.3% | 147.9 | 65.5 |
| **Ensemble** | 99% | **156.5** | **63.6** |

The results in five modified buildings are in [Results](https://university-projectz.github.io/Advanced-Reinforcement-Learning-Based-Autonomous-Firefighting-Robot/results/).

## Quick start

```bash
git clone https://github.com/University-Projectz/Advanced-Reinforcement-Learning-Based-Autonomous-Firefighting-Robot.git
cd Advanced-Reinforcement-Learning-Based-Autonomous-Firefighting-Robot
pip install -r requirements.txt
python Firefighting_RL_Software_Simulation/GUI/app.py
```

The trained models come with the project, so no training is needed.
More options, and the program of the real car, are in [Getting started](https://university-projectz.github.io/Advanced-Reinforcement-Learning-Based-Autonomous-Firefighting-Robot/getting-started/).

## Project structure

| Folder | Contents |
|---|---|
| `Firefighting_RL_Software_Simulation/` | The environment, the three agents, the ensemble and the program |
| `Bonus/` | Two cooperating robots, online RL and adaptive difficulty |
| `Hardware_Car/` | The Arduino code and the car's own simulation |
| `docs/` | The documentation site (MkDocs) |

## Documentation

| Page | |
|---|---|
| [Overview](https://university-projectz.github.io/Advanced-Reinforcement-Learning-Based-Autonomous-Firefighting-Robot/overview/) | The story of the project |
| [Environment](https://university-projectz.github.io/Advanced-Reinforcement-Learning-Based-Autonomous-Firefighting-Robot/environment/) | States, actions, rewards and the challenging features |
| [Algorithms](https://university-projectz.github.io/Advanced-Reinforcement-Learning-Based-Autonomous-Firefighting-Robot/algorithms/) | How each agent learns |
| [Ensemble](https://university-projectz.github.io/Advanced-Reinforcement-Learning-Based-Autonomous-Firefighting-Robot/ensemble/) | How the three agents vote |
| [Program (GUI)](https://university-projectz.github.io/Advanced-Reinforcement-Learning-Based-Autonomous-Firefighting-Robot/gui/) | The modes and panels of the program |
| [The real car](https://university-projectz.github.io/Advanced-Reinforcement-Learning-Based-Autonomous-Firefighting-Robot/real-car/) | From simulation to Arduino |

## The story

Version 1 of this robot won **third place in Egypt** in the Free Style (Adult) category
of the Robotics Championship Egypt 2025. [Read the story](https://university-projectz.github.io/Advanced-Reinforcement-Learning-Based-Autonomous-Firefighting-Robot/overview/).

## Acknowledgements

Thank you to **Dr. Sameh Zarif**, **Dr. Noha Mohamed** and **Eng. Shams Ashraf**.
[The people behind it](https://university-projectz.github.io/Advanced-Reinforcement-Learning-Based-Autonomous-Firefighting-Robot/overview/#the-people-behind-it).

## Authors

| **Mina Wagih** | **Amr Alaa** |
|:---:|:---:|
| [GitHub: MinaWagihz](https://github.com/MinaWagihz) | [GitHub: Amor296](https://github.com/Amor296) |

## License

© 2026 Mina Wagih. All rights reserved. See [LICENSE](LICENSE).
