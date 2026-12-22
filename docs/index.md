# Advanced RL-Based Autonomous Firefighting Robot

**A robot that learns, by itself, to find a fire and put it out.**

It searches a burning building it cannot fully see, puts out the fires with limited water,
and returns to its station before the battery runs out. Nobody programmed the route:
it learned it with reinforcement learning. The same idea also runs on a real car.

[Get started](getting-started.md){ .md-button .md-button--primary }
[Read the story](overview.md){ .md-button }
[Watch the demo](https://youtu.be/ihOu6UpoRVM){ .md-button }

<div class="video">
  <iframe src="https://www.youtube-nocookie.com/embed/ihOu6UpoRVM" title="Demo video"
    allow="accelerometer; encrypted-media; gyroscope; picture-in-picture; fullscreen" allowfullscreen></iframe>
</div>

## At a glance

<div class="stats" markdown>
<div><strong>99%</strong><span>success of the ensemble in the normal building</span></div>
<div><strong>3 + 1</strong><span>learning agents and an ensemble</span></div>
<div><strong>30</strong><span>states on the real car</span></div>
<div><strong>3rd</strong><span>place in Egypt, Robotics Championship 2025</span></div>
</div>

## Explore

<div class="grid cards" markdown>

-   **[The environment](environment.md)**

    ---

    A burning building with smoke, moving people and limited water.

-   **[The algorithms](algorithms.md)**

    ---

    Q-Learning, SARSA and Double DQN, written from scratch.

-   **[The ensemble](ensemble.md)**

    ---

    Three agents vote on every move.

-   **[The program](gui.md)**

    ---

    Watch every decision, in 2D and 3D.

-   **[Results](results.md)**

    ---

    Six buildings, 300 tests each.

-   **[The real car](real-car.md)**

    ---

    From simulation to Arduino.

</div>

## Quick start

```bash
conda env create -f conda-environment.yml
conda activate firefighting-robot
python Firefighting_RL_Software_Simulation/GUI/app.py
```

The trained models come with the project, so no training is needed.
