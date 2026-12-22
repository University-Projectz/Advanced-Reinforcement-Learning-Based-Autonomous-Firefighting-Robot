# Bonus features

## Multi-agent RL

Two robots start from different stations. Each has its own Q-table and reward, and they share
one map of the rooms. Each learns alone first (80,000 episodes), then both learn together (100,000).

| Team | Success | Steps (successful episodes) | Fires by robot 1 | Fires by robot 2 |
|---|---|---|---|---|
| One robot | 99.2% | 69.0 | 2.70 | |
| **Two robots** | **100%** | **38.1** | 0.90 | 1.71 |

![Two robots](assets/images/gui_two_robots_end.png)

## Online RL

The trained Q-Learning agent keeps updating its table after every step
(learning rate 0.1, 2% random actions). Heavy smoke starts after episode 500.
The fixed policy stays near 0%; the online agent recovers to about 90% without restarting.

![Online RL](assets/images/online_rl.png)

## Adaptive environment

Five difficulty levels change the number of people, the slip, the sight and the battery.
After every 10 episodes, 80% success or more makes it harder and 50% or less makes it easier.

| Level | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Success at fixed level | 96% | 99% | 98% | 65% | 0% |
| Episodes in the adaptive run (of 400) | 10 | 10 | 60 | 250 | 70 |

The level settles where the robot is challenged but not lost.

![Adaptive difficulty](assets/images/adaptive.png)

## 3D view

The same episode in 3D, with a free camera or a camera that follows the robot.

![Camera following the robot](assets/images/3d_follow.png){ width="500" }
