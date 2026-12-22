# Environment

`FireRescue-v0` is a Gymnasium environment: a building of 15 × 11 cells with four rooms
(A, B, C, D), a corridor, a water point and the robot's station.

![The building at the start of an episode](assets/images/initial_environment.png){ width="600" }

*The smoke is hidden here for the reader. Yellow: station. Blue: water point. Fires burn in some rooms.*

```python
import gymnasium as gym
import Environment  # registers FireRescue-v0

env = gym.make("FireRescue-v0")
obs, info = env.reset(seed=0)
```

## A partially observable problem

The robot does **not** know where the fires are. It only sees up to 4 cells through the smoke,
and not through walls. What it has seen so far is its **observation**: for each room,
*unknown*, *fire* or *clear*. This makes the problem a **POMDP**.

## Observation

=== "Tables (Q-Learning, SARSA)"

    One number that combines:

    | Part | Values |
    |---|---|
    | Robot cell | 87 |
    | Belief about the 4 rooms | 3⁴ = 81 |
    | Water | 0, 1, 2 |
    | Person next to the robot | none, or one of 4 sides |
    | Blocked door seen | none, or one of 5 doors |

    Total: **634,230** states.

=== "Network (Double DQN)"

    133 numbers: the same cell, belief, water and blocked-door information,
    plus the battery level and a 5 × 5 view around the robot.

## Actions

`Up`, `Down`, `Left`, `Right`, `Spray`

## Rewards

| Event | Reward |
|---|---|
| Every step | −1 |
| Bump into a wall | −3 |
| Hit a person | −8 |
| Drive into a fire | −10 |
| Spray with no fire near | −5 |
| Refill | +5 |
| Fire put out | +50 |
| Mission complete | +100 |
| Battery empty | −50 |

The rewards of one step are added. Putting out a fire gives $+50 - 1 = +49$.

## End of an episode

- **Success:** every fire is out and the robot is back at its station.
- **Failure:** the battery is empty after 130 steps.

## Challenging features

| Feature | What it does |
|---|---|
| Smoke | The robot sees at most 4 cells |
| Moving people | Two people walk randomly in the corridor |
| Water and battery | The tank holds 2 sprays, but there can be 3 fires |
| Slippery floor | A move goes sideways with 10% chance |
| Blocked doors | Debris can close a door |
| New fires | In 20% of episodes a safe room catches fire later |

<div class="grid" markdown>
![Smoke](assets/images/feature_smoke.png){ width="48%" }
![Moving people](assets/images/feature_people.png){ width="48%" }
![Blocked door](assets/images/feature_blocked_door.png){ width="48%" }
![Refilling](assets/images/feature_water.png){ width="48%" }
</div>

## Code

| File | Contents |
|---|---|
| `Environment/building.py` | Map, rooms, fires, doors, water point, stations, actions |
| `Environment/observations.py` | The two observation forms |
| `Environment/rewards.py` | Rewards and test conditions |
| `Environment/rescue_env.py` | The environment: `reset` and `step` |
