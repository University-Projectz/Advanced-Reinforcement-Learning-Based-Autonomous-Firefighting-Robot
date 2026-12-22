# Results

Every agent was tested without random actions on the **same 300 starts** in each condition.
These starts were never used for training. Run `python Firefighting_RL_Software_Simulation/Experiments/evaluate.py` to repeat it.

## Normal building

| Agent | Average reward | Success | Average steps |
|---|---|---|---|
| Random | −429.6 | 0% | 130.0 |
| Q-Learning | 149.8 | **100%** | 69.5 |
| SARSA | 149.8 | 98.3% | 64.9 |
| Double DQN | 147.9 | 98.3% | 65.5 |
| **Ensemble** | **156.5** | 99% | **63.6** |

## Modified buildings

Success rate (best in bold):

| Condition | Q-Learning | SARSA | Double DQN | Ensemble |
|---|---|---|---|---|
| Normal | **100%** | 98.3% | 98.3% | 99% |
| Blocked door | **76.7%** | 74% | 0% | 56.7% |
| Small tank | **99.7%** | 99.3% | 97.3% | **99.7%** |
| Heavy smoke | 0.7% | 0% | **24.3%** | 0.7% |
| Wet floor | 94.7% | 95.7% | 95% | **97.7%** |
| Crowded | 94% | 95.7% | 91.3% | **98.3%** |

![Success in each condition](assets/images/conditions.png)

## What we learn

- The three agents are close in the normal building.
- The ensemble is best on a wet floor and in a crowd.
- An ensemble is not always better: with the blocked door, Double DQN pulls it down.
- Heavy smoke was never seen in training, so all agents fail. With [online RL](bonus.md#online-rl)
  Q-Learning recovers to about 90%.
