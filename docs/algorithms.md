# Algorithms

Three agents learn the same task in three different ways. Each one is a file in
`Firefighting_RL_Software_Simulation/RL_Algorithms/`.

## The idea: how good is each action?

All three agents learn the same thing: a number called **Q(s, a)**. It answers one question:
*if I am in this situation and I take this action, how much reward will I collect from now on?*

Once these numbers are good, the decision is easy: take the action with the highest one.

At the start the numbers mean nothing, so the robot tries random actions (**exploration**).
As it learns, it uses what it knows more and more (**exploitation**).
The share of random actions is called **ε**.

## Q-Learning

A big table: one row for every situation (634,230) and one column for every action.
After every step, one number is corrected a little:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \big[\, r + \gamma \max_{a'} Q(s',a') - Q(s,a) \,\big]
$$

- **α** is how big the correction is.
- **γ** is how much the future counts (0.98).
- **r + γ max Q** is what the robot now believes the action is worth. It is called the **target**.

!!! example "Example"
    The old value is 10, the reward is −1, the best next action is worth 20, and α = 0.5.

    Target = −1 + 0.98 × 20 = 18.6

    New value = 10 + 0.5 × (18.6 − 10) = **14.3**

Q-Learning always assumes the best next action, even if the robot then does something random.
This is called **off-policy**.

## SARSA

The same table, with one difference: it uses the action the robot **really takes** next.

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \big[\, r + \gamma\, Q(s',a') - Q(s,a) \,\big]
$$

!!! example "The same example"
    This time the next action was a random one, worth only 5.

    Target = −1 + 0.98 × 5 = 3.9

    New value = 10 + 0.5 × (3.9 − 10) = **6.95**

The step is the same, but Q-Learning raises the value and SARSA lowers it,
because SARSA counts its own random mistakes. This is called **on-policy**.

## Double DQN

A table treats every situation separately. A neural network can see that two situations are similar,
so it can use what it learned in one of them in the other.

The network reads 133 numbers, passes them through two layers of 128 neurons,
and gives 5 values, one for each action.

$$
\text{target} = r + \gamma^{n}\, Q_{\text{target}}\big(s',\ \arg\max_{a'} Q_{\text{main}}(s',a')\big)
$$

The main network **chooses** the next action, and the target network **values** it.

| Part | Why it is there |
|---|---|
| Replay memory | Learns from old steps too, in random order |
| Target network | Keeps the target still while the network learns |
| Double | One network chooses and the other values, so the values are not exaggerated |
| 5-step returns (n = 5) | Rewards reach earlier steps faster |
| Huber loss, Adam | Keep the learning stable |

!!! info "Guided start"
    Trained alone in the varied building, the network stayed at 0% success after 7,000 episodes:
    random driving almost never completes a mission. In the first half of training,
    some episodes are therefore driven by the trained Q-Learning agent, with a share that
    falls from 100% to 0%. In the second half the network drives alone.

## Side by side

| | Q-Learning | SARSA | Double DQN |
|---|---|---|---|
| Stores | Table | Table | Neural network |
| Learns from | Best next action | Real next action | Best next action |
| Type | Off-policy | On-policy | Off-policy |
| Training episodes | 300,000 | 300,000 | 10,000 |
| Success, normal building | 100% | 98.3% | 98.3% |

The full comparison, with the modified buildings, is in [Results](results.md).

## Training settings

All values are in `Firefighting_RL_Software_Simulation/config.py`.

| Setting | Q-Learning and SARSA | Double DQN |
|---|---|---|
| Episodes | 300,000 | 10,000 |
| Discount γ | 0.98 | 0.98 |
| Learning rate | 0.4 → 0.02 | 5·10⁻⁴ → 10⁻⁴ |
| Exploration ε | 1 → 0.02 over 70% | 0.5 → 0.03 over 50% |
| Batch / memory | | 64 / 100,000 |
| Target update | | every 1,000 updates |

During training an episode may have a blocked door (40%), a one-spray tank (20%)
or a wetter floor. Heavy smoke and crowds are never used in training.

## Learning curves

![Learning curves](assets/images/learning_curves.png)

*Mean of three runs with different seeds; the band shows the lowest and highest run.*

## Why NumPy

The three agents are written from scratch in NumPy, without a ready-made reinforcement learning library.

- **Every step can be read.** The update rules above are the lines in the code.
- **The ensemble needs the Q-values** of every agent, and here they are easy to reach.
- **It is light.** The project runs without a large deep learning library.
