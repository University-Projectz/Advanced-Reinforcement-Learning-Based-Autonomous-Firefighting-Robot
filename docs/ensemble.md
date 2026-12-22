# Ensemble

The ensemble does not learn. At every step it asks the three trained agents and combines their answers.

## How it works

1. **Same scale.** Each agent's Q-values are turned into percentages with a softmax
   (temperature 8), because the agents use different scales.
2. **Add the confidence.** For every action, the percentages of the three agents are added.
3. **Add the votes.** Each agent also gives one full vote to its favorite action.
4. **Choose.** The action with the highest total is executed.

$$
\text{score}(a) = \frac{1}{2N} \sum_{i=1}^{N} \Big( p_i(a) + [\, a = \arg\max p_i \,] \Big)
$$

A confident agent counts more than an unsure one.

## Example

Setup 7, step 13. The robot is in room A, which is clear, with one spray left.

![The agents disagree](assets/images/gui_disagreement.png)

| Agent | Up | Down | Left | Right | Spray | Choice |
|---|---|---|---|---|---|---|
| Q-Learning | 17% | 28% | 20% | **35%** | 0% | Right |
| SARSA | 19% | **37%** | 19% | 25% | 0% | Down |
| Double DQN | 29% | **33%** | 10% | 28% | 0% | Down |

- **Down:** 0.28 + 0.37 + 0.33 = 0.98, plus 2 votes → 2.98
- **Right:** 0.35 + 0.25 + 0.28 = 0.88, plus 1 vote → 1.88
- **Up:** 0.65 · **Left:** 0.49

Divided by 6: Down **50%**, Right 31%, Up 11%, Left 8%. The ensemble chooses **Down**.

## When it helps, and when it does not

- **Helps** on a wet floor and in a crowd: the other agents outvote one wrong suggestion.
- **Hurts** with the blocked door to room A: Double DQN is confident and wrong there,
  so the ensemble falls to 56.7%, below Q-Learning (76.7%).
