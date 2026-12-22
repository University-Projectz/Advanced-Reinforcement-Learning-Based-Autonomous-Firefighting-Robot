# Program (GUI)

```bash
python Firefighting_RL_Software_Simulation/GUI/app.py
```

![The main window](assets/images/gui_single.png)

## Modes

| Mode | What it shows |
|---|---|
| **Single robot** | One robot with the agent you choose |
| **Two robots** | Two Q-Learning robots that share what they find |
| **Online RL** | The agent keeps learning while it drives |
| **Adaptive** | The building gets harder or easier by itself |
| **Learn from zero** | An empty table, trained in front of you |

## Controls

- **Agent:** Q-Learning, SARSA, Double DQN or Ensemble.
- **Run all from the same start:** every agent drives the same setup, one after the other.
- **Start / Pause, Step, Reset, New setup, Speed.**
- **Change the environment:** blocked door, small tank, heavy smoke, wet floor, crowded, new fire.
  These work while the robot is driving.

## Panels

- **Live decision panel:** the suggestion and confidence of every agent, and the final action.
- **Last transition:** state → action → reward → next state.
- **Finished episodes:** result, reward and steps of each episode.

## 3D view

The same episode drawn in 3D with OpenGL: shadows, fire light, smoke and water.
The 3D view only draws; the agents still act in the 2D environment.

![3D view](assets/images/gui_3d.png)
