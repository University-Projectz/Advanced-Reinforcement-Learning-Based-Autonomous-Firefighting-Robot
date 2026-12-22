# The real car

The same idea, on real hardware: a small car that learns to find a flame and drive to it.

## The car

An Arduino UNO, four motors and three flame sensors: left, front and right.
It has no camera and no map. All it knows is how strong the flame looks on each side.

## What it sees: 30 states

| What the sensors read | States |
|---|---|
| Each sensor reads *near*, *far* or *none* (3 × 3 × 3, without "none" on all three) | 26 |
| No flame anywhere: which part of the search the car is in | 4 |

The last four matter. Without them the car does not know how long it has been searching,
and it finds the flame far less often.

## What it can do

`Forward`, `Right`, `Left`, `Stop`

## Rewards

| Event | Reward |
|---|---|
| Reaches the flame | +50 |
| Stays at the flame | +50 |
| Gets closer | +10 |
| No clear change | −1 |
| Stops too early | −5 |
| Gets farther | −10 |
| Leaves the flame | −20 |

## Training in simulation

The car learns with [Q-Learning](algorithms.md#q-learning), first in its own simulation:
150,000 steps in an empty space of 1.5 to 3 metres.

Every episode is different: the strength of the flame, the speed of the car, the noise of the sensors,
the slip of the wheels, and sometimes a fake infrared lamp. This is called **domain randomization**.
It prepares the table for a real car whose exact numbers we do not know.

![The car's training program](assets/images/car_gui.png){ width="700" }

*The training program shows the car learning in 2D or 3D.*

## From simulation to Arduino

1. Train the car on the computer and save the table.
2. Export the table to a file the Arduino can read.
3. Upload it. The table has only 30 × 4 numbers, so it fits easily.
4. The car can keep learning on the floor. It saves what it learns every 25 steps, so it stays after the power is off.

## Results

Each agent was tested on the same 300 episodes **in the simulation**. Q-Learning is the mean of 5 training runs.

| Agent | Normal: found the flame | Hard: found the flame |
|---|---|---|
| Rule-based | 68.7% | 65.0% |
| **Q-Learning** | **84.9%** | **92.5%** |

*Hard* means a weaker flame, noisier sensors, more wheel slip and a fake infrared lamp in every episode.

## Run it

From the project root (all settings are in `Hardware_Car/Simulation/config.py`):

```bash
pip install -r requirements.txt
python Hardware_Car/Simulation/GUI/app.py                     # train in 2D/3D, save the model, export to Arduino
python Hardware_Car/Simulation/Experiments/train.py           # train 5 runs and write the results
python Hardware_Car/Simulation/Experiments/export_to_arduino.py
```

## On the real car

1. Lift the wheels and upload `Arduino/wiring_test/wiring_test.ino` (board: Arduino Uno).
   Open the Serial Monitor at 9600 and send `f`, `r`, `l`, `m`.
2. If a direction is wrong, flip `SWAP_FORWARD` or `SWAP_TURNS` in **both** sketches.
3. Upload `Arduino/rl_car/rl_car.ino`.

| Key | What it does |
|---|---|
| `m` | sensor readings, motors off (check the thresholds first) |
| `p` | load the table trained in the simulation |
| `t` | train on the car |
| `r` | run what was learned |
| `x` | stop |
| `h` | history as CSV |
| `q` | print the Q-table |
| `c` | clear the table |

With no USB, training starts 5 s after power on. The table is saved in EEPROM every 25 steps.
