"""All settings of the project in one place.

Change a number here and every script uses it. The saved models were trained with
these values, so change the training settings only if you train again.
(The rewards are in Environment/rewards.py, the map in Environment/building.py.)
"""

from pathlib import Path

# ---------- Folders ----------
ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "Firefighting_RL_Software_Simulation"
MODELS = SOURCE / "models"  # the saved agents the program uses
RESULTS = SOURCE / "results"  # tables and graphs
TRAINING_LOGS = RESULTS / "training" / "logs"  # reward and success of every training episode
OTHER_SEEDS = RESULTS / "training" / "other_seeds"  # agents trained with seeds 1 and 2 (not used by the program)
BONUS = ROOT / "Bonus"
BONUS_MODELS = BONUS / "models"  # saved agents of the bonus parts
BONUS_RESULTS = BONUS / "results"  # tables and graphs, one folder per bonus part

# ---------- Environment (the normal building) ----------
SLIP = 0.1  # chance that a move goes sideways
PEOPLE = 2  # people walking in the corridor
SIGHT_RANGE = 4  # how many cells the robot sees through the smoke
BATTERY = 130  # steps before the battery is empty
REIGNITE = 0.2  # chance per episode that a safe room catches fire later

# Training mode ("varied"): every episode can be a little different.
VARIED_BLOCKED_DOOR = 0.4  # chance of one blocked door
VARIED_SMALL_TANK = 0.2  # chance of a one-spray tank
VARIED_SLIP = (0.1, 0.1, 0.2)  # the slip is chosen from these

# ---------- Q-Learning and SARSA ----------
GAMMA = 0.98  # discount: how much future rewards count
TABLE_EPISODES = 300_000
TABLE_ALPHA_START = 0.4  # learning rate, falls in a straight line ...
TABLE_ALPHA_END = 0.02  # ... to this value
EPSILON_END = 0.02  # random actions at the end of training
EPSILON_DECAY_SHARE = 0.7  # epsilon falls from 1 to EPSILON_END over this share of the episodes

# ---------- Double DQN ----------
DQN_EPISODES = 10_000
DQN_HIDDEN = 128  # neurons in each of the two hidden layers
DQN_LR = 5e-4  # learning rate (Adam) ...
DQN_LR_LATE = 1e-4  # ... and after this share of training:
DQN_LR_LATE_AFTER = 0.75
DQN_BATCH = 64
DQN_MEMORY = 100_000  # replay memory size
DQN_N_STEP = 5  # rewards added before using the network's estimate
DQN_TARGET_EVERY = 1000  # updates between copies to the target network
DQN_EPSILON_START = 0.5
DQN_EPSILON_END = 0.03
DQN_GUIDED_SHARE = 0.5  # Q-Learning drives some episodes in this first share of training
DQN_WARMUP = 2000  # experiences stored before learning starts
DQN_REWARD_SCALE = 0.02  # rewards are made smaller for the network
DQN_CHECK_EVERY = 500  # episodes between tests of the network (second half only)
DQN_CHECK_EPISODES = 100
DQN_CHECK_SEED = 500_000  # these seeds are never used in the evaluation

# ---------- Ensemble ----------
ENSEMBLE_TEMPERATURE = 8.0  # softmax temperature that turns Q-values into percentages

# ---------- Evaluation ----------
EVAL_EPISODES = 300  # starts per condition, the same for every agent
EVAL_SEED = 10_000

# ---------- Bonus: online RL ----------
ONLINE_ALPHA = 0.1
ONLINE_EPSILON = 0.02
ONLINE_EPISODES = 6000
ONLINE_CHANGE_AT = 500  # heavy smoke starts at this episode

# ---------- Bonus: adaptive environment ----------
LEVELS = [
    {"people": 0, "slip": 0.00, "sight": 5, "battery": 150},
    {"people": 2, "slip": 0.10, "sight": 4, "battery": 130},  # the training conditions
    {"people": 3, "slip": 0.20, "sight": 4, "battery": 120},
    {"people": 4, "slip": 0.30, "sight": 4, "battery": 105},
    {"people": 5, "slip": 0.40, "sight": 3, "battery": 95},
]
LEVEL_WINDOW = 10  # episodes between difficulty checks
LEVEL_UP = 0.8  # success at or above this makes it harder
LEVEL_DOWN = 0.5  # success at or below this makes it easier
ADAPTIVE_EPISODES = 400

# ---------- Bonus: two robots ----------
TEAM_ALONE_EPISODES = 80_000  # each robot first learns alone ...
TEAM_EPISODES = 100_000  # ... then both learn together,
TEAM_EPSILON_START = 0.3  # starting from this much exploration ...
TEAM_ALPHA_START = 0.3  # ... and this learning rate
TEAM_TEST_EPISODES = 500
