"""Rewards of the environment, and the test conditions used in the report and the GUI.

The rewards of one step are added: for example putting out a fire gives +50 - 1 = +49.
"""

REWARDS = {
    "step": -1,
    "bump": -3,
    "person": -8,
    "burn": -10,
    "wasted spray": -5,
    "fire out": 50,
    "refill": 5,
    "mission complete": 100,
    "battery empty": -50,
}

# The test conditions used in the report and in the GUI.
CONDITIONS = {
    "Normal": {},
    "Blocked door": {"debris": [(3, 4)]},
    "Small tank": {"capacity": 1},
    "Heavy smoke": {"sight": 1},
    "Wet floor": {"slip": 0.3},
    "Crowded": {"people": 5},
}
