"""Write the trained Q-Learning table to a C header for the Arduino sketch.

Run:  python Hardware_Car/Simulation/Experiments/export_to_arduino.py   (after train.py)
The program in GUI/app.py uses export() for its "Export to Arduino" button.
"""

import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # Hardware_Car/Simulation

from config import ARDUINO_SKETCH, MODEL_FILE, MODELS, SEARCH_PHASE_STEPS, SEARCH_PHASES


def arduino_mismatch():
    """Return a message if the Arduino sketch does not use the same search phases as config.py, else None."""
    code = (ARDUINO_SKETCH / "rl_car.ino").read_text()
    found = {}
    for name in ("SEARCH_PHASES", "SEARCH_PHASE_STEPS"):
        match = re.search(rf"{name}\s*=\s*(\d+)", code)
        if match is None:
            return f"rl_car.ino has no {name}."
        found[name] = int(match.group(1))
    wanted = {"SEARCH_PHASES": SEARCH_PHASES, "SEARCH_PHASE_STEPS": SEARCH_PHASE_STEPS}
    if found != wanted:
        return f"rl_car.ino uses {found}, but config.py uses {wanted}."
    return None


def export(table, path=ARDUINO_SKETCH / "pretrained.h"):
    """Save the Q-table as Q-values x 10 and return the file path."""
    q = np.rint(np.asarray(table) * 10).astype(int)
    assert abs(q).max() < 32768
    n = len(q)
    rows = ",\n".join("  {" + ", ".join(map(str, r)) + "}" for r in q)
    path.write_text(
        "// Made by export_to_arduino.py - Q-values x 10.\n"
        f"// Rows: {n} states. Columns: forward, right, left, stop.\n"
        f"const int PRETRAINED[{n}][4] PROGMEM = {{\n{rows}\n}};\n"
    )
    return path


if __name__ == "__main__":
    problem = arduino_mismatch()
    if problem:
        sys.exit(f"Not exported: {problem}")
    print(f"saved {export(np.load(MODELS / MODEL_FILE))}")
