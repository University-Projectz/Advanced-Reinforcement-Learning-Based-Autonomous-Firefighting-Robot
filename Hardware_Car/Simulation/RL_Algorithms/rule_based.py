"""Hand-written if/else rules: the baseline that does not learn."""

from config import SEARCH_PHASES
from Environment.flame_env import FORWARD, LEFT, NO_FLAME, RIGHT, STOP


class RuleBased:
    name = "Rule-based"

    def best_action(self, state):
        if state >= NO_FLAME:  # no flame
            if SEARCH_PHASES:  # spin for a while, then drive to look from another place
                return FORWARD if state == NO_FLAME + SEARCH_PHASES - 1 else RIGHT
            return LEFT if state == NO_FLAME + 1 else RIGHT  # keep turning the same way
        left, front, right = state // 9, state // 3 % 3, state % 3  # 0 = near, 1 = far, 2 = none
        if front == 0:
            return STOP
        if front == 1:
            return FORWARD
        return RIGHT if right < left else LEFT
