"""
Necto-style lookup-table action parser.

Despite the historical filename, this module now provides the discrete policy
action space used by training and live RLBot inference.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from rlgym.api.config.action_parser import ActionParser

from training.control_schemes import sanitize_action

CONTROL_DIM = 8


def make_lookup_table(control_mode: str = "grounded_basic") -> np.ndarray:
    if control_mode == "grounded_basic":
        actions = [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, -0.5, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0],
            [0.45, -0.5, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0],
            [0.45, 0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0],
        ]
        return np.asarray(actions, dtype=np.float32)

    if control_mode != "full":
        raise ValueError(f"Unknown control_mode: {control_mode}")

    actions = []
    for throttle in (-1, 0, 1):
        for steer in (-1, 0, 1):
            for boost in (0, 1):
                for handbrake in (0, 1):
                    if boost == 1 and throttle != 1:
                        continue
                    actions.append([throttle or boost, steer, 0, steer, 0, 0, boost, handbrake])

    for pitch in (-1, 0, 1):
        for yaw in (-1, 0, 1):
            for roll in (-1, 0, 1):
                for jump in (0, 1):
                    for boost in (0, 1):
                        if jump == 1 and yaw != 0:
                            continue
                        if pitch == roll == jump == 0:
                            continue
                        handbrake = jump == 1 and (pitch != 0 or yaw != 0 or roll != 0)
                        actions.append([boost, yaw, pitch, yaw, roll, jump, boost, handbrake])

    return np.asarray(actions, dtype=np.float32)


def decode_policy_action(action: np.ndarray | float | int, control_mode: str = "grounded_basic") -> np.ndarray:
    lookup_table = make_lookup_table(control_mode)
    action_array = np.asarray(action)

    if action_array.shape == (CONTROL_DIM,):
        return sanitize_action(action_array.astype(np.float32), control_mode=control_mode)

    if action_array.shape == ():
        index = int(action_array.item())
    elif action_array.ndim == 1 and action_array.shape[0] == 1:
        index = int(action_array[0])
    else:
        raise ValueError(f"Unsupported action shape {action_array.shape}")

    index = int(np.clip(index, 0, lookup_table.shape[0] - 1))
    return lookup_table[index].copy()


class LookupTableActionParser(ActionParser):
    def __init__(self, repeats: int = 8, control_mode: str = "grounded_basic"):
        self.repeats = max(1, int(repeats))
        self.control_mode = control_mode
        self.lookup_table = make_lookup_table(control_mode)
        self.num_actions = int(self.lookup_table.shape[0])

    def get_action_space(self, agent):
        return ("discrete", self.num_actions)

    def reset(self, agents: List, initial_state, shared_info: Dict[str, Any]) -> None:
        return None

    def parse_actions(self, actions: Dict, state, shared_info: Dict[str, Any]) -> Dict:
        del state, shared_info
        parsed = {}
        for agent_id, action in actions.items():
            parsed_action = decode_policy_action(action, control_mode=self.control_mode)
            parsed[agent_id] = np.repeat(parsed_action.reshape(1, CONTROL_DIM), self.repeats, axis=0)
        return parsed


# Backward compatibility for older imports.
ContinuousActionParser = LookupTableActionParser
