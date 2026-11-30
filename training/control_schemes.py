"""
Shared action sanitization for training and live RLBot play.

For early ground-play training we intentionally restrict controls so the policy
focuses on throttle, steering, and selective boost instead of learning degenerate
behaviors with jump, aerial torque, and handbrake.
"""

from __future__ import annotations

import numpy as np


def sanitize_action(action: np.ndarray, control_mode: str = "grounded_basic") -> np.ndarray:
    action = np.asarray(action, dtype=np.float32).copy()

    if control_mode == "full":
        action[5] = 1.0 if action[5] > 0.5 else 0.0
        action[6] = 1.0 if action[6] > 0.5 else 0.0
        action[7] = 1.0 if action[7] > 0.5 else 0.0
        return action

    if control_mode == "grounded_basic":
        sanitized = np.zeros(8, dtype=np.float32)
        # In the early forward-only curriculum, use throttle magnitude as drive intent
        # so saturated negative throttle does not translate into a stationary bot.
        sanitized[0] = float(np.clip(abs(action[0]), 0.0, 1.0))

        steer = float(np.clip(action[1], -1.0, 1.0))
        if abs(steer) < 0.15:
            steer = 0.0
        steer = float(np.clip(steer, -0.5, 0.5))

        # Prevent early-stage policies from locking into high-throttle donut behavior.
        if abs(steer) > 0.35:
            sanitized[0] = min(sanitized[0], 0.45)

        sanitized[1] = steer
        # Keep boost disabled in Stage 0.5 until the bot can drive at the ball cleanly.
        sanitized[6] = 0.0
        return sanitized

    raise ValueError(f"Unknown control_mode: {control_mode}")
