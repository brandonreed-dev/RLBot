"""Modular reward function library for Rocket League bot training."""

from rewards.base import BaseReward, RewardFunction
from rewards.ball_rewards import BallTouchReward, BallVelocityReward, GoalReward
from rewards.boost_rewards import BoostPickupReward
from rewards.aerial_rewards import AerialContactReward
from rewards.combat_rewards import DemoReward, SaveReward
from rewards.positioning_rewards import PositioningReward
from rewards.combined import CombinedReward, build_reward_from_config

__all__ = [
    "BaseReward",
    "RewardFunction",
    "BallTouchReward",
    "BallVelocityReward",
    "GoalReward",
    "BoostPickupReward",
    "AerialContactReward",
    "DemoReward",
    "SaveReward",
    "PositioningReward",
    "CombinedReward",
    "build_reward_from_config",
]