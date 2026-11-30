"""
Combined reward function that aggregates multiple reward components.
"""

from typing import Dict, Any, Optional, List
import yaml
from rewards.base import BaseReward
from rewards.ball_rewards import (
    BallApproachReward,
    BallPlayerDistanceReward,
    BallOrbitPenaltyReward,
    TurningRatePenaltyReward,
    TurningWithoutProgressPenaltyReward,
    BallGoalDistanceReward,
    BallTouchReward,
    BallVelocityReward,
    GoalReward,
    PlayerToBallVelocityReward,
)
from rewards.boost_rewards import BoostPickupReward, BoostWastedReward
from rewards.aerial_rewards import AerialContactReward
from rewards.combat_rewards import DemoReward, SaveReward
from rewards.positioning_rewards import (
    FacingBallReward,
    FlipWastedReward,
    PlayerQualityDeltaReward,
    PositioningReward,
    SpeedReward,
    StateQualityDeltaReward,
)


# Registry of available reward functions
REWARD_REGISTRY = {
    "ball_touch": BallTouchReward,
    "ball_approach": BallApproachReward,
    "ball_distance": BallPlayerDistanceReward,
    "player_velocity_toward_ball": PlayerToBallVelocityReward,
    "ball_orbit_penalty": BallOrbitPenaltyReward,
    "turning_rate_penalty": TurningRatePenaltyReward,
    "turning_without_progress_penalty": TurningWithoutProgressPenaltyReward,
    "ball_velocity_toward_goal": BallVelocityReward,
    "ball_goal_distance_delta": BallGoalDistanceReward,
    "goal_scored": GoalReward,
    "goal_conceded": GoalReward,  # Alias - handled by GoalReward
    "boost_pickup": BoostPickupReward,
    "aerial_contact": AerialContactReward,
    "demo": DemoReward,
    "save": SaveReward,
    "positioning_knn": PositioningReward,
    "state_quality_delta": StateQualityDeltaReward,
    "player_quality_delta": PlayerQualityDeltaReward,
    "speed": SpeedReward,
    "facing_ball": FacingBallReward,
    "flip_wasted": FlipWastedReward,
    "boost_wasted": BoostWastedReward,
}


class CombinedReward(BaseReward):
    """
    Combines multiple reward functions into a single reward.
    
    Each component is weighted independently, allowing for easy tuning
    via configuration files.
    """
    
    def __init__(
        self,
        reward_functions: List[BaseReward],
        name: str = "combined_reward",
    ):
        """
        Initialize combined reward.
        
        Args:
            reward_functions: List of reward function instances
            name: Name for this combined reward
        """
        super().__init__(weight=1.0, name=name)
        self.reward_functions = reward_functions
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        """
        Compute combined reward from all components.
        
        Args:
            state: Current game state
            prev_state: Previous game state
        
        Returns:
            Sum of all weighted reward components
        """
        total_reward = 0.0
        
        for reward_fn in self.reward_functions:
            reward = reward_fn(state, prev_state)
            total_reward += reward
        
        return total_reward

    def compute_components(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> tuple[float, Dict[str, float]]:
        """
        Compute the total reward and per-component breakdown in a single pass.
        """
        total_reward = 0.0
        breakdown: Dict[str, float] = {}

        for reward_fn in self.reward_functions:
            reward = reward_fn(state, prev_state)
            breakdown[reward_fn.name] = reward
            total_reward += reward

        return total_reward, breakdown
    
    def reset(self):
        """Reset all reward functions."""
        for reward_fn in self.reward_functions:
            reward_fn.reset()
    
    def get_reward_breakdown(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        """
        Get individual reward values for logging/debugging.
        
        Args:
            state: Current game state
            prev_state: Previous game state
        
        Returns:
            Dictionary mapping reward names to values
        """
        _, breakdown = self.compute_components(state, prev_state)
        return breakdown
    
    def __repr__(self) -> str:
        components = ", ".join(str(r) for r in self.reward_functions)
        return f"CombinedReward({components})"


def build_reward_from_config(config_path: str) -> CombinedReward:
    """
    Build a CombinedReward from a YAML configuration file.
    
    Args:
        config_path: Path to YAML config file
    
    Returns:
        CombinedReward instance with configured components
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return build_reward_from_dict(config)


def build_reward_from_dict(config: dict) -> CombinedReward:
    """
    Build a CombinedReward from a configuration dictionary.
    
    Args:
        config: Configuration dictionary with 'rewards' section
    
    Returns:
        CombinedReward instance
    """
    reward_config = config.get('rewards', {})
    reward_functions = []
    
    for reward_name, weight in reward_config.items():
        if abs(float(weight)) <= 1e-12:
            continue

        if reward_name in REWARD_REGISTRY:
            reward_cls = REWARD_REGISTRY[reward_name]
            
            # Special handling for goal reward (has two weights)
            if reward_name == "goal_scored":
                reward_fn = reward_cls(
                    goal_weight=weight,
                    concede_weight=reward_config.get('goal_conceded', -5.0),
                )
            elif reward_name == "goal_conceded":
                # Skip - handled by goal_scored
                continue
            else:
                reward_fn = reward_cls(weight=weight)
            
            reward_functions.append(reward_fn)
        else:
            print(f"Warning: Unknown reward function '{reward_name}'")
    
    return CombinedReward(reward_functions)


class RewardLogger:
    """
    Helper class for logging reward breakdowns during training.
    """
    
    def __init__(self, combined_reward: CombinedReward):
        self.combined_reward = combined_reward
        self.episode_rewards = {}
        self.step_count = 0
    
    def log_step(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ):
        """Log rewards for a single step."""
        breakdown = self.combined_reward.get_reward_breakdown(state, prev_state)
        
        for name, value in breakdown.items():
            if name not in self.episode_rewards:
                self.episode_rewards[name] = 0.0
            self.episode_rewards[name] += value
        
        self.step_count += 1
    
    def get_episode_summary(self) -> Dict[str, float]:
        """Get average rewards per step for the episode."""
        if self.step_count == 0:
            return {}
        
        return {
            name: total / self.step_count
            for name, total in self.episode_rewards.items()
        }
    
    def reset(self):
        """Reset for new episode."""
        self.episode_rewards = {}
        self.step_count = 0
