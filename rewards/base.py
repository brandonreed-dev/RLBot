"""
Base reward function classes for Rocket League bot training.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import numpy as np


class BaseReward(ABC):
    """
    Abstract base class for reward functions.
    
    All reward functions should inherit from this class and implement
    the compute_reward method.
    """
    
    def __init__(self, weight: float = 1.0, name: Optional[str] = None):
        """
        Initialize reward function.
        
        Args:
            weight: Weight multiplier for this reward
            name: Optional name for logging/debugging
        """
        self.weight = weight
        self.name = name or self.__class__.__name__
    
    @abstractmethod
    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        """
        Compute reward for current state transition.
        
        Args:
            state: Current game state dictionary
            prev_state: Previous game state (for computing deltas)
        
        Returns:
            Reward value (will be multiplied by weight)
        """
        pass
    
    def __call__(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Call compute_reward and apply weight."""
        return self.weight * self.compute_reward(state, prev_state)
    
    def reset(self):
        """Reset any internal state (for stateful rewards)."""
        pass
    
    def __repr__(self) -> str:
        return f"{self.name}(weight={self.weight})"


class RewardFunction(BaseReward):
    """
    A more flexible reward function that can be customized with a callable.
    
    Useful for simple rewards that don't need a full class.
    """
    
    def __init__(
        self,
        fn: callable,
        weight: float = 1.0,
        name: Optional[str] = None,
    ):
        """
        Initialize with a function.
        
        Args:
            fn: Function that takes (state, prev_state) and returns reward
            weight: Weight multiplier
            name: Optional name
        """
        super().__init__(weight, name)
        self.fn = fn
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        return self.fn(state, prev_state)


class StateAccessor:
    """
    Helper class for accessing game state values.
    
    Provides convenient methods for extracting common values from
    the state dictionary.
    """
    
    @staticmethod
    def get_ball_position(state: Dict[str, Any]) -> np.ndarray:
        """Get ball position as [x, y, z]."""
        return np.array(state.get('ball_position', [0, 0, 0]))
    
    @staticmethod
    def get_ball_velocity(state: Dict[str, Any]) -> np.ndarray:
        """Get ball velocity as [vx, vy, vz]."""
        return np.array(state.get('ball_velocity', [0, 0, 0]))
    
    @staticmethod
    def get_player_position(state: Dict[str, Any], player_idx: int = 0) -> np.ndarray:
        """Get player position as [x, y, z]."""
        key = f'player_{player_idx}_position' if player_idx > 0 else 'player_position'
        return np.array(state.get(key, [0, 0, 0]))
    
    @staticmethod
    def get_player_velocity(state: Dict[str, Any], player_idx: int = 0) -> np.ndarray:
        """Get player velocity as [vx, vy, vz]."""
        key = f'player_{player_idx}_velocity' if player_idx > 0 else 'player_velocity'
        return np.array(state.get(key, [0, 0, 0]))
    
    @staticmethod
    def get_player_boost(state: Dict[str, Any], player_idx: int = 0) -> float:
        """Get player boost amount (0-100)."""
        key = f'player_{player_idx}_boost' if player_idx > 0 else 'player_boost'
        return float(state.get(key, 0))
    
    @staticmethod
    def get_player_on_ground(state: Dict[str, Any], player_idx: int = 0) -> bool:
        """Check if player is on ground."""
        key = f'player_{player_idx}_on_ground' if player_idx > 0 else 'player_on_ground'
        return bool(state.get(key, True))
    
    @staticmethod
    def get_player_has_flip(state: Dict[str, Any], player_idx: int = 0) -> bool:
        """Check if player has flip available."""
        key = f'player_{player_idx}_has_flip' if player_idx > 0 else 'player_has_flip'
        return bool(state.get(key, True))
    
    @staticmethod
    def get_opponent_position(state: Dict[str, Any], opponent_idx: int = 0) -> np.ndarray:
        """Get opponent position."""
        key = f'opponent_{opponent_idx}_position'
        return np.array(state.get(key, [0, 0, 0]))
    
    @staticmethod
    def get_score(state: Dict[str, Any]) -> tuple:
        """Get current score as (team_score, opponent_score)."""
        return (
            state.get('team_score', 0),
            state.get('opponent_score', 0),
        )
    
    @staticmethod
    def get_goal_y() -> float:
        """Get Y coordinate of goal center (opponent's goal)."""
        return 5120.0  # Standard Rocket League goal Y position