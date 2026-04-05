"""
Boost-related reward functions for Rocket League bot training.
"""

import numpy as np
from typing import Dict, Any, Optional
from rewards.base import BaseReward, StateAccessor


class BoostPickupReward(BaseReward):
    """
    Reward for collecting boost pads.
    
    Encourages boost management and awareness.
    """
    
    def __init__(self, weight: float = 0.05, name: str = "boost_pickup"):
        super().__init__(weight, name)
        self.prev_boost = 0
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Reward when boost amount increases (picked up boost)."""
        current_boost = StateAccessor.get_player_boost(state)
        
        if prev_state is not None:
            prev_boost = StateAccessor.get_player_boost(prev_state)
            
            # Boost increased means we picked up boost
            if current_boost > prev_boost:
                # Reward proportional to boost gained
                boost_gained = current_boost - prev_boost
                return boost_gained / 100.0  # Normalize to [0, 1]
        
        self.prev_boost = current_boost
        return 0.0
    
    def reset(self):
        self.prev_boost = 0


class BoostWastedReward(BaseReward):
    """
    Penalty for wasting boost (picking up boost when already full).
    
    Encourages efficient boost usage.
    """
    
    def __init__(self, weight: float = -0.05, name: str = "boost_wasted"):
        super().__init__(weight, name)
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Penalty when boost is wasted (overfilling)."""
        # This would require tracking boost pad pickups
        # For now, return 0 - would need game event tracking
        return 0.0


class BoostAmountReward(BaseReward):
    """
    Reward for maintaining a healthy boost amount.
    
    Encourages keeping boost reserves for opportunities.
    """
    
    def __init__(
        self,
        weight: float = 0.01,
        optimal_boost: float = 50.0,
        name: str = "boost_amount",
    ):
        super().__init__(weight, name)
        self.optimal_boost = optimal_boost
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Reward based on current boost level."""
        boost = StateAccessor.get_player_boost(state)
        
        # Reward having boost, but don't over-reward hoarding
        # Sigmoid-like reward that peaks around optimal_boost
        if boost < self.optimal_boost:
            # Low boost - small reward
            return boost / self.optimal_boost * 0.5
        else:
            # Good boost - full reward
            return 0.5 + 0.5 * min((boost - self.optimal_boost) / (100 - self.optimal_boost), 1.0)


class BoostUsageReward(BaseReward):
    """
    Reward for efficient boost usage (using boost to gain speed).
    
    Encourages purposeful boost usage.
    """
    
    def __init__(self, weight: float = 0.02, name: str = "boost_usage"):
        super().__init__(weight, name)
        self.prev_boost = 0
        self.prev_velocity = np.zeros(3)
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Reward when boost usage results in speed gain."""
        current_boost = StateAccessor.get_player_boost(state)
        current_vel = StateAccessor.get_player_velocity(state)
        
        if prev_state is not None:
            prev_boost = StateAccessor.get_player_boost(prev_state)
            prev_vel = StateAccessor.get_player_velocity(prev_state)
            
            # Check if boost was used
            boost_used = prev_boost - current_boost
            
            if boost_used > 0:
                # Calculate speed gained
                prev_speed = np.linalg.norm(prev_vel)
                current_speed = np.linalg.norm(current_vel)
                speed_gained = current_speed - prev_speed
                
                if speed_gained > 0:
                    # Reward proportional to efficiency
                    # Max speed gain per boost unit
                    efficiency = speed_gained / (boost_used + 1e-8)
                    return min(efficiency / 10.0, 1.0)  # Normalize
        
        self.prev_boost = current_boost
        self.prev_velocity = current_vel
        return 0.0
    
    def reset(self):
        self.prev_boost = 0
        self.prev_velocity = np.zeros(3)