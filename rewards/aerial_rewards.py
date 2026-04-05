"""
Aerial-related reward functions for Rocket League bot training.
"""

import numpy as np
from typing import Dict, Any, Optional
from rewards.base import BaseReward, StateAccessor


class AerialContactReward(BaseReward):
    """
    Reward for making contact with the ball while in the air.
    
    Encourages aerial skills.
    """
    
    # Minimum height to be considered an aerial
    MIN_AERIAL_HEIGHT = 500.0  # Unreal units
    
    def __init__(self, weight: float = 0.2, name: str = "aerial_contact"):
        super().__init__(weight, name)
        self.last_touch_count = 0
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Reward for aerial ball touches."""
        ball_pos = StateAccessor.get_ball_position(state)
        player_pos = StateAccessor.get_player_position(state)
        on_ground = StateAccessor.get_player_on_ground(state)
        
        # Check if player is in the air
        if on_ground:
            return 0.0
        
        # Check if ball is at aerial height
        ball_height = ball_pos[2]
        if ball_height < self.MIN_AERIAL_HEIGHT:
            return 0.0
        
        # Check for ball touch
        current_touches = state.get('player_ball_hits', 0)
        
        if prev_state is not None:
            prev_touches = prev_state.get('player_ball_hits', 0)
            if current_touches > prev_touches:
                # Aerial touch!
                # Bonus for higher aerials
                height_bonus = min(ball_height / 1500.0, 1.0)
                return 1.0 + height_bonus
        
        return 0.0
    
    def reset(self):
        self.last_touch_count = 0


class AerialHeightReward(BaseReward):
    """
    Reward for being in the air at appropriate times.
    
    Encourages going for aerials when the ball is high.
    """
    
    def __init__(self, weight: float = 0.05, name: str = "aerial_height"):
        super().__init__(weight, name)
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Reward for being airborne when ball is high."""
        ball_pos = StateAccessor.get_ball_position(state)
        player_pos = StateAccessor.get_player_position(state)
        on_ground = StateAccessor.get_player_on_ground(state)
        
        ball_height = ball_pos[2]
        
        # Only reward if ball is high and player is going for it
        if ball_height < 500:
            return 0.0
        
        if on_ground:
            return 0.0
        
        # Player is in the air and ball is high
        # Reward based on how close player is to ball height
        player_height = player_pos[2]
        height_diff = abs(ball_height - player_height)
        
        # Closer to ball height = better
        proximity_reward = max(0, 1.0 - height_diff / 1000.0)
        
        return proximity_reward


class DoubleTapReward(BaseReward):
    """
    Reward for double tap goals (ball bounces off backboard then in).
    
    Advanced aerial mechanic.
    """
    
    def __init__(self, weight: float = 5.0, name: str = "double_tap"):
        super().__init__(weight, name)
        self.hit_backboard = False
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Reward for double tap attempts."""
        # This would require backboard hit detection
        # Simplified version - check if ball is near backboard
        ball_pos = StateAccessor.get_ball_position(state)
        
        # Backboard is at Y = ~5000
        backboard_y = 5000.0
        backboard_distance = abs(ball_pos[1] - backboard_y)
        
        if backboard_distance < 200 and ball_pos[2] > 600:
            self.hit_backboard = True
        
        # Check for goal after backboard hit
        if self.hit_backboard:
            team_score, _ = StateAccessor.get_score(state)
            if prev_state is not None:
                prev_team, _ = StateAccessor.get_score(prev_state)
                if team_score > prev_team:
                    self.hit_backboard = False
                    return 1.0
        
        return 0.0
    
    def reset(self):
        self.hit_backboard = False