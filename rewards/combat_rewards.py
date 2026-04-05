"""
Combat-related reward functions for Rocket League bot training.
"""

import numpy as np
from typing import Dict, Any, Optional
from rewards.base import BaseReward, StateAccessor


class DemoReward(BaseReward):
    """
    Reward for demolishing opponents.
    
    Encourages aggressive play and demo strategy.
    """
    
    def __init__(self, weight: float = 1.0, name: str = "demo"):
        super().__init__(weight, name)
        self.prev_demo_count = 0
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Reward for demoing opponents."""
        current_demos = state.get('player_demos_inflicted', 0)
        
        if prev_state is not None:
            prev_demos = prev_state.get('player_demos_inflicted', 0)
            if current_demos > prev_demos:
                return 1.0
        
        self.prev_demo_count = current_demos
        return 0.0
    
    def reset(self):
        self.prev_demo_count = 0


class SaveReward(BaseReward):
    """
    Reward for making saves.
    
    Encourages defensive play.
    """
    
    def __init__(self, weight: float = 3.0, name: str = "save"):
        super().__init__(weight, name)
        self.prev_save_count = 0
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Reward for making saves."""
        current_saves = state.get('player_saves', 0)
        
        if prev_state is not None:
            prev_saves = prev_state.get('player_saves', 0)
            if current_saves > prev_saves:
                return 1.0
        
        self.prev_save_count = current_saves
        return 0.0
    
    def reset(self):
        self.prev_save_count = 0


class DemoedPenalty(BaseReward):
    """
    Penalty for being demoed.
    
    Encourages awareness and avoiding demos.
    """
    
    def __init__(self, weight: float = -0.5, name: str = "demoed_penalty"):
        super().__init__(weight, name)
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Penalty for being demoed."""
        is_demoed = state.get('player_is_demoed', False)
        
        if prev_state is not None:
            was_demoed = prev_state.get('player_is_demoed', False)
            if is_demoed and not was_demoed:
                return 1.0  # Will be multiplied by negative weight
        
        return 0.0


class DefensivePositionReward(BaseReward):
    """
    Reward for being in good defensive position when ball is near own goal.
    
    Encourages defensive rotations.
    """
    
    GOAL_Y = 5120.0
    DEFENSIVE_ZONE = 2000.0  # Distance from goal to consider "defensive zone"
    
    def __init__(self, weight: float = 0.1, name: str = "defensive_position"):
        super().__init__(weight, name)
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Reward for defensive positioning."""
        ball_pos = StateAccessor.get_ball_position(state)
        player_pos = StateAccessor.get_player_position(state)
        team = state.get('player_team', 0)
        
        # Own goal Y position
        own_goal_y = -self.GOAL_Y if team == 0 else self.GOAL_Y
        
        # Check if ball is in defensive zone
        ball_dist_to_own_goal = abs(ball_pos[1] - own_goal_y)
        
        if ball_dist_to_own_goal > self.DEFENSIVE_ZONE:
            return 0.0  # Ball not in defensive zone
        
        # Player should be between ball and goal
        player_dist_to_own_goal = abs(player_pos[1] - own_goal_y)
        
        # Reward being close to goal when defending
        if player_dist_to_own_goal < self.DEFENSIVE_ZONE:
            # Good defensive position
            position_quality = 1.0 - (player_dist_to_own_goal / self.DEFENSIVE_ZONE)
            return position_quality
        
        return 0.0


class ChallengeReward(BaseReward):
    """
    Reward for successfully challenging the opponent for the ball.
    
    Encourages 50/50 challenges and possession fights.
    """
    
    def __init__(self, weight: float = 0.15, name: str = "challenge"):
        super().__init__(weight, name)
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Reward for winning challenges."""
        if prev_state is None:
            return 0.0
        
        ball_pos = StateAccessor.get_ball_position(state)
        player_pos = StateAccessor.get_player_position(state)
        opponent_pos = StateAccessor.get_opponent_position(state)
        
        prev_ball_pos = StateAccessor.get_ball_position(prev_state)
        prev_player_pos = StateAccessor.get_player_position(prev_state)
        prev_opponent_pos = StateAccessor.get_opponent_position(prev_state)
        
        # Check if both players were close to ball (challenge situation)
        player_dist = np.linalg.norm(player_pos - ball_pos)
        opponent_dist = np.linalg.norm(opponent_pos - ball_pos)
        
        prev_player_dist = np.linalg.norm(prev_player_pos - prev_ball_pos)
        prev_opponent_dist = np.linalg.norm(prev_opponent_pos - prev_ball_pos)
        
        # Challenge occurred if both were close
        if prev_player_dist < 500 and prev_opponent_dist < 500:
            # Check who "won" the challenge (who is closer now)
            if player_dist < opponent_dist:
                return 1.0
            elif opponent_dist < player_dist:
                return -0.5  # Lost the challenge
        
        return 0.0