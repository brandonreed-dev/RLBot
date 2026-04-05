"""
Ball-related reward functions for Rocket League bot training.
"""

import numpy as np
from typing import Dict, Any, Optional
from rewards.base import BaseReward, StateAccessor


class BallTouchReward(BaseReward):
    """
    Reward for making contact with the ball.
    
    Encourages the agent to touch the ball frequently.
    """
    
    def __init__(self, weight: float = 0.1, name: str = "ball_touch"):
        super().__init__(weight, name)
        self.last_touch_count = 0
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Reward when ball touch count increases."""
        current_touches = state.get('player_ball_hits', 0)
        
        if prev_state is not None:
            prev_touches = prev_state.get('player_ball_hits', 0)
            if current_touches > prev_touches:
                return 1.0
        
        return 0.0
    
    def reset(self):
        self.last_touch_count = 0


class BallVelocityReward(BaseReward):
    """
    Reward for hitting the ball toward the opponent's goal.
    
    Measures the component of ball velocity pointing toward the goal.
    """
    
    # Goal Y position in Rocket League
    GOAL_Y = 5120.0
    
    def __init__(self, weight: float = 0.3, name: str = "ball_velocity_toward_goal"):
        super().__init__(weight, name)
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        """
        Reward based on ball velocity toward opponent goal.
        
        Returns value in [-1, 1] based on how fast ball is moving
        toward the goal (positive = toward goal, negative = away).
        """
        ball_vel = StateAccessor.get_ball_velocity(state)
        ball_pos = StateAccessor.get_ball_position(state)
        
        # Determine which goal we're attacking (opponent's goal)
        # For blue team, attack orange goal (positive Y)
        # For orange team, attack blue goal (negative Y)
        team = state.get('player_team', 0)  # 0 = blue, 1 = orange
        goal_y = self.GOAL_Y if team == 0 else -self.GOAL_Y
        
        # Direction to goal
        goal_direction = np.array([0, goal_y, 0]) - ball_pos
        goal_direction = goal_direction / (np.linalg.norm(goal_direction) + 1e-8)
        
        # Ball velocity magnitude
        ball_speed = np.linalg.norm(ball_vel)
        
        # Normalize ball velocity
        if ball_speed > 1e-8:
            ball_direction = ball_vel / ball_speed
        else:
            return 0.0
        
        # Dot product gives component toward goal
        velocity_toward_goal = np.dot(ball_direction, goal_direction)
        
        # Scale by ball speed (max speed ~6000)
        max_ball_speed = 6000.0
        scaled_speed = min(ball_speed / max_ball_speed, 1.0)
        
        return velocity_toward_goal * scaled_speed


class GoalReward(BaseReward):
    """
    Reward for scoring goals and penalty for conceding.
    
    Large sparse reward for goals.
    """
    
    def __init__(
        self,
        goal_weight: float = 10.0,
        concede_weight: float = -5.0,
        name: str = "goal",
    ):
        super().__init__(goal_weight, name)
        self.concede_weight = concede_weight
        self.prev_team_score = 0
        self.prev_opponent_score = 0
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Reward for scoring, penalty for conceding."""
        team_score, opponent_score = StateAccessor.get_score(state)
        
        reward = 0.0
        
        if prev_state is not None:
            prev_team, prev_opponent = StateAccessor.get_score(prev_state)
            
            # Check if we scored
            if team_score > prev_team:
                reward += 1.0  # Will be multiplied by goal_weight
            
            # Check if opponent scored
            if opponent_score > prev_opponent:
                reward += self.concede_weight / self.weight  # Normalize to weight
        
        self.prev_team_score = team_score
        self.prev_opponent_score = opponent_score
        
        return reward
    
    def reset(self):
        self.prev_team_score = 0
        self.prev_opponent_score = 0


class BallHeightReward(BaseReward):
    """
    Reward for keeping the ball in the air (for aerial training).
    """
    
    def __init__(self, weight: float = 0.05, min_height: float = 500.0, name: str = "ball_height"):
        super().__init__(weight, name)
        self.min_height = min_height
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Reward when ball is above minimum height."""
        ball_pos = StateAccessor.get_ball_position(state)
        ball_height = ball_pos[2]  # Z is up
        
        if ball_height > self.min_height:
            # Scale reward by how high the ball is
            max_height = 2000.0
            return min(ball_height / max_height, 1.0)
        
        return 0.0


class BallPlayerDistanceReward(BaseReward):
    """
    Reward/penalty based on distance to ball.
    
    Can be used to encourage approaching the ball or staying close.
    """
    
    def __init__(
        self,
        weight: float = 0.01,
        max_distance: float = 3000.0,
        reward_closer: bool = True,
        name: str = "ball_distance",
    ):
        super().__init__(weight, name)
        self.max_distance = max_distance
        self.reward_closer = reward_closer
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Reward based on distance to ball."""
        ball_pos = StateAccessor.get_ball_position(state)
        player_pos = StateAccessor.get_player_position(state)
        
        distance = np.linalg.norm(ball_pos - player_pos)
        
        # Normalize distance
        normalized_distance = min(distance / self.max_distance, 1.0)
        
        if self.reward_closer:
            # Closer = higher reward
            return 1.0 - normalized_distance
        else:
            # Further = higher reward (for positioning)
            return normalized_distance