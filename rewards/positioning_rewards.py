"""
Positioning-related reward functions for Rocket League bot training.
"""

import numpy as np
from typing import Dict, Any, Optional, List
from rewards.base import BaseReward, StateAccessor


def _goal_centers_for_team(team: int) -> tuple[np.ndarray, np.ndarray]:
    own_goal = np.array([0.0, -5120.0 if team == 0 else 5120.0, 0.0], dtype=np.float32)
    opponent_goal = np.array([0.0, 5120.0 if team == 0 else -5120.0, 0.0], dtype=np.float32)
    return own_goal, opponent_goal


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_norm = float(np.linalg.norm(a))
    b_norm = float(np.linalg.norm(b))
    if a_norm < 1e-8 or b_norm < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (a_norm * b_norm))


class StateQualityDeltaReward(BaseReward):
    """
    Reward improvement in the global ball state.

    Inspired by Necto's state quality term: the ball being closer to the
    opponent goal and farther from our goal is a smoother, more strategic
    objective than rewarding isolated steering behavior.
    """

    def __init__(
        self,
        weight: float = 1.0,
        distance_scale: float = 2300.0,
        name: str = "state_quality_delta",
    ):
        super().__init__(weight, name)
        self.distance_scale = distance_scale

    def _state_quality(self, state: Dict[str, Any]) -> float:
        team = int(state.get("player_team", 0))
        own_goal, opponent_goal = _goal_centers_for_team(team)
        ball_pos = StateAccessor.get_ball_position(state)
        toward_opponent = np.exp(-np.linalg.norm(opponent_goal - ball_pos) / self.distance_scale)
        toward_own = np.exp(-np.linalg.norm(own_goal - ball_pos) / self.distance_scale)
        return 0.5 * float(toward_opponent - toward_own)

    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        if prev_state is None:
            return 0.0
        return self._state_quality(state) - self._state_quality(prev_state)


class PlayerQualityDeltaReward(BaseReward):
    """
    Reward improvement in the player's strategic positioning.

    This combines smooth distance-to-ball and alignment-to-play terms, similar
    in spirit to Necto's per-player quality reward.
    """

    def __init__(
        self,
        weight: float = 1.0,
        dist_weight: float = 0.7,
        align_weight: float = 0.3,
        distance_scale: float = 1410.0,
        name: str = "player_quality_delta",
    ):
        super().__init__(weight, name)
        self.dist_weight = dist_weight
        self.align_weight = align_weight
        self.distance_scale = distance_scale

    def _player_quality(self, state: Dict[str, Any]) -> float:
        team = int(state.get("player_team", 0))
        own_goal, opponent_goal = _goal_centers_for_team(team)
        ball_pos = StateAccessor.get_ball_position(state)
        player_pos = StateAccessor.get_player_position(state)

        to_ball = ball_pos - player_pos
        to_opp_goal = opponent_goal - player_pos
        to_own_goal = own_goal - player_pos

        distance_term = float(np.exp(-np.linalg.norm(to_ball) / self.distance_scale))
        alignment_term = 0.5 * (
            _cosine_similarity(to_ball, to_opp_goal) - _cosine_similarity(to_ball, to_own_goal)
        )
        return self.dist_weight * distance_term + self.align_weight * alignment_term

    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        if prev_state is None:
            return 0.0
        return self._player_quality(state) - self._player_quality(prev_state)


class PositioningReward(BaseReward):
    """
    Reward for being in good positions based on game state.
    
    Uses KNN-like approach to reward positions similar to expert positions.
    """
    
    GOAL_Y = 5120.0
    
    def __init__(
        self,
        weight: float = 0.15,
        name: str = "positioning_knn",
    ):
        super().__init__(weight, name)
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        """
        Reward based on positioning relative to ball and goals.
        
        Good positions:
        - Between ball and own goal when defending
        - Behind ball when attacking
        - Not too far from the play
        """
        ball_pos = StateAccessor.get_ball_position(state)
        player_pos = StateAccessor.get_player_position(state)
        team = state.get('player_team', 0)
        
        # Own and opponent goal positions
        own_goal_y = -self.GOAL_Y if team == 0 else self.GOAL_Y
        opp_goal_y = self.GOAL_Y if team == 0 else -self.GOAL_Y
        
        reward = 0.0
        
        # 1. Distance to ball (not too far, not too close)
        ball_dist = np.linalg.norm(player_pos[:2] - ball_pos[:2])
        optimal_dist = 1500.0  # Good distance for rotation
        dist_reward = max(0, 1.0 - abs(ball_dist - optimal_dist) / optimal_dist)
        reward += dist_reward * 0.3
        
        # 2. Being between ball and own goal when ball is on our side
        ball_on_our_side = (team == 0 and ball_pos[1] < 0) or (team == 1 and ball_pos[1] > 0)
        
        if ball_on_our_side:
            # Check if player is between ball and goal
            player_between = (own_goal_y < player_pos[1] < ball_pos[1]) if team == 0 else \
                            (ball_pos[1] < player_pos[1] < own_goal_y)
            
            if player_between:
                reward += 0.4
        
        # 3. Being behind ball when attacking
        ball_on_their_side = (team == 0 and ball_pos[1] > 0) or (team == 1 and ball_pos[1] < 0)
        
        if ball_on_their_side:
            # Check if player is behind ball (toward our goal)
            player_behind = player_pos[1] < ball_pos[1] if team == 0 else player_pos[1] > ball_pos[1]
            
            if player_behind:
                reward += 0.3
        
        return reward


class FlipWastedReward(BaseReward):
    """
    Penalty for wasting flip (flipping without purpose).
    """
    
    def __init__(self, weight: float = -0.1, name: str = "flip_wasted"):
        super().__init__(weight, name)
        self.had_flip = True
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Penalty for using flip without touching ball."""
        has_flip = StateAccessor.get_player_has_flip(state)
        
        if prev_state is not None:
            prev_had_flip = StateAccessor.get_player_has_flip(prev_state)
            
            # Flip was used
            if prev_had_flip and not has_flip:
                # Check if ball was touched
                current_touches = state.get('player_ball_hits', 0)
                prev_touches = prev_state.get('player_ball_hits', 0)
                
                if current_touches == prev_touches:
                    # Flip used without touching ball
                    return 1.0
        
        self.had_flip = has_flip
        return 0.0
    
    def reset(self):
        self.had_flip = True


class SpeedReward(BaseReward):
    """
    Reward for maintaining good speed.
    
    Encourages not sitting still.
    """
    
    def __init__(self, weight: float = 0.02, min_speed: float = 500.0, name: str = "speed"):
        super().__init__(weight, name)
        self.min_speed = min_speed
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Reward for moving at good speed."""
        velocity = StateAccessor.get_player_velocity(state)
        speed = np.linalg.norm(velocity)
        
        if speed < self.min_speed:
            return 0.0
        
        # Reward up to max speed
        max_speed = 2300.0
        return min(speed / max_speed, 1.0)


class FacingBallReward(BaseReward):
    """
    Reward for facing toward the ball.
    
    Encourages good orientation.
    """
    
    def __init__(
        self,
        weight: float = 0.05,
        min_alignment: float = 0.6,
        name: str = "facing_ball",
    ):
        super().__init__(weight, name)
        self.min_alignment = min_alignment
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Reward for facing the ball."""
        ball_pos = StateAccessor.get_ball_position(state)
        player_pos = StateAccessor.get_player_position(state)
        player_rot = state.get('player_rotation', [0, 0, 0])  # pitch, yaw, roll
        
        # Direction to ball
        to_ball = ball_pos - player_pos
        to_ball_2d = to_ball[:2]  # X, Y only
        to_ball_dist = np.linalg.norm(to_ball_2d)
        
        if to_ball_dist < 1e-8:
            return 0.0
        
        to_ball_dir = to_ball_2d / to_ball_dist
        
        # Player forward direction from yaw
        yaw = player_rot[1]  # Yaw is second element
        forward = np.array([np.cos(yaw), np.sin(yaw)])
        
        # Dot product gives alignment
        alignment = np.dot(forward, to_ball_dir)
        
        if alignment <= self.min_alignment:
            return 0.0

        return (alignment - self.min_alignment) / (1.0 - self.min_alignment)
