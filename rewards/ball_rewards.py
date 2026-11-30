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


class BallApproachReward(BaseReward):
    """
    Reward progress toward the ball from one step to the next.

    This is a dense shaping reward for early training when the bot still needs to
    learn that reducing distance to the ball is almost always productive.
    """

    def __init__(
        self,
        weight: float = 0.08,
        max_progress_per_step: float = 400.0,
        min_progress_per_step: float = 15.0,
        min_facing_alignment: float = 0.6,
        max_tangential_ratio: float = 0.6,
        name: str = "ball_approach",
    ):
        super().__init__(weight, name)
        self.max_progress_per_step = max_progress_per_step
        self.min_progress_per_step = min_progress_per_step
        self.min_facing_alignment = min_facing_alignment
        self.max_tangential_ratio = max_tangential_ratio

    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        if prev_state is None:
            return 0.0

        prev_ball_pos = StateAccessor.get_ball_position(prev_state)
        prev_player_pos = StateAccessor.get_player_position(prev_state)
        ball_pos = StateAccessor.get_ball_position(state)
        player_pos = StateAccessor.get_player_position(state)

        prev_distance = np.linalg.norm(prev_ball_pos[:2] - prev_player_pos[:2])
        current_distance = np.linalg.norm(ball_pos[:2] - player_pos[:2])
        progress = prev_distance - current_distance

        if progress <= self.min_progress_per_step:
            return 0.0

        player_rot = state.get("player_rotation", [0.0, 0.0, 0.0])
        yaw = float(player_rot[1])
        forward = np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float32)
        to_ball = ball_pos[:2] - player_pos[:2]
        distance = float(np.linalg.norm(to_ball))
        if distance < 1e-8:
            return 0.0
        to_ball_dir = to_ball / distance
        facing_alignment = float(np.dot(forward, to_ball_dir))
        if facing_alignment < self.min_facing_alignment:
            return 0.0

        player_vel = StateAccessor.get_player_velocity(state)[:2]
        planar_speed = float(np.linalg.norm(player_vel))
        if planar_speed > 1e-8:
            radial_speed = abs(float(np.dot(player_vel, to_ball_dir)))
            tangential_speed = float(np.linalg.norm(player_vel - (np.dot(player_vel, to_ball_dir) * to_ball_dir)))
            if tangential_speed > radial_speed * self.max_tangential_ratio:
                return 0.0

        normalized = np.clip(progress / self.max_progress_per_step, -1.0, 1.0)
        # Stage-0 training is easiest when we only pay for obvious forward progress.
        return float(max(0.0, normalized))


class PlayerToBallVelocityReward(BaseReward):
    """
    Reward moving in the direction of the ball.

    Compared with raw speed rewards, this encourages useful speed instead of random
    movement or circles.
    """

    def __init__(
        self,
        weight: float = 0.06,
        include_negative: bool = True,
        min_alignment: float = 0.15,
        deadzone: float = 0.08,
        close_distance_cutoff: float = 220.0,
        name: str = "player_velocity_toward_ball",
    ):
        super().__init__(weight, name)
        self.include_negative = include_negative
        self.min_alignment = min_alignment
        self.deadzone = deadzone
        self.close_distance_cutoff = close_distance_cutoff

    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        del prev_state

        ball_pos = StateAccessor.get_ball_position(state)
        player_pos = StateAccessor.get_player_position(state)
        player_vel = StateAccessor.get_player_velocity(state)

        to_ball = ball_pos[:2] - player_pos[:2]
        distance = np.linalg.norm(to_ball)
        if distance < 1e-8:
            return 0.0
        if distance <= self.close_distance_cutoff:
            return 0.0

        direction = to_ball / distance
        planar_velocity = player_vel[:2]
        planar_speed = float(np.linalg.norm(planar_velocity))
        if planar_speed < 1e-8:
            return 0.0

        velocity_dir = planar_velocity / planar_speed
        alignment = float(np.dot(velocity_dir, direction))
        if abs(alignment) <= self.deadzone:
            return 0.0

        speed_toward_ball = float(np.dot(planar_velocity, direction))
        normalized = np.clip(speed_toward_ball / 2300.0, -1.0, 1.0)

        if alignment > 0.0 and alignment < self.min_alignment:
            return 0.0
        if alignment < 0.0 and alignment > -self.min_alignment:
            return 0.0

        if self.include_negative:
            return normalized
        return max(0.0, normalized)


class BallOrbitPenaltyReward(BaseReward):
    """
    Penalize sideways motion around the ball.

    This directly targets the common degenerate behavior where the car circles
    the ball instead of driving into it.
    """

    def __init__(
        self,
        weight: float = -0.08,
        min_distance: float = 200.0,
        name: str = "ball_orbit_penalty",
    ):
        super().__init__(weight, name)
        self.min_distance = min_distance

    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        del prev_state

        ball_pos = StateAccessor.get_ball_position(state)
        player_pos = StateAccessor.get_player_position(state)
        player_vel = StateAccessor.get_player_velocity(state)

        to_ball = ball_pos[:2] - player_pos[:2]
        distance = float(np.linalg.norm(to_ball))
        if distance <= self.min_distance:
            return 0.0

        planar_velocity = player_vel[:2]
        planar_speed = float(np.linalg.norm(planar_velocity))
        if planar_speed < 1e-8:
            return 0.0

        direction = to_ball / distance
        radial_speed = float(np.dot(planar_velocity, direction))
        tangential_velocity = planar_velocity - (radial_speed * direction)
        tangential_speed = float(np.linalg.norm(tangential_velocity))
        return float(np.clip(tangential_speed / 2300.0, 0.0, 1.0))


class TurningWithoutProgressPenaltyReward(BaseReward):
    """
    Penalize hard turning when the car is not actually closing on the ball.

    This specifically targets the degenerate "drive in circles" behavior.
    """

    def __init__(
        self,
        weight: float = -0.08,
        min_distance: float = 250.0,
        progress_tolerance: float = 10.0,
        name: str = "turning_without_progress_penalty",
    ):
        super().__init__(weight, name)
        self.min_distance = min_distance
        self.progress_tolerance = progress_tolerance

    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        if prev_state is None:
            return 0.0

        prev_ball_pos = StateAccessor.get_ball_position(prev_state)
        prev_player_pos = StateAccessor.get_player_position(prev_state)
        ball_pos = StateAccessor.get_ball_position(state)
        player_pos = StateAccessor.get_player_position(state)

        prev_to_ball = prev_ball_pos[:2] - prev_player_pos[:2]
        current_to_ball = ball_pos[:2] - player_pos[:2]
        prev_distance = float(np.linalg.norm(prev_to_ball))
        current_distance = float(np.linalg.norm(current_to_ball))

        if current_distance <= self.min_distance:
            return 0.0

        progress = prev_distance - current_distance
        if progress > self.progress_tolerance:
            return 0.0

        prev_yaw = float(prev_state.get("player_rotation", [0.0, 0.0, 0.0])[1])
        current_yaw = float(state.get("player_rotation", [0.0, 0.0, 0.0])[1])
        yaw_delta = np.arctan2(np.sin(current_yaw - prev_yaw), np.cos(current_yaw - prev_yaw))
        turn_amount = abs(float(yaw_delta))

        # Roughly scale strong per-step yaw changes toward 1.0.
        return float(np.clip(turn_amount / 0.25, 0.0, 1.0))


class TurningRatePenaltyReward(BaseReward):
    """
    Penalize large yaw changes in general ground play.

    This complements the signed toward-ball reward by discouraging constant
    steering even when other shaping terms are absent.
    """

    def __init__(
        self,
        weight: float = -0.05,
        deadzone: float = 0.03,
        name: str = "turning_rate_penalty",
    ):
        super().__init__(weight, name)
        self.deadzone = deadzone

    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        if prev_state is None:
            return 0.0

        prev_yaw = float(prev_state.get("player_rotation", [0.0, 0.0, 0.0])[1])
        current_yaw = float(state.get("player_rotation", [0.0, 0.0, 0.0])[1])
        yaw_delta = np.arctan2(np.sin(current_yaw - prev_yaw), np.cos(current_yaw - prev_yaw))
        turn_amount = abs(float(yaw_delta))
        if turn_amount <= self.deadzone:
            return 0.0

        return float(np.clip((turn_amount - self.deadzone) / 0.22, 0.0, 1.0))


class BallGoalDistanceReward(BaseReward):
    """
    Reward progress moving the ball closer to the opponent goal.

    This acts as a dense "play offense" signal before the bot can reliably score.
    """

    GOAL_Y = 5120.0

    def __init__(
        self,
        weight: float = 0.12,
        max_progress_per_step: float = 300.0,
        name: str = "ball_goal_distance_delta",
    ):
        super().__init__(weight, name)
        self.max_progress_per_step = max_progress_per_step

    def compute_reward(
        self,
        state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]] = None,
    ) -> float:
        if prev_state is None:
            return 0.0

        team = state.get("player_team", 0)
        goal_y = self.GOAL_Y if team == 0 else -self.GOAL_Y

        prev_ball_pos = StateAccessor.get_ball_position(prev_state)
        ball_pos = StateAccessor.get_ball_position(state)

        prev_distance = abs(goal_y - float(prev_ball_pos[1]))
        current_distance = abs(goal_y - float(ball_pos[1]))
        progress = prev_distance - current_distance

        normalized = np.clip(progress / self.max_progress_per_step, -1.0, 1.0)
        return float(max(0.0, normalized))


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
        if abs(float(self.weight)) <= 1e-12:
            return 0.0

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
