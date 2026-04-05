"""
State encoder for processing game observations.
Handles normalization and feature extraction from raw game state.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Optional


class StateEncoder(nn.Module):
    """
    Encodes raw game state observations into a normalized feature vector.
    
    Handles:
    - Position normalization (field is ~8000 x 6000 units)
    - Velocity normalization (max ~2300 uu/s)
    - Angular velocity normalization
    - Boolean features
    """
    
    # Rocket League constants
    FIELD_LENGTH = 10280.0  # Length of field in Unreal Units
    FIELD_WIDTH = 8240.0    # Width of field
    FIELD_HEIGHT = 2050.0   # Height of ceiling
    MAX_SPEED = 2300.0      # Maximum car speed
    MAX_ANGULAR_VEL = 5.5   # Maximum angular velocity
    BALL_RADIUS = 92.75     # Ball radius
    GOAL_WIDTH = 1786.0     # Goal width
    
    def __init__(
        self,
        normalize: bool = True,
        include_teammates: int = 0,
        include_opponents: int = 1,
        use_advanced_features: bool = True,
    ):
        super().__init__()
        
        self.normalize = normalize
        self.include_teammates = include_teammates
        self.include_opponents = include_opponents
        self.use_advanced_features = use_advanced_features
        
        # Calculate output dimension
        self.output_dim = self._calculate_output_dim()
        
        # Learnable normalization parameters (optional)
        self.use_learned_norm = False
        if self.use_learned_norm:
            self.register_buffer('mean', torch.zeros(self.output_dim))
            self.register_buffer('std', torch.ones(self.output_dim))
    
    def _calculate_output_dim(self) -> int:
        """Calculate the dimension of the encoded state."""
        dim = 0
        
        # Ball features: position (3) + velocity (3) = 6
        dim += 6
        
        # Agent features: position (3) + velocity (3) + rotation (3) + angular_vel (3) = 12
        dim += 12
        
        # Agent state: boost (1) + on_ground (1) + has_flip (1) + is_demoed (1) = 4
        dim += 4
        
        # Teammates: same as agent features per teammate
        dim += 12 * self.include_teammates
        
        # Opponents: same as agent features per opponent
        dim += 12 * self.include_opponents
        
        # Advanced features
        if self.use_advanced_features:
            # Relative ball position (3) + relative ball velocity (3)
            dim += 6
            # Goal center relative position (3)
            dim += 3
        
        return dim
    
    def forward(self, obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Encode observation dictionary into feature vector.
        
        Args:
            obs: Dictionary containing game state observations
        
        Returns:
            Encoded feature tensor of shape (batch_size, output_dim)
        """
        features = []
        
        # Ball features
        ball_pos = obs.get('ball_position', torch.zeros(3))
        ball_vel = obs.get('ball_velocity', torch.zeros(3))
        
        if self.normalize:
            ball_pos = self._normalize_position(ball_pos)
            ball_vel = self._normalize_velocity(ball_vel)
        
        features.extend([ball_pos, ball_vel])
        
        # Agent features
        agent_pos = obs.get('player_position', torch.zeros(3))
        agent_vel = obs.get('player_velocity', torch.zeros(3))
        agent_rot = obs.get('player_rotation', torch.zeros(3))
        agent_ang_vel = obs.get('player_angular_velocity', torch.zeros(3))
        
        if self.normalize:
            agent_pos = self._normalize_position(agent_pos)
            agent_vel = self._normalize_velocity(agent_vel)
            agent_rot = self._normalize_rotation(agent_rot)
            agent_ang_vel = self._normalize_angular_velocity(agent_ang_vel)
        
        features.extend([agent_pos, agent_vel, agent_rot, agent_ang_vel])
        
        # Agent state features
        boost = obs.get('player_boost', torch.zeros(1)) / 100.0  # Normalize to [0, 1]
        on_ground = obs.get('player_on_ground', torch.zeros(1)).float()
        has_flip = obs.get('player_has_flip', torch.zeros(1)).float()
        is_demoed = obs.get('player_is_demoed', torch.zeros(1)).float()
        
        features.extend([boost, on_ground, has_flip, is_demoed])
        
        # Teammate features
        for i in range(self.include_teammates):
            teammate_pos = obs.get(f'teammate_{i}_position', torch.zeros(3))
            teammate_vel = obs.get(f'teammate_{i}_velocity', torch.zeros(3))
            teammate_rot = obs.get(f'teammate_{i}_rotation', torch.zeros(3))
            teammate_ang_vel = obs.get(f'teammate_{i}_angular_velocity', torch.zeros(3))
            
            if self.normalize:
                teammate_pos = self._normalize_position(teammate_pos)
                teammate_vel = self._normalize_velocity(teammate_vel)
                teammate_rot = self._normalize_rotation(teammate_rot)
                teammate_ang_vel = self._normalize_angular_velocity(teammate_ang_vel)
            
            features.extend([teammate_pos, teammate_vel, teammate_rot, teammate_ang_vel])
        
        # Opponent features
        for i in range(self.include_opponents):
            opp_pos = obs.get(f'opponent_{i}_position', torch.zeros(3))
            opp_vel = obs.get(f'opponent_{i}_velocity', torch.zeros(3))
            opp_rot = obs.get(f'opponent_{i}_rotation', torch.zeros(3))
            opp_ang_vel = obs.get(f'opponent_{i}_angular_velocity', torch.zeros(3))
            
            if self.normalize:
                opp_pos = self._normalize_position(opp_pos)
                opp_vel = self._normalize_velocity(opp_vel)
                opp_rot = self._normalize_rotation(opp_rot)
                opp_ang_vel = self._normalize_angular_velocity(opp_ang_vel)
            
            features.extend([opp_pos, opp_vel, opp_rot, opp_ang_vel])
        
        # Advanced features
        if self.use_advanced_features:
            # Relative ball position and velocity
            rel_ball_pos = ball_pos - agent_pos
            rel_ball_vel = ball_vel - agent_vel
            features.extend([rel_ball_pos, rel_ball_vel])
            
            # Goal center relative position (opponent's goal)
            goal_center = torch.tensor([0.0, self.FIELD_LENGTH / 2, 0.0])
            rel_goal = goal_center - agent_pos
            if self.normalize:
                rel_goal = self._normalize_position(rel_goal)
            features.append(rel_goal)
        
        # Concatenate all features
        encoded = torch.cat([f.flatten() for f in features])
        
        # Add batch dimension if needed
        if encoded.dim() == 1:
            encoded = encoded.unsqueeze(0)
        
        return encoded
    
    def _normalize_position(self, pos: torch.Tensor) -> torch.Tensor:
        """Normalize position to approximately [-1, 1]."""
        return pos / (self.FIELD_LENGTH / 2)
    
    def _normalize_velocity(self, vel: torch.Tensor) -> torch.Tensor:
        """Normalize velocity to approximately [-1, 1]."""
        return vel / self.MAX_SPEED
    
    def _normalize_rotation(self, rot: torch.Tensor) -> torch.Tensor:
        """Normalize rotation (pitch, yaw, roll) to [-1, 1]."""
        # Rotations are already in radians, normalize by pi
        return rot / np.pi
    
    def _normalize_angular_velocity(self, ang_vel: torch.Tensor) -> torch.Tensor:
        """Normalize angular velocity to approximately [-1, 1]."""
        return ang_vel / self.MAX_ANGULAR_VEL
    
    def encode_rlgym_obs(self, obs: np.ndarray) -> torch.Tensor:
        """
        Encode observation from RLGym format.
        
        RLGym provides observations as a flat numpy array.
        This method converts it to our format.
        
        Args:
            obs: RLGym observation array
        
        Returns:
            Encoded feature tensor
        """
        # RLGym observation format varies by configuration
        # This is a basic implementation for standard 1v1
        return torch.from_numpy(obs).float()


def build_encoder(config: dict) -> StateEncoder:
    """Build StateEncoder from config."""
    env_config = config.get("environment", {})
    
    return StateEncoder(
        normalize=True,
        include_teammates=env_config.get("num_teammates", 0),
        include_opponents=env_config.get("num_opponents", 1),
        use_advanced_features=env_config.get("use_advanced_obs", True),
    )