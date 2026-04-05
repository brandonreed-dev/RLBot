"""
Actor-Critic neural network architecture for Rocket League bot.
Implements PPO-compatible policy and value networks with residual connections.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List
import numpy as np


class ResidualBlock(nn.Module):
    """Residual block with two linear layers and skip connection."""
    
    def __init__(self, hidden_size: int, activation: nn.Module = nn.ELU()):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.activation = activation
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.activation(self.fc1(x))
        x = self.fc2(x)
        return self.activation(x + residual)


class ActorCritic(nn.Module):
    """
    Actor-Critic network for PPO training.
    
    Architecture:
        - Input encoder for game state observations
        - Shared trunk with residual blocks
        - Separate policy (actor) and value (critic) heads
    
    Input: Observation vector from game state
        - Ball position/velocity (6)
        - Agent position/velocity/rotation (9)
        - Opponent position/velocity/rotation (9)
        - Boost amount (1)
        - On ground, has flip, is demoed (3)
        Total: 28 dimensions (can vary based on config)
    
    Output:
        - Action logits (discrete) or mu/sigma (continuous)
        - Value estimate
    """
    
    def __init__(
        self,
        input_dim: int = 28,
        hidden_sizes: List[int] = [512, 512, 256],
        action_dim: int = 8,  # throttle, steer, pitch, yaw, roll, jump, boost, handbrake
        activation: str = "elu",
        use_residual: bool = True,
        use_lstm: bool = False,
        lstm_hidden_size: int = 256,
    ):
        super().__init__()
        
        # Activation function
        activation_fn = self._get_activation(activation)
        
        # Build shared trunk
        layers = []
        prev_size = input_dim
        
        for i, hidden_size in enumerate(hidden_sizes):
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(activation_fn)
            
            # Add residual blocks after first layer of each size
            if use_residual and i > 0 and hidden_size == prev_size:
                layers.append(ResidualBlock(hidden_size, activation_fn))
            
            prev_size = hidden_size
        
        self.trunk = nn.Sequential(*layers)
        self.trunk_output_dim = prev_size
        
        # LSTM for temporal memory (optional)
        self.use_lstm = use_lstm
        if use_lstm:
            self.lstm = nn.LSTMCell(prev_size, lstm_hidden_size)
            self.trunk_output_dim = lstm_hidden_size
        
        # Policy head (actor)
        self.policy_head = nn.Sequential(
            nn.Linear(self.trunk_output_dim, 128),
            activation_fn,
            nn.Linear(128, action_dim),
        )
        
        # Value head (critic)
        self.value_head = nn.Sequential(
            nn.Linear(self.trunk_output_dim, 128),
            activation_fn,
            nn.Linear(128, 1),
        )
        
        # Action space parameters
        self.action_dim = action_dim
        
        # Action bounds for continuous actions
        # throttle: [-1, 1], steer: [-1, 1], pitch: [-1, 1], yaw: [-1, 1], roll: [-1, 1]
        # jump: [0, 1], boost: [0, 1], handbrake: [0, 1]
        self.action_bounds = torch.tensor([
            [-1.0, 1.0],   # throttle
            [-1.0, 1.0],   # steer
            [-1.0, 1.0],   # pitch
            [-1.0, 1.0],   # yaw
            [-1.0, 1.0],   # roll
            [0.0, 1.0],    # jump
            [0.0, 1.0],    # boost
            [0.0, 1.0],    # handbrake
        ])
        
        # Initialize weights
        self._init_weights()
    
    def _get_activation(self, name: str) -> nn.Module:
        """Get activation function by name."""
        activations = {
            "elu": nn.ELU(),
            "relu": nn.ReLU(),
            "tanh": nn.Tanh(),
            "gelu": nn.GELU(),
            "silu": nn.SiLU(),
        }
        if name.lower() not in activations:
            raise ValueError(f"Unknown activation: {name}. Choose from {list(activations.keys())}")
        return activations[name.lower()]
    
    def _init_weights(self):
        """Initialize network weights using orthogonal initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.zeros_(module.bias)
        
        # Initialize policy head with smaller weights
        for module in self.policy_head.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=0.01)
                nn.init.zeros_(module.bias)
        
        # Initialize value head
        for module in self.value_head.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=1.0)
                nn.init.zeros_(module.bias)
    
    def forward(
        self,
        obs: torch.Tensor,
        hidden_states: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass through the network.
        
        Args:
            obs: Observation tensor of shape (batch_size, input_dim)
            hidden_states: Tuple of (h, c) for LSTM, if using LSTM
        
        Returns:
            action_logits: Action logits of shape (batch_size, action_dim)
            value: Value estimate of shape (batch_size, 1)
            new_hidden_states: New LSTM hidden states if using LSTM, else None
        """
        # Pass through trunk
        x = self.trunk(obs)
        
        # Pass through LSTM if enabled
        new_hidden_states = None
        if self.use_lstm:
            if hidden_states is None:
                h = torch.zeros(obs.size(0), self.lstm.hidden_size, device=obs.device)
                c = torch.zeros(obs.size(0), self.lstm.hidden_size, device=obs.device)
                hidden_states = (h, c)
            
            h, c = self.lstm(x, hidden_states)
            x = h
            new_hidden_states = (h, c)
        
        # Get action logits and value
        action_logits = self.policy_head(x)
        value = self.value_head(x)
        
        return action_logits, value, new_hidden_states
    
    def get_action(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
        hidden_states: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Sample action from policy.
        
        Args:
            obs: Observation tensor
            deterministic: If True, return deterministic action (mode)
            hidden_states: LSTM hidden states if using LSTM
        
        Returns:
            action: Sampled action
            log_prob: Log probability of action
            value: Value estimate
            new_hidden_states: New LSTM hidden states
        """
        action_logits, value, new_hidden_states = self.forward(obs, hidden_states)
        
        # Apply tanh to get continuous actions in [-1, 1]
        action_mean = torch.tanh(action_logits)
        
        # Use fixed standard deviation for exploration
        log_std = torch.zeros_like(action_logits) - 1.0  # std ≈ 0.37
        std = torch.exp(log_std)
        
        # Create distribution
        dist = torch.distributions.Normal(action_mean, std)
        
        if deterministic:
            action = action_mean
            log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        else:
            action = dist.rsample()  # Reparameterization trick
            log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        
        # Clamp actions to valid bounds
        action = torch.clamp(action, -1.0, 1.0)
        
        return action, log_prob, value, new_hidden_states
    
    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        hidden_states: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate actions for PPO update.
        
        Args:
            obs: Observation tensor
            actions: Actions to evaluate
            hidden_states: LSTM hidden states
        
        Returns:
            log_prob: Log probability of actions
            entropy: Entropy of distribution
            value: Value estimate
        """
        action_logits, value, _ = self.forward(obs, hidden_states)
        
        action_mean = torch.tanh(action_logits)
        log_std = torch.zeros_like(action_logits) - 1.0
        std = torch.exp(log_std)
        
        dist = torch.distributions.Normal(action_mean, std)
        
        log_prob = dist.log_prob(actions).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        
        return log_prob, entropy, value
    
    def get_value(
        self,
        obs: torch.Tensor,
        hidden_states: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Get value estimate only (for evaluation)."""
        _, value, _ = self.forward(obs, hidden_states)
        return value


def build_model(config: dict) -> ActorCritic:
    """
    Build ActorCritic model from config.
    
    Args:
        config: Model configuration dictionary
    
    Returns:
        ActorCritic model
    """
    model_config = config.get("model", {})
    
    return ActorCritic(
        input_dim=config.get("input_dim", 28),
        hidden_sizes=model_config.get("hidden_sizes", [512, 512, 256]),
        action_dim=config.get("action_dim", 8),
        activation=model_config.get("activation", "elu"),
        use_residual=model_config.get("use_residual", True),
        use_lstm=model_config.get("use_lstm", False),
        lstm_hidden_size=model_config.get("lstm_hidden_size", 256),
    )