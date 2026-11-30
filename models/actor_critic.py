"""
Actor-Critic neural network architecture for Rocket League bot.

Implements PPO-compatible categorical policy and value networks with residual
connections over a discrete lookup-table action space.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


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
    def __init__(
        self,
        input_dim: int = 28,
        hidden_sizes: List[int] = [512, 512, 256],
        num_actions: int = 6,
        activation: str = "elu",
        use_residual: bool = True,
        use_lstm: bool = False,
        lstm_hidden_size: int = 256,
    ):
        super().__init__()

        activation_fn = self._get_activation(activation)

        layers = []
        prev_size = input_dim
        for i, hidden_size in enumerate(hidden_sizes):
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(activation_fn)
            if use_residual and i > 0 and hidden_size == prev_size:
                layers.append(ResidualBlock(hidden_size, activation_fn))
            prev_size = hidden_size

        self.trunk = nn.Sequential(*layers)
        self.trunk_output_dim = prev_size

        self.use_lstm = use_lstm
        if use_lstm:
            self.lstm = nn.LSTMCell(prev_size, lstm_hidden_size)
            self.trunk_output_dim = lstm_hidden_size

        self.policy_head = nn.Sequential(
            nn.Linear(self.trunk_output_dim, 128),
            activation_fn,
            nn.Linear(128, num_actions),
        )
        self.value_head = nn.Sequential(
            nn.Linear(self.trunk_output_dim, 128),
            activation_fn,
            nn.Linear(128, 1),
        )

        self.num_actions = num_actions
        self._init_weights()

    def _get_activation(self, name: str) -> nn.Module:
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
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.zeros_(module.bias)

        for module in self.policy_head.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=0.01)
                nn.init.zeros_(module.bias)

        for module in self.value_head.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=1.0)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        obs: torch.Tensor,
        hidden_states: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        x = self.trunk(obs)

        new_hidden_states = None
        if self.use_lstm:
            if hidden_states is None:
                h = torch.zeros(obs.size(0), self.lstm.hidden_size, device=obs.device)
                c = torch.zeros(obs.size(0), self.lstm.hidden_size, device=obs.device)
                hidden_states = (h, c)
            h, c = self.lstm(x, hidden_states)
            x = h
            new_hidden_states = (h, c)

        action_logits = self.policy_head(x)
        value = self.value_head(x)
        return action_logits, value, new_hidden_states

    def get_action(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
        hidden_states: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        action_logits, value, new_hidden_states = self.forward(obs, hidden_states)
        dist = torch.distributions.Categorical(logits=action_logits)

        if deterministic:
            action = torch.argmax(action_logits, dim=-1, keepdim=True)
        else:
            action = dist.sample().unsqueeze(-1)

        log_prob = dist.log_prob(action.squeeze(-1)).unsqueeze(-1)
        return action, log_prob, value, new_hidden_states

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        hidden_states: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        action_logits, value, _ = self.forward(obs, hidden_states)
        dist = torch.distributions.Categorical(logits=action_logits)
        action_indices = actions.squeeze(-1).long()
        log_prob = dist.log_prob(action_indices).unsqueeze(-1)
        entropy = dist.entropy().unsqueeze(-1)
        return log_prob, entropy, value

    def get_value(
        self,
        obs: torch.Tensor,
        hidden_states: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        _, value, _ = self.forward(obs, hidden_states)
        return value


def build_model(config: dict) -> ActorCritic:
    model_config = config.get("model", {})
    return ActorCritic(
        input_dim=config.get("input_dim", 28),
        hidden_sizes=model_config.get("hidden_sizes", [512, 512, 256]),
        num_actions=config.get("num_actions", config.get("action_dim", 6)),
        activation=model_config.get("activation", "elu"),
        use_residual=model_config.get("use_residual", True),
        use_lstm=model_config.get("use_lstm", False),
        lstm_hidden_size=model_config.get("lstm_hidden_size", 256),
    )
