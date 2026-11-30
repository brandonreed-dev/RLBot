"""
RLBot controller for Rocket League bot.

This module provides the interface between the trained model and
the Rocket League game via RLBot.
"""

import numpy as np
import torch
from typing import Optional, Dict, Any
import os
import sys
import yaml

# RLBot imports
try:
    from rlbot.agents.base_agent import BaseAgent, SimpleControllerState
    from rlbot.utils.structures.game_data_struct import GameTickPacket
    HAS_RLBOT = True
except ImportError:
    HAS_RLBOT = False
    print("Warning: rlbot not installed. Install with: pip install rlbot")

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.actor_critic import ActorCritic, build_model
from training.continuous_action_parser import decode_policy_action, make_lookup_table
from training.observation import ACTION_DIM, OBSERVATION_DIM, build_observation_from_packet

BOT_PARAMETERS_HEADER = "Bot Parameters"
DEFAULT_CONFIG_PATH = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "config", "default.yaml"))


def find_default_model_path() -> str:
    candidates = [
        os.path.join(os.path.dirname(__file__), "..", "artifacts", "checkpoints", "latest", "final.pt"),
        os.path.join(os.path.dirname(__file__), "..", "artifacts", "checkpoints", "smoke_real_env", "final.pt"),
        os.path.join(os.path.dirname(__file__), "..", "artifacts", "checkpoints", "v1_base", "final.pt"),
        os.path.join(os.path.dirname(__file__), "..", "checkpoints", "v1_base", "final.pt"),
    ]
    for candidate in candidates:
        normalized = os.path.normpath(candidate)
        if os.path.exists(normalized):
            return normalized
    return os.path.normpath(candidates[0])


def load_runtime_config(config_path: Optional[str] = None) -> dict:
    resolved = os.path.normpath(config_path or DEFAULT_CONFIG_PATH)
    if os.path.exists(resolved):
        with open(resolved, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
    else:
        config = {
            "model": {
                "hidden_sizes": [512, 512, 256],
                "activation": "elu",
                "use_residual": True,
                "use_lstm": False,
            },
        }

    config["input_dim"] = OBSERVATION_DIM
    control_mode = config.get("environment", {}).get("control_mode", "grounded_basic")
    config["action_dim"] = 1
    config["num_actions"] = int(make_lookup_table(control_mode).shape[0])
    return config


def action_to_controller_state(action: np.ndarray, control_mode: str = "grounded_basic"):
    action = decode_policy_action(action, control_mode=control_mode)
    controller = SimpleControllerState()
    controller.throttle = float(np.clip(action[0], -1, 1))
    controller.steer = float(np.clip(action[1], -1, 1))
    controller.pitch = float(np.clip(action[2], -1, 1))
    controller.yaw = float(np.clip(action[3], -1, 1))
    controller.roll = float(np.clip(action[4], -1, 1))
    controller.jump = action[5] > 0.5
    controller.boost = action[6] > 0.5
    controller.handbrake = action[7] > 0.5
    return controller


class BotController:
    """
    Controller that interfaces trained model with RLBot.
    
    Handles:
    - Loading model checkpoints
    - Converting game state to observations
    - Converting model outputs to controller inputs
    """
    
    def __init__(
        self,
        model_path: str,
        config: Optional[dict] = None,
        device: str = "auto",
    ):
        """
        Initialize bot controller.
        
        Args:
            model_path: Path to model checkpoint
            config: Model configuration
            device: Device for inference
        """
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        self.model_path = model_path
        self.config = config or {}
        self.control_mode = self.config.get("environment", {}).get("control_mode", "grounded_basic")
        self.tick_skip = int(self.config.get("environment", {}).get("tick_skip", 8))
        
        # Load model
        self.model = self._load_model()
        self.model.eval()
        
        # Hidden state for LSTM (if used)
        self.hidden_state = None
        self.previous_action = np.zeros(ACTION_DIM, dtype=np.float32)
    
    def _load_model(self) -> ActorCritic:
        """Load model from checkpoint."""
        checkpoint = torch.load(self.model_path, map_location=self.device)
        checkpoint_config = checkpoint.get("config", {})
        merged_config = dict(checkpoint_config)
        merged_config.update(self.config)

        if "model" in checkpoint_config and "model" in self.config:
            merged_config["model"] = dict(checkpoint_config["model"])
            merged_config["model"].update(self.config["model"])

        self.config = merged_config
        model = build_model(self.config)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device)
        
        print(f"Loaded model from: {self.model_path}")
        return model
    
    def get_action(self, observation: np.ndarray) -> np.ndarray:
        """
        Get action from model given observation.
        
        Args:
            observation: Game state observation
        
        Returns:
            Discrete policy action index array of shape (1,)
        """
        with torch.no_grad():
            obs_tensor = torch.from_numpy(observation).float().unsqueeze(0).to(self.device)
            
            action, _, _, new_hidden = self.model.get_action(
                obs_tensor,
                deterministic=True,
                hidden_states=self.hidden_state,
            )
            
            self.hidden_state = new_hidden
            action = action.squeeze(0).cpu().numpy().astype(np.int64)
        
        return action
    
    def reset(self):
        """Reset controller state (call at episode start)."""
        self.hidden_state = None
        self.previous_action = np.zeros(ACTION_DIM, dtype=np.float32)


def load_bot(model_path: str, config: Optional[dict] = None) -> BotController:
    """
    Load a bot controller from checkpoint.
    
    Args:
        model_path: Path to model checkpoint
        config: Model configuration
    
    Returns:
        BotController instance
    """
    return BotController(model_path, config)


# RLBot Agent implementation
if HAS_RLBOT:
    class ModelDrivenAgent(BaseAgent):
        """
        Shared RLBot agent behavior for both framework and standalone launches.
        """

        @staticmethod
        def create_agent_configurations(config) -> None:
            params = config.add_header_name(BOT_PARAMETERS_HEADER)
            params.add_value("model_path", str, default=os.path.relpath(find_default_model_path(), os.path.dirname(__file__)))
            params.add_value("model_config_path", str, default=os.path.relpath(DEFAULT_CONFIG_PATH, os.path.dirname(__file__)))
            params.add_value("device", str, default="auto")

        def __init__(self, name: str, team: int, index: int):
            super().__init__(name, team, index)
            self.controller = None
            self.model_path = os.environ.get("RLBOT_MODEL_PATH", find_default_model_path())
            self.model_config_path = os.environ.get("RLBOT_MODEL_CONFIG", DEFAULT_CONFIG_PATH)
            self.device = os.environ.get("RLBOT_DEVICE", "auto")
            self.config = None
            self.controls = SimpleControllerState()
            self.update_action = True
            self.ticks = 0
            self.prev_time = 0.0
            self.current_action = np.zeros(1, dtype=np.int64)

        def load_config(self, config_header):
            """Load custom bot settings from rlbot.cfg."""
            configured_model_path = config_header.getpath("model_path")
            configured_config_path = config_header.getpath("model_config_path")
            configured_device = config_header.get("device")

            if configured_model_path:
                self.model_path = configured_model_path
            if configured_config_path:
                self.model_config_path = configured_config_path
            if configured_device:
                self.device = configured_device

        def initialize_agent(self):
            """Initialize the agent (called by RLBot)."""
            self.config = load_runtime_config(self.model_config_path)
            self.controller = BotController(
                model_path=self.model_path,
                config=self.config,
                device=self.device,
            )
            self.logger.info(
                "Initialized bot with model=%s config=%s device=%s",
                self.model_path,
                self.model_config_path,
                self.device,
            )
            self.controls = SimpleControllerState()
            self.update_action = True
            self.ticks = self.controller.tick_skip
            self.prev_time = 0.0
            self.current_action = np.zeros(1, dtype=np.int64)

        def get_output(self, packet: GameTickPacket) -> SimpleControllerState:
            cur_time = packet.game_info.seconds_elapsed
            delta = cur_time - self.prev_time
            self.prev_time = cur_time
            ticks_elapsed = max(1, round(delta * 120)) if delta > 0 else 1
            self.ticks += ticks_elapsed

            if self.update_action:
                observation = build_observation_from_packet(packet, self.index, previous_action=self.controller.previous_action)
                self.current_action = self.controller.get_action(observation)
                self.update_action = False

            if self.ticks >= self.controller.tick_skip - 1:
                control_mode = self.config.get("environment", {}).get("control_mode", "grounded_basic")
                self.controls = action_to_controller_state(self.current_action, control_mode=control_mode)
                self.controller.previous_action = decode_policy_action(self.current_action, control_mode=control_mode)

            if self.ticks >= self.controller.tick_skip:
                self.ticks = 0
                self.update_action = True

            return self.controls

        def get_model_path(self) -> str:
            return self.model_path

        def get_config(self) -> dict:
            return self.config or load_runtime_config(self.model_config_path)

        def reset(self):
            if self.controller:
                self.controller.reset()
            self.controls = SimpleControllerState()
            self.update_action = True
            self.ticks = 0
            self.prev_time = 0.0

    class RLBotAgent(ModelDrivenAgent):
        """
        RLBot agent that uses trained model for decision making.
        
        This class integrates with the RLBot framework to control
        a car in Rocket League.
        """
        pass
