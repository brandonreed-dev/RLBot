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
        
        # Load model
        self.model = self._load_model()
        self.model.eval()
        
        # Hidden state for LSTM (if used)
        self.hidden_state = None
    
    def _load_model(self) -> ActorCritic:
        """Load model from checkpoint."""
        # Build model architecture
        model = build_model(self.config)
        
        # Load weights
        checkpoint = torch.load(self.model_path, map_location=self.device)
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
            Action array [throttle, steer, pitch, yaw, roll, jump, boost, handbrake]
        """
        with torch.no_grad():
            obs_tensor = torch.from_numpy(observation).float().unsqueeze(0).to(self.device)
            
            action, _, _, new_hidden = self.model.get_action(
                obs_tensor,
                deterministic=True,
                hidden_states=self.hidden_state,
            )
            
            self.hidden_state = new_hidden
            action = action.squeeze(0).cpu().numpy()
        
        return action
    
    def reset(self):
        """Reset controller state (call at episode start)."""
        self.hidden_state = None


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
    class RLBotAgent(BaseAgent):
        """
        RLBot agent that uses trained model for decision making.
        
        This class integrates with the RLBot framework to control
        a car in Rocket League.
        """
        
        def __init__(self, name: str, team: int, index: int):
            super().__init__(name, team, index)
            
            self.controller = None
            self.model_path = None
            self.config = None
        
        def initialize_agent(self):
            """Initialize the agent (called by RLBot)."""
            # Load configuration
            # In practice, these would be loaded from a config file
            self.model_path = self.get_model_path()
            self.config = self.get_config()
            
            # Initialize controller
            self.controller = BotController(
                model_path=self.model_path,
                config=self.config,
            )
            
            self.logger.info(f"Initialized RLBotAgent with model: {self.model_path}")
        
        def get_output(self, packet: GameTickPacket) -> SimpleControllerState:
            """
            Get controller output for current game state.
            
            Args:
                packet: Game tick packet from RLBot
            
            Returns:
                SimpleControllerState with control inputs
            """
            # Convert game state to observation
            observation = self._packet_to_observation(packet)
            
            # Get action from model
            action = self.controller.get_action(observation)
            
            # Convert action to controller state
            controller_state = self._action_to_controller(action)
            
            return controller_state
        
        def _packet_to_observation(self, packet: GameTickPacket) -> np.ndarray:
            """
            Convert RLBot game packet to observation array.
            
            Args:
                packet: Game tick packet
            
            Returns:
                Observation array
            """
            # Get our car data
            my_car = packet.game_cars[self.index]
            
            # Get ball data
            ball = packet.game_ball
            
            # Build observation
            # This should match the observation format used during training
            obs = np.zeros(28, dtype=np.float32)
            
            # Ball position and velocity
            obs[0:3] = [ball.physics.location.x, ball.physics.location.y, ball.physics.location.z]
            obs[3:6] = [ball.physics.velocity.x, ball.physics.velocity.y, ball.physics.velocity.z]
            
            # Our car position and velocity
            obs[6:9] = [my_car.physics.location.x, my_car.physics.location.y, my_car.physics.location.z]
            obs[9:12] = [my_car.physics.velocity.x, my_car.physics.velocity.y, my_car.physics.velocity.z]
            
            # Our car rotation
            obs[12:15] = [my_car.physics.rotation.pitch, my_car.physics.rotation.yaw, my_car.physics.rotation.roll]
            
            # Our car angular velocity
            obs[15:18] = [my_car.physics.angular_velocity.x, my_car.physics.angular_velocity.y, my_car.physics.angular_velocity.z]
            
            # Boost and state flags
            obs[18] = my_car.boost
            obs[19] = float(my_car.has_wheel_contact)
            obs[20] = float(my_car.has_flip)  # Approximate
            obs[21] = float(my_car.is_demolished)
            
            # Opponent data (first opponent)
            for i in range(packet.num_cars):
                car = packet.game_cars[i]
                if car.team != self.team:
                    obs[22:25] = [car.physics.location.x, car.physics.location.y, car.physics.location.z]
                    obs[25:28] = [car.physics.velocity.x, car.physics.velocity.y, car.physics.velocity.z]
                    break
            
            return obs
        
        def _action_to_controller(self, action: np.ndarray) -> SimpleControllerState:
            """
            Convert model action to RLBot controller state.
            
            Args:
                action: Action array from model
            
            Returns:
                SimpleControllerState
            """
            controller = SimpleControllerState()
            
            # Continuous actions
            controller.throttle = float(np.clip(action[0], -1, 1))
            controller.steer = float(np.clip(action[1], -1, 1))
            controller.pitch = float(np.clip(action[2], -1, 1))
            controller.yaw = float(np.clip(action[3], -1, 1))
            controller.roll = float(np.clip(action[4], -1, 1))
            
            # Binary actions (threshold at 0.5)
            controller.jump = action[5] > 0.5
            controller.boost = action[6] > 0.5
            controller.handbrake = action[7] > 0.5
            
            return controller
        
        def get_model_path(self) -> str:
            """Get path to model checkpoint."""
            # This would typically be loaded from a config file
            # For now, return a default path
            return os.path.join(
                os.path.dirname(__file__),
                "..", "checkpoints", "default", "final.pt"
            )
        
        def get_config(self) -> dict:
            """Get model configuration."""
            # Default configuration
            return {
                "model": {
                    "hidden_sizes": [512, 512, 256],
                    "activation": "elu",
                    "use_residual": True,
                    "use_lstm": False,
                },
                "input_dim": 28,
                "action_dim": 8,
            }
        
        def reset(self):
            """Reset agent state."""
            if self.controller:
                self.controller.reset()