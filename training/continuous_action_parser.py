"""
Continuous action parser for RLGym 2.0.

Accepts continuous actions directly from the model and passes them to the engine.
"""

import numpy as np
from typing import Dict, Any, List
from rlgym.api.config.action_parser import ActionParser


class ContinuousActionParser(ActionParser):
    """
    Action parser that accepts continuous actions.
    
    Input actions should be numpy arrays of shape (8,) with:
    - throttle: [-1, 1]
    - steer: [-1, 1]
    - yaw: [-1, 1]
    - pitch: [-1, 1]
    - roll: [-1, 1]
    - jump: [0, 1] (will be thresholded at 0.5)
    - boost: [0, 1] (will be thresholded at 0.5)
    - handbrake: [0, 1] (will be thresholded at 0.5)
    """
    
    def get_action_space(self, agent):
        """Return continuous action space."""
        # ('real', 8) means 8 continuous values
        return ('real', 8)
    
    def reset(self, agents: List, initial_state, shared_info: Dict[str, Any]) -> None:
        """Reset the action parser."""
        pass
    
    def parse_actions(
        self,
        actions: Dict,
        state,
        shared_info: Dict[str, Any]
    ) -> Dict:
        """
        Parse continuous actions to engine format.
        
        The engine expects numpy arrays of shape (ticks, 8) where:
        - throttle, steer, yaw, pitch, roll: [-1, 1]
        - jump, boost, handbrake: 0 or 1
        """
        parsed = {}
        
        for agent_id, action in actions.items():
            action = np.asarray(action, dtype=np.float32)
            
            # Ensure shape is (8,)
            if action.shape == (8,):
                pass
            elif len(action.shape) == 1 and action.shape[0] == 8:
                pass
            else:
                raise ValueError(f"Action shape {action.shape} not supported. Expected (8,)")
            
            # Threshold discrete actions (jump, boost, handbrake)
            parsed_action = action.copy()
            parsed_action[5] = 1.0 if action[5] > 0.5 else 0.0  # jump
            parsed_action[6] = 1.0 if action[6] > 0.5 else 0.0  # boost
            parsed_action[7] = 1.0 if action[7] > 0.5 else 0.0  # handbrake
            
            # Engine expects shape (ticks, 8) - we use 1 tick
            parsed[agent_id] = parsed_action.reshape(1, 8)
        
        return parsed