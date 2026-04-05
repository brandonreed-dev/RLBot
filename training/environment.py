"""
RLGym environment wrapper for Rocket League bot training.
"""

import numpy as np
from typing import Dict, Any, Optional, Tuple, List
import gymnasium as gym

# Lazy import flags - actual imports happen when needed
HAS_RLGYM = None
HAS_RLGYM_TOOLS = None
rlgym_make = None
rlgym_tools_make = None


def _check_rlgym():
    """Lazy check for rlgym availability."""
    global HAS_RLGYM
    if HAS_RLGYM is None:
        print("[RLGymEnv] Checking for rlgym...")
        try:
            # RLGym 2.0 uses RLGym class from api
            from rlgym.api import RLGym
            HAS_RLGYM = True
            print("[RLGymEnv] rlgym found!")
        except ImportError:
            HAS_RLGYM = False
            print("[RLGymEnv] rlgym not installed")
    return HAS_RLGYM


def _check_rlgym_tools():
    """Lazy check for rlgym-tools availability."""
    global HAS_RLGYM_TOOLS
    if HAS_RLGYM_TOOLS is None:
        print("[RLGymEnv] Checking for rlgym-tools (this may take a moment)...")
        try:
            # Check for rocket league tools
            from rlgym_tools.rocket_league.state_mutators import game_mutator
            from rlgym_tools.rocket_league.obs_builders import default_obs
            HAS_RLGYM_TOOLS = True
            print("[RLGymEnv] rlgym-tools found!")
        except ImportError:
            HAS_RLGYM_TOOLS = False
            print("[RLGymEnv] rlgym-tools not installed")
    return HAS_RLGYM_TOOLS


class RLGymEnv:
    """
    Wrapper around RLGym environment for Rocket League bot training.
    
    Provides a standard interface for training with PPO and other
    reinforcement learning algorithms.
    """
    
    def __init__(
        self,
        use_rocketsim: bool = True,
        spawn_opponents: bool = True,
        num_opponents: int = 1,
        num_teammates: int = 0,
        game_speed: float = 1.0,
        tick_skip: int = 8,
        random_resets: bool = True,
        reward_fn: Optional[callable] = None,
    ):
        """
        Initialize the RLGym environment.
        
        Args:
            use_rocketsim: Use RocketSim for headless training
            spawn_opponents: Whether to spawn opponent bots
            num_opponents: Number of opponent bots
            num_teammates: Number of teammate bots
            game_speed: Game speed multiplier
            tick_skip: Number of physics ticks per action
            random_resets: Randomize starting positions
            reward_fn: Custom reward function
        """
        self.use_rocketsim = use_rocketsim and _check_rlgym_tools()
        self.spawn_opponents = spawn_opponents
        self.num_opponents = num_opponents
        self.num_teammates = num_teammates
        self.game_speed = game_speed
        self.tick_skip = tick_skip
        self.random_resets = random_resets
        self.reward_fn = reward_fn
        
        # Environment instance
        self.env = None
        self.observation_space = None
        self.action_space = None
        
        # State tracking
        self.prev_state = None
        self.current_state = None
        
        # Initialize environment
        print("[RLGymEnv] Initializing environment...")
        self._init_env()
        print("[RLGymEnv] Environment ready!")
    
    def _init_env(self):
        """Initialize the RLGym environment."""
        if not _check_rlgym():
            raise RuntimeError(
                "RLGym is not installed. Please install it with: pip install rlgym"
            )
        
        print("[RLGymEnv] Building environment configuration...")
        # Build environment configuration
        env_config = {
            "spawn_opponents": self.spawn_opponents,
            "num_opponents": self.num_opponents,
            "num_teammates": self.num_teammates,
            "game_speed": self.game_speed,
            "tick_skip": self.tick_skip,
            "random_resets": self.random_resets,
        }
        
        # Create environment
        if self.use_rocketsim:
            # Use RocketSim for faster headless training
            self.env = self._create_rocketsim_env(env_config)
        else:
            # Use standard RLGym
            self.env = self._create_rlgym_env(env_config)
        
        # Set spaces (RLGym 2.0 uses methods requiring agent ID)
        if self.env is not None:
            try:
                # RLGym 2.0 requires agent ID for observation/action spaces
                obs_space = self.env.observation_space(0)
                action_space = self.env.action_space(0)
                self.observation_space = obs_space
                self.action_space = action_space
            except Exception as e:
                print(f"Warning: Could not get observation/action spaces: {e}")
                self.observation_space = None
                self.action_space = None
    
    def _create_rlgym_env(self, config: dict):
        """Create standard RLGym environment using RLGym 2.0 API."""
        try:
            from rlgym.api import RLGym
            from rlgym.rocket_league.api.game_state import GameState
            from rlgym.rocket_league.state_mutators.kickoff_mutator import KickoffMutator
            from rlgym_tools.rocket_league.state_mutators.variable_team_size_mutator import VariableTeamSizeMutator
            from rlgym_tools.rocket_league.obs_builders.relative_default_obs import RelativeDefaultObs
            from rlgym_tools.rocket_league.reward_functions.velocity_player_to_ball_reward import VelocityPlayerToBallReward
            from rlgym_tools.rocket_league.done_conditions.game_condition import GameCondition
            from rlgym.rocket_league.sim.rocketsim_engine import RocketSimEngine
            from rlgym.api.config.state_mutator import StateMutator
            from typing import Dict, Any
            from training.continuous_action_parser import ContinuousActionParser
            
            # Create a combined mutator that adds cars then sets kickoff positions
            class CombinedMutator(StateMutator):
                def __init__(self):
                    self.team_mutator = VariableTeamSizeMutator(mode_weights={(1, 0): 1.0})
                    self.kickoff_mutator = KickoffMutator()
                
                def apply(self, state: GameState, shared_info: Dict[str, Any]) -> None:
                    # First add cars
                    self.team_mutator.apply(state, shared_info)
                    # Then set kickoff positions
                    self.kickoff_mutator.apply(state, shared_info)
            
            # Create environment with combined mutator and continuous action parser
            env = RLGym(
                state_mutator=CombinedMutator(),
                obs_builder=RelativeDefaultObs(),
                action_parser=ContinuousActionParser(),
                reward_fn=VelocityPlayerToBallReward(),
                transition_engine=RocketSimEngine(),
                termination_cond=GameCondition(),
            )
            
            # Test reset to verify configuration
            try:
                result = env.reset()
                if isinstance(result, dict) and len(result) > 0:
                    # Check action space - our model only supports continuous actions
                    action_space = env.action_space(0)
                    if isinstance(action_space, tuple) and action_space[0] == 'discrete':
                        print(f"Warning: RLGym uses discrete actions ({action_space[1]} actions)")
                        print("Our model currently only supports continuous actions.")
                        print("Falling back to dummy environment for testing.")
                        print("To use RLGym, switch to a continuous action parser.")
                        return None
                    print(f"RLGym environment created successfully with {len(result)} agent(s)")
                    return env
                else:
                    print("Warning: RLGym reset returned no agents")
                    print("Falling back to dummy environment for testing.")
                    return None
            except Exception as reset_error:
                print(f"Warning: RLGym environment reset failed: {reset_error}")
                print("Falling back to dummy environment for testing.")
                return None
                
        except Exception as e:
            print(f"Error creating RLGym environment: {e}")
            import traceback
            traceback.print_exc()
            print("Falling back to dummy environment for testing.")
            return None
    
    def _create_rocketsim_env(self, config: dict):
        """Create RocketSim environment for fast headless training."""
        # For now, use the same as standard RLGym since RocketSim is integrated
        return self._create_rlgym_env(config)
    
    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, dict]:
        """
        Reset the environment.
        
        Args:
            seed: Optional random seed
        
        Returns:
            observation: Initial observation
            info: Additional information
        """
        if self.env is None:
            # Return dummy observation for testing
            return np.zeros(28), {}
        
        # RLGym 2.0 reset returns dict of observations per agent
        result = self.env.reset()
        
        # Handle dict return (RLGym 2.0 returns {agent_id: obs})
        if isinstance(result, dict):
            if len(result) > 0:
                # Get first agent's observation
                obs = list(result.values())[0]
                info = {}
            else:
                # Empty dict - shouldn't happen but handle gracefully
                obs = np.zeros(28)
                info = {}
        elif isinstance(result, tuple):
            obs, info = result
        else:
            obs = result
            info = {}
        
        # Reset state tracking
        self.prev_state = None
        self.current_state = self._extract_state(obs)
        
        return obs, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """
        Take a step in the environment.
        
        Args:
            action: Action to take
        
        Returns:
            observation: New observation
            reward: Reward for this step
            terminated: Whether episode ended (goal scored, etc.)
            truncated: Whether episode was truncated (time limit)
            info: Additional information
        """
        if self.env is None:
            # Return dummy values for testing
            return np.zeros(28), 0.0, False, False, {}
        
        # Store previous state
        self.prev_state = self.current_state
        
        # RLGym 2.0 step expects dict of actions and returns dict of results
        # Wrap single action in dict for agent 0
        action_dict = {0: action}
        
        try:
            result = self.env.step(action_dict)
            
            # Handle dict return (RLGym 2.0 returns dicts per agent)
            if isinstance(result, dict):
                # Get first agent's results
                if len(result) > 0:
                    agent_result = list(result.values())[0]
                    if isinstance(agent_result, tuple):
                        obs, reward, terminated, truncated, info = agent_result
                    else:
                        obs = agent_result
                        reward = 0.0
                        terminated = False
                        truncated = False
                        info = {}
                else:
                    obs = np.zeros(28)
                    reward = 0.0
                    terminated = False
                    truncated = False
                    info = {}
            elif isinstance(result, tuple):
                obs, reward, terminated, truncated, info = result
            else:
                obs = result
                reward = 0.0
                terminated = False
                truncated = False
                info = {}
        except Exception as e:
            print(f"Warning: Step failed: {e}")
            return np.zeros(28), 0.0, False, False, {}
        
        # Extract current state
        self.current_state = self._extract_state(obs)
        
        # Compute custom reward if provided
        if self.reward_fn is not None:
            reward = self.reward_fn(self.current_state, self.prev_state)
        
        return obs, reward, terminated, truncated, info
    
    def _extract_state(self, obs: np.ndarray) -> Dict[str, Any]:
        """
        Extract state dictionary from observation array.
        
        Args:
            obs: Raw observation from environment
        
        Returns:
            State dictionary for reward computation
        """
        # This mapping depends on the RLGym observation format
        # Standard format varies by configuration
        state = {
            'ball_position': obs[:3] if len(obs) >= 3 else np.zeros(3),
            'ball_velocity': obs[3:6] if len(obs) >= 6 else np.zeros(3),
            'player_position': obs[6:9] if len(obs) >= 9 else np.zeros(3),
            'player_velocity': obs[9:12] if len(obs) >= 12 else np.zeros(3),
            'player_rotation': obs[12:15] if len(obs) >= 15 else np.zeros(3),
            'player_boost': obs[15] if len(obs) >= 16 else 0,
            'player_on_ground': bool(obs[16]) if len(obs) >= 17 else True,
            'player_has_flip': bool(obs[17]) if len(obs) >= 18 else True,
            'player_is_demoed': bool(obs[18]) if len(obs) >= 19 else False,
        }
        
        return state
    
    def render(self):
        """Render the environment (if supported)."""
        if self.env is not None and hasattr(self.env, 'render'):
            return self.env.render()
        return None
    
    def close(self):
        """Close the environment."""
        if self.env is not None:
            self.env.close()
    
    def get_state(self) -> Dict[str, Any]:
        """Get current state dictionary."""
        return self.current_state
    
    @property
    def observation_dim(self) -> int:
        """Get observation dimension."""
        if self.observation_space is not None:
            # Handle tuple (from RLGym 2.0) - ('real', dim) format
            if isinstance(self.observation_space, tuple):
                # RLGym 2.0 returns ('real', dimension) or similar
                if len(self.observation_space) == 2 and isinstance(self.observation_space[1], int):
                    return self.observation_space[1]
                return len(self.observation_space)
            elif hasattr(self.observation_space, 'shape'):
                return self.observation_space.shape[0]
        return 28  # Default
    
    @property
    def action_dim(self) -> int:
        """Get action dimension."""
        if self.action_space is not None:
            # Handle tuple (from RLGym 2.0) - ('discrete', n) or ('real', dim)
            if isinstance(self.action_space, tuple):
                # RLGym 2.0 returns ('discrete', n) or ('real', dim)
                if len(self.action_space) == 2 and isinstance(self.action_space[1], int):
                    return self.action_space[1]
                return len(self.action_space)
            elif hasattr(self.action_space, 'shape'):
                return self.action_space.shape[0]
        return 8  # Default: throttle, steer, pitch, yaw, roll, jump, boost, handbrake
    
    @property
    def is_discrete_action(self) -> bool:
        """Check if action space is discrete."""
        if self.action_space is not None:
            if isinstance(self.action_space, tuple) and len(self.action_space) == 2:
                return self.action_space[0] == 'discrete'
        return False


def make_env(
    config: dict,
    reward_fn: Optional[callable] = None,
) -> RLGymEnv:
    """
    Create an RLGym environment from configuration.
    
    Args:
        config: Configuration dictionary
        reward_fn: Optional custom reward function
    
    Returns:
        RLGymEnv instance
    """
    env_config = config.get("environment", {})
    
    return RLGymEnv(
        use_rocketsim=env_config.get("use_rocketsim", True),
        spawn_opponents=env_config.get("spawn_opponents", True),
        num_opponents=env_config.get("num_opponents", 1),
        num_teammates=env_config.get("num_teammates", 0),
        game_speed=env_config.get("game_speed", 1.0),
        tick_skip=env_config.get("tick_skip", 8),
        random_resets=env_config.get("random_resets", True),
        reward_fn=reward_fn,
    )


class DummyEnv:
    """
    Dummy environment for testing without RLGym installed.
    """
    
    def __init__(self, obs_dim: int = 28, action_dim: int = 8):
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1, high=1, shape=(action_dim,), dtype=np.float32
        )
        self._obs_dim = obs_dim
        self._action_dim = action_dim
    
    @property
    def observation_dim(self) -> int:
        return self._obs_dim
    
    @property
    def action_dim(self) -> int:
        return self._action_dim
    
    def reset(self, seed=None):
        return np.zeros(self._obs_dim), {}
    
    def step(self, action):
        obs = np.random.randn(self._obs_dim) * 0.1
        reward = np.random.randn() * 0.1
        terminated = np.random.random() < 0.01
        truncated = False
        info = {}
        return obs, reward, terminated, truncated, info
    
    def close(self):
        pass