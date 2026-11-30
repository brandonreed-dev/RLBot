"""
RLGym environment wrapper for a real Rocket League training baseline.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np

from training.continuous_action_parser import CONTROL_DIM, LookupTableActionParser, decode_policy_action
from training.control_schemes import sanitize_action
from training.observation import ACTION_DIM, OBSERVATION_DIM, CanonicalObsBuilder, extract_state_dict, get_default_agent_id


class FixedScoreboardMutator:
    """Initializes each episode from a standard 5-minute 0-0 kickoff."""

    def __init__(self, game_length_seconds: float = 300.0, kickoff_buffer_seconds: float = 0.0):
        from rlgym_tools.rocket_league.shared_info_providers.scoreboard_provider import ScoreboardInfo

        self.game_length_seconds = game_length_seconds
        self.kickoff_buffer_seconds = kickoff_buffer_seconds
        self._scoreboard_cls = ScoreboardInfo

    def apply(self, state, shared_info: Dict[str, Any]) -> None:
        shared_info["scoreboard"] = self._scoreboard_cls(
            game_timer_seconds=float(self.game_length_seconds),
            kickoff_timer_seconds=float(self.kickoff_buffer_seconds),
            blue_score=0,
            orange_score=0,
            go_to_kickoff=False,
            is_over=False,
        )


class CombinedStateMutator:
    """Builds a fixed-size match and initializes kickoff + scoreboard."""

    def __init__(
        self,
        num_teammates: int,
        num_opponents: int,
        game_length_seconds: float = 300.0,
        random_resets: bool = True,
        kickoff_reset_prob: float = 0.3,
    ):
        from rlgym.rocket_league.state_mutators.kickoff_mutator import KickoffMutator
        from rlgym_tools.rocket_league.state_mutators.variable_team_size_mutator import VariableTeamSizeMutator
        from rlgym_tools.rocket_league.state_mutators.weighted_sample_mutator import WeightedSampleMutator

        blue_team_size = 1 + max(0, int(num_teammates))
        orange_team_size = max(0, int(num_opponents))
        self.team_mutator = VariableTeamSizeMutator(mode_weights={(blue_team_size, orange_team_size): 1.0})
        self.scoreboard_mutator = FixedScoreboardMutator(game_length_seconds=game_length_seconds)
        self.kickoff_mutator = KickoffMutator()
        self.random_resets = random_resets
        self.kickoff_reset_prob = float(np.clip(kickoff_reset_prob, 0.0, 1.0))
        self.curriculum_mutator = WeightedSampleMutator.from_zipped(
            (self.kickoff_mutator, self.kickoff_reset_prob),
            (GroundBallChaseMutator(), 1.0 - self.kickoff_reset_prob),
        )

    def apply(self, state, shared_info: Dict[str, Any]) -> None:
        self.team_mutator.apply(state, shared_info)
        self.scoreboard_mutator.apply(state, shared_info)
        if self.random_resets and self.kickoff_reset_prob < 1.0:
            self.curriculum_mutator.apply(state, shared_info)
        else:
            self.kickoff_mutator.apply(state, shared_info)


class GroundBallChaseMutator:
    """
    Simple curriculum reset for early learning.

    Places the ball on the ground and spawns cars in varied, mostly grounded situations
    so the agent learns to drive toward the ball and push it downfield instead of
    memorizing one kickoff action.
    """

    BALL_REST_Z = 93.15
    CAR_REST_Z = 17.0

    def apply(self, state, shared_info: Dict[str, Any]) -> None:
        del shared_info

        ball_x = float(np.random.uniform(-1200.0, 1200.0))
        ball_y = float(np.random.uniform(-1200.0, 1200.0))
        state.ball.position = np.array([ball_x, ball_y, self.BALL_REST_Z], dtype=np.float32)
        state.ball.linear_velocity = np.random.uniform(
            low=[-75.0, -75.0, 0.0],
            high=[75.0, 75.0, 0.0],
        ).astype(np.float32)
        state.ball.angular_velocity = np.zeros(3, dtype=np.float32)

        blue_cars = [car for car in state.cars.values() if car.team_num == 0]
        orange_cars = [car for car in state.cars.values() if car.team_num == 1]

        for index, car in enumerate(blue_cars):
            self._place_car(car, ball_x, ball_y, is_blue=True, slot=index)

        for index, car in enumerate(orange_cars):
            self._place_car(car, ball_x, ball_y, is_blue=False, slot=index)

    def _place_car(self, car, ball_x: float, ball_y: float, is_blue: bool, slot: int) -> None:
        if is_blue:
            longitudinal_gap = np.random.uniform(600.0 + slot * 150.0, 1400.0 + slot * 150.0)
            lateral_offset = np.random.uniform(-500.0, 500.0)
            target_x = float(np.clip(ball_x + lateral_offset, -2500.0, 2500.0))
            target_y = float(np.clip(ball_y - longitudinal_gap, -3000.0, 3000.0))
        else:
            # If opponents are enabled later, keep them far enough away that
            # they do not dominate the foundation "touch the ball" task.
            longitudinal_gap = np.random.uniform(2200.0 + slot * 250.0, 3200.0 + slot * 250.0)
            lateral_offset = np.random.uniform(-1200.0, 1200.0)
            target_x = float(np.clip(ball_x + lateral_offset, -3200.0, 3200.0))
            target_y = float(np.clip(ball_y + longitudinal_gap, -3800.0, 3800.0))

        to_ball = np.array([ball_x - target_x, ball_y - target_y], dtype=np.float32)
        desired_yaw = math.atan2(float(to_ball[1]), float(to_ball[0]))
        desired_yaw += float(np.random.uniform(-0.18, 0.18))

        forward_speed = float(np.random.uniform(150.0, 900.0 if is_blue else 500.0))
        forward_vec = np.array([math.cos(desired_yaw), math.sin(desired_yaw), 0.0], dtype=np.float32)

        car.physics.position = np.array([target_x, target_y, self.CAR_REST_Z], dtype=np.float32)
        car.physics.linear_velocity = forward_vec * forward_speed
        car.physics.angular_velocity = np.zeros(3, dtype=np.float32)
        car.physics.euler_angles = np.array([0.0, desired_yaw, 0.0], dtype=np.float32)
        car.boost_amount = float(np.random.uniform(35.0, 80.0 if is_blue else 60.0))


class CombinedRewardAdapter:
    """
    Bridges the repo's dict-based reward functions onto the RLGym reward API.
    """

    def __init__(self, combined_reward):
        self.combined_reward = combined_reward
        self.prev_states: Dict[Any, Dict[str, Any]] = {}

    def reset(self, agents, initial_state, shared_info: Dict[str, Any]) -> None:
        self.prev_states = {
            agent_id: extract_state_dict(agent_id, initial_state, shared_info)
            for agent_id in agents
        }
        self.combined_reward.reset()
        shared_info["reward_breakdowns"] = {agent_id: {} for agent_id in agents}

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info: Dict[str, Any]) -> Dict[Any, float]:
        rewards = {}
        breakdowns = {}

        for agent_id in agents:
            current_state = extract_state_dict(agent_id, state, shared_info)
            prev_state = self.prev_states.get(agent_id)
            total_reward, breakdown = self.combined_reward.compute_components(current_state, prev_state)
            rewards[agent_id] = total_reward
            breakdowns[agent_id] = breakdown
            self.prev_states[agent_id] = current_state

        shared_info["reward_breakdowns"] = breakdowns
        return rewards


class RLGymEnv:
    """
    Single-agent wrapper over a real multi-agent RLGym match.

    The learner controls the first blue car. If an opponent exists, it is driven by a
    small hand-coded policy so training/evaluation always runs against a real adversary.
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
        kickoff_reset_prob: float = 0.25,
        control_mode: str = "grounded_basic",
        reward_fn=None,
    ):
        self.use_rocketsim = use_rocketsim
        self.spawn_opponents = spawn_opponents
        self.num_opponents = num_opponents if spawn_opponents else 0
        self.num_teammates = num_teammates
        self.game_speed = game_speed
        self.tick_skip = tick_skip
        self.random_resets = random_resets
        self.kickoff_reset_prob = kickoff_reset_prob
        self.control_mode = control_mode
        self.reward_fn = reward_fn
        self.action_parser = LookupTableActionParser(repeats=self.tick_skip, control_mode=self.control_mode)

        self.env = self._build_env()
        self.backend_name = "RocketSim" if use_rocketsim else "RLGym"
        self.observation_space = ("real", OBSERVATION_DIM)
        self.action_space = ("discrete", self.action_parser.num_actions)

        self.agents = []
        self.learner_agent = None
        self.opponent_agents = []
        self.current_obs: Dict[Any, np.ndarray] = {}
        self.current_state = None
        self.current_shared_info: Dict[str, Any] = {}
        self.last_info: Dict[str, Any] = {}

        self._validate_environment()

    def _build_env(self):
        try:
            from rlgym.api import RLGym
            from rlgym.rocket_league.sim.rocketsim_engine import RocketSimEngine
            from rlgym_tools.rocket_league.done_conditions.game_condition import GameCondition
            from rlgym_tools.rocket_league.shared_info_providers.scoreboard_provider import ScoreboardProvider
        except ImportError as exc:
            raise RuntimeError(
                "Real training requires rlgym, rlgym-tools, and RocketSim-compatible dependencies."
            ) from exc

        if self.reward_fn is None:
            raise RuntimeError("RLGymEnv requires a real reward function; received None.")

        shared_reward = CombinedRewardAdapter(self.reward_fn)
        transition_engine = RocketSimEngine() if self.use_rocketsim else RocketSimEngine()

        return RLGym(
            state_mutator=CombinedStateMutator(
                num_teammates=self.num_teammates,
                num_opponents=self.num_opponents,
                random_resets=self.random_resets,
                kickoff_reset_prob=self.kickoff_reset_prob,
            ),
            obs_builder=CanonicalObsBuilder(),
            action_parser=self.action_parser,
            reward_fn=shared_reward,
            transition_engine=transition_engine,
            termination_cond=GameCondition(),
            shared_info_provider=ScoreboardProvider(),
        )

    def _validate_environment(self) -> None:
        obs, _ = self.reset()
        if obs.shape != (OBSERVATION_DIM,):
            raise RuntimeError(f"Unexpected observation shape {obs.shape}; expected {(OBSERVATION_DIM,)}")
        if self.action_dim != 1:
            raise RuntimeError(f"Unexpected policy action dimension {self.action_dim}; expected 1")
        zero_action = np.zeros(self.action_dim, dtype=np.float32)
        _, _, _, _, info = self.step(zero_action)
        if "scoreboard" not in info:
            raise RuntimeError("Environment validation failed: scoreboard info missing after step.")
        self.reset()

    def _refresh_agents(self, obs_dict: Dict[Any, np.ndarray]) -> None:
        self.agents = list(obs_dict.keys())
        self.learner_agent = get_default_agent_id(self.env.state)
        self.opponent_agents = [agent_id for agent_id in self.agents if agent_id != self.learner_agent]

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, dict]:
        del seed
        self.current_obs = self.env.reset()
        self._refresh_agents(self.current_obs)
        self.env.shared_info["previous_actions"] = {
            agent_id: np.zeros(CONTROL_DIM, dtype=np.float32)
            for agent_id in self.agents
        }
        self.current_state = self.env.state
        self.current_shared_info = dict(self.env.shared_info)
        self.last_info = self._build_info(self.current_state, self.current_shared_info, None, None)
        return np.asarray(self.current_obs[self.learner_agent], dtype=np.float32), dict(self.last_info)

    def _build_opponent_action(self, agent_id: Any) -> np.ndarray:
        car = self.current_state.cars[agent_id]
        car_pos = np.asarray(car.physics.position, dtype=np.float32)
        car_vel = np.asarray(car.physics.linear_velocity, dtype=np.float32)
        ball_pos = np.asarray(self.current_state.ball.position, dtype=np.float32)

        to_ball = ball_pos[:2] - car_pos[:2]
        distance = float(np.linalg.norm(to_ball))
        if distance < 1e-6:
            return np.zeros(ACTION_DIM, dtype=np.float32)

        target_angle = math.atan2(float(to_ball[1]), float(to_ball[0]))
        yaw_error = math.atan2(math.sin(target_angle - float(car.physics.yaw)), math.cos(target_angle - float(car.physics.yaw)))

        speed = float(np.linalg.norm(car_vel[:2]))
        steer = float(np.clip(yaw_error * 3.0, -1.0, 1.0))
        throttle = 1.0 if abs(yaw_error) < 1.7 else 0.4
        boost = 1.0 if abs(yaw_error) < 0.2 and distance > 1200 and speed < 1800 and car.boost_amount > 5 else 0.0
        handbrake = 1.0 if abs(yaw_error) > 1.2 else 0.0
        jump = 1.0 if distance < 220 and ball_pos[2] > 180 and not car.is_demoed else 0.0

        return np.array([throttle, steer, 0.0, steer, 0.0, jump, boost, handbrake], dtype=np.float32)

    def _build_action_dict(self, learner_action: np.ndarray) -> Dict[Any, np.ndarray]:
        action_dict = {
            self.learner_agent: np.asarray(learner_action, dtype=np.float32)
        }
        for agent_id in self.opponent_agents:
            action_dict[agent_id] = self._build_opponent_action(agent_id)
        return action_dict

    def _build_previous_action_dict(self, learner_action: np.ndarray) -> Dict[Any, np.ndarray]:
        prev_actions = {
            self.learner_agent: self.decode_action(learner_action),
        }
        for agent_id in self.opponent_agents:
            prev_actions[agent_id] = sanitize_action(
                np.asarray(self._build_opponent_action(agent_id), dtype=np.float32),
                control_mode=self.control_mode,
            )
        return prev_actions

    def decode_action(self, action: np.ndarray | float | int) -> np.ndarray:
        return decode_policy_action(action, control_mode=self.control_mode)

    def _build_info(
        self,
        state,
        shared_info: Dict[str, Any],
        rewards: Optional[Dict[Any, float]],
        terminated: Optional[Dict[Any, bool]],
    ) -> Dict[str, Any]:
        learner_state = extract_state_dict(self.learner_agent, state, shared_info)
        prev_state = getattr(self, "_prev_learner_state", None)
        scoreboard = shared_info.get("scoreboard")

        ball_touch = False
        if prev_state is not None:
            ball_touch = learner_state["player_ball_hits"] > prev_state["player_ball_hits"]

        info = {
            "agent_id": self.learner_agent,
            "ball_touch": ball_touch,
            "goal_scored": learner_state["goal_scored"],
            "goal_conceded": learner_state["goal_conceded"],
            "team_score": learner_state["team_score"],
            "opponent_score": learner_state["opponent_score"],
            "player_ball_hits": learner_state["player_ball_hits"],
            "player_boost": learner_state["player_boost"],
            "scoreboard": {
                "blue_score": int(scoreboard.blue_score) if scoreboard is not None else 0,
                "orange_score": int(scoreboard.orange_score) if scoreboard is not None else 0,
                "game_timer_seconds": float(scoreboard.game_timer_seconds) if scoreboard is not None else 0.0,
                "go_to_kickoff": bool(scoreboard.go_to_kickoff) if scoreboard is not None else False,
                "is_over": bool(scoreboard.is_over) if scoreboard is not None else False,
            },
            "reward_breakdown": shared_info.get("reward_breakdowns", {}).get(self.learner_agent, {}),
        }
        if rewards is not None:
            info["raw_reward"] = float(rewards.get(self.learner_agent, 0.0))
        if terminated is not None:
            info["terminated"] = bool(terminated.get(self.learner_agent, False))

        self._prev_learner_state = learner_state
        return info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        action_dict = self._build_action_dict(action)
        self.env.shared_info["previous_actions"] = self._build_previous_action_dict(action)
        obs_dict, rewards, terminated, truncated = self.env.step(action_dict)

        self.current_obs = obs_dict
        self.current_state = self.env.state
        self.current_shared_info = dict(self.env.shared_info)

        learner_obs = np.asarray(obs_dict[self.learner_agent], dtype=np.float32)
        learner_reward = float(rewards[self.learner_agent])
        learner_terminated = bool(terminated[self.learner_agent])
        learner_truncated = bool(truncated[self.learner_agent])
        info = self._build_info(self.current_state, self.current_shared_info, rewards, terminated)
        self.last_info = info

        return learner_obs, learner_reward, learner_terminated, learner_truncated, info

    def render(self):
        if hasattr(self.env, "render") and self.env.renderer is not None:
            return self.env.render()
        return None

    def close(self):
        self.env.close()

    def get_state(self) -> Dict[str, Any]:
        return extract_state_dict(self.learner_agent, self.current_state, self.current_shared_info)

    @property
    def observation_dim(self) -> int:
        return OBSERVATION_DIM

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def num_actions(self) -> int:
        return self.action_parser.num_actions

    @property
    def is_discrete_action(self) -> bool:
        return True


def make_env(config: dict, reward_fn=None) -> RLGymEnv:
    env_config = config.get("environment", {})
    return RLGymEnv(
        use_rocketsim=env_config.get("use_rocketsim", True),
        spawn_opponents=env_config.get("spawn_opponents", True),
        num_opponents=env_config.get("num_opponents", 1),
        num_teammates=env_config.get("num_teammates", 0),
        game_speed=env_config.get("game_speed", 1.0),
        tick_skip=env_config.get("tick_skip", 8),
        random_resets=env_config.get("random_resets", True),
        kickoff_reset_prob=env_config.get("kickoff_reset_prob", 0.25),
        control_mode=env_config.get("control_mode", "grounded_basic"),
        reward_fn=reward_fn,
    )


class DummyEnv:
    """
    Explicit fallback for isolated smoke tests.

    It is intentionally not used automatically by training or evaluation scripts.
    """

    def __init__(self, obs_dim: int = OBSERVATION_DIM, action_dim: int = ACTION_DIM):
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
        del seed
        return np.zeros(self._obs_dim, dtype=np.float32), {}

    def step(self, action):
        del action
        obs = np.random.randn(self._obs_dim).astype(np.float32) * 0.1
        reward = float(np.random.randn() * 0.1)
        terminated = bool(np.random.random() < 0.01)
        truncated = False
        return obs, reward, terminated, truncated, {"scoreboard": {"blue_score": 0, "orange_score": 0}}

    def close(self):
        return None
