"""
Shared observation and state extraction helpers.

This observation path is now closer in spirit to Nexto:
- relative ball/opponent features in the player's local frame
- orientation vectors instead of raw Euler angles alone
- previous action included in the observation

The reward system still uses the raw extracted state dict separately.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from rlgym.api.config.obs_builder import ObsBuilder
from rlgym.rocket_league.api.game_state import GameState

OBSERVATION_DIM = 41
ACTION_DIM = 8  # controller action dimensions, not policy action dimensions
DEFAULT_AGENT_ID = "blue-0"
FIELD_X = 4096.0
FIELD_Y = 5120.0
CEILING_Z = 2044.0
CAR_MAX_SPEED = 2300.0
BALL_MAX_SPEED = 6000.0
BOOST_MAX = 100.0
MATCH_TIME_SECONDS = 300.0


def _normalize_position(position: np.ndarray) -> np.ndarray:
    return np.array(
        [
            float(position[0]) / FIELD_X,
            float(position[1]) / FIELD_Y,
            float(position[2]) / CEILING_Z,
        ],
        dtype=np.float32,
    )


def _normalize_ball_velocity(velocity: np.ndarray) -> np.ndarray:
    return np.asarray(velocity, dtype=np.float32) / BALL_MAX_SPEED


def _normalize_car_velocity(velocity: np.ndarray) -> np.ndarray:
    return np.asarray(velocity, dtype=np.float32) / CAR_MAX_SPEED


def _rotation_from_physics(physics: Any) -> np.ndarray:
    return np.array([physics.pitch, physics.yaw, physics.roll], dtype=np.float32)


def _forward_from_rotation(rotation: np.ndarray) -> np.ndarray:
    pitch, yaw, _ = rotation
    cp = np.cos(pitch)
    sp = np.sin(pitch)
    cy = np.cos(yaw)
    sy = np.sin(yaw)
    return np.array([cp * cy, cp * sy, sp], dtype=np.float32)


def _up_from_rotation(rotation: np.ndarray) -> np.ndarray:
    pitch, yaw, roll = rotation
    cp = np.cos(pitch)
    sp = np.sin(pitch)
    cy = np.cos(yaw)
    sy = np.sin(yaw)
    cr = np.cos(roll)
    sr = np.sin(roll)
    return np.array(
        [
            cy * sp * cr + sy * sr,
            sy * sp * cr - cy * sr,
            cp * cr,
        ],
        dtype=np.float32,
    )


def _localize_with_yaw(vector: np.ndarray, yaw: float) -> np.ndarray:
    cy = np.cos(yaw)
    sy = np.sin(yaw)
    x = cy * float(vector[0]) + sy * float(vector[1])
    y = -sy * float(vector[0]) + cy * float(vector[1])
    return np.array([x, y, float(vector[2])], dtype=np.float32)


def _packet_has_flip(player_info: Any) -> float:
    if hasattr(player_info, "has_flip"):
        return float(player_info.has_flip)

    has_wheel_contact = bool(getattr(player_info, "has_wheel_contact", False))
    jumped = bool(getattr(player_info, "jumped", False))
    double_jumped = bool(getattr(player_info, "double_jumped", False))

    if has_wheel_contact:
        return 1.0
    if double_jumped:
        return 0.0
    if jumped:
        return 1.0
    return 1.0


def _get_opponent_id(agent_id: Any, state: GameState) -> Optional[Any]:
    player_team = state.cars[agent_id].team_num
    for other_id, other_car in state.cars.items():
        if other_id != agent_id and other_car.team_num != player_team:
            return other_id
    return None


def get_ordered_agent_ids(state: GameState) -> List[Any]:
    blue_agents = []
    orange_agents = []
    for agent_id, car in state.cars.items():
        if car.is_blue:
            blue_agents.append(agent_id)
        else:
            orange_agents.append(agent_id)
    return sorted(blue_agents) + sorted(orange_agents)


def get_default_agent_id(state: GameState) -> Any:
    ordered_agents = get_ordered_agent_ids(state)
    if not ordered_agents:
        raise RuntimeError("GameState contains no cars")
    for agent_id in ordered_agents:
        if str(agent_id).startswith("blue-0"):
            return agent_id
    return ordered_agents[0]


def _build_relative_observation(
    *,
    player_position: np.ndarray,
    player_velocity: np.ndarray,
    player_rotation: np.ndarray,
    player_boost: float,
    player_on_ground: float,
    player_has_flip: float,
    player_is_demoed: float,
    ball_position: np.ndarray,
    ball_velocity: np.ndarray,
    opponent_position: Optional[np.ndarray],
    opponent_velocity: Optional[np.ndarray],
    opponent_rotation: Optional[np.ndarray],
    previous_action: Optional[np.ndarray],
    goal_diff: float = 0.0,
    time_left: float = 1.0,
) -> np.ndarray:
    obs = np.zeros(OBSERVATION_DIM, dtype=np.float32)

    yaw = float(player_rotation[1])
    player_forward = _forward_from_rotation(player_rotation)
    player_up = _up_from_rotation(player_rotation)

    ball_rel_pos = _localize_with_yaw(ball_position - player_position, yaw)
    ball_rel_vel = _localize_with_yaw(ball_velocity - player_velocity, yaw)
    self_vel_local = _localize_with_yaw(player_velocity, yaw)

    obs[0:3] = _normalize_position(ball_rel_pos)
    obs[3:6] = _normalize_ball_velocity(ball_rel_vel)
    obs[6:9] = _normalize_car_velocity(self_vel_local)
    obs[9:12] = player_forward
    obs[12:15] = player_up
    obs[15] = float(player_boost) / BOOST_MAX
    obs[16] = float(player_on_ground)
    obs[17] = float(player_has_flip)
    obs[18] = float(player_is_demoed)

    if opponent_position is not None and opponent_velocity is not None and opponent_rotation is not None:
        opponent_rel_pos = _localize_with_yaw(opponent_position - player_position, yaw)
        opponent_rel_vel = _localize_with_yaw(opponent_velocity - player_velocity, yaw)
        opponent_forward = _localize_with_yaw(_forward_from_rotation(opponent_rotation), yaw)
        opponent_up = _localize_with_yaw(_up_from_rotation(opponent_rotation), yaw)
        obs[19:22] = _normalize_position(opponent_rel_pos)
        obs[22:25] = _normalize_car_velocity(opponent_rel_vel)
        obs[25:28] = opponent_forward
        obs[28:31] = opponent_up

    prev_action = np.zeros(ACTION_DIM, dtype=np.float32) if previous_action is None else np.asarray(previous_action, dtype=np.float32)
    obs[31:39] = prev_action[:ACTION_DIM]
    obs[39] = float(np.clip(goal_diff, -5.0, 5.0) / 5.0)
    obs[40] = float(np.clip(time_left, 0.0, MATCH_TIME_SECONDS) / MATCH_TIME_SECONDS)
    return obs


def build_observation_from_game_state(agent_id: Any, state: GameState, shared_info: Optional[Dict[str, Any]] = None) -> np.ndarray:
    player = state.cars[agent_id]
    player_physics = player.physics
    ball = state.ball
    opponent_id = _get_opponent_id(agent_id, state)
    opponent = state.cars[opponent_id] if opponent_id is not None else None
    opponent_physics = opponent.physics if opponent is not None else None
    scoreboard = (shared_info or {}).get("scoreboard")
    previous_actions = (shared_info or {}).get("previous_actions", {})

    goal_diff = 0.0
    time_left = MATCH_TIME_SECONDS
    if scoreboard is not None:
        if player.is_blue:
            goal_diff = float(scoreboard.blue_score - scoreboard.orange_score)
        else:
            goal_diff = float(scoreboard.orange_score - scoreboard.blue_score)
        time_left = float(scoreboard.game_timer_seconds)

    return _build_relative_observation(
        player_position=np.asarray(player_physics.position, dtype=np.float32),
        player_velocity=np.asarray(player_physics.linear_velocity, dtype=np.float32),
        player_rotation=_rotation_from_physics(player_physics),
        player_boost=float(player.boost_amount),
        player_on_ground=float(player.on_ground),
        player_has_flip=float(player.has_flip),
        player_is_demoed=float(player.is_demoed),
        ball_position=np.asarray(ball.position, dtype=np.float32),
        ball_velocity=np.asarray(ball.linear_velocity, dtype=np.float32),
        opponent_position=np.asarray(opponent_physics.position, dtype=np.float32) if opponent_physics is not None else None,
        opponent_velocity=np.asarray(opponent_physics.linear_velocity, dtype=np.float32) if opponent_physics is not None else None,
        opponent_rotation=_rotation_from_physics(opponent_physics) if opponent_physics is not None else None,
        previous_action=previous_actions.get(agent_id),
        goal_diff=goal_diff,
        time_left=time_left,
    )


def extract_state_dict(agent_id: Any, state: GameState, shared_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    player = state.cars[agent_id]
    player_physics = player.physics
    opponent_id = _get_opponent_id(agent_id, state)
    opponent = state.cars[opponent_id] if opponent_id is not None else None
    opponent_physics = opponent.physics if opponent is not None else None
    scoreboard = (shared_info or {}).get("scoreboard")

    team_score = 0
    opponent_score = 0
    if scoreboard is not None:
        if player.is_blue:
            team_score = int(scoreboard.blue_score)
            opponent_score = int(scoreboard.orange_score)
        else:
            team_score = int(scoreboard.orange_score)
            opponent_score = int(scoreboard.blue_score)

    return {
        "ball_position": np.asarray(state.ball.position, dtype=np.float32),
        "ball_velocity": np.asarray(state.ball.linear_velocity, dtype=np.float32),
        "player_position": np.asarray(player_physics.position, dtype=np.float32),
        "player_velocity": np.asarray(player_physics.linear_velocity, dtype=np.float32),
        "player_rotation": _rotation_from_physics(player_physics),
        "player_boost": float(player.boost_amount),
        "player_on_ground": bool(player.on_ground),
        "player_has_flip": bool(player.has_flip),
        "player_is_demoed": bool(player.is_demoed),
        "player_ball_hits": int(player.ball_touches),
        "player_demos_inflicted": 0,
        "player_saves": 0,
        "player_team": int(player.team_num),
        "team_score": team_score,
        "opponent_score": opponent_score,
        "goal_scored": bool(state.goal_scored and ((player.is_blue and state.scoring_team == 0) or (player.is_orange and state.scoring_team == 1))),
        "goal_conceded": bool(state.goal_scored and ((player.is_blue and state.scoring_team == 1) or (player.is_orange and state.scoring_team == 0))),
        "opponent_position": np.asarray(opponent_physics.position, dtype=np.float32) if opponent_physics is not None else np.zeros(3, dtype=np.float32),
        "opponent_velocity": np.asarray(opponent_physics.linear_velocity, dtype=np.float32) if opponent_physics is not None else np.zeros(3, dtype=np.float32),
        "opponent_rotation": _rotation_from_physics(opponent_physics) if opponent_physics is not None else np.zeros(3, dtype=np.float32),
        "opponent_is_demoed": bool(opponent.is_demoed) if opponent is not None else False,
    }


def build_observation_from_packet(packet: Any, player_index: int, previous_action: Optional[np.ndarray] = None) -> np.ndarray:
    my_car = packet.game_cars[player_index]
    opponent_car = None
    for i in range(packet.num_cars):
        candidate = packet.game_cars[i]
        if candidate.team != my_car.team:
            opponent_car = candidate
            break

    ball = packet.game_ball
    goal_diff = float(packet.teams[my_car.team].score - packet.teams[1 - my_car.team].score) if packet.num_teams >= 2 else 0.0
    time_left = float(getattr(packet.game_info, "game_time_remaining", MATCH_TIME_SECONDS))

    return _build_relative_observation(
        player_position=np.array([my_car.physics.location.x, my_car.physics.location.y, my_car.physics.location.z], dtype=np.float32),
        player_velocity=np.array([my_car.physics.velocity.x, my_car.physics.velocity.y, my_car.physics.velocity.z], dtype=np.float32),
        player_rotation=np.array([my_car.physics.rotation.pitch, my_car.physics.rotation.yaw, my_car.physics.rotation.roll], dtype=np.float32),
        player_boost=float(my_car.boost),
        player_on_ground=float(my_car.has_wheel_contact),
        player_has_flip=_packet_has_flip(my_car),
        player_is_demoed=float(my_car.is_demolished),
        ball_position=np.array([ball.physics.location.x, ball.physics.location.y, ball.physics.location.z], dtype=np.float32),
        ball_velocity=np.array([ball.physics.velocity.x, ball.physics.velocity.y, ball.physics.velocity.z], dtype=np.float32),
        opponent_position=np.array([opponent_car.physics.location.x, opponent_car.physics.location.y, opponent_car.physics.location.z], dtype=np.float32) if opponent_car is not None else None,
        opponent_velocity=np.array([opponent_car.physics.velocity.x, opponent_car.physics.velocity.y, opponent_car.physics.velocity.z], dtype=np.float32) if opponent_car is not None else None,
        opponent_rotation=np.array([opponent_car.physics.rotation.pitch, opponent_car.physics.rotation.yaw, opponent_car.physics.rotation.roll], dtype=np.float32) if opponent_car is not None else None,
        previous_action=previous_action,
        goal_diff=goal_diff,
        time_left=time_left,
    )


class CanonicalObsBuilder(ObsBuilder[Any, np.ndarray, GameState, tuple]):
    def get_obs_space(self, agent: Any) -> tuple:
        return ("real", OBSERVATION_DIM)

    def reset(self, agents: List[Any], initial_state: GameState, shared_info: Dict[str, Any]) -> None:
        return None

    def build_obs(self, agents: List[Any], state: GameState, shared_info: Dict[str, Any]) -> Dict[Any, np.ndarray]:
        return {
            agent_id: build_observation_from_game_state(agent_id, state, shared_info)
            for agent_id in agents
        }
