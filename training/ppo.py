"""
PPO (Proximal Policy Optimization) trainer for Rocket League bot.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from collections import defaultdict, deque
import time
import os
from datetime import datetime
import json
import shutil

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

from models.actor_critic import ActorCritic, build_model

class RolloutBuffer:
    """
    Buffer for storing rollout data during training.
    """
    
    def __init__(self, buffer_size: int, obs_dim: int, action_dim: int, device: str = "cpu"):
        self.buffer_size = buffer_size
        self.device = device
        
        # Storage
        self.observations = torch.zeros((buffer_size, obs_dim), device=device)
        self.actions = torch.zeros((buffer_size, action_dim), device=device)
        self.rewards = torch.zeros(buffer_size, device=device)
        self.values = torch.zeros(buffer_size, device=device)
        self.log_probs = torch.zeros(buffer_size, device=device)
        self.dones = torch.zeros(buffer_size, device=device)
        
        self.ptr = 0
        self.size = 0
    
    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        value: float,
        log_prob: float,
        done: bool,
    ):
        """Add a single transition to the buffer."""
        self.observations[self.ptr] = torch.from_numpy(obs).float()
        self.actions[self.ptr] = torch.from_numpy(action).float()
        self.rewards[self.ptr] = reward
        self.values[self.ptr] = value
        self.log_probs[self.ptr] = log_prob
        self.dones[self.ptr] = float(done)
        
        self.ptr = (self.ptr + 1) % self.buffer_size
        self.size = min(self.size + 1, self.buffer_size)
    
    def get(self) -> Dict[str, torch.Tensor]:
        """Get all data from buffer."""
        return {
            "observations": self.observations[:self.size],
            "actions": self.actions[:self.size],
            "rewards": self.rewards[:self.size],
            "values": self.values[:self.size],
            "log_probs": self.log_probs[:self.size],
            "dones": self.dones[:self.size],
        }
    
    def clear(self):
        """Clear the buffer."""
        self.ptr = 0
        self.size = 0


class PPOTrainer:
    """
    PPO trainer for Rocket League bot.
    
    Implements Proximal Policy Optimization with:
    - Generalized Advantage Estimation (GAE)
    - Value function clipping
    - Entropy bonus
    - Gradient clipping
    """
    
    def __init__(
        self,
        model: ActorCritic,
        config: dict,
        device: str = "auto",
    ):
        """
        Initialize PPO trainer.
        
        Args:
            model: ActorCritic model to train
            config: Training configuration dictionary
            device: Device to use ("auto", "cpu", "cuda")
        """
        # Device setup
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        self.model = model.to(self.device)
        self.config = config
        
        # Training hyperparameters
        training_config = config.get("training", {})
        self.learning_rate = training_config.get("learning_rate", 3e-4)
        self.gamma = training_config.get("gamma", 0.99)
        self.gae_lambda = training_config.get("gae_lambda", 0.95)
        self.clip_range = training_config.get("clip_range", 0.2)
        self.ent_coef = training_config.get("ent_coef", 0.01)
        self.vf_coef = training_config.get("vf_coef", 0.5)
        self.max_grad_norm = training_config.get("max_grad_norm", 0.5)
        self.n_epochs = training_config.get("n_epochs", 10)
        self.batch_size = training_config.get("batch_size", 4096)
        
        # Optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.LinearLR(
            self.optimizer,
            start_factor=1.0,
            end_factor=0.0,
            total_iters=training_config.get("timesteps_per_run", 100_000_000),
        )
        
        # Logging
        self.use_wandb = training_config.get("use_wandb", False) and HAS_WANDB
        self.wandb_project = training_config.get("wandb_project", "rl-bot")
        self.wandb_entity = training_config.get("wandb_entity", None)
        
        # Checkpointing
        self.save_freq = training_config.get("save_freq", 1_000_000)
        self.save_path = training_config.get("save_path", "checkpoints/")
        
        # Training state
        self.total_timesteps = 0
        self.episode_rewards = deque(maxlen=100)
        self.episode_lengths = deque(maxlen=100)
        self.episode_ball_touches = deque(maxlen=100)
        self.episode_goals_scored = deque(maxlen=100)
        self.episode_goals_conceded = deque(maxlen=100)
        self.reward_component_windows = defaultdict(lambda: deque(maxlen=100))
        self.action_metric_windows = defaultdict(lambda: deque(maxlen=100))
        self.training_history = []
        self.current_episode_stats = self._new_episode_stats()

    def _new_episode_stats(self) -> Dict[str, Any]:
        return {
            "reward": 0.0,
            "length": 0,
            "ball_touches": 0,
            "goals_scored": 0,
            "goals_conceded": 0,
            "reward_breakdown": defaultdict(float),
            "action_usage": defaultdict(float),
        }

    def _record_step_stats(
        self,
        reward: float,
        info: Dict[str, Any],
        effective_action: np.ndarray,
    ) -> None:
        self.current_episode_stats["reward"] += float(reward)
        self.current_episode_stats["length"] += 1
        self.current_episode_stats["ball_touches"] += int(bool(info.get("ball_touch", False)))
        self.current_episode_stats["goals_scored"] += int(bool(info.get("goal_scored", False)))
        self.current_episode_stats["goals_conceded"] += int(bool(info.get("goal_conceded", False)))

        for name, value in info.get("reward_breakdown", {}).items():
            self.current_episode_stats["reward_breakdown"][name] += float(value)

        effective_action = np.asarray(effective_action, dtype=np.float32)
        action_usage = self.current_episode_stats["action_usage"]
        action_usage["effective_throttle_mean"] += float(effective_action[0])
        action_usage["effective_steer_mean"] += float(effective_action[1])
        action_usage["effective_abs_steer_mean"] += abs(float(effective_action[1]))
        action_usage["effective_boost_rate"] += float(effective_action[6] > 0.5)
        action_usage["left_steer_rate"] += float(effective_action[1] < -0.2)
        action_usage["right_steer_rate"] += float(effective_action[1] > 0.2)
        action_usage["straight_rate"] += float(abs(float(effective_action[1])) < 0.05)

    def _finalize_episode_stats(self) -> Dict[str, Any]:
        reward_breakdown_totals = dict(self.current_episode_stats["reward_breakdown"])
        action_usage_totals = dict(self.current_episode_stats["action_usage"])
        episode_length = max(1, int(self.current_episode_stats["length"]))
        episode_stats = {
            "reward": float(self.current_episode_stats["reward"]),
            "length": int(self.current_episode_stats["length"]),
            "ball_touches": int(self.current_episode_stats["ball_touches"]),
            "goals_scored": int(self.current_episode_stats["goals_scored"]),
            "goals_conceded": int(self.current_episode_stats["goals_conceded"]),
            "reward_breakdown": {
                name: float(value) / episode_length
                for name, value in reward_breakdown_totals.items()
            },
            "action_usage": {
                name: float(value) / episode_length
                for name, value in action_usage_totals.items()
            },
        }

        self.episode_rewards.append(episode_stats["reward"])
        self.episode_lengths.append(episode_stats["length"])
        self.episode_ball_touches.append(episode_stats["ball_touches"])
        self.episode_goals_scored.append(episode_stats["goals_scored"])
        self.episode_goals_conceded.append(episode_stats["goals_conceded"])

        for name, value in episode_stats["reward_breakdown"].items():
            self.reward_component_windows[name].append(value)
        for name, value in episode_stats["action_usage"].items():
            self.action_metric_windows[name].append(value)

        self.current_episode_stats = self._new_episode_stats()
        return episode_stats

    def _build_training_snapshot(self, metrics: Dict[str, float], elapsed: float) -> Dict[str, Any]:
        current_length = max(1, int(self.current_episode_stats["length"]))
        reward_components = {
            name: float(np.mean(values))
            for name, values in self.reward_component_windows.items()
            if values
        }
        if not reward_components and self.current_episode_stats["reward_breakdown"]:
            reward_components = {
                name: float(value) / current_length
                for name, value in self.current_episode_stats["reward_breakdown"].items()
            }

        action_usage = {
            name: float(np.mean(values))
            for name, values in self.action_metric_windows.items()
            if values
        }
        if not action_usage and self.current_episode_stats["action_usage"]:
            action_usage = {
                name: float(value) / current_length
                for name, value in self.current_episode_stats["action_usage"].items()
            }

        snapshot = {
            "timesteps": int(self.total_timesteps),
            "time_elapsed_sec": float(elapsed),
            "policy_loss": float(metrics["policy_loss"]),
            "value_loss": float(metrics["value_loss"]),
            "entropy": float(metrics["entropy"]),
            "learning_rate": float(metrics["learning_rate"]),
            "mean_episode_reward": float(np.mean(self.episode_rewards)) if self.episode_rewards else 0.0,
            "mean_episode_length": float(np.mean(self.episode_lengths)) if self.episode_lengths else 0.0,
            "mean_ball_touches": float(np.mean(self.episode_ball_touches)) if self.episode_ball_touches else 0.0,
            "mean_goals_scored": float(np.mean(self.episode_goals_scored)) if self.episode_goals_scored else 0.0,
            "mean_goals_conceded": float(np.mean(self.episode_goals_conceded)) if self.episode_goals_conceded else 0.0,
            "reward_components": reward_components,
            "action_usage": action_usage,
        }
        return snapshot

    def _save_training_metrics(self, checkpoint_dir: str) -> None:
        metrics_path = os.path.join(checkpoint_dir, "training_metrics.json")
        payload = {
            "run_name": os.path.basename(checkpoint_dir),
            "saved_at": datetime.utcnow().isoformat() + "Z",
            "history": self.training_history,
        }
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    
    def compute_gae(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
        next_value: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Generalized Advantage Estimation.
        
        Args:
            rewards: Reward tensor
            values: Value estimates
            dones: Done flags
            next_value: Value estimate for state after last in buffer
        
        Returns:
            advantages: GAE advantages
            returns: Discounted returns
        """
        advantages = torch.zeros_like(rewards)
        last_gae = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_val = next_value
            else:
                next_val = values[t + 1]
            
            delta = rewards[t] + self.gamma * next_val * (1 - dones[t]) - values[t]
            advantages[t] = last_gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * last_gae
        
        returns = advantages + values
        
        return advantages, returns
    
    def update(self, buffer: RolloutBuffer) -> Dict[str, float]:
        """
        Perform PPO update.
        
        Args:
            buffer: Rollout buffer with collected data
        
        Returns:
            Dictionary of training metrics
        """
        # Get data from buffer
        data = buffer.get()
        
        obs = data["observations"]
        actions = data["actions"]
        old_log_probs = data["log_probs"]
        rewards = data["rewards"]
        values = data["values"]
        dones = data["dones"]
        
        # Get value for last state
        with torch.no_grad():
            _, last_value, _ = self.model(obs[-1].unsqueeze(0))
            last_value = last_value.item()
        
        # Compute GAE
        advantages, returns = self.compute_gae(rewards, values, dones, last_value)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Training metrics
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        num_updates = 0
        
        # PPO epochs
        for _ in range(self.n_epochs):
            # Shuffle indices
            indices = np.random.permutation(len(obs))
            
            # Mini-batch updates
            for start in range(0, len(obs), self.batch_size):
                end = start + self.batch_size
                mb_indices = indices[start:end]
                
                # Get mini-batch
                mb_obs = obs[mb_indices]
                mb_actions = actions[mb_indices]
                mb_old_log_probs = old_log_probs[mb_indices]
                mb_advantages = advantages[mb_indices]
                mb_returns = returns[mb_indices]
                
                # Forward pass
                new_log_probs, entropy, new_values = self.model.evaluate_actions(
                    mb_obs, mb_actions
                )
                
                # Policy loss (clipped)
                ratio = torch.exp(new_log_probs - mb_old_log_probs)
                policy_loss_1 = mb_advantages * ratio
                policy_loss_2 = mb_advantages * torch.clamp(
                    ratio, 1 - self.clip_range, 1 + self.clip_range
                )
                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()
                
                # Value loss
                value_loss = nn.functional.mse_loss(new_values.squeeze(), mb_returns)
                
                # Total loss
                loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy.mean()
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()
                
                # Track metrics
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.mean().item()
                num_updates += 1
        
        # Update learning rate
        self.scheduler.step()
        
        return {
            "policy_loss": total_policy_loss / num_updates,
            "value_loss": total_value_loss / num_updates,
            "entropy": total_entropy / num_updates,
            "learning_rate": self.optimizer.param_groups[0]["lr"],
        }
    
    def train(
        self,
        env,
        total_timesteps: int,
        run_name: str = "ppo_run",
        checkpoint_freq: Optional[int] = None,
    ):
        """
        Main training loop.
        
        Args:
            env: Environment to train in
            total_timesteps: Total timesteps to train for
            run_name: Name for this run (for logging/checkpoints)
            checkpoint_freq: How often to save checkpoints
        """
        if checkpoint_freq is None:
            checkpoint_freq = self.save_freq
        
        # Initialize W&B
        if self.use_wandb:
            wandb.init(
                project=self.wandb_project,
                entity=self.wandb_entity,
                name=run_name,
                config={
                    "total_timesteps": total_timesteps,
                    "learning_rate": self.learning_rate,
                    "gamma": self.gamma,
                    "gae_lambda": self.gae_lambda,
                    "clip_range": self.clip_range,
                    "batch_size": self.batch_size,
                },
            )
        
        # Create checkpoint directory
        checkpoint_dir = os.path.join(self.save_path, run_name)
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Get dimensions
        obs_dim = env.observation_dim
        action_dim = env.action_dim
        
        # Create rollout buffer
        buffer = RolloutBuffer(
            buffer_size=self.batch_size * 4,
            obs_dim=obs_dim,
            action_dim=action_dim,
            device=self.device,
        )
        
        # Training loop
        obs, _ = env.reset()
        start_time = time.time()
        
        print(f"Starting training for {total_timesteps:,} timesteps...")
        
        while self.total_timesteps < total_timesteps:
            # Collect rollout
            rollout_steps = min(self.batch_size, total_timesteps - self.total_timesteps)
            for _ in range(rollout_steps):
                # Get action from model
                with torch.no_grad():
                    obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
                    action, log_prob, value, _ = self.model.get_action(obs_tensor)
                    action = action.squeeze(0).cpu().numpy()
                    log_prob = log_prob.item()
                    value = value.item()
                
                # Take step
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                # Store transition
                buffer.add(obs, action, reward, value, log_prob, done)
                self._record_step_stats(
                    reward,
                    info,
                    env.decode_action(action) if hasattr(env, "decode_action") else np.asarray(action, dtype=np.float32),
                )
                
                # Update counters
                obs = next_obs
                self.total_timesteps += 1
                
                # Episode ended
                if done:
                    episode_stats = self._finalize_episode_stats()
                    
                    # Log episode stats
                    if self.use_wandb and len(self.episode_rewards) % 10 == 0:
                        episode_log = {
                            "episode_reward_mean": np.mean(self.episode_rewards),
                            "episode_length_mean": np.mean(self.episode_lengths),
                            "episode_ball_touches_mean": np.mean(self.episode_ball_touches) if self.episode_ball_touches else 0.0,
                            "episode_goals_scored_mean": np.mean(self.episode_goals_scored) if self.episode_goals_scored else 0.0,
                            "episode_goals_conceded_mean": np.mean(self.episode_goals_conceded) if self.episode_goals_conceded else 0.0,
                            "timesteps": self.total_timesteps,
                        }
                        for name, value in episode_stats["reward_breakdown"].items():
                            episode_log[f"reward_component/{name}"] = value
                        for name, value in episode_stats["action_usage"].items():
                            episode_log[f"action_usage/{name}"] = value
                        wandb.log(episode_log)
                    
                    # Reset
                    obs, _ = env.reset()
                
                # Check if we should update
                if buffer.size >= self.batch_size or self.total_timesteps >= total_timesteps:
                    break
            
            # PPO update
            metrics = self.update(buffer)
            buffer.clear()
            
            # Log training metrics
            if self.use_wandb:
                training_log = {
                    "timesteps": self.total_timesteps,
                    "policy_loss": metrics["policy_loss"],
                    "value_loss": metrics["value_loss"],
                    "entropy": metrics["entropy"],
                    "learning_rate": metrics["learning_rate"],
                    "time_elapsed": time.time() - start_time,
                }
                if self.episode_ball_touches:
                    training_log["mean_ball_touches"] = np.mean(self.episode_ball_touches)
                    training_log["mean_goals_scored"] = np.mean(self.episode_goals_scored)
                    training_log["mean_goals_conceded"] = np.mean(self.episode_goals_conceded)
                wandb.log(training_log)
            
            # Print progress with time estimate
            if self.total_timesteps % 10_000 == 0 or self.total_timesteps >= total_timesteps:
                elapsed = time.time() - start_time
                fps = self.total_timesteps / elapsed
                mean_reward = np.mean(self.episode_rewards) if self.episode_rewards else 0
                mean_touches = np.mean(self.episode_ball_touches) if self.episode_ball_touches else 0
                mean_goals = np.mean(self.episode_goals_scored) if self.episode_goals_scored else 0
                mean_conceded = np.mean(self.episode_goals_conceded) if self.episode_goals_conceded else 0
                
                # Calculate progress and ETA
                progress = self.total_timesteps / total_timesteps * 100
                remaining_timesteps = total_timesteps - self.total_timesteps
                eta_seconds = remaining_timesteps / fps if fps > 0 else 0
                eta_hours = int(eta_seconds // 3600)
                eta_minutes = int((eta_seconds % 3600) // 60)
                eta_seconds = int(eta_seconds % 60)
                
                # Format elapsed time
                elapsed_hours = int(elapsed // 3600)
                elapsed_minutes = int((elapsed % 3600) // 60)
                elapsed_secs = int(elapsed % 60)

                snapshot = self._build_training_snapshot(metrics, elapsed)
                self.training_history.append(snapshot)
                top_components = snapshot["reward_components"]
                action_usage = snapshot["action_usage"]
                key_component_text = ", ".join(
                    f"{name}={top_components.get(name, 0.0):.3f}"
                    for name in [
                        "state_quality_delta",
                        "player_quality_delta",
                        "ball_approach",
                        "ball_distance",
                        "player_velocity_toward_ball",
                        "ball_orbit_penalty",
                        "turning_rate_penalty",
                        "turning_without_progress_penalty",
                        "ball_touch",
                        "facing_ball",
                    ]
                    if name in top_components
                )
                action_text = ", ".join(
                    [
                        f"left={action_usage.get('left_steer_rate', 0.0):.2f}",
                        f"right={action_usage.get('right_steer_rate', 0.0):.2f}",
                        f"straight={action_usage.get('straight_rate', 0.0):.2f}",
                        f"|steer|={action_usage.get('effective_abs_steer_mean', 0.0):.2f}",
                        f"thr={action_usage.get('effective_throttle_mean', 0.0):.2f}",
                        f"boost={action_usage.get('effective_boost_rate', 0.0):.2f}",
                    ]
                )
                
                print(
                    f"\n{'='*60}\n"
                    f"Progress: {progress:.1f}% ({self.total_timesteps:,}/{total_timesteps:,})\n"
                    f"Elapsed: {elapsed_hours:02d}:{elapsed_minutes:02d}:{elapsed_secs:02d} | "
                    f"ETA: {eta_hours:02d}:{eta_minutes:02d}:{eta_seconds:02d}\n"
                    f"FPS: {fps:.0f} | Mean Reward: {mean_reward:.2f} | Touches: {mean_touches:.2f}\n"
                    f"Goals: {mean_goals:.2f} | Conceded: {mean_conceded:.2f}\n"
                    f"Policy Loss: {metrics['policy_loss']:.4f} | "
                    f"Value Loss: {metrics['value_loss']:.4f}\n"
                    f"Action Usage: {action_text}\n"
                    f"Reward Signals: {key_component_text or 'n/a'}\n"
                    f"{'='*60}"
                )
                self._save_training_metrics(checkpoint_dir)
            
            # Save checkpoint
            if self.total_timesteps % checkpoint_freq == 0:
                checkpoint_path = os.path.join(
                    checkpoint_dir, f"checkpoint_{self.total_timesteps}.pt"
                )
                self.save(checkpoint_path, run_name=run_name, obs_dim=obs_dim, action_dim=action_dim)
                self.save(
                    os.path.join(checkpoint_dir, "latest.pt"),
                    run_name=run_name,
                    obs_dim=obs_dim,
                    action_dim=action_dim,
                )
                self._save_training_metrics(checkpoint_dir)
                print(f"Saved checkpoint: {checkpoint_path}")
        
        # Save final model
        final_path = os.path.join(checkpoint_dir, "final.pt")
        self.save(final_path, run_name=run_name, obs_dim=obs_dim, action_dim=action_dim)
        latest_dir = os.path.join(self.save_path, "latest")
        os.makedirs(latest_dir, exist_ok=True)
        latest_final_path = os.path.join(latest_dir, "final.pt")
        shutil.copyfile(final_path, latest_final_path)
        self._save_training_metrics(checkpoint_dir)
        print(f"Training complete! Final model saved to: {final_path}")
        
        # Finish W&B run
        if self.use_wandb:
            wandb.finish()
    
    def save(self, path: str, run_name: Optional[str] = None, obs_dim: Optional[int] = None, action_dim: Optional[int] = None):
        """Save model checkpoint."""
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "total_timesteps": self.total_timesteps,
            "config": self.config,
            "run_name": run_name,
            "observation_dim": obs_dim,
            "action_dim": action_dim,
            "saved_at": datetime.utcnow().isoformat() + "Z",
        }, path)
    
    def load(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.total_timesteps = checkpoint.get("total_timesteps", 0)
        print(f"Loaded checkpoint from: {path}")


def build_trainer(config: dict, device: str = "auto") -> PPOTrainer:
    """
    Build PPO trainer from configuration.
    
    Args:
        config: Full configuration dictionary
        device: Device to use
    
    Returns:
        PPOTrainer instance
    """
    # Build model
    model = build_model(config)
    
    # Create trainer
    return PPOTrainer(model, config, device=device)
