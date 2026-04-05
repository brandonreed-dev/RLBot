"""
Statistics collector for Rocket League bot training and evaluation.

Collects, aggregates, and exports statistics for performance tracking.
"""

import os
import json
from typing import Dict, List, Optional, Any
from collections import defaultdict, deque
from dataclasses import dataclass, field
import numpy as np
from datetime import datetime


@dataclass
class EpisodeStats:
    """Statistics for a single episode."""
    
    episode_num: int
    total_reward: float
    length: int
    goals_scored: int = 0
    goals_conceded: int = 0
    ball_touches: int = 0
    saves: int = 0
    demos: int = 0
    boost_used: float = 0.0
    average_speed: float = 0.0
    
    # Reward breakdown
    reward_breakdown: Dict[str, float] = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        return {
            "episode_num": self.episode_num,
            "total_reward": self.total_reward,
            "length": self.length,
            "goals_scored": self.goals_scored,
            "goals_conceded": self.goals_conceded,
            "ball_touches": self.ball_touches,
            "saves": self.saves,
            "demos": self.demos,
            "boost_used": self.boost_used,
            "average_speed": self.average_speed,
            "reward_breakdown": self.reward_breakdown,
        }


class StatsCollector:
    """
    Collects and aggregates statistics during training/evaluation.
    
    Tracks:
    - Episode rewards and lengths
    - Game-specific stats (goals, saves, etc.)
    - Reward component breakdowns
    - Performance trends over time
    """
    
    def __init__(
        self,
        window_size: int = 100,
        save_dir: Optional[str] = None,
    ):
        """
        Initialize stats collector.
        
        Args:
            window_size: Size of rolling window for averages
            save_dir: Directory to save stats (optional)
        """
        self.window_size = window_size
        self.save_dir = save_dir
        
        # Episode tracking
        self.episodes: List[EpisodeStats] = []
        self.current_episode: Optional[EpisodeStats] = None
        
        # Rolling windows
        self.reward_window = deque(maxlen=window_size)
        self.length_window = deque(maxlen=window_size)
        self.goals_window = deque(maxlen=window_size)
        self.saves_window = deque(maxlen=window_size)
        
        # Reward breakdown tracking
        self.reward_components = defaultdict(lambda: deque(maxlen=window_size))
        
        # Step-level tracking
        self.step_count = 0
        self.episode_count = 0
        
        # Best performance tracking
        self.best_reward = float("-inf")
        self.best_episode = 0
    
    def start_episode(self):
        """Start tracking a new episode."""
        self.current_episode = EpisodeStats(
            episode_num=self.episode_count,
            total_reward=0.0,
            length=0,
        )
        self.episode_count += 1
    
    def add_step(
        self,
        reward: float,
        info: Optional[Dict[str, Any]] = None,
        reward_breakdown: Optional[Dict[str, float]] = None,
    ):
        """
        Add a step to the current episode.
        
        Args:
            reward: Reward for this step
            info: Additional info from environment
            reward_breakdown: Breakdown of reward components
        """
        if self.current_episode is None:
            self.start_episode()
        
        self.current_episode.total_reward += reward
        self.current_episode.length += 1
        self.step_count += 1
        
        # Track reward breakdown
        if reward_breakdown:
            for name, value in reward_breakdown.items():
                self.current_episode.reward_breakdown[name] = \
                    self.current_episode.reward_breakdown.get(name, 0.0) + value
        
        # Track info stats
        if info:
            if info.get("goal_scored", False):
                self.current_episode.goals_scored += 1
            if info.get("goal_conceded", False):
                self.current_episode.goals_conceded += 1
            if info.get("ball_touch", False):
                self.current_episode.ball_touches += 1
            if info.get("save", False):
                self.current_episode.saves += 1
            if info.get("demo", False):
                self.current_episode.demos += 1
    
    def end_episode(self) -> EpisodeStats:
        """End the current episode and record stats."""
        if self.current_episode is None:
            raise RuntimeError("No episode in progress")
        
        episode = self.current_episode
        
        # Add to rolling windows
        self.reward_window.append(episode.total_reward)
        self.length_window.append(episode.length)
        self.goals_window.append(episode.goals_scored)
        self.saves_window.append(episode.saves)
        
        # Add reward breakdown to rolling windows
        for name, value in episode.reward_breakdown.items():
            self.reward_components[name].append(value)
        
        # Track best performance
        if episode.total_reward > self.best_reward:
            self.best_reward = episode.total_reward
            self.best_episode = episode.episode_num
        
        # Store episode
        self.episodes.append(episode)
        self.current_episode = None
        
        return episode
    
    def get_stats(self) -> Dict[str, Any]:
        """Get current statistics."""
        stats = {
            "total_steps": self.step_count,
            "total_episodes": self.episode_count,
            "best_reward": self.best_reward,
            "best_episode": self.best_episode,
        }
        
        # Rolling averages
        if self.reward_window:
            stats["mean_reward"] = np.mean(self.reward_window)
            stats["std_reward"] = np.std(self.reward_window)
            stats["min_reward"] = np.min(self.reward_window)
            stats["max_reward"] = np.max(self.reward_window)
        
        if self.length_window:
            stats["mean_length"] = np.mean(self.length_window)
        
        if self.goals_window:
            stats["mean_goals"] = np.mean(self.goals_window)
        
        if self.saves_window:
            stats["mean_saves"] = np.mean(self.saves_window)
        
        # Reward component averages
        reward_avgs = {}
        for name, values in self.reward_components.items():
            if values:
                reward_avgs[name] = np.mean(values)
        stats["reward_components"] = reward_avgs
        
        return stats
    
    def get_summary(self) -> str:
        """Get a formatted summary string."""
        stats = self.get_stats()
        
        summary = [
            f"Episodes: {stats['total_episodes']}",
            f"Steps: {stats['total_steps']}",
            f"Mean Reward: {stats.get('mean_reward', 0):.2f} ± {stats.get('std_reward', 0):.2f}",
            f"Best Reward: {stats['best_reward']:.2f} (Episode {stats['best_episode']})",
            f"Mean Length: {stats.get('mean_length', 0):.1f}",
            f"Mean Goals: {stats.get('mean_goals', 0):.2f}",
            f"Mean Saves: {stats.get('mean_saves', 0):.2f}",
        ]
        
        return " | ".join(summary)
    
    def save(self, filename: Optional[str] = None):
        """
        Save statistics to file.
        
        Args:
            filename: Output filename (optional)
        """
        if self.save_dir is None:
            return
        
        os.makedirs(self.save_dir, exist_ok=True)
        
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"stats_{timestamp}.json"
        
        filepath = os.path.join(self.save_dir, filename)
        
        data = {
            "stats": self.get_stats(),
            "episodes": [ep.to_dict() for ep in self.episodes],
        }
        
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)
        
        print(f"Stats saved to: {filepath}")
    
    def load(self, filepath: str):
        """
        Load statistics from file.
        
        Args:
            filepath: Path to stats file
        """
        with open(filepath, "r") as f:
            data = json.load(f)
        
        # Restore episodes
        self.episodes = []
        for ep_data in data.get("episodes", []):
            episode = EpisodeStats(
                episode_num=ep_data["episode_num"],
                total_reward=ep_data["total_reward"],
                length=ep_data["length"],
                goals_scored=ep_data.get("goals_scored", 0),
                goals_conceded=ep_data.get("goals_conceded", 0),
                ball_touches=ep_data.get("ball_touches", 0),
                saves=ep_data.get("saves", 0),
                demos=ep_data.get("demos", 0),
                boost_used=ep_data.get("boost_used", 0.0),
                average_speed=ep_data.get("average_speed", 0.0),
                reward_breakdown=ep_data.get("reward_breakdown", {}),
            )
            self.episodes.append(episode)
        
        # Restore counters
        self.episode_count = len(self.episodes)
        self.step_count = sum(ep.length for ep in self.episodes)
        
        # Restore rolling windows
        for ep in self.episodes[-self.window_size:]:
            self.reward_window.append(ep.total_reward)
            self.length_window.append(ep.length)
            self.goals_window.append(ep.goals_scored)
            self.saves_window.append(ep.saves)
        
        # Restore best
        if self.episodes:
            best_ep = max(self.episodes, key=lambda x: x.total_reward)
            self.best_reward = best_ep.total_reward
            self.best_episode = best_ep.episode_num
        
        print(f"Loaded stats from: {filepath}")
    
    def reset(self):
        """Reset all statistics."""
        self.episodes = []
        self.current_episode = None
        self.reward_window.clear()
        self.length_window.clear()
        self.goals_window.clear()
        self.saves_window.clear()
        self.reward_components.clear()
        self.step_count = 0
        self.episode_count = 0
        self.best_reward = float("-inf")
        self.best_episode = 0


class TrainingStats:
    """
    High-level training statistics tracker.
    
    Combines episode stats with training metrics like loss, learning rate, etc.
    """
    
    def __init__(self, save_dir: Optional[str] = None):
        self.save_dir = save_dir
        self.collector = StatsCollector(save_dir=save_dir)
        
        # Training metrics
        self.policy_losses = deque(maxlen=1000)
        self.value_losses = deque(maxlen=1000)
        self.entropies = deque(maxlen=1000)
        self.learning_rates = deque(maxlen=1000)
        
        # Timestep tracking
        self.timesteps = []
        self.timestamps = []
    
    def log_training_step(
        self,
        timesteps: int,
        policy_loss: float,
        value_loss: float,
        entropy: float,
        learning_rate: float,
    ):
        """Log a training step."""
        self.timesteps.append(timesteps)
        self.timestamps.append(datetime.now().isoformat())
        self.policy_losses.append(policy_loss)
        self.value_losses.append(value_loss)
        self.entropies.append(entropy)
        self.learning_rates.append(learning_rate)
    
    def get_training_stats(self) -> Dict[str, Any]:
        """Get training-specific statistics."""
        return {
            "mean_policy_loss": np.mean(self.policy_losses) if self.policy_losses else 0,
            "mean_value_loss": np.mean(self.value_losses) if self.value_losses else 0,
            "mean_entropy": np.mean(self.entropies) if self.entropies else 0,
            "current_learning_rate": self.learning_rates[-1] if self.learning_rates else 0,
            "total_timesteps": self.timesteps[-1] if self.timesteps else 0,
        }
    
    def save(self, filename: Optional[str] = None):
        """Save all statistics."""
        self.collector.save(filename)