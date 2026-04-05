#!/usr/bin/env python
"""
Evaluation script for Rocket League bot.

Usage:
    python scripts/evaluate.py --checkpoint checkpoints/v1_base/final.pt --opponent Nexto
"""

import argparse
import os
import sys
import yaml
import json
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from collections import defaultdict

from training.environment import make_env, DummyEnv
from models.actor_critic import build_model


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate Rocket League bot")
    
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
        help="Number of episodes to evaluate",
    )
    parser.add_argument(
        "--opponent",
        type=str,
        default=None,
        help="Opponent bot type (Nexto, Necto, etc.)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to use for inference",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render the environment during evaluation",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save evaluation results (JSON)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed episode information",
    )
    
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


class Evaluator:
    """
    Evaluator for Rocket League bot.
    
    Runs evaluation episodes and collects statistics.
    """
    
    def __init__(
        self,
        model,
        env,
        device: str = "auto",
    ):
        """
        Initialize evaluator.
        
        Args:
            model: Trained model
            env: Environment to evaluate in
            device: Device for inference
        """
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        self.model = model.to(self.device)
        self.model.eval()
        self.env = env
        
        # Statistics
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_stats = defaultdict(list)
    
    def evaluate(
        self,
        num_episodes: int = 100,
        render: bool = False,
        verbose: bool = False,
    ) -> dict:
        """
        Run evaluation episodes.
        
        Args:
            num_episodes: Number of episodes to run
            render: Whether to render the environment
            verbose: Whether to print detailed info
        
        Returns:
            Dictionary of evaluation statistics
        """
        print(f"Running {num_episodes} evaluation episodes...")
        
        for episode in range(num_episodes):
            obs, _ = self.env.reset()
            episode_reward = 0
            episode_length = 0
            done = False
            
            # Episode-specific stats
            goals_scored = 0
            goals_conceded = 0
            ball_touches = 0
            
            while not done:
                # Get action from model (deterministic)
                with torch.no_grad():
                    obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
                    action, _, _, _ = self.model.get_action(obs_tensor, deterministic=True)
                    action = action.squeeze(0).cpu().numpy()
                
                # Take step
                obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                
                episode_reward += reward
                episode_length += 1
                
                # Track stats from info
                if "goal_scored" in info and info["goal_scored"]:
                    goals_scored += 1
                if "goal_conceded" in info and info["goal_conceded"]:
                    goals_conceded += 1
                if "ball_touch" in info and info["ball_touch"]:
                    ball_touches += 1
                
                if render:
                    self.env.render()
            
            # Record episode stats
            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(episode_length)
            self.episode_stats["goals_scored"].append(goals_scored)
            self.episode_stats["goals_conceded"].append(goals_conceded)
            self.episode_stats["ball_touches"].append(ball_touches)
            
            if verbose:
                print(
                    f"Episode {episode + 1}: "
                    f"Reward={episode_reward:.2f}, "
                    f"Length={episode_length}, "
                    f"Goals={goals_scored}, "
                    f"Conceded={goals_conceded}"
                )
            
            # Progress update
            if (episode + 1) % 10 == 0:
                mean_reward = np.mean(self.episode_rewards[-10:])
                print(f"  Completed {episode + 1}/{num_episodes} episodes (mean reward: {mean_reward:.2f})")
        
        return self.get_statistics()
    
    def get_statistics(self) -> dict:
        """Get evaluation statistics."""
        stats = {
            "num_episodes": len(self.episode_rewards),
            "mean_reward": np.mean(self.episode_rewards),
            "std_reward": np.std(self.episode_rewards),
            "min_reward": np.min(self.episode_rewards),
            "max_reward": np.max(self.episode_rewards),
            "mean_length": np.mean(self.episode_lengths),
            "mean_goals_scored": np.mean(self.episode_stats["goals_scored"]),
            "mean_goals_conceded": np.mean(self.episode_stats["goals_conceded"]),
            "mean_ball_touches": np.mean(self.episode_stats["ball_touches"]),
        }
        
        # Win rate (more goals than conceded)
        wins = sum(
            1 for s, c in zip(self.episode_stats["goals_scored"], self.episode_stats["goals_conceded"])
            if s > c
        )
        stats["win_rate"] = wins / len(self.episode_rewards) if self.episode_rewards else 0
        
        return stats


def main():
    """Main evaluation function."""
    args = parse_args()
    
    # Load configuration
    print(f"Loading config from: {args.config}")
    config = load_config(args.config)
    
    # Set device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"Using device: {device}")
    
    # Create environment
    print("Creating environment...")
    try:
        env = make_env(config)
        print(f"Environment created successfully")
    except RuntimeError as e:
        print(f"Warning: {e}")
        print("Using dummy environment for testing...")
        env = DummyEnv()
    
    # Update config with environment dimensions
    config["input_dim"] = env.observation_dim
    config["action_dim"] = env.action_dim
    
    # Build model
    print("Building model...")
    model = build_model(config)
    
    # Load checkpoint
    print(f"Loading checkpoint from: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    
    # Create evaluator
    evaluator = Evaluator(model, env, device=device)
    
    # Run evaluation
    stats = evaluator.evaluate(
        num_episodes=args.episodes,
        render=args.render,
        verbose=args.verbose,
    )
    
    # Print results
    print("\n" + "=" * 50)
    print("Evaluation Results")
    print("=" * 50)
    print(f"Episodes: {stats['num_episodes']}")
    print(f"Mean Reward: {stats['mean_reward']:.2f} ± {stats['std_reward']:.2f}")
    print(f"Min/Max Reward: {stats['min_reward']:.2f} / {stats['max_reward']:.2f}")
    print(f"Mean Episode Length: {stats['mean_length']:.1f}")
    print(f"Mean Goals Scored: {stats['mean_goals_scored']:.2f}")
    print(f"Mean Goals Conceded: {stats['mean_goals_conceded']:.2f}")
    print(f"Win Rate: {stats['win_rate']:.1%}")
    print(f"Mean Ball Touches: {stats['mean_ball_touches']:.1f}")
    print("=" * 50 + "\n")
    
    # Save results
    if args.output:
        results = {
            "checkpoint": args.checkpoint,
            "opponent": args.opponent,
            "timestamp": datetime.now().isoformat(),
            "statistics": stats,
        }
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to: {args.output}")
    
    env.close()


if __name__ == "__main__":
    main()