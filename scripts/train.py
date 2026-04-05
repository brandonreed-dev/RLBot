#!/usr/bin/env python
"""
Training script for Rocket League bot.

Usage:
    python scripts/train.py --config config/default.yaml --run-name v1_base
"""

import argparse
import os
import sys
import yaml

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np

from training.environment import make_env, DummyEnv
from training.ppo import PPOTrainer, build_trainer
from rewards.combined import build_reward_from_dict
from models.actor_critic import build_model


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train Rocket League bot")
    
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="ppo_run",
        help="Name for this training run",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Override total timesteps from config",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to use for training",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable Weights & Biases logging",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )
    
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    """Main training function."""
    args = parse_args()
    
    # Load configuration
    print(f"Loading config from: {args.config}")
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.no_wandb:
        config["training"]["use_wandb"] = False
    
    if args.timesteps is not None:
        config["training"]["timesteps_per_run"] = args.timesteps
    
    # Set random seed
    if args.seed is not None:
        set_seed(args.seed)
        print(f"Set random seed to: {args.seed}")
    
    # Print configuration
    print("\n" + "=" * 50)
    print("Training Configuration")
    print("=" * 50)
    print(f"Run name: {args.run_name}")
    print(f"Total timesteps: {config['training'].get('timesteps_per_run', 100_000_000):,}")
    print(f"Learning rate: {config['training'].get('learning_rate', 3e-4)}")
    print(f"Batch size: {config['training'].get('batch_size', 4096)}")
    print(f"Device: {args.device}")
    print("=" * 50 + "\n")
    
    # Build reward function
    print("Building reward function...")
    reward_fn = build_reward_from_dict(config)
    print(f"Reward function: {reward_fn}")
    
    # Create environment
    print("Creating environment...")
    try:
        env = make_env(config, reward_fn=reward_fn)
        # Check if RLGym environment was actually created
        if env.env is None:
            print("RLGym environment not available, using dummy environment for testing...")
            env = DummyEnv()
        else:
            print(f"Environment created successfully")
        print(f"  Observation dim: {env.observation_dim}")
        print(f"  Action dim: {env.action_dim}")
    except RuntimeError as e:
        print(f"Warning: {e}")
        print("Using dummy environment for testing...")
        env = DummyEnv()
    
    # Update config with environment dimensions
    config["input_dim"] = env.observation_dim
    config["action_dim"] = env.action_dim
    
    # Build trainer
    print("Building PPO trainer...")
    trainer = build_trainer(config, device=args.device)
    
    # Load checkpoint if provided
    if args.checkpoint is not None:
        print(f"Loading checkpoint from: {args.checkpoint}")
        trainer.load(args.checkpoint)
    
    # Start training
    total_timesteps = config["training"].get("timesteps_per_run", 100_000_000)
    
    try:
        trainer.train(
            env=env,
            total_timesteps=total_timesteps,
            run_name=args.run_name,
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        # Save checkpoint on interrupt
        checkpoint_dir = os.path.join(config["training"].get("save_path", "checkpoints/"), args.run_name)
        os.makedirs(checkpoint_dir, exist_ok=True)
        interrupt_path = os.path.join(checkpoint_dir, "interrupted.pt")
        trainer.save(interrupt_path)
        print(f"Saved interrupted checkpoint to: {interrupt_path}")
    finally:
        env.close()
    
    print("\nTraining complete!")


if __name__ == "__main__":
    main()