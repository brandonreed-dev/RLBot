# AI-Powered Rocket League Bot

A competitive Rocket League bot trained using Proximal Policy Optimization (PPO) and modern reinforcement learning techniques.

## Overview

This project implements an AI-powered Rocket League bot capable of competing at a high level. It uses:

- **PPO (Proximal Policy Optimization)** for stable policy learning
- **RLGym** for the Rocket League gym environment
- **RocketSim** for fast headless training
- **RLBot** for integration with the actual game
- **Weights & Biases** for experiment tracking

## Project Structure

```
rl-bot/
├── bot/                    # RLBot controller interface
│   ├── __init__.py
│   └── controller.py       # Game integration
├── config/                 # YAML configuration files
│   └── default.yaml        # Default training config
├── models/                 # Neural network definitions
│   ├── __init__.py
│   ├── actor_critic.py     # PPO actor-critic network
│   └── encoder.py          # State encoding
├── rewards/                # Modular reward functions
│   ├── __init__.py
│   ├── base.py             # Base reward classes
│   ├── ball_rewards.py     # Ball-related rewards
│   ├── boost_rewards.py    # Boost management rewards
│   ├── aerial_rewards.py   # Aerial rewards
│   ├── combat_rewards.py   # Demo/save rewards
│   ├── positioning_rewards.py
│   └── combined.py         # Reward aggregation
├── training/               # Training pipeline
│   ├── __init__.py
│   ├── environment.py      # RLGym environment wrapper
│   └── ppo.py              # PPO trainer
├── analysis/               # Replay analysis tools
│   ├── __init__.py
│   ├── replay_parser.py    # Replay file parsing
│   └── stats_collector.py  # Statistics tracking
├── scripts/                # Utility scripts
│   ├── train.py            # Training script
│   └── evaluate.py         # Evaluation script
├── checkpoints/            # Legacy exploratory checkpoints
├── artifacts/              # Writable run artifacts (checkpoints, eval JSON)
├── replays/                # Replay files for analysis
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

## Quick Start

### 1. Prerequisites

- Python 3.11+
- Rocket League (installed via Steam or Epic)
- CUDA-capable GPU (recommended for training)

### 2. Installation

```bash
# Clone the repository
git clone https://github.com/yourname/rl-bot.git
cd rl-bot

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install RLBot (if not included in requirements)
pip install rlbot

# Install RLGym and RocketSim
pip install rlgym rlgym-sim
```

### 3. Training

Start training with default configuration:

```bash
python scripts/train.py --config config/default.yaml --run-name v1_base
```

> **Note:** W&B logging is disabled by default. To enable it:
> 1. Log in: `wandb login`
> 2. Set `use_wandb: true` in your config file

Training options:

```bash
python scripts/train.py \
    --config config/default.yaml \
    --run-name my_experiment \
    --timesteps 10000000 \
    --device cuda \
    --seed 42
```

Resume from checkpoint:

```bash
python scripts/train.py \
    --config config/default.yaml \
    --run-name v1_base_continued \
    --checkpoint artifacts/checkpoints/v1_base/final.pt
```

### 4. Evaluation

Evaluate a trained model:

```bash
python scripts/evaluate.py \
    --checkpoint artifacts/checkpoints/v1_base/final.pt \
    --episodes 100 \
    --verbose
```

Evaluation results are saved to `artifacts/evaluations/` by default.

### 5. Running in Rocket League

To use the bot in the actual game:

1. Ensure Rocket League is running
2. Run the RLBot framework with your bot configuration
3. The bot will connect and control a car in-game

Quick local option:

```bash
python bot/standalone.py
```

That standalone launcher defaults to `bot/rlbot.cfg` and will try to self-spawn through RLBot for local testing. The bot bundle files live in `bot/`:

- `bot/standalone.py` for standalone launching
- `bot/rlbot.cfg` for RLBot configuration
- `bot/appearance.cfg` for the in-game loadout

To watch a different model in game, update `model_path` inside `bot/rlbot.cfg`.

If the bot does not automatically appear in RLBot's bot list, load the top-level config file manually:

```text
RL-Learning-Bot.cfg
```

RLBot typically does not auto-discover arbitrary repos unless they are inside one of its scanned botpack folders.

## Configuration

The training configuration is defined in YAML files. Key settings:

```yaml
training:
  algorithm: PPO
  timesteps_per_run: 100_000_000
  learning_rate: 3e-4
  batch_size: 4096
  gamma: 0.99
  clip_range: 0.2
  save_path: artifacts/checkpoints/

rewards:
  ball_touch: 0.1
  ball_velocity_toward_goal: 0.3
  goal_scored: 10.0
  goal_conceded: -5.0
  boost_pickup: 0.05
  aerial_contact: 0.2
  demo: 1.0
  save: 3.0
  positioning_knn: 0.15

model:
  hidden_sizes: [512, 512, 256]
  activation: "elu"
  use_residual: true
```

## Reward Function Design

The reward function is modular, allowing independent tuning of each component:

| Reward Component | Description | Default Weight |
|-----------------|-------------|----------------|
| Ball Touch | Reward for ball contact | 0.5 |
| Ball Approach | Reward for reducing distance to the ball | 0.12 |
| Player Velocity Toward Ball | Reward for moving toward the ball with useful momentum | 0.08 |
| Facing Ball | Reward for orienting the car toward the ball | 0.04 |
| Ball Velocity Toward Goal | Reward for hitting ball toward opponent goal | 0.35 |
| Ball Goal Distance Delta | Reward for moving the ball closer to the opponent goal | 0.18 |
| Goal Scored | Large reward for scoring | 10.0 |
| Goal Conceded | Penalty for conceding | -5.0 |
| Boost Pickup | Reward for collecting boost | 0.05 |
| Aerial Contact | Reward for aerial touches | 0.2 |
| Demo | Reward for demolitions | 1.0 |
| Save | Reward for saves | 3.0 |
| Positioning | Reward for good positioning | 0.08 |

## Training Pipeline

The training pipeline follows an iterative cycle:

1. **Train**: Run headless training using RocketSim
2. **Evaluate**: Test against benchmark opponents
3. **Analyze**: Review W&B dashboards and replay stats
4. **Adjust**: Modify reward weights or hyperparameters
5. **Repeat**

Target iteration time: **< 30 minutes per cycle**

## Real Baseline Notes

- Training and evaluation now use a real RLGym + RocketSim environment with a shared 28-feature observation contract.
- The learner controls the primary blue car in a 1v1 match; the opponent is a simple in-environment heuristic chaser used as a baseline adversary.
- New runs save to `artifacts/checkpoints/` because the legacy `checkpoints/` tree is treated as read-only exploratory history in this workspace.

## Development Roadmap

### Phase 1 — Foundation (Weeks 1–2)
- [x] Environment setup (RLBot + RLGym + RocketSim)
- [x] Basic PPO agent that can hit the ball
- [x] W&B logging integrated
- [x] YAML config for reward weights

### Phase 2 — Core Mechanics (Weeks 3–5)
- [ ] Consistent ball contact and goal scoring
- [ ] Boost management
- [ ] Basic ground dribbling
- [ ] Defensive positioning

### Phase 3 — Intermediate Play (Weeks 6–9)
- [ ] Aerials
- [ ] Wall play
- [ ] Team rotation (if 2v2/3v3)
- [ ] Kickoff behavior

### Phase 4 — Advanced Skills (Weeks 10–14)
- [ ] Flip resets
- [ ] Musty flick / ceiling shots
- [ ] Adaptive opponent reading
- [ ] Pressure + demo strategy

### Phase 5 — Optimization (Ongoing)
- [ ] Reward function fine-tuning
- [ ] Architecture experiments (LSTM, attention)
- [ ] Curriculum learning

## Metrics & Success Criteria

| Metric | Target | How Measured |
|--------|--------|--------------|
| Goals per game vs. Nexto | > 2.0 | RLBot match stats |
| Goals conceded vs. Nexto | < 3.0 | RLBot match stats |
| Win rate vs. Necto | > 50% | 100-game sample |
| Aerial success rate | > 40% | Replay analysis |
| Training time per 100M steps | < 2 hours | W&B timestamps |

## Troubleshooting

### Common Issues

**RLGym not found:**
```bash
pip install rlgym rlgym-sim
```

**CUDA out of memory:**
- Reduce `batch_size` in config
- Reduce `num_envs` (parallel environments)

**RocketSim physics mismatch:**
- Validate in actual game client regularly
- Add noise to training observations

**Reward hacking:**
- Playtest frequently
- Clip extreme behaviors in reward function
- Use W&B to monitor reward component distributions

## References

- [RLBot Documentation](https://rlbot.org/)
- [RLGym GitHub](https://github.com/lucas-emery/rocket-league-gym)
- [Necto Bot](https://github.com/Rolv-Arild/Necto)
- [RocketSim](https://github.com/ZealanL/RocketSim)
- [PPO Paper](https://arxiv.org/abs/1707.06347)

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- The RLBot community for the excellent framework
- RLGym developers for the RL-specific gym environment
- Psyonix for creating Rocket League
