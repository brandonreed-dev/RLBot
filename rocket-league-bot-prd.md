# Product Requirements Document: AI-Powered Rocket League Bot

**Version:** 1.0  
**Date:** February 21, 2026  
**Status:** Draft

---

## 1. Overview

### 1.1 Vision
Build the most competitive AI-powered Rocket League bot by leveraging modern machine learning techniques, rapid iteration, and AI-assisted development. The goal is a streamlined training and testing pipeline that allows fast experimentation and incremental improvement.

### 1.2 Goals
- Develop a bot capable of performing at a high competitive rank (Diamond+)
- Minimize iteration time between training runs and behavioral testing
- Use AI tooling (LLM-assisted coding) to accelerate development and debugging
- Create a modular architecture so individual skills (aerials, boost management, rotations) can be tuned independently

### 1.3 Non-Goals
- Building a bot for ranked competitive play or violating Psyonix ToS
- Multiplayer deployment or real-time online matchmaking integration (initially)
- Custom game engine or physics simulation from scratch

---

## 2. Technology Stack

| Component | Technology | Rationale |
|---|---|---|
| Bot Framework | [RLBot](https://rlbot.org/) | Open-source, supports custom bots, rich community |
| ML Framework | PyTorch + [RLGym](https://rlgym.org/) | GPU-accelerated RL training with RL-specific abstractions |
| Training Algorithm | PPO (Proximal Policy Optimization) | Stable, well-documented, proven in RL game bots |
| Physics Engine | RocketSim | Fast headless simulation for training without game running |
| Language | Python 3.11+ | Ecosystem compatibility |
| Experiment Tracking | Weights & Biases (W&B) | Track metrics, compare runs, visualize reward curves |
| Version Control | Git + GitHub | Code and model checkpoint versioning |
| Dev Environment | VS Code + GitHub Copilot / Claude | AI-assisted coding |

---

## 3. Architecture

### 3.1 System Components

```
┌─────────────────────────────────────────────────────────────┐
│                     Training Pipeline                        │
│                                                             │
│  RocketSim ──► RLGym Env ──► PPO Agent ──► Model Checkpoint │
│                    │                           │             │
│              Reward Shaping              W&B Logging        │
└─────────────────────────────────────────────────────────────┘
                          │
                    Model Checkpoint
                          │
┌─────────────────────────────────────────────────────────────┐
│                      Testing Pipeline                        │
│                                                             │
│  RLBot Framework ──► Rocket League ──► Replay Analysis      │
│                           │                                  │
│                    Bot Controller               Stats Export │
└─────────────────────────────────────────────────────────────┘
```

### 3.2 Module Breakdown

**`/bot`** — RLBot controller, loads model and interfaces with game  
**`/training`** — RLGym environment config, reward functions, training scripts  
**`/rewards`** — Modular reward function library  
**`/models`** — Neural network architecture definitions  
**`/checkpoints`** — Saved model weights, organized by run  
**`/analysis`** — Replay parsing, stat collection, performance dashboards  
**`/scripts`** — Utility scripts for launching training, testing, and evaluation  
**`/config`** — YAML-based configuration for hyperparameters and reward weights  

---

## 4. Core Features

### 4.1 Training System

#### Reward Function (Modular Design)
Each reward component is independently weighted via config to allow fast tuning without code changes.

| Reward Component | Description | Initial Weight |
|---|---|---|
| Ball Touch | Reward for making contact with ball | 0.1 |
| Ball Velocity Toward Goal | Reward for hitting ball toward opponent goal | 0.3 |
| Goal Scored | Large reward for scoring | 10.0 |
| Goal Conceded | Large penalty for conceding | -5.0 |
| Boost Pickup | Small reward for collecting boost | 0.05 |
| Aerial Contact | Reward for aerial touches | 0.2 |
| Demo | Reward for demolishing opponent | 1.0 |
| Save | Reward for blocking shots | 3.0 |
| Positioning (KNN) | Reward for being in correct rotation position | 0.15 |

#### Training Configuration (YAML)
```yaml
training:
  algorithm: PPO
  timesteps_per_run: 100_000_000
  num_envs: 32            # parallel environments via RocketSim
  learning_rate: 3e-4
  gamma: 0.99
  clip_range: 0.2
  batch_size: 4096

rewards:
  ball_touch: 0.1
  ball_velocity_toward_goal: 0.3
  goal_scored: 10.0
  goal_conceded: -5.0
  ...
```

### 4.2 Neural Network Architecture

**Input Layer:** Observation vector from game state  
- Ball position/velocity (6)
- Agent position/velocity/rotation (9)
- Opponent position/velocity/rotation (9)
- Boost amount (1)
- On ground, has flip, is demoed (3)

**Network:** MLP with residual connections  
- Input → 512 → 512 → 256 → Action output  
- Activation: ELU  
- Separate policy and value heads

**Output Layer:** Discrete or continuous action space  
- Throttle, Steer, Pitch, Yaw, Roll, Jump, Boost, Handbrake

### 4.3 Fast Iteration Pipeline

The core principle is **train → test → analyze → adjust** in under 30 minutes per cycle.

**Step 1 — Train:** Launch headless training using RocketSim (no game client needed)
```bash
python scripts/train.py --config config/default.yaml --run-name v1_base
```

**Step 2 — Evaluate:** Run bot against hardcoded bot or prior checkpoint in RLBot
```bash
python scripts/evaluate.py --checkpoint checkpoints/v1_base/final.pt --opponent Nexto
```

**Step 3 — Analyze:** Review W&B dashboard + replay stats
```bash
python scripts/analyze_replay.py --replay replays/latest.replay
```

**Step 4 — Adjust:** Modify reward weights or architecture in YAML/code, re-run

### 4.4 Testing & Evaluation

| Test Type | Description | Frequency |
|---|---|---|
| Self-play | Bot vs. prior version of itself | Every training run |
| Benchmark opponents | vs. Nexto, Necto, or scripted bots | Every training run |
| Human testing | Developer plays against bot | Weekly |
| Replay review | Manual analysis of replays | Weekly |
| Skill drills | Isolated scenarios (aerials, 1v0 shots) | Per skill improvement |

---

## 5. Skill Development Roadmap

### Phase 1 — Foundation (Weeks 1–2)
- [ ] Environment setup (RLBot + RLGym + RocketSim)
- [ ] Basic PPO agent that can hit the ball
- [ ] W&B logging integrated
- [ ] YAML config for reward weights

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
- [ ] Architecture experiments (LSTM for memory, attention)
- [ ] Curriculum learning (progressive difficulty)

---

## 6. Development Workflow

### AI-Assisted Coding Guidelines
- Use Claude or Copilot to generate reward functions, boilerplate, and training scripts
- Prompt with context: paste current reward config + describe desired behavior change
- Review all AI-generated code before running; validate reward shapes mathematically
- Use AI to debug W&B curves: paste metrics and ask for diagnosis

### Git Workflow
- `main` — stable, tested checkpoints only
- `dev` — active development
- `exp/[name]` — experiment branches (reward experiments, architecture changes)
- Tag releases with checkpoint metadata: `v1.2_diamond_golds`

---

## 7. Metrics & Success Criteria

| Metric | Target | How Measured |
|---|---|---|
| Goals per game vs. Nexto | > 2.0 | RLBot match stats |
| Goals conceded vs. Nexto | < 3.0 | RLBot match stats |
| Win rate vs. Necto | > 50% | 100-game sample |
| Aerial success rate | > 40% | Replay analysis |
| Avg boost at time of touch | > 30 | Replay analysis |
| Training time per 100M steps | < 2 hours | W&B timestamps |
| Iteration cycle time | < 30 min | Developer log |

---

## 8. Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Reward hacking (bot finds unintended shortcuts) | High | Playtest frequently; clip extreme behaviors in reward function |
| Training instability | Medium | Use PPO with conservative clip range; save checkpoints frequently |
| RocketSim physics mismatch | Medium | Validate in actual game client; add noise to training |
| Slow iteration cycles | High | Use headless RocketSim; parallelize environments |
| Scope creep on skill development | Medium | Stick to phase milestones; don't add new skills until prior phase is stable |

---

## 9. Dependencies & Setup

### Prerequisites
```bash
# Python environment
python -m venv rl_env
source rl_env/bin/activate
pip install rlgym rlgym-sim stable-baselines3 wandb torch

# RLBot
pip install rlbot

# RocketSim (for headless training)
pip install rocketsim
```

### First Run
```bash
git clone https://github.com/yourname/rl-bot
cd rl-bot
cp config/default.yaml config/my_run.yaml
python scripts/train.py --config config/my_run.yaml --run-name my_first_run
```

---

## 10. References

- [RLBot Documentation](https://rlbot.org/)
- [RLGym GitHub](https://github.com/lucas-emery/rocket-league-gym)
- [Necto Bot (reference implementation)](https://github.com/Rolv-Arild/Necto)
- [RocketSim](https://github.com/ZealanL/RocketSim)
- [PPO Paper (Schulman et al., 2017)](https://arxiv.org/abs/1707.06347)

---

*This document is a living PRD. Update version and date with each significant change.*
